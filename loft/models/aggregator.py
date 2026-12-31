import math
from collections.abc import Callable

import torch
import torch.nn as nn

from loft.models.heads import CameraEncoder, CameraHead
from loft.models.layers import Mlp, RopePositionEmbedding, SelfAttentionBlock
from loft.models.layers.utils import named_apply
from loft.models.layers.vision_transformer import DinoVisionTransformer, init_weights_vit
from loft.utils.pose_enc import pose_encoding_to_se3, se3_to_pose_encoding
from loft.utils.reference_frame import validate_reference_frame_idx
from loft.utils.se3 import damped_se3_update

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]
_MIN_FOV = 1e-4
_MAX_FOV = math.pi - _MIN_FOV


class LoopedAggregator(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth_lb1: int = 8,
        depth_lb2: int = 8,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        cached_iteration_indices: tuple[int, ...] = (3, 7, 11, 15),
        camera_encoder_depth: int = 2,
        camera_head_trunk_depth: int = 2,
        canonical_fov_deg: float = 60.0,
        alpha_start: float = 0.5,
        alpha_end: float = 0.8,
        use_middle_frame_as_reference: bool = True,
        patch_embed_depth: int = 24,
        camera_prior_hold: bool = True,
        adaptive_window: bool = False,
    ) -> None:
        super().__init__()

        if depth_lb1 < 1 or depth_lb2 < 1:
            raise ValueError(f"depth_lb1/depth_lb2 must be >= 1, got {depth_lb1}/{depth_lb2}")

        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens
        self.use_middle_frame_as_reference = use_middle_frame_as_reference
        self.lb1_patch_token_start = num_register_tokens
        self.lb2_patch_token_start = 1 + num_register_tokens
        self.depth_lb1 = depth_lb1
        self.depth_lb2 = depth_lb2
        self.total_iterations = depth_lb1 + depth_lb2
        self.cached_iteration_indices = set(cached_iteration_indices)

        for index in cached_iteration_indices:
            if index < 0 or index >= self.total_iterations:
                raise ValueError(
                    f"cached_iteration_indices contains invalid index {index} "
                    f"for depth_lb1={depth_lb1}, depth_lb2={depth_lb2}"
                )

        self.patch_embed = _build_patch_embed(
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=patch_embed_depth,
            num_heads=num_heads,
        )
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100,
            normalize_coords="max",
            dtype=torch.float32,
        )

        def _make_block() -> SelfAttentionBlock:
            return SelfAttentionBlock(
                dim=embed_dim,
                num_heads=num_heads,
                ffn_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                ffn_layer=Mlp,
                init_values=1e-5,
                use_qk_norm=True,
                mask_k_bias=True,
            )

        self.lb1_frame_block = _make_block()
        self.lb1_inter_block = _make_block()
        self.lb2_frame_block = _make_block()
        self.lb2_inter_block = _make_block()

        self.adaptive_window = bool(adaptive_window)
        if self.adaptive_window and depth_lb1 != 8:
            raise ValueError(f"adaptive_window requires depth_lb1=8, got {depth_lb1}")
        self.window_schedule_lb1 = tuple(
            2 * (2 ** (i // 2)) + 1 if i % 2 == 0 else 0 for i in range(depth_lb1)
        )

        self.register_token = nn.Parameter(torch.empty(1, 2, num_register_tokens, embed_dim))
        self.canonical_fov_rad = math.radians(canonical_fov_deg)
        self.camera_encoder = CameraEncoder(
            embed_dim=embed_dim,
            trunk_depth=camera_encoder_depth,
            num_heads=num_heads,
            ffn_ratio=mlp_ratio,
        )
        self.camera_head = CameraHead(
            dim_in=2 * embed_dim,
            trunk_depth=camera_head_trunk_depth,
            num_heads=num_heads,
        )
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.camera_prior_hold = camera_prior_hold
        with torch.device("cpu" if self.register_token.is_meta else self.register_token.device):
            schedule = _build_alpha_schedule(depth_lb2, alpha_start, alpha_end)
            self.register_buffer("alpha_schedule", schedule, persistent=False)
            for name, value in (("_resnet_mean", _RESNET_MEAN), ("_resnet_std", _RESNET_STD)):
                tensor = torch.tensor(value, dtype=torch.float32).view(1, 1, 3, 1, 1)
                self.register_buffer(name, tensor, persistent=False)

        self.init_weights()

    def init_weights(self) -> None:
        self.rope_embed._init_weights()
        for block in (self.lb1_frame_block, self.lb1_inter_block, self.lb2_frame_block, self.lb2_inter_block):
            named_apply(init_weights_vit, block)
        nn.init.normal_(self.register_token, std=1e-3)
        readout = self.camera_head.camera_branch[-1]
        nn.init.zeros_(readout.weight)
        with torch.no_grad():
            bias = torch.zeros_like(readout.bias)
            bias[6] = -1.0
            bias[7:] = self.canonical_fov_rad - 0.01
            readout.bias.copy_(bias)

    def select_reference_frame_idx(self, images: torch.Tensor) -> int:
        num_frames = images.shape[0] if images.ndim == 4 else images.shape[1]
        return num_frames // 2 if self.use_middle_frame_as_reference else 0

    def forward(
        self,
        images: torch.Tensor,
        camera_prior: torch.Tensor | None = None,
        camera_prior_mask: torch.Tensor | None = None,
        *,
        reference_frame_idx: int | torch.Tensor | None = None,
        project_patches: Callable[[int, torch.Tensor, torch.Tensor, tuple[int, int]], torch.Tensor] | None = None,
    ) -> tuple[list[torch.Tensor | None], torch.Tensor, list[torch.Tensor]]:
        batch_size, num_frames, num_channels, height, width = images.shape
        if num_channels != 3:
            raise ValueError(f"Expected 3 input channels, got {num_channels}")
        if reference_frame_idx is None:
            reference_frame_idx = self.select_reference_frame_idx(images)

        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(batch_size * num_frames, num_channels, height, width)

        patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        register_token = slice_expand_and_flatten(
            self.register_token, batch_size, num_frames, reference_frame_idx
        )
        tokens = torch.cat([register_token, patch_tokens], dim=1)
        tokens = tokens.view(batch_size, num_frames, *tokens.shape[1:])

        patch_grid_size = (height // self.patch_size, width // self.patch_size)
        with torch.no_grad():
            rope_sin, rope_cos = self.rope_embed(H=patch_grid_size[0], W=patch_grid_size[1])
            frame_rope = (
                rope_sin.to(device=patch_tokens.device, dtype=torch.float32),
                rope_cos.to(device=patch_tokens.device, dtype=torch.float32),
            )

        del images, patch_tokens, register_token

        def cache_patches(
            iteration: int, frame: torch.Tensor, inter: torch.Tensor, start: int
        ) -> torch.Tensor | None:
            if iteration not in self.cached_iteration_indices:
                return None
            frame, inter = frame[:, :, start:], inter[:, :, start:]
            if project_patches is None:
                return torch.cat([frame, inter], dim=-1)
            return project_patches(iteration, frame, inter, patch_grid_size)

        window_schedule_lb1 = self.window_schedule_lb1
        if self.adaptive_window:
            a0 = 1 if num_frames <= 64 else min(((num_frames - 1) // 32).bit_length(), 5)
            window_schedule_lb1 = (2 * a0 + 1, 0, 4 * a0 + 1, 0, 8 * a0 + 1, 0, 16 * a0 + 1, 0)
        patch_token_list: list[torch.Tensor | None] = []
        for iteration in range(self.depth_lb1):
            window = 0 if iteration in self.cached_iteration_indices else window_schedule_lb1[iteration]
            tokens, frame_tokens = self._run_iteration(
                tokens,
                self.lb1_frame_block,
                self.lb1_inter_block,
                frame_rope,
                window,
            )
            patch_token_list.append(
                cache_patches(iteration, frame_tokens, tokens, self.lb1_patch_token_start)
            )
            del frame_tokens

        camera, fov, pose_encoding = self._init_camera_state(
            batch_size, num_frames, tokens.device, camera_prior, camera_prior_mask
        )
        camera_token = self._camera_token(pose_encoding, tokens)
        tokens = torch.cat([camera_token, tokens], dim=2)

        hold = (camera_prior_mask, camera, fov) if (self.camera_prior_hold and camera_prior_mask is not None) else None
        pose_enc_list: list[torch.Tensor] = []

        for step in range(self.depth_lb2):
            iteration = self.depth_lb1 + step
            tokens, frame_tokens = self._run_iteration(
                tokens,
                self.lb2_frame_block,
                self.lb2_inter_block,
                frame_rope,
            )
            patch_token_list.append(
                cache_patches(iteration, frame_tokens, tokens, self.lb2_patch_token_start)
            )

            prefix_tokens = torch.cat(
                [
                    frame_tokens[:, :, : self.lb2_patch_token_start],
                    tokens[:, :, : self.lb2_patch_token_start],
                ],
                dim=-1,
            )
            del frame_tokens
            target_pose_encoding = self.camera_head(
                [prefix_tokens], patch_token_start=self.lb2_patch_token_start
            )
            pose_enc_list.append(target_pose_encoding)

            if step < self.depth_lb2 - 1:
                camera, fov, state_encoding = self._advance_camera_state(
                    camera, fov, target_pose_encoding, step, hold
                )
                camera_token = self._camera_token(state_encoding, tokens)
                if torch.is_inference_mode_enabled():
                    tokens[:, :, :1].copy_(camera_token)
                else:
                    tokens = torch.cat([camera_token, tokens[:, :, 1:]], dim=2)

        return patch_token_list, prefix_tokens, pose_enc_list

    def _run_iteration(
        self,
        tokens: torch.Tensor,
        frame_block: nn.Module,
        inter_frame_block: nn.Module,
        rope_sincos: tuple[torch.Tensor, torch.Tensor],
        window: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_frames, num_tokens, embed_dim = tokens.shape
        tokens = tokens.reshape(batch_size * num_frames, num_tokens, embed_dim)
        tokens = frame_block(tokens, rope_sincos)
        frame_tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        tokens = self._inter_frame_attention(frame_tokens, inter_frame_block, window)
        return tokens, frame_tokens

    def _inter_frame_attention(
        self,
        tokens: torch.Tensor,
        block: nn.Module,
        window: int,
    ) -> torch.Tensor:
        if window != 0:
            return block(tokens, sliding_window_size=window)
        batch_size, num_frames, num_tokens, embed_dim = tokens.shape
        out = block(tokens.reshape(batch_size, num_frames * num_tokens, embed_dim), None)
        return out.view(batch_size, num_frames, num_tokens, embed_dim)

    def _init_camera_state(
        self,
        batch_size: int,
        num_frames: int,
        device: torch.device,
        camera_prior: torch.Tensor | None = None,
        camera_prior_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        camera = torch.eye(4, dtype=torch.float32, device=device)
        camera = camera.expand(batch_size, num_frames, 4, 4).contiguous()
        fov = torch.full(
            (batch_size, num_frames, 2),
            self.canonical_fov_rad,
            dtype=torch.float32,
            device=device,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            pose_encoding = se3_to_pose_encoding(camera, fov)
            if camera_prior is not None and camera_prior_mask is not None:
                pose_encoding = torch.where(
                    camera_prior_mask.view(-1, 1, 1), camera_prior.float(), pose_encoding
                )
                camera = pose_encoding_to_se3(pose_encoding)
                fov = pose_encoding[..., 7:]
        return camera, fov, pose_encoding

    def _camera_token(self, pose_encoding: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=pose_encoding.device.type, enabled=False):
            camera_token = self.camera_encoder(pose_encoding.float())
        return camera_token.to(tokens.dtype)[:, :, None]

    def _advance_camera_state(
        self,
        camera: torch.Tensor,
        fov: torch.Tensor,
        target_pose_encoding: torch.Tensor,
        step: int,
        hold: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=camera.device.type, enabled=False):
            target_pose_encoding = target_pose_encoding.float()
            target_camera = pose_encoding_to_se3(target_pose_encoding)
            fov = _safe_feedback_fov(fov, self.canonical_fov_rad)
            target_fov = _safe_feedback_fov(target_pose_encoding[..., 7:], fov)

            alpha = self.alpha_schedule[step]
            camera = damped_se3_update(camera, target_camera, alpha)
            log_fov = torch.log(fov)
            fov = torch.exp(log_fov + alpha * (torch.log(target_fov) - log_fov))

            if hold is not None:
                hold_mask, held_camera, held_fov = hold
                camera = torch.where(hold_mask.view(-1, 1, 1, 1), held_camera, camera)
                fov = torch.where(hold_mask.view(-1, 1, 1), held_fov, fov)

            fov = _safe_feedback_fov(fov, self.canonical_fov_rad)
            pose_encoding = se3_to_pose_encoding(camera, fov)
        return camera, fov, pose_encoding


def _safe_feedback_fov(fov: torch.Tensor, fallback: torch.Tensor | float) -> torch.Tensor:
    return torch.where(torch.isfinite(fov), fov, fallback).clamp(_MIN_FOV, _MAX_FOV)


def _build_alpha_schedule(depth_lb2: int, alpha_start: float, alpha_end: float) -> torch.Tensor:
    for name, value in (("alpha_start", alpha_start), ("alpha_end", alpha_end)):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be in (0, 1], got {value}")
    num_updates = max(depth_lb2 - 1, 0)
    if num_updates == 0:
        return torch.zeros(0)
    if num_updates == 1:
        return torch.tensor([float(alpha_end)])
    return torch.linspace(float(alpha_start), float(alpha_end), num_updates)


def _build_patch_embed(
    patch_size: int,
    embed_dim: int,
    *,
    depth: int = 24,
    num_heads: int = 16,
) -> DinoVisionTransformer:
    model = DinoVisionTransformer(
        img_size=224,
        patch_size=patch_size,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="max",
        pos_embed_rope_dtype="fp32",
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        ffn_ratio=4,
        qkv_bias=True,
        layerscale_init=1.0e-5,
        norm_layer="layernormbf16",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )
    model.init_weights()
    return model


def slice_expand_and_flatten(
    token_tensor: torch.Tensor,
    batch_size: int,
    num_frames: int,
    reference_frame_idx: int | torch.Tensor = 0,
) -> torch.Tensor:
    reference_frame_idx = validate_reference_frame_idx(
        reference_frame_idx, batch_size, num_frames, token_tensor.device
    )
    if isinstance(reference_frame_idx, torch.Tensor):
        reference_mask = (
            torch.arange(num_frames, device=token_tensor.device)[None, :]
            == reference_frame_idx[:, None]
        ).view(batch_size, num_frames, *([1] * (token_tensor.ndim - 2)))
        tokens = torch.where(reference_mask, token_tensor[:, 0:1], token_tensor[:, 1:2])
        return tokens.view(batch_size * num_frames, *tokens.shape[2:])

    reference_frame_token = token_tensor[:, 0:1].expand(batch_size, 1, *token_tensor.shape[2:])
    other_frame_tokens = token_tensor[:, 1:].expand(batch_size, num_frames - 1, *token_tensor.shape[2:])
    tokens = torch.cat(
        [
            other_frame_tokens[:, :reference_frame_idx],
            reference_frame_token,
            other_frame_tokens[:, reference_frame_idx:],
        ],
        dim=1,
    )
    return tokens.view(batch_size * num_frames, *tokens.shape[2:])
