import math

import torch
import torch.nn as nn

from loft.models.aggregator import LoopedAggregator
from loft.models.heads import DenseHead
from loft.utils.pose_enc import extri_intri_to_pose_encoding

_MAX_ROTATION_DET_ERROR = 1e-3
_MAX_ROTATION_ORTHOGONALITY_ERROR = 1e-3
_MAX_INTRINSIC_ERROR = 1e-4


class Loft(nn.Module):
    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        depth_lb1: int = 8,
        depth_lb2: int = 8,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 16,
        intermediate_layer_idx: list[int] | None = None,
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

        if intermediate_layer_idx is None:
            intermediate_layer_idx = block_intermediate_layer_idx(depth_lb1, depth_lb2)
        self.intermediate_layer_idx = list(intermediate_layer_idx)

        self.aggregator = LoopedAggregator(
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth_lb1=depth_lb1,
            depth_lb2=depth_lb2,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            num_register_tokens=num_register_tokens,
            cached_iteration_indices=tuple(self.intermediate_layer_idx),
            camera_encoder_depth=camera_encoder_depth,
            camera_head_trunk_depth=camera_head_trunk_depth,
            canonical_fov_deg=canonical_fov_deg,
            alpha_start=alpha_start,
            alpha_end=alpha_end,
            camera_prior_hold=camera_prior_hold,
            use_middle_frame_as_reference=use_middle_frame_as_reference,
            patch_embed_depth=patch_embed_depth,
            adaptive_window=adaptive_window,
        )
        self.dense_head = DenseHead(
            dim_in=2 * embed_dim,
            patch_size=patch_size,
            intermediate_layer_idx=list(self.intermediate_layer_idx),
        )

    def _encode_camera_prior(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor | None,
        intrinsics: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if extrinsics is None and intrinsics is None:
            return None, None
        if extrinsics is None or intrinsics is None:
            raise ValueError("extrinsics and intrinsics must be provided together")
        if not isinstance(extrinsics, torch.Tensor) or not isinstance(intrinsics, torch.Tensor):
            raise TypeError("extrinsics and intrinsics must be tensors")
        if extrinsics.dim() == 3:
            extrinsics = extrinsics.unsqueeze(0)
        if intrinsics.dim() == 3:
            intrinsics = intrinsics.unsqueeze(0)
        expected_batch_shape = images.shape[:2]
        if (
            extrinsics.ndim != 4
            or extrinsics.shape[:2] != expected_batch_shape
            or extrinsics.shape[-2:] not in ((3, 4), (4, 4))
        ):
            raise ValueError("extrinsics must have shape (B, S, 3, 4) or (B, S, 4, 4) matching images")
        if intrinsics.shape != (*expected_batch_shape, 3, 3):
            raise ValueError("intrinsics must have shape (B, S, 3, 3) matching images")
        if extrinsics.device != images.device or intrinsics.device != images.device:
            raise ValueError("camera priors and images must be on the same device")

        with torch.autocast(device_type=images.device.type, enabled=False):
            extrinsics = extrinsics.float()
            intrinsics = intrinsics.float()
            finite_intrinsics = torch.isfinite(intrinsics).flatten(2).all(dim=-1)
            height, width = images.shape[-2:]
            supported_intrinsics = intrinsics.new_tensor(
                [[0.0, 0.0, width / 2], [0.0, 0.0, height / 2], [0.0, 0.0, 1.0]]
            ).expand_as(intrinsics).clone()
            supported_intrinsics[..., 0, 0] = intrinsics[..., 0, 0]
            supported_intrinsics[..., 1, 1] = intrinsics[..., 1, 1]
            supported = torch.isclose(
                intrinsics, supported_intrinsics, rtol=0.0, atol=_MAX_INTRINSIC_ERROR
            ).flatten(2).all(dim=-1)
            if (finite_intrinsics & ~supported).any():
                raise ValueError(
                    "camera priors require centered intrinsics with cx=W/2, cy=H/2, "
                    "zero skew, and last row [0, 0, 1] for the preprocessed images"
                )
            pose_encoding = extri_intri_to_pose_encoding(
                extrinsics,
                intrinsics,
                images.shape[-2:],
                positive_w=False,
            )
            fov = pose_encoding[..., 7:]
            usable = torch.isfinite(extrinsics).flatten(2).all(dim=-1)
            usable = usable & finite_intrinsics
            usable = usable & torch.isfinite(pose_encoding).all(dim=-1)
            usable = usable & ((fov > 0.0) & (fov < math.pi)).all(dim=-1)
            rotation = extrinsics[..., :3, :3]
            determinant = torch.linalg.det(rotation)
            usable = usable & ((determinant - 1.0).abs() < _MAX_ROTATION_DET_ERROR)
            identity = torch.eye(3, device=rotation.device, dtype=rotation.dtype)
            orthogonality_error = (rotation.transpose(-1, -2) @ rotation - identity).abs()
            usable = usable & (
                orthogonality_error.flatten(2).amax(dim=-1) < _MAX_ROTATION_ORTHOGONALITY_ERROR
            )
            if extrinsics.shape[-2] == 4:
                bottom_row = extrinsics.new_tensor([0.0, 0.0, 0.0, 1.0])
                usable = usable & ((extrinsics[..., 3, :] - bottom_row).abs() < 1e-3).all(dim=-1)
            usable = usable.all(dim=-1)
        return pose_encoding, usable

    def forward(
        self,
        images: torch.Tensor,
        extrinsics: torch.Tensor | None = None,
        intrinsics: torch.Tensor | None = None,
        *,
        reference_frame_idx: int | torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Predict geometry from floating-point RGB images normalized to [0, 1]."""
        if not isinstance(images, torch.Tensor):
            raise TypeError("images must be a tensor")
        if not images.is_floating_point():
            raise TypeError("images must be floating-point RGB values in [0, 1]")
        if images.ndim == 4:
            images = images.unsqueeze(0)
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("images must have shape (S, 3, H, W) or (B, S, 3, H, W)")
        if any(size <= 0 for size in images.shape):
            raise ValueError("images must have nonempty batch, frame, and spatial dimensions")
        if any(size % self.aggregator.patch_size for size in images.shape[-2:]):
            raise ValueError(f"image height and width must be divisible by patch_size={self.aggregator.patch_size}")
        if reference_frame_idx is None:
            reference_frame_idx = self.aggregator.select_reference_frame_idx(images)

        camera_prior, camera_prior_mask = self._encode_camera_prior(images, extrinsics, intrinsics)

        layers = self.intermediate_layer_idx
        project_patches = None
        if (
            not self.training
            and not torch.is_grad_enabled()
            and layers == self.dense_head.intermediate_layer_idx
            and len(layers) == len(set(layers)) == len(self.dense_head.projects)
        ):
            project_patches = self.dense_head.project_patches
        patch_token_list, prefix_tokens, pose_enc_list = self.aggregator(
            images,
            camera_prior=camera_prior,
            camera_prior_mask=camera_prior_mask,
            reference_frame_idx=reference_frame_idx,
            project_patches=project_patches,
        )
        depth, depth_conf = self.dense_head(
            patch_token_list,
            images=images,
            patch_token_start=0,
            intermediate_layer_idx=layers,
        )

        return {
            "camera_and_register_tokens": prefix_tokens.contiguous().float(),
            "pose_enc_list": pose_enc_list,
            "pose_enc": pose_enc_list[-1].float(),
            "depth": depth.float(),
            "depth_conf": depth_conf.float(),
            "images": images.float(),
        }


def block_intermediate_layer_idx(depth_lb1: int, depth_lb2: int) -> list[int]:
    if depth_lb1 < 2 or depth_lb2 < 2:
        raise ValueError(f"Need at least 2 iterations per block, got {depth_lb1} and {depth_lb2}")
    return [
        depth_lb1 // 2 - 1,
        depth_lb1 - 1,
        depth_lb1 + depth_lb2 // 2 - 1,
        depth_lb1 + depth_lb2 - 1,
    ]
