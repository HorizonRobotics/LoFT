import torch
import torch.nn as nn
import torch.nn.functional as F

from loft.models.layers import SelfAttentionBlock
from loft.models.layers.utils import named_apply
from loft.models.layers.vision_transformer import init_weights_vit


class CameraHead(nn.Module):
    def __init__(
        self,
        dim_in: int = 2048,
        trunk_depth: int = 4,
        num_heads: int = 16,
    ) -> None:
        super().__init__()

        self.token_norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.trunk = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=dim_in,
                    num_heads=num_heads,
                    ffn_ratio=4.0,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=1e-5,
                    use_qk_norm=False,
                    mask_k_bias=True,
                )
                for _ in range(trunk_depth)
            ]
        )
        self.trunk_norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.camera_branch = nn.Sequential(
            nn.Linear(dim_in, dim_in // 2, bias=True),
            nn.GELU(),
            nn.Linear(dim_in // 2, 9, bias=True),
        )
        named_apply(init_weights_vit, self.trunk)

    def forward(
        self,
        aggregated_tokens_list: list[torch.Tensor | None],
        patch_token_start: int,
    ) -> torch.Tensor:
        tokens = aggregated_tokens_list[-1]
        if tokens is None:
            raise ValueError("CameraHead requires the current iteration's prefix tokens")
        batch_size, num_frames, num_tokens, _ = tokens.shape
        if patch_token_start > num_tokens:
            raise ValueError(f"patch_token_start ({patch_token_start}) exceeds token length ({num_tokens})")

        prefix = self.token_norm(tokens[:, :, :patch_token_start])
        prefix = prefix.reshape(batch_size, num_frames * patch_token_start, -1)
        for block in self.trunk:
            prefix = block(prefix, None)

        prefix = prefix.reshape(batch_size, num_frames, patch_token_start, -1)
        camera_tokens = self.trunk_norm(prefix[:, :, 0])
        return _apply_camera_activation(self.camera_branch(camera_tokens).float())


def _apply_camera_activation(raw_camera: torch.Tensor) -> torch.Tensor:
    translation = raw_camera[..., :3]
    quaternion = raw_camera[..., 3:7]
    fov = F.relu(raw_camera[..., 7:]) + 0.01
    return torch.cat([translation, quaternion, fov], dim=-1)
