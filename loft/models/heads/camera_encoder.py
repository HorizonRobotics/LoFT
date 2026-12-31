import math

import torch
import torch.nn as nn

from loft.models.layers import Mlp, SelfAttentionBlock
from loft.models.layers.utils import named_apply
from loft.models.layers.vision_transformer import init_weights_vit


class CameraEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int = 1024,
        pose_dim: int = 9,
        trunk_depth: int = 4,
        num_heads: int = 16,
        ffn_ratio: float = 4.0,
        init_values: float = 0.01,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()

        if not isinstance(trunk_depth, int) or trunk_depth < 0:
            raise ValueError(f"trunk_depth must be a non-negative integer, got {trunk_depth}")
        hidden_dim = embed_dim // 2 if hidden_dim is None else hidden_dim
        if not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim}")
        if trunk_depth > 0:
            if not isinstance(num_heads, int) or num_heads < 1 or embed_dim % num_heads != 0:
                raise ValueError(f"num_heads must divide embed_dim={embed_dim}, got {num_heads}")
            if not math.isfinite(ffn_ratio) or int(embed_dim * ffn_ratio) < 1:
                raise ValueError(f"ffn_ratio must give a positive hidden width, got {ffn_ratio}")

        self.pose_branch = Mlp(
            in_features=pose_dim,
            hidden_features=hidden_dim,
            out_features=embed_dim,
            drop=0.0,
        )
        self.token_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.trunk = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=True,
                    proj_bias=True,
                    ffn_bias=True,
                    init_values=init_values,
                    use_qk_norm=False,
                    mask_k_bias=True,
                )
                for _ in range(trunk_depth)
            ]
        )
        self.trunk_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        named_apply(init_weights_vit, self.trunk)

    def forward(self, pose_encoding: torch.Tensor) -> torch.Tensor:
        if pose_encoding.dim() != 3:
            raise ValueError(f"CameraEncoder expects (B, S, D) input, got {tuple(pose_encoding.shape)}")

        tokens = self.pose_branch(pose_encoding)
        tokens = self.token_norm(tokens)
        for block in self.trunk:
            tokens = block(tokens, None)
        return self.trunk_norm(tokens)
