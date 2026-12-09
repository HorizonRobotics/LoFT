from typing import Callable, List

from torch import Tensor, nn

from .attention import SelfAttention, is_sliding_window_size
from .ffn_layers import Mlp
from .layer_scale import LayerScale


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        init_values=None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        use_qk_norm: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            use_qk_norm=use_qk_norm,
            device=device,
        )
        self.ls1 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
            bias=ffn_bias,
            device=device,
        )
        self.ls2 = LayerScale(dim, init_values=init_values, device=device) if init_values else nn.Identity()

    def _forward_list(self, x_list: List[Tensor], rope_list=None) -> List[Tensor]:
        if rope_list is None:
            rope_list = [None] * len(x_list)
        if len(x_list) != len(rope_list):
            raise ValueError("x_list and rope_list must have the same length")
        x_out = []
        for x, rope in zip(x_list, rope_list):
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            x_ffn = x_attn + self.ls2(self.mlp(self.norm2(x_attn)))
            x_out.append(x_ffn)
        return x_out

    def forward_sliding_frames(self, x: Tensor, window_size: int = 3) -> Tensor:
        if x.ndim != 4 or x.shape[1] < 1:
            raise ValueError("sliding frame attention expects (B, S, N, C) with S >= 1")
        if x.shape[1] == 1:
            if not is_sliding_window_size(window_size):
                raise ValueError("sliding_window_size must be a positive odd integer")
            return self._forward_list([x[:, 0]], rope_list=[None])[0].unsqueeze(1)
        x_attn = x + self.ls1(self.attn(self.norm1(x), sliding_window_size=window_size))
        return x_attn + self.ls2(self.mlp(self.norm2(x_attn)))

    def forward(
        self,
        x_or_x_list,
        rope_or_rope_list=None,
        *,
        sliding_window_size: int | None = None,
    ) -> List[Tensor] | Tensor:
        if sliding_window_size is not None:
            if not isinstance(x_or_x_list, Tensor) or rope_or_rope_list is not None:
                raise ValueError("sliding frame attention requires a tensor and no RoPE")
            return self.forward_sliding_frames(x_or_x_list, sliding_window_size)
        if isinstance(x_or_x_list, Tensor):
            return self._forward_list([x_or_x_list], rope_list=[rope_or_rope_list])[0]
        if isinstance(x_or_x_list, list):
            return self._forward_list(x_or_x_list, rope_list=rope_or_rope_list)
        raise AssertionError
