import math
from numbers import Integral
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def is_sliding_window_size(window: int) -> bool:
    if isinstance(window, bool) or not isinstance(window, Integral):
        return False
    return window > 0 and window % 2 == 1


def rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        use_qk_norm: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        if attn_drop != 0.0:
            raise ValueError("attn_drop must be zero for inference attention")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.use_qk_norm = use_qk_norm
        if self.use_qk_norm:
            self.q_norm = nn.LayerNorm(head_dim, eps=1e-5)
            self.k_norm = nn.LayerNorm(head_dim, eps=1e-5)
        else:
            self.q_norm = None
            self.k_norm = None

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(self, q: Tensor, k: Tensor, rope: Tensor | Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        rope_dtype = sin.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - sin.shape[-2]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = rope_apply(q[:, :, prefix:, :], sin, cos)
        q = torch.cat((q_prefix, q), dim=-2)
        k_prefix = k[:, :, :prefix, :]
        k = rope_apply(k[:, :, prefix:, :], sin, cos)
        k = torch.cat((k_prefix, k), dim=-2)
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(
        self,
        x: Tensor,
        attn_bias=None,
        rope: Tensor = None,
        *,
        sliding_window_size: int | None = None,
    ) -> Tensor:
        if sliding_window_size is not None:
            if attn_bias is not None or rope is not None:
                raise ValueError("sliding frame attention does not use an attention mask or RoPE")
            return self.forward_sliding_frames(x, sliding_window_size)
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    def forward_sliding_frames(self, x: Tensor, window_size: int = 3) -> Tensor:
        if not is_sliding_window_size(window_size):
            raise ValueError("sliding_window_size must be a positive odd integer")
        if x.ndim != 4 or x.shape[1] < 1:
            raise ValueError("sliding frame attention expects (B, S, N, C) with S >= 1")
        batch_size, num_frames, num_tokens, embed_dim = x.shape
        radius = min(window_size // 2, num_frames - 1)
        if radius == 0:
            return self.forward(x.reshape(-1, num_tokens, embed_dim)).reshape_as(x)
        if window_size > 3 and radius == num_frames - 1:
            return self.forward(x.reshape(batch_size, -1, embed_dim)).reshape_as(x)

        head_dim = embed_dim // self.num_heads
        qkv = self.qkv(x).reshape(
            batch_size, num_frames * num_tokens, 3, self.num_heads, head_dim
        )
        queries, keys, values = [part.transpose(1, 2) for part in qkv.unbind(dim=2)]
        if self.use_qk_norm:
            queries = self.q_norm(queries).to(values.dtype)
            keys = self.k_norm(keys).to(values.dtype)

        outputs = []
        for center in range(num_frames):
            start = max(0, center - radius)
            stop = min(num_frames, center + radius + 1)
            query = queries.narrow(2, center * num_tokens, num_tokens)
            key = keys.narrow(2, start * num_tokens, (stop - start) * num_tokens)
            value = values.narrow(2, start * num_tokens, (stop - start) * num_tokens)
            result = F.scaled_dot_product_attention(query, key, value)
            outputs.append(result.transpose(1, 2))
        out = torch.stack(outputs, dim=1).view(batch_size, num_frames, num_tokens, embed_dim)
        return self.proj_drop(self.proj(out))

    def compute_attention(self, qkv: Tensor, attn_bias=None, rope=None) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if self.use_qk_norm:
            dtype = v.dtype if rope is None else rope[0].dtype
            q = self.q_norm(q).to(dtype)
            k = self.k_norm(k).to(dtype)
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
            q = q.to(v.dtype)
            k = k.to(v.dtype)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2)
        return x.reshape([B, N, C])
