import numpy as np
import torch


def as_homogeneous(ext):
    if isinstance(ext, torch.Tensor):
        if ext.shape[-2:] == (4, 4):
            return ext
        if ext.shape[-2:] == (3, 4):
            ones = torch.zeros_like(ext[..., :1, :4])
            ones[..., 0, 3] = 1.0
            return torch.cat([ext, ones], dim=-2)
        raise ValueError(f"Invalid shape for torch.Tensor: {ext.shape}")

    if isinstance(ext, np.ndarray):
        if ext.shape[-2:] == (4, 4):
            return ext
        if ext.shape[-2:] == (3, 4):
            ones = np.zeros_like(ext[..., :1, :4])
            ones[..., 0, 3] = 1.0
            return np.concatenate([ext, ones], axis=-2)
        raise ValueError(f"Invalid shape for np.ndarray: {ext.shape}")

    raise TypeError("Input must be a torch.Tensor or np.ndarray.")


def closed_form_inverse_se3(se3, R=None, T=None):
    is_numpy = isinstance(se3, np.ndarray)
    if se3.shape[-2:] not in ((3, 4), (4, 4)):
        raise ValueError(f"se3 must have shape (..., 3, 4) or (..., 4, 4), got {se3.shape}.")

    if R is None:
        R = se3[..., :3, :3]
    if T is None:
        T = se3[..., :3, 3:]

    if is_numpy:
        R_t = np.swapaxes(R, -1, -2)
        top_right = -np.matmul(R_t, T)
        out = np.broadcast_to(np.eye(4, dtype=se3.dtype), se3.shape[:-2] + (4, 4)).copy()
    else:
        R_t = R.transpose(-1, -2)
        top_right = -torch.matmul(R_t, T)
        out = torch.eye(4, dtype=se3.dtype, device=se3.device).expand(
            se3.shape[:-2] + (4, 4)
        ).clone()

    out[..., :3, :3] = R_t
    out[..., :3, 3:] = top_right
    return out
