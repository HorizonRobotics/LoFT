import torch

from .rotation import mat_to_quat

_SMALL_ANGLE = 1e-3
_EXP_SMALL_ANGLE = 1e-2
_SQ_FLOOR = 1e-24


def se3_inverse(transform: torch.Tensor) -> torch.Tensor:
    _check_square_transform(transform, "se3_inverse")
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3:]
    rotation_t = rotation.transpose(-1, -2)
    top = torch.cat([rotation_t, -rotation_t @ translation], dim=-1)
    return torch.cat([top, transform[..., 3:, :]], dim=-2)


def so3_hat(omega: torch.Tensor) -> torch.Tensor:
    if omega.shape[-1] != 3:
        raise ValueError(f"so3_hat expects (..., 3) input, got {tuple(omega.shape)}")

    zero = torch.zeros_like(omega[..., 0])
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    return torch.stack(
        [
            torch.stack([zero, -wz, wy], dim=-1),
            torch.stack([wz, zero, -wx], dim=-1),
            torch.stack([-wy, wx, zero], dim=-1),
        ],
        dim=-2,
    )


def so3_log(rotation: torch.Tensor) -> torch.Tensor:
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(f"so3_log expects (..., 3, 3) input, got {tuple(rotation.shape)}")

    quaternion = mat_to_quat(rotation, positive_w=True)
    axis_part = quaternion[..., :3]
    real_part = quaternion[..., 3]
    sin_half_squared = axis_part.square().sum(dim=-1)
    sin_half = torch.sqrt(sin_half_squared.clamp_min(_SQ_FLOOR))
    angle = 2.0 * torch.atan2(sin_half, real_part)
    is_small = sin_half_squared < _SMALL_ANGLE**2
    safe_sin_half = torch.where(is_small, torch.ones_like(sin_half), sin_half)
    ratio = torch.where(
        is_small,
        2.0 + sin_half_squared / 3.0,
        angle / safe_sin_half,
    )
    return axis_part * ratio[..., None]


def se3_log(transform: torch.Tensor) -> torch.Tensor:
    _check_square_transform(transform, "se3_log")

    omega = so3_log(transform[..., :3, :3])
    translation = transform[..., :3, 3]

    angle_squared = omega.square().sum(dim=-1)
    is_small = angle_squared < _SMALL_ANGLE**2
    angle = torch.sqrt(angle_squared.clamp_min(_SQ_FLOOR))
    safe_angle = torch.where(is_small, torch.ones_like(angle), angle)
    omega_hat = so3_hat(omega)

    half = safe_angle / 2.0
    coefficient = torch.where(
        is_small,
        1.0 / 12.0 + angle_squared / 720.0,
        1.0 / safe_angle.square() - torch.cos(half) / (2.0 * safe_angle * torch.sin(half)),
    )

    identity = torch.eye(3, dtype=transform.dtype, device=transform.device)
    identity = identity.expand(omega_hat.shape)
    v_inverse = identity - 0.5 * omega_hat + coefficient[..., None, None] * (omega_hat @ omega_hat)

    rho = (v_inverse @ translation[..., None])[..., 0]
    return torch.cat([rho, omega], dim=-1)


def se3_exp(xi: torch.Tensor) -> torch.Tensor:
    if xi.shape[-1] != 6:
        raise ValueError(f"se3_exp expects (..., 6) input, got {tuple(xi.shape)}")

    rho, omega = xi[..., :3], xi[..., 3:]
    angle_squared = omega.square().sum(dim=-1)
    is_small = angle_squared < _EXP_SMALL_ANGLE**2
    safe_squared = torch.where(is_small, torch.ones_like(angle_squared), angle_squared)
    angle = torch.sqrt(safe_squared)
    sin_angle = torch.sin(angle)
    angle_fourth = angle_squared.square()
    a = torch.where(
        is_small,
        1.0 - angle_squared / 6.0 + angle_fourth / 120.0,
        sin_angle / angle,
    )
    b = torch.where(
        is_small,
        0.5 - angle_squared / 24.0 + angle_fourth / 720.0,
        2.0 * (torch.sin(angle / 2.0) / angle).square(),
    )
    c = torch.where(
        is_small,
        1.0 / 6.0 - angle_squared / 120.0 + angle_fourth / 5040.0,
        (angle - sin_angle) / (safe_squared * angle),
    )

    omega_hat = so3_hat(omega)
    identity = torch.eye(3, dtype=xi.dtype, device=xi.device)
    rotation = (
        identity
        + a[..., None, None] * omega_hat
        + b[..., None, None] * (omega_hat @ omega_hat)
    )
    cross_rho = torch.linalg.cross(omega, rho)
    translation = (
        rho
        + b[..., None] * cross_rho
        + c[..., None] * torch.linalg.cross(omega, cross_rho)
    )
    top = torch.cat([rotation, translation[..., None]], dim=-1)
    bottom = torch.zeros_like(top[..., :1, :])
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def damped_se3_update(
    current: torch.Tensor,
    target: torch.Tensor,
    alpha: torch.Tensor | float,
) -> torch.Tensor:
    _check_square_transform(current, "damped_se3_update")
    _check_square_transform(target, "damped_se3_update")

    xi = se3_log(target @ se3_inverse(current))
    if not torch.is_tensor(alpha):
        alpha = torch.as_tensor(alpha, dtype=xi.dtype, device=xi.device)
    if alpha.ndim > 0:
        alpha = alpha[..., None]
    return se3_exp(alpha * xi) @ current


def _check_square_transform(transform: torch.Tensor, name: str) -> None:
    if transform.shape[-2:] != (4, 4):
        raise ValueError(f"{name} expects (..., 4, 4) input, got {tuple(transform.shape)}")
