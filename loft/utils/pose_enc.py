import math

import torch

from .rotation import mat_to_quat, quat_to_mat


def extri_intri_to_pose_encoding(extrinsics, intrinsics, image_size_hw, positive_w=True):
    R = extrinsics[:, :, :3, :3]
    T = extrinsics[:, :, :3, 3]

    H, W = image_size_hw
    quat = mat_to_quat(R, positive_w=positive_w)
    fov_h = 2 * torch.atan((H / 2) / intrinsics[..., 1, 1])
    fov_w = 2 * torch.atan((W / 2) / intrinsics[..., 0, 0])
    return torch.cat([T, quat, fov_h[..., None], fov_w[..., None]], dim=-1).float()


def encoding_to_camera(pose_encoding, image_size_hw, build_intrinsics=True):
    if pose_encoding.ndim < 1 or pose_encoding.shape[-1] != 9:
        raise ValueError("pose_encoding must have shape (..., 9)")
    if not torch.isfinite(pose_encoding).all():
        raise ValueError("pose_encoding must contain only finite values")
    T = pose_encoding[..., :3]
    quat = pose_encoding[..., 3:7]
    fov_h = pose_encoding[..., 7]
    fov_w = pose_encoding[..., 8]
    norm_squared = quat.square().sum(dim=-1)
    if not (torch.isfinite(norm_squared) & (norm_squared >= 1e-12)).all():
        raise ValueError("pose_encoding contains an invalid quaternion (norm must be at least 1e-6)")
    fov = pose_encoding[..., 7:]
    if not ((fov > 0.0) & (fov < math.pi)).all():
        raise ValueError("pose_encoding field of view must be strictly between 0 and pi")

    R = quat_to_mat(quat)
    extrinsics = torch.cat([R, T[..., None]], dim=-1)

    intrinsics = None
    if build_intrinsics:
        H, W = image_size_hw
        if not (math.isfinite(H) and math.isfinite(W) and H > 0 and W > 0):
            raise ValueError("image height and width must be finite and positive")
        fy = (H / 2.0) / torch.tan(fov_h / 2.0)
        fx = (W / 2.0) / torch.tan(fov_w / 2.0)
        if not (torch.isfinite(fx) & torch.isfinite(fy) & (fx > 0) & (fy > 0)).all():
            raise ValueError("pose_encoding produces invalid focal lengths")

        intrinsics = torch.zeros(pose_encoding.shape[:-1] + (3, 3), device=pose_encoding.device)
        intrinsics[..., 0, 0] = fx
        intrinsics[..., 1, 1] = fy
        intrinsics[..., 0, 2] = W / 2
        intrinsics[..., 1, 2] = H / 2
        intrinsics[..., 2, 2] = 1.0

    return extrinsics, intrinsics


def pose_encoding_to_se3(pose_encoding, eps=1e-6):
    translation = pose_encoding[..., :3]
    quaternion = pose_encoding[..., 3:7]
    norm_squared = quaternion.square().sum(dim=-1, keepdim=True)
    valid = torch.isfinite(norm_squared) & (norm_squared >= eps * eps)
    identity = torch.zeros_like(quaternion)
    identity[..., 3] = 1.0
    quaternion = torch.where(valid, quaternion, identity)
    quaternion = quaternion / torch.sqrt(quaternion.square().sum(dim=-1, keepdim=True))

    rotation = quat_to_mat(quaternion)
    top = torch.cat([rotation, translation[..., None]], dim=-1)
    bottom = torch.zeros_like(top[..., :1, :])
    bottom[..., 0, 3] = 1.0
    return torch.cat([top, bottom], dim=-2)


def se3_to_pose_encoding(transform, fov, positive_w=False):
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]
    quaternion = mat_to_quat(rotation, positive_w=positive_w)
    return torch.cat([translation, quaternion, fov], dim=-1)
