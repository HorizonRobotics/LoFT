import torch


def validate_reference_frame_idx(
    reference_frame_idx: int | torch.Tensor,
    batch_size: int,
    num_frames: int,
    device: torch.device,
) -> int | torch.Tensor:
    if isinstance(reference_frame_idx, torch.Tensor):
        if reference_frame_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("reference_frame_idx must have int32 or int64 dtype")
        if reference_frame_idx.shape != (batch_size,):
            raise ValueError(
                f"reference_frame_idx must have shape ({batch_size},), "
                f"got {tuple(reference_frame_idx.shape)}"
            )
        if ((reference_frame_idx < 0) | (reference_frame_idx >= num_frames)).any():
            raise ValueError(f"reference_frame_idx must be in [0, {num_frames})")
        return reference_frame_idx.to(device=device, dtype=torch.long)

    if not isinstance(reference_frame_idx, int):
        raise TypeError("reference_frame_idx must be an integer or a (B,) integer tensor")
    if not 0 <= reference_frame_idx < num_frames:
        raise ValueError(
            f"reference_frame_idx must be in [0, {num_frames}), got {reference_frame_idx}"
        )
    return reference_frame_idx
