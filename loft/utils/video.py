from __future__ import annotations

import math
import os
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from loft.utils.load_fn import preprocess_images


def validate_video_fps(fps: float | None) -> None:
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be a finite positive number.")


def load_and_preprocess_video(
    video_path: str | os.PathLike[str],
    *,
    fps: float | None = None,
    mode: str = "balanced",
    image_resolution: int = 512,
    patch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Decode and preprocess sampled frames from the first video stream.

    Sampling includes the first frame, then the first available frame at or
    after each target time. If the nominal frame interval cannot be expressed
    in whole timestamp ticks, sampling allows one tick for quantization.
    Frames are never duplicated. Omitted ``fps`` keeps all frames. Returned
    timestamps are seconds relative to the first decoded frame; missing
    timestamps use the stream's average frame interval.
    """
    validate_video_fps(fps)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    frame_indices: list[int] = []
    frame_timestamps: list[float] = []
    target_rate = None if fps is None else Fraction(str(fps))

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream found in: {path}")
            stream = container.streams.video[0]
            source_rate = stream.average_rate
            if source_rate is not None and source_rate <= 0:
                source_rate = None
            interval = None if source_rate is None else 1 / source_rate

            def sampled_images():
                origin = None
                previous_time = None
                next_sample = 0
                for frame_index, frame in enumerate(container.decode(stream)):
                    if frame.pts is not None and frame.time_base is not None:
                        absolute_time = frame.pts * frame.time_base
                        interval_ticks = None if interval is None else interval / frame.time_base
                        # Relative time subtracts two rounded timestamps, so
                        # their combined error can reach one tick. Exact
                        # frame intervals need no tolerance (a tick may itself
                        # be a whole frame, e.g. a 1/30 time base at 30 fps).
                        tolerance = (
                            frame.time_base
                            if interval_ticks is not None and interval_ticks.denominator != 1
                            else Fraction(0)
                        )
                        if origin is None:
                            elapsed = (
                                Fraction(0) if previous_time is None else previous_time + interval
                            )
                            origin = absolute_time - elapsed
                        timestamp = absolute_time - origin
                    elif interval is not None:
                        timestamp = Fraction(0) if previous_time is None else previous_time + interval
                        tolerance = Fraction(0)
                    else:
                        raise ValueError(
                            f"Video has no usable timestamps or frame rate: {path}"
                        )
                    if previous_time is not None and timestamp < previous_time:
                        raise ValueError(f"Video timestamps are not in presentation order: {path}")
                    previous_time = timestamp
                    sample_position = (
                        None if target_rate is None else (timestamp + tolerance) * target_rate
                    )
                    if sample_position is None or sample_position >= next_sample:
                        frame_indices.append(frame_index)
                        frame_timestamps.append(float(timestamp))
                        if sample_position is not None:
                            # Skip elapsed grid points after a gap instead of
                            # repeatedly selecting frames to catch up.
                            next_sample = max(next_sample + 1, sample_position // 1 + 1)
                        yield frame.to_image()
                if not frame_indices:
                    raise ValueError(f"No video frames could be decoded from: {path}")

            images, valid_masks = preprocess_images(
                sampled_images(),
                mode=mode,
                image_resolution=image_resolution,
                patch_size=patch_size,
                return_valid_mask=True,
            )
    except av.error.FFmpegError as exc:
        raise ValueError(f"Could not decode video {path}: {exc}") from exc

    return (
        images,
        valid_masks,
        np.asarray(frame_indices, dtype=np.int64),
        np.asarray(frame_timestamps, dtype=np.float64),
    )
