from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from loft.models.loft import Loft
from loft.utils.geometry import as_homogeneous, closed_form_inverse_se3
from loft.utils.load_fn import load_and_preprocess_images
from loft.utils.pose_enc import encoding_to_camera
from loft.utils.video import load_and_preprocess_video, validate_video_fps

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def run_inference(
    cfg: DictConfig | Mapping[str, Any],
    image_paths: Sequence[str | os.PathLike[str]] | None = None,
    *,
    video_path: str | os.PathLike[str] | None = None,
    fps: float | None = None,
    checkpoint_path: str | os.PathLike[str] = "checkpoint.pt",
    output_dir: str | os.PathLike[str] | None = None,
    device: str | None = None,
    image_resolution: int | None = None,
    preprocess_mode: str = "balanced",
    max_points: int = 1_000_000,
    conf_percentile: float | None = 40.0,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Infer from ordered images or one video, optionally sampled at ``fps``."""
    image_paths = [] if image_paths is None else [str(path) for path in image_paths]
    _validate_input_source(image_paths, video_path, fps)

    cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(cfg), resolve=True))
    OmegaConf.set_struct(cfg, False)
    if device is not None:
        cfg.device = device

    checkpoint_path = _resolve_checkpoint_path(checkpoint_path)
    _validate_prediction_inputs(
        cfg, [video_path] if video_path is not None else image_paths,
        image_resolution, preprocess_mode, conf_percentile,
    )
    runner = InferenceRunner(cfg)
    runner.load_checkpoint(checkpoint_path)
    prediction_options = dict(
        image_resolution=image_resolution, preprocess_mode=preprocess_mode,
        max_points=max_points, conf_percentile=conf_percentile,
    )
    if video_path is not None:
        outputs = runner.predict_video(video_path, fps=fps, **prediction_options)
    else:
        outputs = runner.predict_images(image_paths, **prediction_options)
    if output_dir is not None and save_outputs:
        save_inference_outputs(outputs, output_dir)
    return outputs


class InferenceRunner:
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.model_conf = cfg.model
        self.amp_conf = cfg.get("amp", {}) or {}
        self.device = self._resolve_device(str(cfg.get("device", "cuda")))
        self.amp_enabled, self.amp_dtype = self._autocast_settings()

        model_kwargs = dict(OmegaConf.to_container(self.model_conf, resolve=True))
        with torch.device("meta"):
            self.model = Loft(**model_kwargs).eval()

    def load_checkpoint(
        self,
        checkpoint_path: str | os.PathLike[str] = "checkpoint.pt",
    ) -> None:
        path = _resolve_checkpoint_path(checkpoint_path)
        state_dict = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(state_dict, strict=True, assign=True)
        if self.amp_enabled and self.amp_conf.get("precast_weights", True):
            for name, module in self.model.named_modules():
                if name.startswith("aggregator.camera_encoder."):
                    continue
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                    module.to(dtype=self.amp_dtype)
        self.model.to(self.device)
        LOGGER.info("Loaded checkpoint %s", path)

    @torch.inference_mode()
    def predict_images(
        self,
        image_paths: Sequence[str],
        *,
        image_resolution: int | None = None,
        preprocess_mode: str = "balanced",
        max_points: int = 1_000_000,
        conf_percentile: float | None = 40.0,
    ) -> dict[str, Any]:
        patch_size, resolution = _validate_prediction_inputs(
            self.cfg, image_paths, image_resolution, preprocess_mode, conf_percentile
        )
        images, valid_pixel_masks = load_and_preprocess_images(
            image_paths,
            mode=preprocess_mode,
            image_resolution=resolution,
            patch_size=patch_size,
            return_valid_mask=True,
        )
        return self._predict_frames(
            images, valid_pixel_masks, image_paths,
            max_points=max_points, conf_percentile=conf_percentile,
        )

    @torch.inference_mode()
    def predict_video(
        self,
        video_path: str | os.PathLike[str],
        *,
        fps: float | None = None,
        image_resolution: int | None = None,
        preprocess_mode: str = "balanced",
        max_points: int = 1_000_000,
        conf_percentile: float | None = 40.0,
    ) -> dict[str, Any]:
        """Infer sampled video frames and return their original indices and times."""
        _validate_input_source([], video_path, fps)
        patch_size, resolution = _validate_prediction_inputs(
            self.cfg, [video_path], image_resolution, preprocess_mode, conf_percentile
        )
        images, masks, frame_indices, frame_timestamps = load_and_preprocess_video(
            video_path, fps=fps, mode=preprocess_mode,
            image_resolution=resolution, patch_size=patch_size,
        )
        LOGGER.info("Selected %d frames from %s (fps=%s)", len(images), video_path, fps)
        frame_paths = [f"{video_path}#frame={index}" for index in frame_indices]
        outputs = self._predict_frames(
            images, masks, frame_paths,
            max_points=max_points, conf_percentile=conf_percentile,
        )
        outputs.update(
            video_path=str(video_path), frame_indices=frame_indices,
            frame_timestamps=frame_timestamps,
        )
        return outputs

    def _predict_frames(
        self,
        images: torch.Tensor,
        valid_pixel_masks: torch.Tensor,
        image_paths: Sequence[str],
        *,
        max_points: int,
        conf_percentile: float | None,
    ) -> dict[str, Any]:
        images_cpu = images.unsqueeze(0)
        images = images_cpu.to(self.device, non_blocking=True)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled, dtype=self.amp_dtype):
            raw_outputs = self.model(images=images)

        if raw_outputs.get("images") is images:
            raw_outputs["images"] = images_cpu
        del images
        raw_outputs = detach_tree(raw_outputs)
        if raw_outputs.get("images") is not None:
            images_cpu = raw_outputs["images"]
        outputs = self._decode_outputs(raw_outputs, images_cpu, image_paths)
        outputs["valid_pixel_masks"] = valid_pixel_masks.numpy()
        outputs.update(
            build_point_cloud(outputs, max_points=max_points, conf_percentile=conf_percentile)
        )
        return outputs

    def _autocast_settings(self) -> tuple[bool, torch.dtype]:
        dtype = parse_torch_dtype(self.amp_conf.get("dtype", "bfloat16")) or torch.float32
        enabled = bool(self.amp_conf.get("enabled", True)) and self.device.type == "cuda"
        if not enabled or dtype == torch.float32:
            return False, torch.float32
        if dtype == torch.bfloat16:
            try:
                supported = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:
                supported = torch.cuda.is_bf16_supported()
            if not supported:
                LOGGER.warning("CUDA device lacks native BF16 support. Using FP16 autocast.")
                dtype = torch.float16
        return True, dtype

    @staticmethod
    def _decode_outputs(
        raw_outputs: Mapping[str, Any],
        images_cpu: torch.Tensor,
        image_paths: Sequence[str],
    ) -> dict[str, Any]:
        outputs: dict[str, Any] = {
            "image_paths": np.asarray(image_paths),
            "images": images_cpu.squeeze(0).permute(0, 2, 3, 1).numpy(),
            "raw": raw_outputs,
        }
        if "depth" in raw_outputs:
            outputs["depth"] = squeeze_depth(tensor_to_numpy(raw_outputs["depth"]))
        if "depth_conf" in raw_outputs:
            outputs["depth_conf"] = squeeze_frame_map(tensor_to_numpy(raw_outputs["depth_conf"]))

        pose_enc = raw_outputs.get("pose_enc")
        if pose_enc is not None:
            outputs["pose_enc"] = tensor_to_numpy(pose_enc).squeeze(0)
            extrinsics, intrinsics = encoding_to_camera(pose_enc, image_size_hw=tuple(images_cpu.shape[-2:]))
            ext = as_homogeneous(tensor_to_numpy(extrinsics).squeeze(0))
            outputs["extrinsics"] = ext[..., :3, :]
            outputs["camera_poses"] = closed_form_inverse_se3(ext)
            outputs["intrinsics"] = tensor_to_numpy(intrinsics).squeeze(0)
        return outputs

    @staticmethod
    def _resolve_device(device_name: str) -> torch.device:
        if device_name.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
            device = torch.device(device_name)
            if device.index is not None:
                torch.cuda.set_device(device)
            return device
        if device_name == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device: {device_name}")


def _resolve_checkpoint_path(checkpoint_path: str | os.PathLike[str]) -> str:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    return str(path)


def _validate_input_source(
    image_paths: Sequence[str], video_path: str | os.PathLike[str] | None, fps: float | None
) -> None:
    if video_path is not None and image_paths:
        raise ValueError("Use either video_path or image_paths, not both.")
    if fps is not None and video_path is None:
        raise ValueError("fps is only supported for video input.")
    validate_video_fps(fps)
    if video_path is None and not image_paths:
        raise ValueError("At least one image path or a video path is required.")
    if video_path is not None and not Path(video_path).is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")


def _validate_prediction_inputs(
    cfg: DictConfig,
    image_paths: Sequence[str | os.PathLike[str]],
    image_resolution: int | None,
    preprocess_mode: str,
    conf_percentile: float | None,
) -> tuple[int, int]:
    if not image_paths:
        raise ValueError("At least one image path is required.")
    missing = [str(path) for path in image_paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image files: {missing[:5]}")
    patch_size = int(cfg.model.get("patch_size", 16))
    resolution = int(cfg.get("img_size", 512) if image_resolution is None else image_resolution)
    if patch_size <= 0 or resolution <= 0:
        raise ValueError("patch_size and image_resolution must be positive.")
    if resolution % patch_size:
        raise ValueError("image_resolution must be divisible by patch_size.")
    if preprocess_mode not in {"balanced", "max_size"}:
        raise ValueError("preprocess_mode must be 'balanced' or 'max_size'.")
    if conf_percentile is not None and (
        not np.isfinite(conf_percentile) or not 0 <= conf_percentile <= 100
    ):
        raise ValueError("conf_percentile must be between 0 and 100.")
    return patch_size, resolution


def parse_torch_dtype(name: str | None) -> torch.dtype | None:
    if name is None or str(name).lower() in ("none", "null"):
        return None
    name = str(name).lower()
    if name in ("float32", "fp32"):
        return torch.float32
    if name in ("bfloat16", "bf16"):
        return torch.bfloat16
    if name in ("float16", "fp16"):
        return torch.float16
    raise ValueError(f"Unsupported dtype: {name}")


def detach_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: detach_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [detach_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(detach_tree(item) for item in value)
    return value


def tensor_to_numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def squeeze_depth(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth)
    if depth.ndim == 5 and depth.shape[0] == 1 and depth.shape[-1] == 1:
        return depth[0, ..., 0]
    if depth.ndim == 4 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return depth


def squeeze_frame_map(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value)
    if value.ndim >= 1 and value.shape[0] == 1:
        value = value[0]
    if value.ndim >= 1 and value.shape[-1:] == (1,):
        value = value[..., 0]
    return value


def build_point_cloud(
    outputs: Mapping[str, Any],
    *,
    max_points: int,
    conf_percentile: float | None,
) -> dict[str, np.ndarray]:
    depth = outputs.get("depth")
    extrinsics = outputs.get("extrinsics")
    intrinsics = outputs.get("intrinsics")
    images = outputs.get("images")
    if depth is None or extrinsics is None or intrinsics is None:
        return {}

    depth = np.asarray(depth)
    extrinsics = as_homogeneous(np.asarray(extrinsics))
    intrinsics = np.asarray(intrinsics)
    conf = outputs.get("depth_conf")
    conf = np.asarray(conf) if conf is not None else None
    valid_masks = np.isfinite(depth) & (depth > 1e-8) & (depth < 1e4)
    valid_pixels = outputs.get("valid_pixel_masks")
    if valid_pixels is not None:
        valid_pixels = np.asarray(valid_pixels, dtype=bool)
        if valid_pixels.shape != depth.shape:
            raise ValueError("valid_pixel_masks must have the same shape as depth.")
        valid_masks &= valid_pixels
    if conf is not None:
        if conf.shape != depth.shape:
            raise ValueError("depth_conf must have the same shape as depth.")
        valid_masks &= np.isfinite(conf)
    conf_thresh = None
    if conf is not None and conf_percentile is not None:
        if not np.isfinite(conf_percentile) or not 0 <= conf_percentile <= 100:
            raise ValueError("conf_percentile must be between 0 and 100.")
        finite_conf = conf[valid_masks]
        if finite_conf.size > 0:
            conf_thresh = np.percentile(finite_conf, conf_percentile, overwrite_input=True)
        del finite_conf

    dense_points = np.empty((*depth.shape, 3), dtype=np.float32)
    for frame_idx in range(depth.shape[0]):
        points = depth_to_world_points(depth[frame_idx], extrinsics[frame_idx], intrinsics[frame_idx])
        dense_points[frame_idx] = points
        mask = valid_masks[frame_idx]
        mask &= np.isfinite(points).all(axis=-1)
        if conf is not None and conf_thresh is not None:
            mask &= conf[frame_idx] >= conf_thresh

    pixels = np.flatnonzero(valid_masks)
    if 0 < max_points < pixels.size:
        rng = np.random.default_rng(42)
        pixels = pixels[rng.choice(pixels.size, max_points, replace=False)]

    result = {
        "world_points": dense_points,
        "point_masks": valid_masks,
        "point_cloud_points": dense_points.reshape(-1, 3)[pixels],
    }
    if images is not None:
        frame_size = depth.shape[1] * depth.shape[2]
        rgb = np.asarray(images).reshape(len(depth), frame_size, 3)
        result["point_cloud_colors"] = images_to_uint8(rgb[np.divmod(pixels, frame_size)])
    return result


def depth_to_world_points(depth: np.ndarray, extrinsic_w2c: np.ndarray, intrinsic: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32), sparse=True)
    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    cam_points = np.stack(
        [
            (u - cx) * depth / fx,
            (v - cy) * depth / fy,
            depth,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    cam_to_world = closed_form_inverse_se3(extrinsic_w2c[None])[0]
    return cam_points @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]


def images_to_uint8(images: np.ndarray) -> np.ndarray:
    if images.dtype == np.uint8:
        return images
    return np.clip(images * 255.0, 0, 255).astype(np.uint8)


def save_inference_outputs(outputs: Mapping[str, Any], output_dir: str | os.PathLike[str]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    depths = None
    if "depth" in outputs:
        depths, previous_count = _begin_depth_export(outputs["depth"], output_dir)

    _atomic_write(output_dir / "raw_outputs.pt", lambda stream: torch.save(outputs["raw"], stream))

    save_dict = {
        key: outputs[key]
        for key in (
            "image_paths",
            "video_path",
            "frame_indices",
            "frame_timestamps",
            "images",
            "valid_pixel_masks",
            "depth",
            "depth_conf",
            "pose_enc",
            "extrinsics",
            "camera_poses",
            "intrinsics",
            "world_points",
            "point_masks",
            "point_cloud_points",
            "point_cloud_colors",
        )
        if key in outputs
    }
    if depths is not None:
        _write_depth_frames(depths, output_dir)
    _atomic_write(output_dir / "results.npz", lambda stream: np.savez_compressed(stream, **save_dict))

    if "point_cloud_points" in outputs:
        _atomic_write(
            output_dir / "point_cloud.ply",
            lambda stream: write_ply(
                stream.name, outputs["point_cloud_points"], outputs.get("point_cloud_colors")
            ),
        )
    if depths is not None:
        _finish_depth_export(len(depths), previous_count, output_dir)


def save_depth_outputs(depths: np.ndarray, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    depths, previous_count = _begin_depth_export(depths, output_dir)
    _write_depth_frames(depths, output_dir)
    _finish_depth_export(len(depths), previous_count, output_dir)


def _atomic_write(path: Path, writer) -> None:
    """Replace one output only after its temporary file has been written successfully."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".loft-{path.name}-", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer(stream)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _write_depth_manifest(output_dir: Path, manifest: Mapping[str, int]) -> None:
    payload = (json.dumps(dict(manifest)) + "\n").encode("utf-8")
    _atomic_write(output_dir / ".loft_depth_manifest.json", lambda stream: stream.write(payload))


def _begin_depth_export(depths: np.ndarray, output_dir: Path) -> tuple[np.ndarray, int]:
    depths = np.asarray(depths)
    if depths.ndim != 3 or any(size <= 0 for size in depths.shape[1:]):
        raise ValueError("depths must have shape (S, H, W) with positive height and width")
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_count = _previous_depth_frame_count(output_dir / ".loft_depth_manifest.json")
    for directory, suffix in (("depth", ".npy"), ("depth_png", ".png"), ("depth_vis", ".png")):
        for idx in range(len(depths)):
            target = output_dir / directory / f"{idx:04d}{suffix}"
            if target.is_symlink() or (idx >= previous_count and target.exists()):
                raise FileExistsError(f"Refusing to replace an untracked depth output: {target}")

    # Record the whole intended range before touching outputs, so a retry can
    # clean up frames from a failed longer export. Untracked collisions were
    # rejected above and therefore cannot be mistaken for our own tail frames.
    _write_depth_manifest(
        output_dir,
        {"frame_count": previous_count, "pending_frame_count": max(previous_count, len(depths))},
    )
    return depths, previous_count


def _write_depth_frames(depths: np.ndarray, output_dir: Path) -> None:
    depth_dir = output_dir / "depth"
    depth_png_dir = output_dir / "depth_png"
    depth_vis_dir = output_dir / "depth_vis"
    depth_dir.mkdir(exist_ok=True)
    depth_png_dir.mkdir(exist_ok=True)
    depth_vis_dir.mkdir(exist_ok=True)

    for idx, depth in enumerate(depths):
        depth = np.asarray(depth, dtype=np.float32)
        depth_for_vis = np.where(np.isfinite(depth), depth, 0.0)
        _atomic_write(depth_dir / f"{idx:04d}.npy", lambda stream: np.save(stream, depth))
        _atomic_write(
            depth_png_dir / f"{idx:04d}.png",
            lambda stream: Image.fromarray(depth_to_uint16(depth)).save(stream, format="PNG"),
        )
        _atomic_write(
            depth_vis_dir / f"{idx:04d}.png",
            lambda stream: Image.fromarray(depth_to_rgb(depth_for_vis)).save(stream, format="PNG"),
        )


def _finish_depth_export(frame_count: int, previous_count: int, output_dir: Path) -> None:
    # Only remove names recorded by a completed or pending export.
    for idx in range(frame_count, previous_count):
        for directory, suffix in (("depth", ".npy"), ("depth_png", ".png"), ("depth_vis", ".png")):
            stale = output_dir / directory / f"{idx:04d}{suffix}"
            if stale.is_file() and not stale.is_symlink():
                stale.unlink()
    _write_depth_manifest(output_dir, {"frame_count": frame_count})


def _previous_depth_frame_count(manifest_path: Path) -> int:
    try:
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            counts = (manifest["frame_count"], manifest.get("pending_frame_count", 0))
            if all(isinstance(count, int) and not isinstance(count, bool) and count >= 0 for count in counts):
                return max(counts)
    except (OSError, ValueError, KeyError, TypeError):
        LOGGER.warning("Could not determine previous depth outputs; leaving existing files in place.")
    return 0


def depth_to_uint16(depth: np.ndarray, percentile: float = 99.9) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() == 0:
        return np.zeros(depth.shape, dtype=np.uint16)
    lo = float(np.min(depth[valid]))
    hi = float(np.percentile(depth[valid], percentile))
    if hi <= lo:
        hi = lo + 1e-6
    normalized = np.zeros_like(depth, dtype=np.float32)
    normalized[valid] = np.clip((depth[valid] - lo) / (hi - lo), 0.0, 1.0)
    return np.round(normalized * np.iinfo(np.uint16).max).astype(np.uint16)


def depth_to_rgb(depth: np.ndarray, percentile: float = 2.0) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() <= 10:
        return np.zeros(depth.shape + (3,), dtype=np.uint8)
    inv_depth = np.zeros_like(depth, dtype=np.float32)
    inv_depth[valid] = 1.0 / np.maximum(depth[valid], 1e-8)
    lo = float(np.percentile(inv_depth[valid], percentile))
    hi = float(np.percentile(inv_depth[valid], 100.0 - percentile))
    if hi <= lo:
        hi = lo + 1e-6
    normalized = np.zeros_like(depth, dtype=np.float32)
    normalized[valid] = np.clip((inv_depth[valid] - lo) / (hi - lo), 0.0, 1.0)
    hue = (1.0 - normalized) * (2.0 / 3.0)
    saturation = np.ones_like(normalized, dtype=np.float32)
    value = valid.astype(np.float32)
    return np.round(hsv_to_rgb(hue, saturation, value) * 255.0).astype(np.uint8)


def hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    hue = np.mod(hue, 1.0)
    h6 = hue * 6.0
    i = np.floor(h6).astype(np.int32)
    f = h6 - i
    p = value * (1.0 - saturation)
    q = value * (1.0 - f * saturation)
    t = value * (1.0 - (1.0 - f) * saturation)

    rgb = np.zeros(hue.shape + (3,), dtype=np.float32)
    idx = i % 6
    for mask, channels in (
        (idx == 0, (value, t, p)),
        (idx == 1, (q, value, p)),
        (idx == 2, (p, value, t)),
        (idx == 3, (p, q, value)),
        (idx == 4, (t, p, value)),
        (idx == 5, (value, p, q)),
    ):
        for channel_idx, channel in enumerate(channels):
            rgb[..., channel_idx] = np.where(mask, channel, rgb[..., channel_idx])
    return rgb


def write_ply(path: str | os.PathLike[str], points: np.ndarray, colors: np.ndarray | None = None) -> None:
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = None if colors is None else np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if colors is not None and colors.shape[0] != points.shape[0]:
        raise ValueError("PLY colors must have the same number of rows as points.")

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if colors is not None:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if colors is None:
            for point in points:
                f.write(f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g}\n")
        else:
            for point, color in zip(points, colors):
                f.write(
                    f"{point[0]:.8g} {point[1]:.8g} {point[2]:.8g} "
                    f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
                )


def collect_image_paths(images: Sequence[str], *, image_list: str | None = None) -> list[str]:
    paths: list[str] = []
    if image_list:
        with open(image_list, "r", encoding="utf-8") as f:
            paths.extend(line.strip() for line in f if line.strip())
    for item in images:
        path = Path(item)
        if path.is_dir():
            paths.extend(
                str(child)
                for child in sorted(path.iterdir())
                if child.suffix.lower() in IMAGE_SUFFIXES
            )
        else:
            paths.append(str(path))
    if not paths:
        raise ValueError("No input images found.")
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing image files: {missing[:5]}")
    return paths


def load_config(config_path: str | os.PathLike[str] | None, overrides: Sequence[str]) -> DictConfig:
    if config_path is None:
        packaged = resources.files("loft").joinpath("configs", "infer.yaml")
        with packaged.open("r", encoding="utf-8") as stream:
            cfg = OmegaConf.load(stream)
    else:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoFT inference")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config (default: bundled infer.yaml).")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pt", help="Path to checkpoint.pt.")
    parser.add_argument("--images", nargs="*", default=[], help="Image files or directories.")
    parser.add_argument("--image-list", type=str, default=None, help="Text file with one image path per line.")
    parser.add_argument("--video", type=str, default=None, help="Input video file (instead of images).")
    parser.add_argument("--fps", type=float, default=None, help="Downsample video to this positive frame rate (default: all frames).")
    parser.add_argument("--output-dir", type=str, default="outputs/infer", help="Directory for inference outputs.")
    parser.add_argument("--device", type=str, default=None, help="Device override (cuda or cpu).")
    parser.add_argument("--image-resolution", type=int, default=None, help="Override input image resolution.")
    parser.add_argument("--preprocess-mode", type=str, default="balanced", choices=["balanced", "max_size"])
    parser.add_argument("--max-points", type=int, default=1_000_000, help="Max PLY points (<=0 keeps all).")
    parser.add_argument("--conf-percentile", type=float, default=40.0, help="Confidence percentile filter.")
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Optional dotlist config overrides; separate with --.")
    args = parser.parse_args()
    if args.video is not None and (args.images or args.image_list is not None):
        parser.error("--video cannot be combined with --images or --image-list")
    if args.fps is not None and args.video is None:
        parser.error("--fps requires --video")
    try:
        validate_video_fps(args.fps)
    except ValueError as error:
        parser.error(str(error))
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    overrides = [item for item in args.overrides if item != "--"]
    cfg = load_config(args.config, overrides)
    image_paths = None if args.video is not None else collect_image_paths(args.images, image_list=args.image_list)
    outputs = run_inference(
        cfg,
        image_paths,
        video_path=args.video,
        fps=args.fps,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device=args.device,
        image_resolution=args.image_resolution,
        preprocess_mode=args.preprocess_mode,
        max_points=args.max_points,
        conf_percentile=args.conf_percentile,
    )
    keys = ", ".join(key for key in outputs.keys() if key != "raw")
    LOGGER.info("Saved inference outputs to %s. Returned keys: %s", args.output_dir, keys)


if __name__ == "__main__":
    main()
