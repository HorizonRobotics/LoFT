<div align="center">

<h1><img src="assets/mark.svg" width="28" height="28" align="absmiddle" alt="LoFT icon"> LoFT</h1>
<h3>Looped Foundation Transformer for Video Geometry</h3>

<a href="https://horizonrobotics.github.io/robot_lab/loft/loft.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://arxiv.org/abs/2612.12494"><img src="https://img.shields.io/badge/arXiv-2612.12494-b31b1b" alt="arXiv: 2612.12494"></a>
<a href="https://horizonrobotics.github.io/robot_lab/loft/"><img src="https://img.shields.io/badge/Project_Page-LoFT-007ec6" alt="Project page"></a>
<a href="https://huggingface.co/HorizonRobotics/LoFT"><img src="https://img.shields.io/badge/Hugging_Face-Model-ffcc4d" alt="Hugging Face model"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-80b918" alt="License: Apache 2.0"></a>

<p>
  Zequn Chen<sup>1,*</sup> &nbsp;
  Zhengyu Zou<sup>1,*</sup> &nbsp;
  Xiangyu Sun<sup>1,*</sup> &nbsp;
  Liu Liu<sup>1</sup> &nbsp;
  Dingwen Zhang<sup>2</sup> &nbsp;
  Zhizhong Su<sup>1</sup>
</p>
<p>
  <sup>1</sup>Horizon Robotics &nbsp;&nbsp;
  <sup>2</sup>IAI, Hefei Comprehensive National Science Center<br>
  <sup>*</sup>Equal contribution
</p>

</div>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="LoFT reconstructs a street scene from RGB video, with radar plots comparing depth, camera pose, and trajectory accuracy on three benchmarks">
  <br>
  <sub><b>Video to 3D geometry.</b> LoFT reconstructs a street scene from ordered RGB frames. Radar plots compare LoFT with five baselines across three benchmarks. Larger radii indicate better performance. SpatialBench<sup>†</sup> denotes the continuous subset of SpatialBench. VGGT-Ω* denotes the officially retrained model.</sub>
</p>

## Overview

**LoFT** is a transformer with a two-loop architecture for video reconstruction. We focus on video because a large proportion of real-world visual data, particularly data from dynamic scenes, takes the form of continuous video.

- **Visual feature aggregation.** The first loop aggregates visual features over progressively wider temporal windows, alternating these local steps with attention over the full clip to exploit the temporal continuity prior.
- **Camera-state feedback.** The second loop predicts a camera pose and field of view for each frame and explicitly feeds the updated camera state back into the next feature update.
- **Weight sharing.** Each loop reuses its own weights across iterations, allowing a single model to run at different refinement depths.
- **Training and evaluation.** We train LoFT on a mixture of 80 public dataset sources. On SpatialBench, ClassicBench, and VRBench, LoFT achieves strong results across depth, camera pose, and trajectory estimation.
- **Adaptive temporal windows.** Scaling its initial local window radius with clip length at inference further suppresses long-horizon trajectory drift.

This repository provides the inference implementation.

## Method

<p align="center">
  <img src="assets/method.webp" width="100%" alt="LoFT architecture: a DINOv3 image encoder, temporal aggregation loop LB1, camera refinement loop LB2, and a dense depth and confidence head">
</p>

**Loop Block 1 (LB1)** aggregates DINOv3 image features through alternating local and global attention. With the fixed initial radius of 1, its four local steps use radii of 1, 2, 4, and 8 frames, each followed by full-clip attention.

**Loop Block 2 (LB2)** predicts a pose and two fields of view for each frame. Between iterations, it moves the camera state partway toward the prediction and re-encodes that state as a camera token. A DPT-style head combines features from both loops to decode depth and confidence once per frame. Back-projecting depth with the final cameras produces a 3D point cloud.

## Installation

Use **Python 3.10–3.12** and **PyTorch 2.4 or newer**. Install PyTorch and a matching torchvision build for your platform, then install LoFT from the repository root:

```bash
python -m pip install -e .
```

By default, CUDA inference uses BF16 on devices with native BF16 support and FP16 otherwise. Use `--device cpu` for FP32 inference on CPU.

## Checkpoint

Download the pretrained weights from [Hugging Face](https://huggingface.co/HorizonRobotics/LoFT). With the Hugging Face CLI installed, run from the repository root:

```bash
hf download HorizonRobotics/LoFT checkpoint.pt --local-dir .
```

This places the weights at `checkpoint.pt`. Use `--checkpoint /path/to/checkpoint.pt` for a different location. The loader expects an FP32 state dictionary matching the released model, saved in the default `torch.save` format.

## Quick Start

### Command line

Pass a video directly and optionally downsample it to a target frame rate:

```bash
python -m loft.infer \
  --video /path/to/video.mp4 \
  --fps 5 \
  --checkpoint checkpoint.pt \
  --output-dir outputs/infer
```

Omit `--fps` to use every decoded frame. The rate must be a finite positive number (fractional rates such as `2.5` are supported). Sampling uses frame timestamps, selecting the first available frame at or after each target time within timestamp precision, starting with the first frame. It only drops frames and never duplicates them. Variable frame rate videos are sampled by their timestamps, even when the requested rate exceeds their average frame rate. Video decoding uses PyAV, installed with LoFT. All selected frames are inferred together, so choose a lower rate for longer videos to reduce memory use.

You can also pass a directory with zero-padded filenames such as `0000.jpg`, `0001.jpg`, and `0002.jpg`. Frames are read in filename order and should preserve the video's temporal order.

```bash
python -m loft.infer \
  --images /path/to/frames \
  --checkpoint checkpoint.pt \
  --output-dir outputs/infer
```

For an explicit frame order, use `--image-list frames.txt` instead of `--images`. List one image path per line, either absolute or relative to the working directory.

Use `--video` separately from `--images` and `--image-list`; `--fps` applies only to video input.

### Python

```python
from pathlib import Path

from loft.infer import load_config, run_inference

outputs = run_inference(
    load_config(None, []),
    sorted(Path("frames").glob("*.jpg")),
    checkpoint_path="checkpoint.pt",
    output_dir="outputs/infer",
    device="cuda",
)

camera_poses = outputs["camera_poses"]  # (N, 4, 4), camera-to-world
intrinsics = outputs["intrinsics"]      # (N, 3, 3)
depth = outputs["depth"]                # (N, H, W)
points = outputs["point_cloud_points"]  # (M, 3), filtered point cloud
```

`run_inference` handles preprocessing, model loading, inference, and export. Omit `output_dir` to return predictions without writing files.

For video input, replace the image path list with `video_path` and optionally set `fps`:

```python
outputs = run_inference(
    load_config(None, []),
    video_path="video.mp4",
    fps=5,
    checkpoint_path="checkpoint.pt",
    output_dir="outputs/video",
    device="cuda",
)
```

### Inference settings

The bundled [configuration](loft/configs/infer.yaml) uses eight iterations per loop and **adaptive temporal windows**. Adaptive inference keeps the initial radius at 1 for clips of up to 64 frames and increases it for longer clips, up to a maximum of 5.

The **LoFT (default)** setting in the paper and figures uses a fixed initial radius of 1. To select it:

```bash
python -m loft.infer --images /path/to/frames -- model.adaptive_window=false
```

Balanced preprocessing targets approximately the pixel count of a 512 × 512 image, with spatial dimensions divisible by 16. Depth maps and intrinsics refer to these preprocessed images.

| Option | Purpose |
| --- | --- |
| `--video /path/to/video.mp4` | Decode a video instead of loading image files |
| `--fps 5` | Downsample video to a target frame rate; omit to keep all frames |
| `--image-resolution 512` | Set the target resolution; use a multiple of 16 |
| `--preprocess-mode max_size` | Resize by the longest side instead of the default balanced pixel budget |
| `--device cpu` | Run inference on CPU |
| `--conf-percentile 40` | Filter point-cloud pixels below this confidence percentile |
| `--max-points 1000000` | Limit exported point-cloud size; use `0` to keep all filtered points |
| `--config /path/to/config.yaml` | Load a custom configuration |

Configuration overrides follow `--`, for example `-- amp.enabled=false`. Run `python -m loft.infer --help` for all command-line options.

With CUDA autocast, the loader converts linear and convolution weights to the selected precision before GPU transfer. The camera encoder stays in FP32. Use `-- amp.precast_weights=false` to keep all weights in FP32.

## Outputs

| File | Contents |
| --- | --- |
| `results.npz` | Images, valid-pixel masks, depth/confidence, cameras, dense world points, and filtered point cloud |
| `point_cloud.ply` | Colored point cloud |
| `depth/*.npy` | Per-frame floating-point depth predictions |
| `depth_png/*.png` | Per-frame normalized 16-bit depth images, not depth in fixed units |
| `depth_vis/*.png` | Colored inverse-depth visualizations |
| `raw_outputs.pt` | Raw model predictions |

`extrinsics` are world-to-camera transforms of shape `(N, 3, 4)`; `camera_poses` are camera-to-world transforms of shape `(N, 4, 4)`. Depth and camera translations share an unknown scale per clip. Point clouds exclude padding and, by default, use a 40th-percentile confidence threshold with at most 1,000,000 points.

For video input, the returned dictionary and `results.npz` also include `video_path`, `frame_indices` (zero-based indices in decoded order), and `frame_timestamps` (seconds relative to the first decoded frame). Missing timestamps are estimated using the stream's average frame interval; videos without either timing source are rejected. Output depth filenames use the sampled sequence order; use this metadata to map predictions back to the video. Video `image_paths` entries are frame identifiers such as `video.mp4#frame=6`, not filesystem paths.

## License

LoFT is released under the **Apache License 2.0**. See [LICENSE](LICENSE) for the full terms.

## Citation

If you find LoFT useful in your research, please cite:

```bibtex
@misc{chen2026loft,
  title         = {Looped Foundation Transformer for Video Geometry},
  author        = {Chen, Zequn and Zou, Zhengyu and Sun, Xiangyu and Liu, Liu and Zhang, Dingwen and Su, Zhizhong},
  year          = {2026},
  eprint        = {2612.12494},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.12494}
}
```

## Acknowledgments

LoFT's image encoder is initialized from [DINOv3](https://github.com/facebookresearch/dinov3) and fine-tuned jointly with the model. We thank the [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) team for releasing their code, which contributed to this implementation. We also thank the authors of the public datasets and reconstruction benchmarks used in this work.
