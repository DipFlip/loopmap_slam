# loopmap_slam

Real-time streaming monocular SLAM built on Meta's [LoopMap](https://github.com/facebookresearch/loopmap), with a decoupled Python engine (`loopmap_slam`) and ROS 2 Jazzy node (`loopmap_slam_ros2`).

## How it works

1. **Adaptive keyframing & accelerated local submaps (`W=32`, `O=8`, `K=3`, `512px`)** — `--auto-keyframe` uses optical-flow parallax with rapid-turn overlap bursts and steady-state GPU pacing; runs upstream LoopMap's fused Triton kernels + W8A16 trunk weights (`1.81 GiB` CUDA / `1.74 GiB` MPS / `0.90 GiB` MLX) and links overlapping submaps via dense IRLS `Sim(3)` odometry.
2. **Token-budgeted motion-aware interlaced anchors (`<=84k` patches @ `384px`, `K=6`)** — leverages LoopMap's hybrid dense/ASAP3R sparse global attention to pack up to `195–400` anchors at `3.7–6.3 GiB` VRAM with zero host offload.
3. **Self-supervised consistency & long-horizon loop bridges** — frame-level consensus registration, odometry-checked gap repair, shattered-anchor safety gate, single-owner point cloud fusion, and free DINOv3 VPR + 16-frame loop bridges on multi-kilometer runs.

## Benchmarks (RTX 4090, `3.7–6.3 GiB` VRAM)

| Dataset | Length | Input Mode | ATE RMSE | Median | Speed (Wall) |
|---|---|---|---|---|---|
| TUM `fr1_desk` | 9 m | Raw 30 Hz (`--auto-keyframe`) | `0.014 m` | `0.011 m` | `1.8× RT` (`5.4 FPS`) |
| TUM `fr3_long_office` | 22 m | Raw 30 Hz (`--auto-keyframe`) | `0.010 m` | `0.007 m` | `1.9× RT` (`2.4 FPS`) |
| TUM `fr1_room` | 16 m | Raw 30 Hz (`--auto-keyframe`) | `0.036 m` | `0.033 m` | `1.0× RT` (`3.3 FPS`) |
| TUM `fr2_large_with_loop` | 46 m | Raw 30 Hz (`--auto-keyframe`) | `0.052 m` | `0.042 m` | `1.3× RT` (`3.3 FPS`) |
| KITTI `07` | 695 m | 5 Hz RGB | `1.080 m` | `0.987 m` | `2.0× RT` (`10.0 FPS`) |
| KITTI `00` | 3.72 km | 2.5 Hz RGB | `3.413 m` | `2.316 m` | `3.9× RT` (`9.8 FPS`) |

## Install

Supports **NVIDIA CUDA** (desktop & Jetson), **Apple Silicon Macs** (`mps` or native `mlx`), **AMD ROCm**, **Intel XPU**, and **CPU**. Requires Hugging Face access to [`facebook/loopmap`](https://huggingface.co/facebook/loopmap) (`hf auth login` or `HF_TOKEN`).

```bash
pip install -e .          # CUDA / MPS / ROCm / XPU / CPU
pip install -e ".[mlx]"   # macOS Apple Silicon native MLX (0.90 GiB weights)
```

## CLI Usage

Auto-detects TUM RGB-D, EuRoC MAV, KITTI, `frames.csv`, image folders, video files, or live cameras (`/dev/video0` on Linux, `0` on macOS) and writes `trajectory_tum.txt`, `trajectory_kitti.txt`, `keyframes_K_stop.npz`, and `loopmap_metric_clean.ply`:

```bash
loopmap-slam /path/to/dataset_or_video -o ./out --auto-keyframe
loopmap-slam /dev/video0 -o ./live_out --indoor --ui                                # Linux / Jetson
loopmap-slam 0 -o ./live_out --indoor --ui --long-side 384 --window 16 --k-submap 2 # macOS (MPS or --device mlx)
```

Useful flags: `--device auto|cuda|mps|mlx|xpu|cpu`, `--accelerate auto|balanced|sparse|low_vram|off`, `--indoor`, `--drone`, `--ui`, `--ui-port 8796`, `--calib cam.yaml` (calibrate wide/fisheye lenses via `loopmap-calibrate video.mp4 --cols 11 --rows 8 -o cam.yaml`), `--fps 3.0`, `--duration 60`, `--ref-gt groundtruth.txt`, `--checkpoint /path/to/model.safetensors`.

## ROS 2 Jazzy

```bash
cd docker
IMAGE_TOPIC=/camera/image_raw IMU_TOPIC=/imu/data docker compose up --build
```

Or build locally (`colcon build --base-paths ros2`) and run `ros2 launch loopmap_slam_ros2 loopmap_slam.launch.py`.

- **Subscribes:** `image_topic` (`sensor_msgs/Image`), optional `imu_topic` (`sensor_msgs/Imu`)
- **Publishes:** `slam/odometry` (`nav_msgs/Odometry`), `slam/path` (`nav_msgs/Path`), `slam/points` (`sensor_msgs/PointCloud2`), TF `map -> camera_optical_frame`
- **Service:** `~/finish` (`std_srvs/Trigger`) flushes trailing frames and writes `output_ply`.

## License

MIT ([LICENSE](LICENSE)). Upstream [`facebook/loopmap`](https://huggingface.co/facebook/loopmap) code and weights are governed separately by Meta's FAIR Noncommercial Research License and are not bundled here.
