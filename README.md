# loopmap_slam

Real-time streaming monocular SLAM built on Meta's [LoopMap](https://github.com/facebookresearch/loopmap), with a decoupled Python engine (`loopmap_slam`) and ROS 2 Jazzy node (`loopmap_slam_ros2`).

## How it works

1. **Adaptive keyframing & local submaps (`W=32`, `O=8`, `K=3`, `512px`)** — `--auto-keyframe` uses optical-flow parallax and self-paces to measured GPU throughput (keeping desktop GPUs and edge devices like Jetson Orin realtime without extra tuning); overlapping submaps link via dense IRLS `Sim(3)` odometry.
2. **Token-budgeted motion-aware interlaced anchors (`<=42k` patches @ `384px`, `K=6`)** — periodically selects anchors evenly along cumulative camera rotation + depth-normalized translation, adapting to any camera aspect ratio at flat `~6.7–8.8 GiB` VRAM (no host offload).
3. **Self-supervised consistency & long-horizon loop bridges** — frame-level consensus registration, odometry-checked gap repair, shattered-anchor safety gate, and free DINOv3 VPR + 16-frame loop bridges on long missions.

## Benchmarks (RTX 4090, `6.7–8.8 GiB` VRAM)

| Dataset | Length | Input Mode | ATE RMSE | Median | Speed (Wall) |
|---|---|---|---|---|---|
| TUM `fr1_desk` | 9 m | Raw 30 Hz (`--auto-keyframe`) | `0.014 m` | `0.012 m` | `1.6× RT` (`4.3 FPS`) |
| TUM `fr3_long_office` | 22 m | Raw 30 Hz (`--auto-keyframe`) | `0.012 m` | `0.009 m` | `1.9× RT` (`2.0 FPS`) |
| TUM `fr1_room` | 16 m | Raw 30 Hz (`--auto-keyframe`) | `0.036 m` | `0.033 m` | `1.03× RT` (`3.3 FPS`) |
| TUM `fr2_large_with_loop` | 46 m | Raw 30 Hz (`--auto-keyframe`) | `0.052 m` | `0.042 m` | `1.3× RT` (`3.3 FPS`) |
| KITTI `07` | 695 m | 5 Hz RGB | `0.890 m` | `0.783 m` | `1.6× RT` (`8.0 FPS`) |
| KITTI `00` | 3.72 km | 2.5 Hz RGB | `11.95 m` | `9.29 m` | `3.0× RT` (`7.6 FPS`) |

## Install

Requires CUDA PyTorch and Hugging Face access to [`facebook/loopmap`](https://huggingface.co/facebook/loopmap) (`hf auth login` or `HF_TOKEN`).

```bash
pip install -e .
```

## CLI Usage

Auto-detects TUM RGB-D, EuRoC MAV, KITTI, `frames.csv`, image folders, video files, or live V4L2 cameras (`/dev/video0`) and writes `trajectory_tum.txt`, `trajectory_kitti.txt`, `keyframes_K_stop.npz`, and `loopmap_metric_clean.ply`:

```bash
loopmap-slam /path/to/dataset_or_video -o ./out --auto-keyframe
loopmap-slam /dev/video0 -o ./live_out --indoor --ui
```

Useful flags: `--indoor`, `--drone`, `--ui`, `--ui-port 8796`, `--calib cam.yaml` (calibrate wide/fisheye lenses via `loopmap-calibrate video.mp4 --cols 11 --rows 8 -o cam.yaml`), `--fps 3.0`, `--duration 60`, `--ref-gt groundtruth.txt`, `--checkpoint /path/to/model.safetensors`.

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
