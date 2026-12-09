# loopmap_slam

Real-time streaming monocular SLAM built on Meta's [LoopMap](https://github.com/facebookresearch/loopmap), with a decoupled Python engine (`loopmap_slam`) and ROS 2 Jazzy node (`loopmap_slam_ros2`).

## Architecture

1. **Local submap frontend (`W=32`, `O=8`, `K=3`, `512px`)** — processes incoming keyframes in overlapping GPU submaps and links them via dense overlapping-pixel IRLS `Sim(3)` odometry.
2. **Motion-aware interlaced global anchors (`<=120` frames, `K=6`, `384px`)** — periodically selects anchor frames spaced by cumulative local camera rotation and depth-normalized translation, solving globally across forward and 180°-reversed revisits with zero VPR thresholds and `<9 GiB` VRAM (no host offload).
3. **Self-supervised registration & `Sim(3)` polish** — frame-level consensus anchor alignment, odometry consistency gating with automatic gap repair, and sparse `Sim(3)` pose graph fusion.

## Install

Requires a CUDA-enabled PyTorch install and Hugging Face access to [`facebook/loopmap`](https://huggingface.co/facebook/loopmap) (`hf auth login` or `HF_TOKEN`).

```bash
pip install -e .
```

## CLI Usage

Run on an image folder, `frames.csv` dataset, or video file:

```bash
loopmap-slam /path/to/frames_or_video -o ./out --checkpoint facebook/loopmap
```

Optional flags: `--indoor`, `--drone`, `--fps 2.0`, `--ref-csv trajectory.csv`.

## ROS 2 Jazzy

Docker (Ubuntu 24.04 + ROS 2 Jazzy + CUDA):

```bash
cd docker
IMAGE_TOPIC=/camera/image_raw IMU_TOPIC=/imu/data docker compose up --build
```

Or build locally in a ROS 2 Jazzy workspace (`colcon build --base-paths ros2`) and run:

```bash
ros2 launch loopmap_slam_ros2 loopmap_slam.launch.py image_topic:=/camera/image_raw
```

- **Subscribes:** `image_topic` (`sensor_msgs/Image`), optional `imu_topic` (`sensor_msgs/Imu`, stationary motion gating)
- **Publishes:** `slam/odometry` (`nav_msgs/Odometry`), `slam/path` (`nav_msgs/Path`), `slam/points` (`sensor_msgs/PointCloud2`), TF `map -> camera_optical_frame`
- **Service:** `~/finish` (`std_srvs/Trigger`) flushes trailing frames and exports `output_ply` if set.

## License

This repository's code is MIT licensed ([LICENSE](LICENSE)). The upstream [`facebook/loopmap`](https://huggingface.co/facebook/loopmap) model and weights are governed separately by Meta's FAIR Noncommercial Research License and are not bundled here.
