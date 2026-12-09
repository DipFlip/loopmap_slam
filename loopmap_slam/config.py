"""Configuration for streaming interlaced LoopMap-SLAM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SlamConfig:
    """Hyperparameters for streaming local submaps and interlaced global anchors."""

    # Model / device
    checkpoint: str = "facebook/loopmap"  # Local .safetensors path or HF Hub repo ID
    device: str = "cuda"
    chunk_tokens: int = 65536
    host_offload_above_patches: int | None = None

    # Local submap frontend
    long_side: int = 512
    window: int = 32
    overlap: int = 8
    k_submap: int = 3

    # Interlaced global anchor backend
    anchor_long_side: int = 384
    k_anchor: int = 6
    max_anchors: int = 120
    anchor_every: int = 10  # Refresh global anchors every N submaps
    enable_gap_repair: bool = True

    # Pose graph weights (anchor priors dominate global drift; odom smooths seams & bridges gated submaps)
    w_odom: float = 0.35
    w_anchor: float = 2.0

    # Input frame quality filtering
    filter_bad_frames: bool = True
    min_channel_std: float = 12.0
    max_green_frac: float = 0.35
    min_laplacian_var: float = 10.0

    # Optional IMU motion gating (skips stationary keyframes when IMU data is provided)
    imu_gyro_rms_thresh: float = 0.08  # rad/s
    imu_accel_std_thresh: float = 0.25  # m/s^2

    # Point cloud export defaults
    max_map_points: int = 500_000
    voxel_size_m: float = 0.06
    filter_sky: bool = True
    max_depth_scale: float = 26.0
