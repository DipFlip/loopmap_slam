"""Configuration for streaming interlaced LoopMap-SLAM."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SlamConfig:
    """Hyperparameters for streaming local submaps, interlaced anchors, and loop closures."""

    # Model / device
    checkpoint: str = "facebook/loopmap"  # Local .safetensors path or HF Hub repo ID
    device: str = "auto"                  # "auto" (cuda/xpu/mps/cpu), "cuda", "mps", "mlx", "xpu", or "cpu"
    accelerate: str = "auto"              # LoopMap schedule: "auto" | "balanced" | "sparse" | "low_vram" | "off"
    memory_efficient: str = "auto"        # Memory schedule: "auto" (W8A16 + chunked) | "on" | "offload" | "low_vram" | "off"
    chunk_tokens: int | None = None       # Optional explicit chunk override (None = use memory_efficient preset)
    host_offload_above_patches: int | None = None

    # Local submap frontend
    long_side: int = 512
    window: int = 32
    overlap: int = 8
    k_submap: int = 3

    # Aspect-ratio-invariant token-budgeted interlaced global anchor backend
    anchor_long_side: int = 384
    k_anchor: int = 6
    max_anchor_patches: int = 84_000  # ~195f @ 4:3, ~250f @ 16:9, ~400f @ 3.3:1 (~5-7 GiB w/ W8A16 + ASAP3R)
    max_anchors: int | None = None    # Optional explicit frame cap (overrides token budget when set)
    anchor_every: int = 10            # Refresh global anchors every N submaps
    enable_gap_repair: bool = True
    max_anchor_gap_frac: float = 0.15  # Reject shattered single-pass anchors above this gap ratio

    # Long-horizon loop-closure bridges (kicks in automatically on long missions / shattered anchors)
    enable_loop_bridges: bool = True
    loop_bridge_min_submaps: int = 28
    k_loop_bridge: int = 4
    loop_sim_thresh: float = 0.78
    max_loops_per_submap: int = 2
    loop_cycle_pos_ratio: float = 0.35

    # Pose graph weights
    w_odom: float = 0.35
    w_anchor: float = 2.0
    w_loop: float = 1.6

    # Input frame quality filtering
    filter_bad_frames: bool = True
    min_channel_std: float = 12.0
    max_green_frac: float = 0.35
    min_laplacian_var: float = 10.0

    # Optional adaptive visual-motion keyframe selector (self-paces to GPU speed)
    auto_keyframe: bool = False
    min_parallax_frac: float = 0.075  # Base median optical-flow shift as fraction of image diagonal
    min_keyframe_dt: float = 0.25     # Base min seconds between keyframes (auto-scales up if GPU lags)
    max_keyframe_dt: float = 0.0      # Force keyframe after N seconds even if static (0 = skip static)

    # Optional IMU motion gating (skips stationary keyframes when IMU data is provided)
    imu_gyro_rms_thresh: float = 0.08  # rad/s
    imu_accel_std_thresh: float = 0.25  # m/s^2

    # Point cloud export defaults
    max_map_points: int = 500_000
    voxel_size_m: float = 0.06
    filter_sky: bool = True
    max_depth_scale: float = 26.0
