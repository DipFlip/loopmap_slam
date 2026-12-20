"""Real-time streaming monocular SLAM built on LoopMap."""

from loopmap_slam.config import SlamConfig
from loopmap_slam.device import resolve_device
from loopmap_slam.filtering import KeyframeSelector
from loopmap_slam.io import open_camera_capture, write_kitti_trajectory, write_tum_trajectory
from loopmap_slam.slam import InterlacedLoopMapSLAM, SlamUpdate, Submap

__all__ = [
    "InterlacedLoopMapSLAM",
    "KeyframeSelector",
    "SlamConfig",
    "SlamUpdate",
    "Submap",
    "open_camera_capture",
    "resolve_device",
    "write_kitti_trajectory",
    "write_tum_trajectory",
]
__version__ = "0.3.0"
