"""Input frame quality filtering and optional IMU motion gating."""

from __future__ import annotations

import cv2
import numpy as np


def compute_sharpness(rgb_u8: np.ndarray) -> float:
    """Laplacian variance sharpness score on an RGB uint8 image."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def is_valid_frame(
    rgb_u8: np.ndarray,
    *,
    min_channel_std: float = 12.0,
    max_green_frac: float = 0.35,
    min_laplacian_var: float = 10.0,
) -> tuple[bool, str, float]:
    """Reject corrupted YUV-green, black/covered, flat, or severely blurred frames.

    Returns ``(ok, reason, sharpness)``.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        return False, "invalid_shape", 0.0

    # Per-channel spatial std catches solid frames like YUV-zero green (0, 153, 0)
    ch_std = float(rgb_u8.std(axis=(0, 1)).max())
    if ch_std < min_channel_std:
        return False, "flat_or_covered", 0.0

    # Partial/full YUV-zero green corruption detector
    r = rgb_u8[:, :, 0].astype(np.int16)
    g = rgb_u8[:, :, 1].astype(np.int16)
    b = rgb_u8[:, :, 2].astype(np.int16)
    green_dom = (g - np.maximum(r, b)) > 35
    if float(green_dom.mean()) > max_green_frac:
        return False, "yuv_green_corrupt", 0.0

    sharp = compute_sharpness(rgb_u8)
    if sharp < min_laplacian_var:
        return False, "blurry", sharp

    return True, "ok", sharp


def is_imu_moving(
    gyro_xyz: np.ndarray,
    accel_xyz: np.ndarray,
    *,
    gyro_rms_thresh: float = 0.08,
    accel_std_thresh: float = 0.25,
) -> bool:
    """Return True if a window of raw IMU readings indicates motion."""
    if len(gyro_xyz) == 0 and len(accel_xyz) == 0:
        return True
    gyro_rms = float(np.sqrt(np.mean(np.sum(gyro_xyz * gyro_xyz, axis=1)))) if len(gyro_xyz) else 0.0
    accel_std = float(np.linalg.norm(accel_xyz.std(axis=0))) if len(accel_xyz) > 1 else 0.0
    return (gyro_rms >= gyro_rms_thresh) or (accel_std >= accel_std_thresh)
