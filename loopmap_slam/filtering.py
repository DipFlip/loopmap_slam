"""Input frame quality filtering, visual-motion keyframe selection, and IMU motion gating."""

from __future__ import annotations

import cv2
import numpy as np


def compute_sharpness(rgb_u8: np.ndarray) -> float:
    """Laplacian variance sharpness score on an RGB uint8 image."""
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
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
    if rgb_u8.ndim == 2:
        rgb_u8 = np.repeat(rgb_u8[:, :, None], 3, axis=2)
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


class KeyframeSelector:
    """Fast (<1 ms) adaptive visual-motion keyframe selector using sparse Lucas-Kanade optical flow.

    Automatically skips stationary/redundant frames and self-paces its effective interval and
    parallax threshold from the measured GPU compute time per keyframe (so fast desktop GPUs
    and slower edge GPUs like Jetson Orin stay realtime with the same defaults).
    """

    def __init__(
        self,
        *,
        min_parallax_frac: float = 0.075,
        min_dt: float = 0.25,
        max_dt: float = 0.0,
        track_width: int = 160,
    ):
        self.base_parallax_frac = float(min_parallax_frac)
        self.base_min_dt = float(min_dt)
        self.min_parallax_frac = float(min_parallax_frac)
        self.min_dt = float(min_dt)
        self.max_dt = float(max_dt)
        self.track_width = int(track_width)

        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None
        self._prev_ts: float = -1e18
        self._diag: float = 1.0
        self._ema_sec_per_kf: float = 0.0

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None
        self._prev_ts = -1e18
        self._ema_sec_per_kf = 0.0
        self.min_dt = self.base_min_dt
        self.min_parallax_frac = self.base_parallax_frac

    def update_compute_budget(self, sec_per_kf: float, *, queue_pressure: float = 0.0) -> None:
        """Self-pace keyframe interval & parallax to match measured GPU compute throughput."""
        if not np.isfinite(sec_per_kf) or sec_per_kf <= 0.0:
            return
        self._ema_sec_per_kf = sec_per_kf if self._ema_sec_per_kf <= 0.0 else (0.7 * self._ema_sec_per_kf + 0.3 * sec_per_kf)
        # Keep ~15% realtime headroom (plus mild scaling if a live ROS queue is backing up)
        pressure_mult = 1.0 + 0.5 * float(np.clip(queue_pressure, 0.0, 1.0))
        target_dt = 1.15 * self._ema_sec_per_kf * pressure_mult
        self.min_dt = float(max(self.base_min_dt, target_dt))
        ratio = self.min_dt / max(self.base_min_dt, 1e-3)
        self.min_parallax_frac = float(self.base_parallax_frac * np.clip(np.sqrt(ratio), 1.0, 1.5))

    def _to_small_gray(self, rgb_u8: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
        h, w = gray.shape[:2]
        if w > self.track_width:
            nh = max(32, int(round(h * (self.track_width / w))))
            gray = cv2.resize(gray, (self.track_width, nh), interpolation=cv2.INTER_AREA)
        return gray

    def _detect_features(self, gray: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(gray, maxCorners=120, qualityLevel=0.02, minDistance=8, blockSize=5)

    def should_accept(self, rgb_u8: np.ndarray, timestamp: float) -> tuple[bool, float]:
        """Return ``(accept, parallax_frac)`` and update internal reference when accepted."""
        gray = self._to_small_gray(rgb_u8)
        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray)
            self._prev_ts = float(timestamp)
            self._diag = float(np.hypot(gray.shape[0], gray.shape[1]))
            return True, 1.0

        dt = float(timestamp) - self._prev_ts
        burst_min_dt = min(self.base_min_dt, 0.20)
        if dt < burst_min_dt - 1e-4:
            return False, 0.0

        parallax = 0.0
        tracked_frac = 0.0
        n_ok = 0
        if self._prev_pts is not None and len(self._prev_pts) >= 8:
            nxt, status, err = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                gray,
                self._prev_pts,
                None,
                winSize=(15, 15),
                maxLevel=3,
            )
            if nxt is not None and status is not None and err is not None:
                ok = (status.ravel() == 1) & (err.ravel() < 25.0)
                n_ok = int(ok.sum())
                tracked_frac = float(n_ok) / float(len(self._prev_pts))
                if n_ok >= 6:
                    disp = np.linalg.norm(nxt[ok, 0] - self._prev_pts[ok, 0], axis=1)
                    parallax = float(np.median(disp)) / max(self._diag, 1.0)
                else:
                    # Large jump / scene change where almost all tracks dropped; verify real image change
                    mad = float(np.mean(np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32)))) / 255.0
                    parallax = 1.0 if mad >= 0.045 else 0.0
        else:
            # Fallback normalized pixel diff when prior frame had few corners
            diff = float(np.mean(np.abs(gray.astype(np.float32) - self._prev_gray.astype(np.float32)))) / 255.0
            parallax = diff * 0.5

        # Overlap-preservation burst: during rapid turns, accept before min_dt so adjacent frames keep overlap
        if dt < self.min_dt - 1e-4:
            burst_thresh = max(0.15, 1.6 * self.min_parallax_frac)
            rapid_turn = (parallax >= burst_thresh) or (
                tracked_frac < 0.35 and (parallax >= 0.06 or (n_ok < 6 and parallax >= 0.5))
            )
            if rapid_turn:
                self._prev_gray = gray
                self._prev_pts = self._detect_features(gray)
                self._prev_ts = float(timestamp)
                return True, parallax
            return False, parallax

        timeout_hit = self.max_dt > 0.0 and dt >= self.max_dt
        # Guard tracked_frac against stationary exposure/noise flicker (require genuine motion or scene change)
        lost_tracks_motion = (tracked_frac < 0.48) and (parallax >= 0.035 or n_ok < 6 and parallax >= 0.5)
        moved_enough = (parallax >= self.min_parallax_frac) or lost_tracks_motion
        if moved_enough or timeout_hit:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray)
            self._prev_ts = float(timestamp)
            return True, parallax
        return False, parallax
