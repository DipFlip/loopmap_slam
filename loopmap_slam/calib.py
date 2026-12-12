"""Fast (<1 ms) camera lens undistortion/rectification and checkerboard calibration for wide-angle/fisheye cameras."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import yaml


@dataclass
class CameraCalibration:
    """Intrinsic calibration parameters in standard OpenCV / ROS camera_info format."""

    width: int
    height: int
    K: np.ndarray  # (3, 3) float64
    D: np.ndarray  # (4,) fisheye or (5..8,) plumb_bob/rational float64
    model: str = "plumb_bob"  # "plumb_bob" | "rational_polynomial" | "equidistant" | "fisheye"
    reproj_rmse_px: float = 0.0

    def save_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d_flat = [float(x) for x in self.D.ravel()]
        data = {
            "image_width": int(self.width),
            "image_height": int(self.height),
            "distortion_model": str(self.model),
            "reprojection_rmse_px": round(float(self.reproj_rmse_px), 4),
            "camera_matrix": {
                "rows": 3,
                "cols": 3,
                "data": [float(x) for x in self.K.reshape(-1)],
            },
            "distortion_coefficients": {
                "rows": 1,
                "cols": len(d_flat),
                "data": d_flat,
            },
        }
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    @classmethod
    def load_yaml(cls, path: str | Path) -> "CameraCalibration":
        raw = yaml.safe_load(Path(path).read_text())
        cm = raw["camera_matrix"]
        dc = raw["distortion_coefficients"]
        K = np.asarray(cm["data"] if isinstance(cm, dict) else cm, dtype=np.float64).reshape(3, 3)
        D = np.asarray(dc["data"] if isinstance(dc, dict) else dc, dtype=np.float64).ravel()
        model = str(raw.get("distortion_model", "plumb_bob")).lower()
        return cls(
            width=int(raw["image_width"]),
            height=int(raw["image_height"]),
            K=K,
            D=D,
            model=model,
            reproj_rmse_px=float(raw.get("reprojection_rmse_px", 0.0)),
        )


class CameraRectifier:
    """Precomputed ``cv2.remap`` undistortion map (<1 ms per 720p frame) with border-free rectilinear crop."""

    def __init__(self, calib: CameraCalibration, *, balance: float = 0.0):
        self.calib = calib
        self.balance = float(np.clip(balance, 0.0, 1.0))
        self._cached_hw: tuple[int, int] | None = None
        self._map1: np.ndarray | None = None
        self._map2: np.ndarray | None = None
        self._crop_slice: tuple[slice, slice] | None = None
        self.rectified_K: np.ndarray | None = None

    def _build_maps(self, h: int, w: int) -> None:
        sx = w / float(self.calib.width)
        sy = h / float(self.calib.height)
        K = self.calib.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        D = self.calib.D.astype(np.float64)

        is_fisheye = self.calib.model in ("equidistant", "fisheye")
        if is_fisheye:
            D4 = D[:4].reshape(4, 1)
            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D4, (w, h), np.eye(3), balance=self.balance, new_size=(w, h)
            )
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D4, np.eye(3), new_K, (w, h), cv2.CV_16SC2
            )
            # Compute maximal inscribed valid rectangle with zero black border
            ones = np.full((h, w), 255, dtype=np.uint8)
            valid = cv2.remap(ones, map1, map2, cv2.INTER_NEAREST) > 128
            self._crop_slice = _largest_valid_box(valid, h, w)
        else:
            new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha=self.balance, newImgSize=(w, h))
            map1, map2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (w, h), cv2.CV_16SC2)
            x, y, rw, rh = roi
            if rw >= int(w * 0.5) and rh >= int(h * 0.5):
                self._crop_slice = (slice(y, y + rh), slice(x, x + rw))
            else:
                ones = np.full((h, w), 255, dtype=np.uint8)
                valid = cv2.remap(ones, map1, map2, cv2.INTER_NEAREST) > 128
                self._crop_slice = _largest_valid_box(valid, h, w)

        self._cached_hw = (h, w)
        self._map1 = map1
        self._map2 = map2
        self.rectified_K = new_K

    def __call__(self, img_hwc: np.ndarray) -> np.ndarray:
        h, w = img_hwc.shape[:2]
        if self._cached_hw != (h, w):
            self._build_maps(h, w)
        assert self._map1 is not None and self._map2 is not None
        out = cv2.remap(img_hwc, self._map1, self._map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if self._crop_slice is not None:
            out = out[self._crop_slice[0], self._crop_slice[1]]
            if out.shape[0] != h or out.shape[1] != w:
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        return out


def _largest_valid_box(valid: np.ndarray, h: int, w: int) -> tuple[slice, slice] | None:
    """Find an axis-aligned rectangle near center containing only valid pixels (no black fisheye borders)."""
    # Shrink symmetrically from edges until >=99.5% of border pixels are valid
    y0, y1 = 0, h
    x0, x1 = 0, w
    for _ in range(max(h, w) // 2):
        if y1 - y0 < h // 2 or x1 - x0 < w // 2:
            break
        top_ok = valid[y0, x0:x1].mean() > 0.995
        bot_ok = valid[y1 - 1, x0:x1].mean() > 0.995
        left_ok = valid[y0:y1, x0].mean() > 0.995
        right_ok = valid[y0:y1, x1 - 1].mean() > 0.995
        if top_ok and bot_ok and left_ok and right_ok:
            break
        if not top_ok:
            y0 += 2
        if not bot_ok:
            y1 -= 2
        if not left_ok:
            x0 += 2
        if not right_ok:
            x1 -= 2
    if y0 == 0 and y1 == h and x0 == 0 and x1 == w:
        return None
    return (slice(y0, y1), slice(x0, x1))


def load_camera_rectifier(calib_path: str | Path, *, balance: float = 0.0) -> CameraRectifier:
    """Load an OpenCV/ROS YAML calibration file and return a fast :class:`CameraRectifier`."""
    return CameraRectifier(CameraCalibration.load_yaml(calib_path), balance=balance)


def calibrate_camera_from_video(
    video_path: str | Path,
    board_cols: int,
    board_rows: int,
    *,
    out_yaml: str | Path | None = None,
    max_views: int = 45,
    sample_stride: int = 3,
) -> tuple[CameraCalibration, dict]:
    """Calibrate pinhole (rational) & fisheye (equidistant) models from a checkerboard video.

    Automatically tests ``(board_cols, board_rows)`` and ``(board_cols - 1, board_rows - 1)``
    in case square counts rather than inner-corner counts were supplied, picks diverse sharp views,
    and returns the model with lower reprojection RMSE.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open calibration video: {video_path}")

    frames: list[np.ndarray] = []
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0:
            frames.append(bgr)
        idx += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read from {video_path}")

    H, W = frames[0].shape[:2]
    candidates = [(board_cols, board_rows)]
    if board_cols > 3 and board_rows > 3:
        candidates.append((board_cols - 1, board_rows - 1))

    # Pick whichever board inner-corner dimensions yield detections (fast parallel probe first)
    probe_idxs = np.linspace(0, len(frames) - 1, min(16, len(frames)), dtype=int)
    probe_frames = [frames[i] for i in probe_idxs]
    chosen_pattern: tuple[int, int] | None = None
    best_probe_hits = 0
    fast_flags = cv2.CALIB_CB_NORMALIZE_IMAGE
    subpix_crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    prev_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        for pat in candidates:
            def _probe(bgr: np.ndarray) -> bool:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                ok, _ = cv2.findChessboardCornersSB(gray, pat, flags=fast_flags)
                return bool(ok)

            with ThreadPoolExecutor(max_workers=4) as ex:
                hits = sum(ex.map(_probe, probe_frames))
            if hits > best_probe_hits:
                best_probe_hits = hits
                chosen_pattern = pat

        det_corners: list[tuple[np.ndarray, float, np.ndarray]] = []  # (corners, sharpness, center_xy)
        if chosen_pattern is not None and best_probe_hits > 0:
            if len(frames) > 140:
                use_frames = [frames[i] for i in np.linspace(0, len(frames) - 1, 140, dtype=int)]
            else:
                use_frames = frames

            def _detect(bgr: np.ndarray) -> tuple[np.ndarray, float, np.ndarray] | None:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                ok, corners = cv2.findChessboardCornersSB(gray, chosen_pattern, flags=fast_flags)
                if not ok or corners is None:
                    return None
                corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1), subpix_crit)
                sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                ctr = corners.reshape(-1, 2).mean(axis=0)
                return (corners.astype(np.float32), sharp, ctr)

            with ThreadPoolExecutor(max_workers=4) as ex:
                det_corners = [r for r in ex.map(_detect, use_frames) if r is not None]
    finally:
        cv2.setNumThreads(prev_threads)

    if chosen_pattern is None or len(det_corners) < 8:
        raise RuntimeError(
            f"Found only {len(det_corners)} checkerboard views in {video_path} "
            f"(tried patterns {candidates}). Move the board slowly across center & corners."
        )

    # Select well-distributed sharp views (farthest-point sampling in board-center + pose space)
    if len(det_corners) > max_views:
        # Keep top 75% sharpest first, then farthest-point sample in (cx, cy, area)
        sharps = np.array([d[1] for d in det_corners])
        sharp_cut = float(np.percentile(sharps, 25))
        pool = [d for d in det_corners if d[1] >= sharp_cut]
        if len(pool) < max_views:
            pool = det_corners
        feats = np.array(
            [
                [
                    d[2][0] / W,
                    d[2][1] / H,
                    float(np.linalg.norm(d[0].reshape(-1, 2).std(axis=0))) / max(W, H),
                ]
                for d in pool
            ],
            dtype=np.float64,
        )
        picked = [int(np.argmax([d[1] for d in pool]))]
        min_d = np.linalg.norm(feats - feats[picked[0]], axis=1)
        while len(picked) < max_views:
            nxt = int(np.argmax(min_d))
            picked.append(nxt)
            min_d = np.minimum(min_d, np.linalg.norm(feats - feats[nxt], axis=1))
        selected = [pool[i] for i in picked]
    else:
        selected = det_corners

    cols, rows = chosen_pattern
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj_pts = [objp for _ in selected]
    img_pts = [d[0] for d in selected]

    # 1. Standard 5-parameter Brown-Conrady pinhole calibration (k1, k2, p1, p2, k3)
    rms_pb, K_pb, D_pb, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (W, H), None, None)
    cal_pb = CameraCalibration(
        width=W, height=H, K=K_pb, D=D_pb.ravel(), model="plumb_bob", reproj_rmse_px=float(rms_pb)
    )

    # 2. OpenCV Fisheye (equidistant) calibration (k1, k2, k3, k4) for ultra-wide >140 deg lenses
    cal_fish: CameraCalibration | None = None
    try:
        obj_f = [objp.reshape(1, -1, 3).astype(np.float64) for _ in selected]
        img_f = [d[0].reshape(1, -1, 2).astype(np.float64) for d in selected]
        K_f = np.eye(3, dtype=np.float64)
        D_f = np.zeros((4, 1), dtype=np.float64)
        f_flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms_fish, K_f, D_f, _, _ = cv2.fisheye.calibrate(
            obj_f, img_f, (W, H), K_f, D_f, None, None, flags=f_flags
        )
        cal_fish = CameraCalibration(
            width=W, height=H, K=K_f, D=D_f.ravel(), model="equidistant", reproj_rmse_px=float(rms_fish)
        )
    except cv2.error:
        cal_fish = None

    # Prefer plumb_bob (clean rectilinear pinhole + tangential decentering) unless equidistant
    # achieves meaningfully lower RMSE (>15% better, typical of >140 deg true fisheye lenses).
    best = cal_pb
    if cal_fish is not None and cal_fish.reproj_rmse_px < cal_pb.reproj_rmse_px * 0.85:
        best = cal_fish

    if out_yaml is not None:
        best.save_yaml(out_yaml)

    stats = {
        "pattern": list(chosen_pattern),
        "total_detected": len(det_corners),
        "used_views": len(selected),
        "plumb_bob_rmse_px": round(float(cal_pb.reproj_rmse_px), 4),
        "fisheye_rmse_px": round(float(cal_fish.reproj_rmse_px), 4) if cal_fish is not None else None,
        "selected_model": best.model,
        "selected_rmse_px": round(float(best.reproj_rmse_px), 4),
        "fx_fy": [round(float(best.K[0, 0]), 1), round(float(best.K[1, 1]), 1)],
    }
    return best, stats


def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Calibrate a wide-angle/fisheye camera from a checkerboard video.")
    ap.add_argument("video", help="Path to recorded checkerboard video (MP4/AVI)")
    ap.add_argument("--cols", type=int, required=True, help="Number of inner checkerboard columns (or squares)")
    ap.add_argument("--rows", type=int, required=True, help="Number of inner checkerboard rows (or squares)")
    ap.add_argument("-o", "--out", required=True, help="Output OpenCV/ROS YAML path")
    ap.add_argument("--max-views", type=int, default=45)
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()

    _, stats = calibrate_camera_from_video(
        args.video,
        args.cols,
        args.rows,
        out_yaml=args.out,
        max_views=args.max_views,
        sample_stride=args.stride,
    )
    print(f"Saved calibration -> {args.out}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
