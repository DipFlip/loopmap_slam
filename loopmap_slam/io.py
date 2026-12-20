"""Dataset auto-detection (TUM, EuRoC, KITTI, frames.csv, video) and standard trajectory export."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Callable, Iterator

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from loopmap_slam.sim3 import project_so3, umeyama_sim3


def write_tum_trajectory(path: str | Path, timestamps: np.ndarray, c2w: np.ndarray) -> None:
    """Write trajectory in TUM RGB-D format: ``timestamp tx ty tz qx qy qz qw``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    quats = Rotation.from_matrix(c2w[:, :3, :3]).as_quat()  # (qx, qy, qz, qw)
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for ts, T, q in zip(timestamps, c2w, quats):
            f.write(
                f"{ts:.6f} {T[0, 3]:.6f} {T[1, 3]:.6f} {T[2, 3]:.6f} "
                f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n"
            )


def write_kitti_trajectory(path: str | Path, c2w: np.ndarray) -> None:
    """Write trajectory in KITTI Odometry format (12 floats per line, 3x4 row-major)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for T in c2w:
            vals = T[:3, :4].reshape(-1)
            f.write(" ".join(f"{v:.6e}" for v in vals) + "\n")


def is_camera_source(src: str | Path) -> bool:
    """Return True if ``src`` refers to a live camera device (e.g. ``/dev/video0`` or ``0``)."""
    s = str(src).strip()
    if s.isdigit():
        return True
    p = Path(s)
    return s.startswith("/dev/video") or (p.exists() and p.is_char_device())


def detect_input_format(src: Path) -> str:
    """Auto-detect dataset format from path."""
    if is_camera_source(src):
        return "camera"
    if src.is_file():
        return "video"
    if (src / "rgb.txt").is_file():
        return "tum"
    if (src / "mav0" / "cam0" / "data.csv").is_file():
        return "euroc"
    if (src / "frames.csv").is_file():
        return "frames_csv"
    if (src / "image_2").is_dir() or (src / "image_0").is_dir():
        return "kitti"
    return "images"


def _iter_decoded_paths(
    items: list[tuple[Path, float]],
    workers: int = 4,
    rectifier: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Decode image files in a bounded parallel prefetch window so disk I/O overlaps with GPU SLAM."""
    if not items:
        return

    def _read(item: tuple[Path, float]) -> tuple[np.ndarray | None, float]:
        p, ts = item
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            return None, ts
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if rectifier is not None:
            rgb = rectifier(rgb)
        return rgb, ts

    prefetch = max(8, workers * 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        buf = [ex.submit(_read, item) for item in items[:prefetch]]
        next_i = prefetch
        head = 0
        while head < len(buf):
            rgb, ts = buf[head].result()
            head += 1
            if next_i < len(items):
                buf.append(ex.submit(_read, items[next_i]))
                next_i += 1
            if rgb is not None:
                yield rgb, ts


def iter_input_frames(
    src: Path,
    *,
    fmt: str = "auto",
    fps: float = 0.0,
    stride: int = 1,
    rectifier: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yield ``(rgb_u8, timestamp_s)`` from TUM, EuRoC, KITTI, frames.csv, image folder, or video.

    When ``fps > 0`` on timestamped datasets (TUM/EuRoC/video), downsamples to at most ``fps``.
    When ``fps <= 0``, yields every ``stride``-th raw frame (ideal for ``--auto-keyframe``).
    """
    kind = detect_input_format(src) if fmt == "auto" else fmt
    min_dt = (1.0 / fps - 1e-4) if fps > 0.0 else 0.0

    if kind == "tum":
        items: list[tuple[Path, float]] = []
        last_t = -1e18
        idx = 0
        for line in (src / "rgb.txt").read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            ts_s, rel = line.split()[:2]
            ts = float(ts_s)
            if idx % stride != 0:
                idx += 1
                continue
            idx += 1
            if min_dt > 0.0 and (ts - last_t) < min_dt:
                continue
            last_t = ts
            items.append((src / rel, ts))
        yield from _iter_decoded_paths(items, rectifier=rectifier)
        return

    if kind == "euroc":
        cam_dir = src / "mav0" / "cam0" / "data"
        items = []
        last_t = -1e18
        idx = 0
        with open(src / "mav0" / "cam0" / "data.csv") as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("#"):
                    continue
                ts = float(row[0]) * 1e-9
                if idx % stride != 0:
                    idx += 1
                    continue
                idx += 1
                if min_dt > 0.0 and (ts - last_t) < min_dt:
                    continue
                last_t = ts
                items.append((cam_dir / row[1].strip(), ts))
        yield from _iter_decoded_paths(items, rectifier=rectifier)
        return

    if kind == "frames_csv":
        with open(src / "frames.csv") as f:
            rows = list(csv.DictReader(f))
        items = []
        last_t = -1e18
        for r in rows[::stride]:
            ts = float(r["header_stamp"])
            if min_dt > 0.0 and (ts - last_t) < min_dt:
                continue
            last_t = ts
            items.append((src / "frames" / r["filename"], ts))
        yield from _iter_decoded_paths(items, rectifier=rectifier)
        return

    if kind in ("kitti", "images"):
        if (src / "image_2").is_dir():
            img_dir = src / "image_2"
            nom_fps = 10.0
        elif (src / "image_0").is_dir():
            img_dir = src / "image_0"
            nom_fps = 10.0
        elif (src / "frames").is_dir():
            img_dir = src / "frames"
            nom_fps = fps if fps > 0.0 else 10.0
        else:
            img_dir = src
            nom_fps = fps if fps > 0.0 else 2.0
        paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        items = []
        last_t = -1e18
        for idx, p in enumerate(paths[::stride]):
            ts = (int(p.stem) / nom_fps) if (kind == "kitti" and p.stem.isdigit()) else (idx * stride / max(nom_fps, 1e-3))
            if kind != "images" and min_dt > 0.0 and (ts - last_t) < min_dt:
                continue
            last_t = ts
            items.append((p, ts))
        yield from _iter_decoded_paths(items, rectifier=rectifier)
        return

    # Video file
    cap = cv2.VideoCapture(str(src))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(vid_fps / fps))) if (fps > 0.0 and stride == 1) else stride
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rectifier is not None:
                rgb = rectifier(rgb)
            yield rgb, idx / vid_fps
        idx += 1
    cap.release()


def open_camera_capture(
    source: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    cam_fps: float = 30.0,
) -> cv2.VideoCapture:
    """Open a live camera cross-platform (AVFoundation on macOS, V4L2 on Linux, default fallback)."""
    src_s = str(source).strip()
    dev: int | str = int(src_s) if src_s.isdigit() else src_s
    cap: cv2.VideoCapture | None = None
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(dev, cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live camera source: {source}")

    # MJPG works reliably on Linux UVC cameras; macOS AVFoundation prefers its native pixel format
    if sys.platform.startswith("linux"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, float(cam_fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

    # Flush a few initial frames so auto-exposure & white-balance settle
    for _ in range(8):
        cap.read()
    return cap


def iter_live_camera_frames(
    source: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    cam_fps: float = 30.0,
    max_fps: float = 0.0,
    duration_s: float = 0.0,
    filter_fn: Callable[[np.ndarray, float, float], tuple[bool, float]] | None = None,
    rectifier: Callable[[np.ndarray], np.ndarray] | None = None,
    stop_event: threading.Event | None = None,
    queue_size: int = 96,
) -> Iterator[tuple[np.ndarray, float, float | None, int]]:
    """Stream frames from a live camera (AVFoundation/V4L2/OpenCV) on a dedicated background thread.

    Runs optional ``filter_fn(rgb_u8, ts, queue_pressure) -> (keep, sharpness)`` inside the
    capture thread so 30 Hz camera capture & optical-flow keyframing never stall during GPU
    submap or anchor solves.

    Yields ``(rgb_u8, timestamp_s, pre_filtered_sharpness_or_None, total_raw_frames_seen)``.
    """
    cap = open_camera_capture(source, width=width, height=height, cam_fps=cam_fps)

    q: queue.Queue[tuple[np.ndarray, float, float | None, int] | None] = queue.Queue(maxsize=queue_size)
    internal_stop = stop_event or threading.Event()
    min_dt = (1.0 / max_fps - 1e-4) if max_fps > 0.0 else 0.0
    t_start = time.monotonic()
    raw_seen = 0

    def _capture_loop() -> None:
        nonlocal raw_seen
        last_push = -1e18
        try:
            while not internal_stop.is_set():
                if duration_s > 0.0 and (time.monotonic() - t_start) >= duration_s:
                    break
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    time.sleep(0.005)
                    continue
                ts = time.time()
                raw_seen += 1
                if min_dt > 0.0 and (ts - last_push) < min_dt:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rectifier is not None:
                    rgb = rectifier(rgb)
                sharp: float | None = None
                if filter_fn is not None:
                    q_press = q.qsize() / max(1, queue_size)
                    keep, sharp = filter_fn(rgb, ts, q_press)
                    if not keep:
                        continue
                last_push = ts
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    q.put_nowait((rgb, ts, sharp, raw_seen))
                except queue.Full:
                    pass
        finally:
            cap.release()
            while True:
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

    th = threading.Thread(target=_capture_loop, name="loopmap-cam-capture", daemon=True)
    th.start()
    try:
        while True:
            try:
                item = q.get(timeout=0.2)
            except queue.Empty:
                if not th.is_alive():
                    break
                continue
            if item is None:
                break
            yield item
    except KeyboardInterrupt:
        internal_stop.set()
    finally:
        internal_stop.set()
        th.join(timeout=3.0)


def load_reference_poses(
    ref_path: Path,
    query_stamps: np.ndarray,
    *,
    dt_offset: float = 0.0,
    max_assoc_dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Load CSV, TUM ``groundtruth.txt``, EuRoC CSV, or KITTI ``XX.txt`` poses.

    Returns ``(gt_p [N,3], gt_R [N,3,3] | None, valid_mask [N])`` where ``valid_mask`` is True
    only for timestamps within ``max_assoc_dt`` of an actual ground-truth measurement (critical
    for datasets with MoCap gaps such as TUM ``freiburg2_large_with_loop``).
    """
    q = query_stamps + dt_offset
    suffix = ref_path.suffix.lower()

    if suffix == ".txt":
        first = next((l.strip() for l in ref_path.read_text().splitlines() if l.strip() and not l.startswith("#")), "")
        ncols = len(first.split())
        if ncols == 12:
            # KITTI 3x4 camera-to-world per frame @ 10 Hz (OpenCV: +X right, +Y down, +Z forward)
            # Rotate into standard Z-up robotics frame (+X forward, +Y left, +Z up)
            raw = np.loadtxt(ref_path, dtype=np.float64).reshape(-1, 3, 4)
            f_idx = np.round(q * 10.0).astype(np.int64)
            valid = (f_idx >= 0) & (f_idx < len(raw))
            f_clip = np.clip(f_idx, 0, len(raw) - 1)
            R_zup_cv = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
            pos = raw[f_clip, :3, 3] @ R_zup_cv.T
            rot = np.einsum("ij,njk->nik", R_zup_cv, raw[f_clip, :3, :3])
            return pos, rot, valid

        # TUM groundtruth.txt: timestamp tx ty tz qx qy qz qw
        ts_l, pos_l, quat_l = [], [], []
        for line in ref_path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            v = [float(x) for x in line.split()]
            ts_l.append(v[0])
            pos_l.append(v[1:4])
            quat_l.append(v[4:8])
        ts_arr = np.asarray(ts_l, dtype=np.float64)
        pos_arr = np.asarray(pos_l, dtype=np.float64)
        q_arr = np.asarray(quat_l, dtype=np.float64)
        has_q = True
    else:
        ts_l, pos_l, quat_l = [], [], []
        with open(ref_path) as f:
            r = csv.DictReader(f)
            cols = r.fieldnames or []
            if any("p_RS_R_x" in c for c in cols):
                # EuRoC state_groundtruth_estimate0/data.csv
                f.seek(0)
                for row in csv.reader(f):
                    if not row or row[0].startswith("#"):
                        continue
                    ts_l.append(float(row[0]) * 1e-9)
                    pos_l.append([float(row[1]), float(row[2]), float(row[3])])
                    quat_l.append([float(row[5]), float(row[6]), float(row[7]), float(row[4])])
                has_q = True
            else:
                kt = "timestamp_unix" if "timestamp_unix" in cols else "timestamp"
                kx = "px" if "px" in cols else "x"
                ky = "py" if "py" in cols else "y"
                kz = "pz" if "pz" in cols else "z"
                has_q = all(k in cols for k in ("qx", "qy", "qz", "qw"))
                for row in r:
                    ts_l.append(float(row[kt]))
                    pos_l.append([float(row[kx]), float(row[ky]), float(row[kz])])
                    if has_q:
                        quat_l.append([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])])
        ts_arr = np.asarray(ts_l, dtype=np.float64)
        pos_arr = np.asarray(pos_l, dtype=np.float64)
        q_arr = np.asarray(quat_l, dtype=np.float64) if has_q else np.empty((0, 4))

    keep = np.concatenate([[True], np.diff(ts_arr) > 1e-9])
    ts_arr, pos_arr = ts_arr[keep], pos_arr[keep]
    idx_r = np.clip(np.searchsorted(ts_arr, q), 0, len(ts_arr) - 1)
    idx_l = np.maximum(0, idx_r - 1)
    nearest_dt = np.minimum(np.abs(ts_arr[idx_r] - q), np.abs(ts_arr[idx_l] - q))
    valid = nearest_dt <= max_assoc_dt

    qc = np.clip(q, ts_arr[0], ts_arr[-1])
    p_interp = np.column_stack([np.interp(qc, ts_arr, pos_arr[:, k]) for k in range(3)])
    r_interp = None
    if has_q and len(q_arr) > 0:
        q_arr = q_arr[keep]
        q_arr /= np.maximum(np.linalg.norm(q_arr, axis=1, keepdims=True), 1e-8)
        r_interp = Slerp(ts_arr, Rotation.from_quat(q_arr))(qc).as_matrix()
    return p_interp, r_interp, valid


def evaluate_trajectory(
    c2w: np.ndarray,
    gt_p: np.ndarray,
    gt_R: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict:
    """Compute Sim(3)-aligned ATE RMSE, median, p90, Z RMSE, median rotation, and Init20 drift."""
    mask = np.ones(len(c2w), dtype=bool) if valid_mask is None else valid_mask
    src_all = c2w[:, :3, 3]
    src = src_all[mask]
    gt = gt_p[mask]
    s, R, t = umeyama_sim3(src, gt)
    pred_all = s * (src_all @ R.T) + t[None, :]
    diff = pred_all[mask] - gt
    errs = np.linalg.norm(diff, axis=1)

    rot_med = rot_p90 = None
    if gt_R is not None:
        R_pred = np.einsum("ij,njk->nik", R, c2w[mask, :3, :3])
        R_rel = np.einsum("nji,njk->nik", gt_R[mask], R_pred)
        R_ext = project_so3(R_rel.mean(0))
        R_diff = np.einsum("ij,njk->nik", R_ext.T, R_rel)
        tr = np.clip((np.trace(R_diff, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
        angs = np.rad2deg(np.arccos(tr))
        rot_med = float(np.median(angs))
        rot_p90 = float(np.percentile(angs, 90))

    m = max(15, int(len(src) * 0.20))
    s20, R20, t20 = umeyama_sim3(src[:m], gt[:m])
    ate_init20 = float(np.sqrt(np.mean(np.sum((s20 * (src @ R20.T) + t20[None, :] - gt) ** 2, axis=1))))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(errs ** 2))),
        "ate_median_m": float(np.median(errs)),
        "ate_p90_m": float(np.percentile(errs, 90)),
        "xy_rmse_m": float(np.sqrt(np.mean(diff[:, 0] ** 2 + diff[:, 1] ** 2))),
        "z_rmse_m": float(np.sqrt(np.mean(diff[:, 2] ** 2))),
        "rot_median_deg": rot_med,
        "rot_p90_deg": rot_p90,
        "ate_init20_m": ate_init20,
        "eval_count": int(mask.sum()),
        "scale": float(s),
        "R": R,
        "t": t,
        "pred_p": pred_all,
    }
