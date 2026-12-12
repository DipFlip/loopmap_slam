"""Live 3D WebUI server for real-time walking monocular SLAM (phone & desktop friendly)."""

from __future__ import annotations

from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import socket
import struct
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
import torch

from loopmap_slam.config import SlamConfig
from loopmap_slam.io import write_kitti_trajectory, write_tum_trajectory
from loopmap_slam.sim3 import rot_angle_deg
from loopmap_slam.slam import InterlacedLoopMapSLAM, _scale_intrinsics

# Right-handed rotation from OpenCV camera-0 world (+X right, +Y down, +Z forward)
# to standard robotics Z-up display (+X forward, +Y left, +Z up).
_R_ZUP_CV = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def _find_local_static_dir() -> Path | None:
    candidates = [
        Path.home() / ".cache" / "loopmap_slam" / "static",
        Path(__file__).resolve().parent / "static",
    ]
    for d in candidates:
        if (d / "three.module.min.js").is_file() and (d / "OrbitControls.js").is_file():
            return d
    return None


def _pack_points_binary(pts_xyz: np.ndarray, cols_u8: np.ndarray) -> bytes:
    """Pack points as ``uint32 N`` + ``float32[N,3]`` + ``uint8[N,3]`` for zero-copy WebGL upload."""
    n = int(len(pts_xyz))
    if n == 0:
        return struct.pack("<I", 0)
    xyz = np.ascontiguousarray(pts_xyz, dtype="<f4")
    rgb = np.ascontiguousarray(cols_u8, dtype=np.uint8)
    return struct.pack("<I", n) + xyz.tobytes() + rgb.tobytes()


def _c2w_to_zup(c2w: np.ndarray) -> np.ndarray:
    """Convert ``(N, 4, 4)`` OpenCV world poses to upright Z-up ``(N, 4, 4)``."""
    out = np.zeros_like(c2w, dtype=np.float64)
    out[:, 3, 3] = 1.0
    out[:, :3, 3] = c2w[:, :3, 3] @ _R_ZUP_CV.T
    out[:, :3, :3] = np.einsum("ij,njk->nik", _R_ZUP_CV, c2w[:, :3, :3])
    return out


class LivePnPTracker:
    """Fast (~1.5 ms) CPU Lucas-Kanade + PnP live camera tracker anchored to the latest LoopMap submap.

    Streams smooth ~10-15 Hz camera poses and a live trajectory tail between GPU LoopMap solves,
    then re-anchors cleanly whenever a new submap or global anchor completes.
    """

    def __init__(self, *, track_width: int = 320):
        self.track_width = int(track_width)
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._ready = False
            self._K: np.ndarray | None = None
            self._hw: tuple[int, int] = (180, self.track_width)
            self._prev_gray: np.ndarray | None = None
            self._prev_pts2d: np.ndarray | None = None
            self._prev_pts3d: np.ndarray | None = None
            self._ref_pos_cv = np.zeros(3, dtype=np.float64)
            self._last_c2w_cv = np.eye(4, dtype=np.float64)
            self._med_depth = 1.5
            self._trail_zup: list[list[float]] = []
            self._last_inliers = 0

    def anchor_to_latest_submap(self, slam: InterlacedLoopMapSLAM) -> None:
        """Extract 3D-2D anchor features from the newest solved LoopMap keyframe & depth map."""
        if not slam.submaps or not slam.global_poses:
            self.reset()
            return
        sm = slam.submaps[-1]
        s_m, R_m, t_m = slam.global_poses[-1]
        loc_i = len(sm.frame_indices) - 1
        glob_i = sm.frame_indices[loc_i]
        if glob_i >= len(slam.anchor_u8):
            return

        H_s, W_s = sm.depth.shape[1], sm.depth.shape[2]
        W_t = self.track_width
        H_t = max(64, int(round(H_s * (W_t / float(W_s)))))
        K_t = _scale_intrinsics(sm.intrinsics[loc_i : loc_i + 1], (H_s, W_s), (H_t, W_t))[0].astype(np.float64)

        rgb_ref = slam.anchor_u8[glob_i]
        gray_ref = cv2.cvtColor(rgb_ref, cv2.COLOR_RGB2GRAY) if rgb_ref.ndim == 3 else rgb_ref
        if gray_ref.shape != (H_t, W_t):
            gray_ref = cv2.resize(gray_ref, (W_t, H_t), interpolation=cv2.INTER_AREA)

        corners = cv2.goodFeaturesToTrack(gray_ref, maxCorners=260, qualityLevel=0.012, minDistance=7, blockSize=5)
        if corners is None or len(corners) < 12:
            return

        pts2d = corners.reshape(-1, 2).astype(np.float32)
        sx = W_t / float(W_s)
        sy = H_t / float(H_s)
        us = np.clip(np.round(pts2d[:, 0] / sx).astype(np.int32), 0, W_s - 1)
        vs = np.clip(np.round(pts2d[:, 1] / sy).astype(np.int32), 0, H_s - 1)

        dep_map = sm.depth[loc_i].astype(np.float32)
        val_mask = sm.valid_mask[loc_i]
        ok = val_mask[vs, us] & np.isfinite(dep_map[vs, us]) & (dep_map[vs, us] > 1e-3)
        if int(ok.sum()) < 12:
            return

        pts2d = pts2d[ok]
        us, vs = us[ok], vs[ok]
        p_loc = sm.backproject_pixels(loc_i, vs, us)
        pts3d = (s_m * (p_loc @ R_m.T) + t_m[None, :]).astype(np.float64)

        c2w_cv = np.eye(4, dtype=np.float64)
        c2w_cv[:3, :3] = R_m @ sm.c2w[loc_i, :3, :3].astype(np.float64)
        c2w_cv[:3, 3] = s_m * (R_m @ sm.c2w[loc_i, :3, 3].astype(np.float64)) + t_m
        c2w_zup = _c2w_to_zup(c2w_cv[None])[0]

        valid_d = dep_map[val_mask]
        med_d = float(np.median(valid_d) * s_m) if valid_d.size else 1.5
        med_d = max(med_d, 0.25)

        with self._lock:
            self._K = K_t
            self._hw = (H_t, W_t)
            self._prev_gray = gray_ref
            self._prev_pts2d = pts2d.reshape(-1, 1, 2)
            self._prev_pts3d = pts3d
            self._ref_pos_cv = c2w_cv[:3, 3].copy()
            self._last_c2w_cv = c2w_cv.copy()
            self._med_depth = med_d
            self._trail_zup = [np.round(c2w_zup[:3, 3], 4).tolist()]
            self._last_inliers = int(len(pts2d))
            self._ready = True

    def track_frame(self, rgb_u8: np.ndarray) -> tuple[list[float] | None, list[list[float]], int]:
        """Track one live RGB frame via FB Lucas-Kanade + PnP. Returns ``(c2w_zup_16, trail_zup, inliers)``."""
        with self._lock:
            if not self._ready or self._prev_gray is None or self._prev_pts2d is None or self._prev_pts3d is None or self._K is None:
                return None, [], 0
            prev_gray = self._prev_gray
            prev_p2 = self._prev_pts2d
            prev_p3 = self._prev_pts3d
            K = self._K
            H_t, W_t = self._hw
            last_c2w = self._last_c2w_cv.copy()
            ref_pos = self._ref_pos_cv.copy()
            med_d = self._med_depth

        if len(prev_p2) < 12:
            with self._lock:
                return None, list(self._trail_zup), 0

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY) if rgb_u8.ndim == 3 else rgb_u8
        if gray.shape != (H_t, W_t):
            gray = cv2.resize(gray, (W_t, H_t), interpolation=cv2.INTER_AREA)

        p_fwd, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_p2, None, winSize=(15, 15), maxLevel=3)
        if p_fwd is None or st_f is None:
            with self._lock:
                return None, list(self._trail_zup), 0
        p_bwd, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p_fwd, None, winSize=(15, 15), maxLevel=3)
        if p_bwd is None or st_b is None:
            with self._lock:
                return None, list(self._trail_zup), 0

        fb_err = np.linalg.norm(p_bwd.reshape(-1, 2) - prev_p2.reshape(-1, 2), axis=1)
        in_bounds = (
            (p_fwd[:, 0, 0] >= 2)
            & (p_fwd[:, 0, 0] < W_t - 2)
            & (p_fwd[:, 0, 1] >= 2)
            & (p_fwd[:, 0, 1] < H_t - 2)
        )
        good = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.5) & in_bounds
        if int(good.sum()) < 12:
            with self._lock:
                self._last_inliers = int(good.sum())
                return None, list(self._trail_zup), self._last_inliers

        cur_p2 = p_fwd[good].reshape(-1, 2).astype(np.float64)
        cur_p3 = prev_p3[good].astype(np.float64)

        # Warm-start from previous live pose for fast, flip-free PnP
        R_cw_init = last_c2w[:3, :3].T
        t_cw_init = (-R_cw_init @ last_c2w[:3, 3]).reshape(3, 1)
        rvec_init, _ = cv2.Rodrigues(R_cw_init)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            cur_p3,
            cur_p2,
            K,
            None,
            rvec=rvec_init.copy(),
            tvec=t_cw_init.copy(),
            useExtrinsicGuess=True,
            iterationsCount=60,
            reprojectionError=3.5,
            confidence=0.99,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok or inliers is None or len(inliers) < 10:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                cur_p3,
                cur_p2,
                K,
                None,
                iterationsCount=80,
                reprojectionError=3.5,
                confidence=0.99,
                flags=cv2.SOLVEPNP_EPNP,
            )
        if not ok or inliers is None or len(inliers) < 10:
            with self._lock:
                self._last_inliers = 0 if inliers is None else int(len(inliers))
                return None, list(self._trail_zup), self._last_inliers

        inl_idx = inliers.ravel()
        try:
            rvec, tvec = cv2.solvePnPRefineLM(cur_p3[inl_idx], cur_p2[inl_idx], K, None, rvec, tvec)
        except cv2.error:
            pass

        R_cw, _ = cv2.Rodrigues(rvec)
        R_wc = R_cw.T
        t_wc = (-R_wc @ tvec.reshape(3)).astype(np.float64)

        # Physical plausibility guard against sudden occlusions or wild jumps
        step_rot = rot_angle_deg(last_c2w[:3, :3], R_wc)
        step_tr = float(np.linalg.norm(t_wc - last_c2w[:3, 3]))
        dist_ref = float(np.linalg.norm(t_wc - ref_pos))
        if (
            not np.isfinite(t_wc).all()
            or step_rot > 32.0
            or step_tr > 0.45 * med_d
            or dist_ref > 3.0 * med_d
        ):
            with self._lock:
                return None, list(self._trail_zup), int(len(inl_idx))

        # Keep all FB-tracked points with reasonable reprojection error (< 6 px) for smooth longevity
        proj, _ = cv2.projectPoints(cur_p3, rvec, tvec, K, None)
        reproj_err = np.linalg.norm(proj.reshape(-1, 2) - cur_p2, axis=1)
        keep_pts = reproj_err < 6.0
        if int(keep_pts.sum()) < 10:
            keep_pts = np.zeros(len(cur_p2), dtype=bool)
            keep_pts[inl_idx] = True

        c2w_cv = np.eye(4, dtype=np.float64)
        c2w_cv[:3, :3] = R_wc
        c2w_cv[:3, 3] = t_wc
        c2w_zup = _c2w_to_zup(c2w_cv[None])[0]
        pos_zup = np.round(c2w_zup[:3, 3], 4).tolist()
        c2w_flat = np.round(c2w_zup.reshape(-1), 5).tolist()

        with self._lock:
            # Verify we weren't re-anchored by the SLAM thread while tracking this frame
            if not self._ready or not np.allclose(self._ref_pos_cv, ref_pos):
                return None, list(self._trail_zup), self._last_inliers
            self._prev_gray = gray
            self._prev_pts2d = cur_p2[keep_pts].reshape(-1, 1, 2).astype(np.float32)
            self._prev_pts3d = cur_p3[keep_pts]
            self._last_c2w_cv = c2w_cv
            self._last_inliers = int(len(inl_idx))
            if not self._trail_zup or float(np.linalg.norm(np.asarray(pos_zup) - np.asarray(self._trail_zup[-1]))) >= max(0.015, 0.012 * med_d):
                self._trail_zup.append(pos_zup)
                if len(self._trail_zup) > 80:
                    self._trail_zup = self._trail_zup[-80:]
            return c2w_flat, list(self._trail_zup), self._last_inliers


class LiveSlamState:
    """Thread-safe shared snapshot read by HTTP handlers without ever blocking on GPU inference."""

    def __init__(self, *, window: int, overlap: int, max_points: int = 140_000):
        self.lock = threading.Lock()
        self.window = int(window)
        self.overlap = int(overlap)
        self.max_points = int(max_points)

        self.start_time = time.time()
        self.status = "Loading LoopMap model..."
        self.solving = "loading"  # loading | idle | submap | anchor | saving
        self.paused = False

        self.raw_frames = 0
        self.kf_accepted = 0
        self.kf_buffered = 0
        self.kf_skipped = 0
        self.kf_rejected = 0
        self.submaps = 0
        self.anchors = 0
        self.loops = 0
        self.vram_gib = 0.0
        self.sec_per_kf = 0.0
        self.min_dt = 0.25
        self.parallax = 0.0
        self.parallax_thresh = 0.075
        self.filter_reason = "ok"
        self.saved_msg = ""
        self.recording = False
        self.rec_frames = 0
        self.rec_path = ""

        self.map_version = 0
        self.traj_xyz: list[list[float]] = []
        self.latest_c2w: list[float] | None = None
        self.live_c2w: list[float] | None = None
        self.live_trail: list[list[float]] = []
        self.pnp_inliers: int = 0
        self.cam_c2w: list[list[float]] = []
        self.submap_ranges: list[list[int]] = []
        self.anchor_fidxs: list[int] = []
        self.num_points = 0
        self.points_blob: bytes = struct.pack("<I", 0)
        self.live_jpeg: bytes = b""

        # Control flags set by HTTP POST handlers, consumed by SLAM / capture loops
        self.solve_event = threading.Event()
        self.finish_event = threading.Event()
        self.reset_event = threading.Event()
        self.record_toggle_event = threading.Event()
        self.stop_event = threading.Event()

    def clear_map_locked(self) -> None:
        self.start_time = time.time()
        self.raw_frames = 0
        self.kf_accepted = 0
        self.kf_buffered = 0
        self.kf_skipped = 0
        self.kf_rejected = 0
        self.submaps = 0
        self.anchors = 0
        self.loops = 0
        self.sec_per_kf = 0.0
        self.traj_xyz = []
        self.latest_c2w = None
        self.live_c2w = None
        self.live_trail = []
        self.pnp_inliers = 0
        self.cam_c2w = []
        self.submap_ranges = []
        self.anchor_fidxs = []
        self.num_points = 0
        self.points_blob = struct.pack("<I", 0)
        self.map_version += 1
        self.status = "Map reset — walk to build map"
        self.solving = "idle"

    def to_fast_state_dict(self) -> dict[str, Any]:
        """Compact (~500 B) payload polled at ~8 Hz for instant live frustum & trail updates."""
        with self.lock:
            return {
                "map_version": self.map_version,
                "status": self.status,
                "solving": self.solving,
                "paused": self.paused,
                "raw_frames": self.raw_frames,
                "kf_accepted": self.kf_accepted,
                "kf_buffered": self.kf_buffered,
                "kf_skipped": self.kf_skipped,
                "kf_rejected": self.kf_rejected,
                "window": self.window,
                "overlap": self.overlap,
                "submaps": self.submaps,
                "anchors": self.anchors,
                "loops": self.loops,
                "num_points": self.num_points,
                "vram_gib": round(self.vram_gib, 2),
                "sec_per_kf": round(self.sec_per_kf, 2),
                "min_dt": round(self.min_dt, 2),
                "parallax": round(self.parallax, 4),
                "parallax_thresh": round(self.parallax_thresh, 4),
                "filter_reason": self.filter_reason,
                "elapsed_s": round(time.time() - self.start_time, 1),
                "saved_msg": self.saved_msg,
                "recording": self.recording,
                "rec_frames": self.rec_frames,
                "rec_path": self.rec_path,
                "live_c2w": self.live_c2w or self.latest_c2w,
                "live_trail": self.live_trail,
                "pnp_inliers": self.pnp_inliers,
                "submap_ranges": self.submap_ranges,
                "anchor_fidxs": self.anchor_fidxs,
            }

    def to_map_meta_dict(self) -> dict[str, Any]:
        """Heavier trajectory & camera frustum metadata fetched only when ``map_version`` changes."""
        with self.lock:
            return {
                "map_version": self.map_version,
                "traj": self.traj_xyz,
                "latest_c2w": self.latest_c2w,
                "cam_c2w": self.cam_c2w,
                "submap_ranges": self.submap_ranges,
                "anchor_fidxs": self.anchor_fidxs,
            }


def _build_html(use_local_three: bool) -> bytes:
    if use_local_three:
        three_import = "./static/three.module.min.js"
        orbit_import = "./static/OrbitControls.js"
    else:
        three_import = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"
        orbit_import = "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/controls/OrbitControls.js"

    html = _HTML_TEMPLATE.replace("__THREE_IMPORT__", three_import).replace("__ORBIT_IMPORT__", orbit_import)
    return html.encode("utf-8")


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        # Suppress noisy tracebacks when mobile browsers close/reload connections mid-transfer
        pass


def _start_http_server(state: LiveSlamState, host: str, port: int) -> _QuietThreadingHTTPServer:
    static_dir = _find_local_static_dir()
    html_bytes = _build_html(use_local_three=static_dir is not None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, body: bytes, content_type: str, cache_ctl: str = "no-store") -> None:
            try:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_ctl)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return
            if path == "/api/state":
                payload = json.dumps(state.to_fast_state_dict()).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return
            if path == "/api/map":
                payload = json.dumps(state.to_map_meta_dict()).encode("utf-8")
                self._send_bytes(payload, "application/json")
                return
            if path == "/api/points":
                with state.lock:
                    blob = state.points_blob
                self._send_bytes(blob, "application/octet-stream")
                return
            if path == "/api/live_frame":
                with state.lock:
                    jpg = state.live_jpeg
                if not jpg:
                    self.send_error(HTTPStatus.NO_CONTENT)
                    return
                self._send_bytes(jpg, "image/jpeg")
                return
            if path.startswith("/static/") and static_dir is not None:
                fname = Path(path).name
                if fname in ("three.module.min.js", "OrbitControls.js"):
                    fpath = static_dir / fname
                    if fpath.is_file():
                        self._send_bytes(
                            fpath.read_bytes(),
                            "application/javascript; charset=utf-8",
                            cache_ctl="public, max-age=86400",
                        )
                        return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/pause":
                with state.lock:
                    state.paused = not state.paused
                    paused = state.paused
                    state.status = "Paused" if paused else "Capturing..."
                self._send_bytes(json.dumps({"paused": paused}).encode("utf-8"), "application/json")
                return
            if path == "/api/solve":
                state.solve_event.set()
                self._send_bytes(json.dumps({"ok": True}).encode("utf-8"), "application/json")
                return
            if path == "/api/finish":
                state.finish_event.set()
                self._send_bytes(json.dumps({"ok": True}).encode("utf-8"), "application/json")
                return
            if path == "/api/reset":
                state.reset_event.set()
                self._send_bytes(json.dumps({"ok": True}).encode("utf-8"), "application/json")
                return
            if path == "/api/record":
                state.record_toggle_event.set()
                self._send_bytes(json.dumps({"ok": True}).encode("utf-8"), "application/json")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    srv = _QuietThreadingHTTPServer((host, port), Handler)
    th = threading.Thread(target=srv.serve_forever, name="loopmap-live-http", daemon=True)
    th.start()
    return srv


def _refresh_map_snapshot(
    state: LiveSlamState,
    slam: InterlacedLoopMapSLAM,
    status_text: str,
    pnp_tracker: LivePnPTracker | None = None,
) -> None:
    """Publish updated Z-up trajectory, frustums, timeline, and binary point cloud to HTTP state."""
    c2w, _ = slam.get_trajectory("global")
    pts, cols = slam.get_pointcloud(max_pts=state.max_points, run_sor=True)
    pts_zup = (pts @ _R_ZUP_CV.T).astype(np.float32) if len(pts) else np.empty((0, 3), dtype=np.float32)
    blob = _pack_points_binary(pts_zup, cols)

    if len(c2w) > 0:
        c2w_zup = _c2w_to_zup(c2w)
        traj_xyz = np.round(c2w_zup[:, :3, 3], 4).tolist()
        latest_c2w = np.round(c2w_zup[-1].reshape(-1), 5).tolist()
        step = max(1, len(c2w_zup) // 80)
        cam_c2w = [np.round(T.reshape(-1), 4).tolist() for T in c2w_zup[::step]]
    else:
        traj_xyz = []
        latest_c2w = None
        cam_c2w = []

    if pnp_tracker is not None:
        pnp_tracker.anchor_to_latest_submap(slam)

    ranges = [[int(sm.frame_indices[0]), int(sm.frame_indices[-1])] for sm in slam.submaps]
    anc_fidxs = [int(i) for i in slam.last_anchor_fidxs]
    vram = (
        torch.cuda.max_memory_allocated() / 1024**3
        if slam.cfg.device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    covered = max(1, slam.submaps[-1].frame_indices[-1] + 1) if slam.submaps else 1
    gpu_s = slam.t_submaps + slam.t_anchors + slam.t_loops + slam.t_align + slam.t_opt
    sec_per_kf = gpu_s / covered if slam.submaps else 0.0

    with state.lock:
        state.submaps = len(slam.submaps)
        state.anchors = slam.anchor_updates
        state.loops = len(slam.loop_edges)
        state.vram_gib = float(vram)
        state.sec_per_kf = float(sec_per_kf)
        state.kf_accepted = slam.num_frames
        state.kf_buffered = max(0, slam.num_frames - slam._next_window_start)
        if slam._kf_selector is not None:
            state.min_dt = float(slam._kf_selector.min_dt)
            state.parallax_thresh = float(slam._kf_selector.min_parallax_frac)
        state.traj_xyz = traj_xyz
        state.latest_c2w = latest_c2w
        state.live_c2w = latest_c2w
        state.live_trail = [traj_xyz[-1]] if traj_xyz else []
        state.cam_c2w = cam_c2w
        state.submap_ranges = ranges
        state.anchor_fidxs = anc_fidxs
        state.num_points = int(len(pts_zup))
        state.points_blob = blob
        state.map_version += 1
        state.status = status_text
        state.solving = "idle"


def _save_walk_outputs(
    slam: InterlacedLoopMapSLAM,
    base_out_dir: Path,
    save_counter: int,
    *,
    indoor: bool,
    no_ply: bool,
) -> tuple[Path, int]:
    save_dir = base_out_dir if save_counter == 0 else (base_out_dir / f"save_{datetime.now().strftime('%H%M%S')}")
    save_dir.mkdir(parents=True, exist_ok=True)
    c2w, K_out = slam.get_trajectory("global")
    stamps = np.asarray(slam.timestamps[: len(c2w)], dtype=np.float64)
    rel_ts = stamps - stamps[0] if len(stamps) else np.empty((0,), dtype=np.float64)

    if len(c2w) > 0:
        write_tum_trajectory(save_dir / "trajectory_tum.txt", stamps, c2w)
        write_kitti_trajectory(save_dir / "trajectory_kitti.txt", c2w)
        np.savez(
            save_dir / "keyframes_K_stop.npz",
            camera_to_world=c2w.astype(np.float32),
            intrinsics=K_out.astype(np.float32),
            stamps=stamps,
            rel_t=rel_ts,
            stop_step=slam.cfg.k_anchor,
            sim3_s=1.0,
            sim3_R=np.eye(3),
            sim3_t=np.zeros(3),
        )

    n_ply = 0
    if not no_ply and slam.submaps:
        n_ply = slam.export_ply(save_dir / "loopmap_metric_clean.ply", run_sor=not indoor)

    meta = {
        "live_ui": True,
        "num_frames": slam.num_frames,
        "num_submaps": len(slam.submaps),
        "anchor_updates": slam.anchor_updates,
        "loop_closures": len(slam.loop_edges),
        "ply_points": n_ply,
        "duration_s": round(float(rel_ts[-1] - rel_ts[0]), 2) if len(rel_ts) > 1 else 0.0,
    }
    (save_dir / "results.json").write_text(json.dumps(meta, indent=2))
    return save_dir, n_ply


def run_live_camera_ui(
    source: str | Path,
    cfg: SlamConfig,
    out_dir: Path,
    *,
    host: str = "0.0.0.0",
    port: int = 8796,
    max_fps: float = 0.0,
    cam_width: int = 1280,
    cam_height: int = 720,
    indoor: bool = False,
    no_ply: bool = False,
    rectifier: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Start the live 3D WebUI HTTP server, background V4L2 camera thread, and GPU SLAM loop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = LiveSlamState(window=cfg.window, overlap=cfg.overlap)
    srv = _start_http_server(state, host, port)

    hostname = socket.gethostname()
    print(f"[live-ui] Serving 3D SLAM WebUI on http://{host}:{port}/ (e.g. http://{hostname}:{port}/)", flush=True)
    print(f"[live-ui] Loading LoopMap model ({cfg.checkpoint}) on {cfg.device}...", flush=True)

    slam = InterlacedLoopMapSLAM(cfg)
    with state.lock:
        state.status = "Opening camera..."
        state.solving = "idle"
        if slam._kf_selector is not None:
            state.min_dt = float(slam._kf_selector.min_dt)
            state.parallax_thresh = float(slam._kf_selector.min_parallax_frac)

    src_s = str(source).strip()
    dev: int | str = int(src_s) if src_s.isdigit() else src_s
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        srv.shutdown()
        raise RuntimeError(f"Could not open live camera source: {source}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_height))
    cap.set(cv2.CAP_PROP_FPS, 30.0)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    for _ in range(8):
        cap.read()

    kf_queue: queue.Queue[tuple[np.ndarray, float, float]] = queue.Queue(maxsize=96)
    pnp_tracker = LivePnPTracker(track_width=320)
    min_dt_cap = (1.0 / max_fps - 1e-4) if max_fps > 0.0 else 0.0
    init_min_kf = min(cfg.window, max(8, cfg.overlap))
    rolling_min_new = max(4, (cfg.window - cfg.overlap) // 2)

    def _capture_loop() -> None:
        last_preview = 0.0
        last_pnp = 0.0
        last_push = -1e18
        rec_writer: cv2.VideoWriter | None = None
        rec_ts_file = None
        rec_file_path: Path | None = None
        rec_count = 0

        def _stop_recording() -> None:
            nonlocal rec_writer, rec_ts_file, rec_file_path, rec_count
            if rec_writer is not None:
                rec_writer.release()
                rec_writer = None
            if rec_ts_file is not None:
                rec_ts_file.close()
                rec_ts_file = None
            if rec_file_path is not None:
                msg = f"Recorded {rec_count} frames -> {rec_file_path}"
                print(f"[live-ui] {msg}", flush=True)
                with state.lock:
                    state.recording = False
                    state.rec_frames = rec_count
                    state.saved_msg = msg
                rec_file_path = None
                rec_count = 0

        while not state.stop_event.is_set():
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.01)
                continue
            now = time.time()

            # Toggle raw 30fps video recording when requested from UI
            if state.record_toggle_event.is_set():
                state.record_toggle_event.clear()
                if rec_writer is None:
                    rec_dir = out_dir / "recordings"
                    rec_dir.mkdir(parents=True, exist_ok=True)
                    stamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    rec_file_path = rec_dir / f"walk_{stamp_str}.mp4"
                    h_r, w_r = bgr.shape[:2]
                    rec_writer = cv2.VideoWriter(
                        str(rec_file_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        30.0,
                        (w_r, h_r),
                    )
                    rec_ts_file = open(rec_dir / f"walk_{stamp_str}_timestamps.txt", "w")
                    rec_count = 0
                    with state.lock:
                        state.recording = True
                        state.rec_frames = 0
                        state.rec_path = str(rec_file_path)
                    print(f"[live-ui] Recording raw video -> {rec_file_path}", flush=True)
                else:
                    _stop_recording()

            if rec_writer is not None:
                rec_writer.write(bgr)
                if rec_ts_file is not None:
                    rec_ts_file.write(f"{rec_count} {now:.6f}\n")
                rec_count += 1
                if rec_count % 10 == 0:
                    with state.lock:
                        state.rec_frames = rec_count

            if rectifier is not None:
                bgr = rectifier(bgr)

            # Encode compact preview JPEG at ~8 Hz for silky live camera PiP
            if (now - last_preview) >= 0.12:
                last_preview = now
                h, w = bgr.shape[:2]
                pw = 360
                ph = max(2, int(round(h * (pw / max(w, 1)))))
                small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
                ok_enc, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                if ok_enc:
                    with state.lock:
                        state.live_jpeg = buf.tobytes()

            with state.lock:
                paused = state.paused
                state.raw_frames += 1

            if paused or state.reset_event.is_set():
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            # Fast (~1.5 ms) ~14 Hz CPU PnP live pose tracking between LoopMap GPU solves
            if (now - last_pnp) >= 0.07:
                last_pnp = now
                live_c2w, live_trail, n_inl = pnp_tracker.track_frame(rgb)
                with state.lock:
                    state.pnp_inliers = int(n_inl)
                    if live_c2w is not None:
                        state.live_c2w = live_c2w
                        state.live_trail = live_trail

            if min_dt_cap > 0.0 and (now - last_push) < min_dt_cap:
                continue

            q_press = kf_queue.qsize() / max(1, kf_queue.maxsize)
            keep, sharp = slam.filter_frame(rgb, now, queue_pressure=q_press)

            with state.lock:
                state.parallax = float(slam.last_parallax)
                state.filter_reason = str(slam.last_filter_reason)
                state.kf_skipped = slam.skipped_static_frames
                state.kf_rejected = slam.rejected_frames
                if slam._kf_selector is not None:
                    state.min_dt = float(slam._kf_selector.min_dt)
                    state.parallax_thresh = float(slam._kf_selector.min_parallax_frac)

            if not keep:
                continue

            last_push = now
            if kf_queue.full():
                try:
                    kf_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                kf_queue.put_nowait((rgb, now, sharp))
            except queue.Full:
                pass
        _stop_recording()
        cap.release()

    with state.lock:
        state.status = f"Capturing — walk to init (0/{init_min_kf} kf)"
    cap_thread = threading.Thread(target=_capture_loop, name="loopmap-live-cap", daemon=True)
    cap_thread.start()
    print(
        f"[live-ui] Camera {source} active (auto_keyframe={cfg.auto_keyframe}, W={cfg.window}, O={cfg.overlap}, "
        f"init_kf={init_min_kf}, rolling_new={rolling_min_new}, PnP=14Hz). Press Ctrl-C to stop.",
        flush=True,
    )

    save_counter = 0
    try:
        while not state.stop_event.is_set():
            # Handle Reset request
            if state.reset_event.is_set():
                state.reset_event.clear()
                while not kf_queue.empty():
                    try:
                        kf_queue.get_nowait()
                    except queue.Empty:
                        break
                pnp_tracker.reset()
                slam.reset()
                if cfg.device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                with state.lock:
                    state.clear_map_locked()
                print("[live-ui] Map reset via UI.", flush=True)
                continue

            # Handle Solve Now request
            if state.solve_event.is_set():
                state.solve_event.clear()
                if slam.num_frames >= 2:
                    with state.lock:
                        state.solving = "submap"
                        state.status = f"Solving {slam.num_frames} buffered keyframes..."
                    upd = slam.flush_window(force_anchor=(len(slam.submaps) >= 3))
                    if upd is not None:
                        _refresh_map_snapshot(
                            state,
                            slam,
                            f"Live · {len(slam.submaps)} submap(s), {slam.num_frames} kf",
                            pnp_tracker=pnp_tracker,
                        )
                        print(f"[live-ui] Manual solve complete -> submap {upd.submap_idx} ({slam.num_frames} kf)", flush=True)
                    else:
                        with state.lock:
                            state.solving = "idle"
                            state.status = f"Live · {len(slam.submaps)} submap(s), {slam.num_frames} kf"
                else:
                    with state.lock:
                        state.status = f"Need >=2 keyframes to solve (have {slam.num_frames})"
                continue

            # Handle Save & Finish request (keeps server alive to inspect or start a new walk)
            if state.finish_event.is_set():
                state.finish_event.clear()
                if slam.num_frames >= 1:
                    with state.lock:
                        state.solving = "saving"
                        state.status = "Flushing final submap & exporting PLY..."
                    slam.finish()
                    _refresh_map_snapshot(state, slam, "Exporting files...", pnp_tracker=pnp_tracker)
                    save_dir, n_ply = _save_walk_outputs(slam, out_dir, save_counter, indoor=indoor, no_ply=no_ply)
                    save_counter += 1
                    msg = f"Saved {slam.num_frames} kf / {n_ply:,} pts -> {save_dir}"
                    with state.lock:
                        state.saved_msg = msg
                        state.status = msg
                        state.solving = "idle"
                    print(f"[live-ui] {msg}", flush=True)
                continue

            # Ingest next accepted keyframe; when GPU is idle, run rolling updates for low latency
            try:
                rgb, ts, sharp = kf_queue.get(timeout=0.08)
            except queue.Empty:
                last_cov = slam.submaps[-1].frame_indices[-1] + 1 if slam.submaps else 0
                new_unsolved = slam.num_frames - last_cov
                should_init = (len(slam.submaps) == 0) and (slam.num_frames >= init_min_kf)
                should_roll = (len(slam.submaps) >= 1) and (new_unsolved >= rolling_min_new)
                if should_init or should_roll:
                    next_sm = len(slam.submaps)
                    will_anchor = ((next_sm + 1) % slam.cfg.anchor_every == 0) and (next_sm + 1 >= 4)
                    with state.lock:
                        state.solving = "anchor" if will_anchor else "submap"
                        state.status = (
                            f"Solving submap {next_sm + 1} + global anchor..."
                            if will_anchor
                            else (
                                f"Initializing 3D map ({slam.num_frames} kf)..."
                                if should_init
                                else f"Updating map (+{new_unsolved} kf)..."
                            )
                        )
                    upd = slam.flush_window(force_anchor=False)
                    if upd is not None:
                        tag = " + global anchor" if upd.anchor_updated else ""
                        _refresh_map_snapshot(
                            state,
                            slam,
                            f"Live · {len(slam.submaps)} submaps ({slam.num_frames} kf){tag}",
                            pnp_tracker=pnp_tracker,
                        )
                        p = upd.latest_c2w[:3, 3]
                        print(
                            f"[live-ui] rolling sm {upd.submap_idx:02d}{tag} | kf={upd.num_frames} | "
                            f"pts={state.num_points:,} | pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})",
                            flush=True,
                        )
                continue

            will_solve = (slam.num_frames + 1 - slam._next_window_start) >= slam.cfg.window
            if will_solve:
                next_sm = len(slam.submaps)
                will_anchor = ((next_sm + 1) % slam.cfg.anchor_every == 0) and (next_sm + 1 >= 4)
                with state.lock:
                    state.solving = "anchor" if will_anchor else "submap"
                    state.status = (
                        f"Solving submap {next_sm + 1} + global anchor..."
                        if will_anchor
                        else f"Solving submap {next_sm + 1} ({cfg.window} kf)..."
                    )

            upd = slam.add_frame(rgb, ts, pre_filtered_sharpness=sharp)

            if upd is not None:
                tag = " + global anchor" if upd.anchor_updated else ""
                _refresh_map_snapshot(
                    state,
                    slam,
                    f"Live · {len(slam.submaps)} submaps ({slam.num_frames} kf){tag}",
                    pnp_tracker=pnp_tracker,
                )
                p = upd.latest_c2w[:3, 3]
                print(
                    f"[live-ui] submap {upd.submap_idx:02d}{tag} | kf={upd.num_frames} | "
                    f"pts={state.num_points:,} | pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})",
                    flush=True,
                )
            else:
                with state.lock:
                    state.kf_accepted = slam.num_frames
                    state.kf_buffered = max(0, slam.num_frames - slam._next_window_start)
                    if not slam.submaps and not state.paused:
                        state.status = f"Capturing — walk to init ({slam.num_frames}/{init_min_kf} kf)"
    except KeyboardInterrupt:
        print("\n[live-ui] Shutting down and saving current map...", flush=True)
    finally:
        state.stop_event.set()
        cap_thread.join(timeout=3.0)
        if slam.num_frames >= 2:
            slam.finish()
            save_dir, n_ply = _save_walk_outputs(slam, out_dir, save_counter, indoor=indoor, no_ply=no_ply)
            print(f"[live-ui] Final save: {slam.num_frames} kf, {n_ply:,} pts -> {save_dir}", flush=True)
        srv.shutdown()
        srv.server_close()


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no" />
<title>LoopMap-SLAM Live</title>
<style>
  :root {
    --bg: #090d14;
    --panel: rgba(13, 19, 29, 0.84);
    --border: rgba(148, 179, 214, 0.2);
    --text: #eef4fb;
    --muted: #8ea3bc;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #f43f5e;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    font-size: 13px;
  }
  #canvas-wrap {
    position: fixed; inset: 0; touch-action: none;
    background: radial-gradient(circle at 50% 35%, #131c2b 0%, #080c12 100%);
  }
  .glass {
    background: var(--panel); border: 1px solid var(--border);
    backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  }
  #hud-top {
    position: fixed; top: 10px; left: 10px; right: 10px; z-index: 20;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 8px; pointer-events: none;
  }
  #status-card {
    pointer-events: auto; border-radius: 11px; padding: 8px 12px;
    display: flex; flex-direction: column; gap: 4px; max-width: 100%;
  }
  .status-row { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; background: var(--green); }
  .dot.solving { background: var(--amber); animation: pulse 0.9s infinite; }
  .dot.paused { background: #64748b; }
  .dot.live { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 1.8s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.45; transform: scale(0.82); } }
  .metrics { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11.5px; color: var(--muted); }
  .metrics b { color: var(--text); font-weight: 600; }

  #init-banner {
    position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
    z-index: 15; text-align: center; padding: 16px 22px; border-radius: 14px;
    max-width: min(340px, 88vw); pointer-events: none;
  }
  #init-banner h2 { margin: 0 0 6px; font-size: 15px; }
  #init-banner p { margin: 0 0 10px; font-size: 12px; color: var(--muted); }
  .bar-bg { height: 7px; border-radius: 99px; background: rgba(255,255,255,0.1); overflow: hidden; }
  .bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #38bdf8, #22c55e); transition: width 0.2s; }

  #pip-box {
    position: fixed; right: 10px; bottom: 86px; z-index: 22;
    width: min(210px, 44vw); border-radius: 11px; overflow: hidden;
  }
  #pip-box.collapsed #pip-body { display: none; }
  #pip-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 9px; font-size: 11px; font-weight: 700; cursor: pointer;
    border-bottom: 1px solid rgba(255,255,255,0.08);
  }
  #pip-badge {
    font-size: 10px; padding: 1px 6px; border-radius: 99px;
    background: rgba(34,197,94,0.2); color: #86efac;
  }
  #pip-badge.static { background: rgba(148,163,184,0.2); color: #cbd5e1; }
  #pip-badge.paused { background: rgba(245,158,11,0.22); color: #fcd34d; }
  #pip-img { display: block; width: 100%; aspect-ratio: 16 / 9; object-fit: cover; background: #05070b; }
  #flow-wrap { padding: 5px 8px 6px; }
  .flow-lbl { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 3px; }
  .flow-bar-bg { height: 5px; border-radius: 99px; background: rgba(255,255,255,0.1); overflow: hidden; }
  .flow-bar-fill { height: 100%; width: 0%; background: #38bdf8; transition: width 0.12s; }

  #bottom-dock {
    position: fixed; left: 10px; right: 10px; bottom: 10px; z-index: 25;
    display: flex; flex-direction: column; gap: 6px; pointer-events: none;
  }
  #timeline-wrap {
    pointer-events: auto; border-radius: 9px; padding: 4px 8px;
    display: none; align-items: center; gap: 8px;
  }
  #timeline-canvas { width: 100%; height: 20px; display: block; }
  #ctrl-bar {
    pointer-events: auto; border-radius: 12px; padding: 7px 8px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px;
  }
  .btn-grp { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  button.btn {
    background: rgba(255,255,255,0.07); color: var(--text);
    border: 1px solid rgba(148,179,214,0.22); border-radius: 8px;
    padding: 7px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    line-height: 1; white-space: nowrap;
  }
  button.btn:active { transform: scale(0.96); }
  button.btn.active { background: rgba(56,189,248,0.24); border-color: rgba(56,189,248,0.65); color: #e0f2fe; }
  button.btn.primary { background: rgba(34,197,94,0.22); border-color: rgba(34,197,94,0.6); color: #dcfce7; }
  button.btn.warn { background: rgba(245,158,11,0.2); border-color: rgba(245,158,11,0.55); color: #fef3c7; }
  button.btn.danger { background: rgba(244,63,94,0.18); border-color: rgba(244,63,94,0.5); color: #ffe4e6; }

  #toast {
    position: fixed; top: 76px; left: 50%; transform: translateX(-50%); z-index: 30;
    padding: 8px 14px; border-radius: 9px; font-size: 12px; font-weight: 600;
    background: rgba(16, 185, 129, 0.92); color: #052e16; display: none;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }
  @media (max-width: 640px) {
    #pip-box { bottom: 112px; width: 155px; }
    button.btn { padding: 6px 8px; font-size: 11.5px; }
  }
</style>
</head>
<body>
<div id="canvas-wrap"></div>

<div id="hud-top">
  <div id="status-card" class="glass">
    <div class="status-row">
      <span id="status-dot" class="dot live"></span>
      <span id="status-text">Connecting to LoopMap-SLAM...</span>
    </div>
    <div class="metrics">
      <span>KF <b id="m-kf">0</b></span>
      <span>Submaps <b id="m-sm">0</b></span>
      <span>Anchors <b id="m-anc">0</b></span>
      <span>Pts <b id="m-pts">0</b></span>
      <span>PnP <b id="m-pnp">—</b></span>
      <span>Pace <b id="m-pace">—</b></span>
      <span>VRAM <b id="m-vram">—</b></span>
    </div>
  </div>
</div>

<div id="init-banner" class="glass">
  <h2>Walk to Initialize 3D Map</h2>
  <p id="init-sub">Collecting first keyframe window...</p>
  <div class="bar-bg"><div id="init-fill" class="bar-fill"></div></div>
</div>

<div id="toast"></div>

<div id="pip-box" class="glass">
  <div id="pip-hdr" title="Tap to collapse/expand live camera">
    <span>Live Camera</span>
    <span id="pip-badge">LIVE</span>
  </div>
  <div id="pip-body">
    <img id="pip-img" alt="Live camera preview" />
    <div id="flow-wrap">
      <div class="flow-lbl"><span>Motion / Parallax</span><span id="flow-val">0%</span></div>
      <div class="flow-bar-bg"><div id="flow-fill" class="flow-bar-fill"></div></div>
    </div>
  </div>
</div>

<div id="bottom-dock">
  <div id="timeline-wrap" class="glass">
    <span style="font-size:10.5px;color:var(--muted);white-space:nowrap;">Timeline</span>
    <canvas id="timeline-canvas"></canvas>
  </div>
  <div id="ctrl-bar" class="glass">
    <div class="btn-grp">
      <button class="btn active" id="btn-follow">Follow</button>
      <button class="btn" id="btn-3d">3D</button>
      <button class="btn" id="btn-top">Top</button>
      <button class="btn" id="btn-fit">Fit</button>
      <button class="btn" id="btn-cams">Cams</button>
      <button class="btn" id="btn-pt-minus" title="Smaller points">Pt-</button>
      <button class="btn" id="btn-pt-plus" title="Larger points">Pt+</button>
    </div>
    <div class="btn-grp">
      <button class="btn warn" id="btn-solve" title="Solve buffered keyframes immediately">Solve</button>
      <button class="btn" id="btn-pause">Pause</button>
      <button class="btn" id="btn-rec" title="Record raw 30fps camera video for offline analysis">Rec</button>
      <button class="btn primary" id="btn-save">Save</button>
      <button class="btn danger" id="btn-reset">Reset</button>
    </div>
  </div>
</div>

<script type="module">
import * as THREE from '__THREE_IMPORT__';
import { OrbitControls } from '__ORBIT_IMPORT__';

function turboRGB(t) {
  t = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(1, 0.13572138 + t*(4.61539260 + t*(-42.66032258 + t*(132.13108234 + t*(-152.94239396 + t*59.28637943))))));
  const g = Math.max(0, Math.min(1, 0.09140261 + t*(2.19418839 + t*(4.84296658 + t*(-14.18503333 + t*(4.27729857 + t*2.82956604))))));
  const b = Math.max(0, Math.min(1, 0.10667330 + t*(12.64194608 + t*(-60.58204836 + t*(110.36276771 + t*(-89.90310912 + t*27.34824973))))));
  return [r, g, b];
}

const wrap = document.getElementById('canvas-wrap');
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
wrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(46, wrap.clientWidth / wrap.clientHeight, 0.02, 2000);
camera.up.set(0, 0, 1);
camera.position.set(-4, -4, 3.5);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.09;
controls.screenSpacePanning = true;
controls.target.set(0, 0, 0);

// Subtle reference ground grid in XY plane (Z-up)
const grid = new THREE.GridHelper(30, 30, 0x2a3b52, 0x162030);
grid.rotation.x = Math.PI / 2;
grid.position.z = -1.2;
scene.add(grid);

const mapGroup = new THREE.Group();
scene.add(mapGroup);

let pointSizeScale = 1.0;
let pointsObj = null;
let trajObj = null;
let startMarker = null;
let activeCamObj = null;
let liveTrailObj = null;
let activeCamScale = 0.22;
let camsGroup = new THREE.Group();
camsGroup.visible = false;
mapGroup.add(camsGroup);

let followMode = true;
let hasFramedOnce = false;
let lastMapVersion = -1;
let lastHeadPos = null;
let lastSceneRadius = 3.0;
let lastSceneCenter = new THREE.Vector3();
let lastSavedMsg = '';

function disposeObject(obj) {
  if (!obj) return;
  obj.traverse((c) => {
    if (c.geometry) c.geometry.dispose();
    if (c.material) {
      if (Array.isArray(c.material)) c.material.forEach((m) => m.dispose());
      else c.material.dispose();
    }
  });
}

function makeThickEdge(a, b, radius, mat) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  const geo = new THREE.CylinderGeometry(radius, radius, len, 6, 1);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.addVectors(a, b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  return mesh;
}

function buildCameraFrustum(c2wArr, scale, colorHex, solid) {
  const M = new THREE.Matrix4().fromArray(c2wArr).transpose();
  const d = scale;
  const w = scale * 0.72;
  const h = scale * 0.44;
  // OpenCV local camera corners (+X right, +Y down, +Z forward)
  const pts = [
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(-w, -h, d),
    new THREE.Vector3(w, -h, d),
    new THREE.Vector3(w, h, d),
    new THREE.Vector3(-w, h, d),
  ].map((p) => p.applyMatrix4(M));

  const g = new THREE.Group();
  const edges = [[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]];
  if (solid) {
    const mat = new THREE.MeshBasicMaterial({ color: colorHex });
    const r = Math.max(0.008, scale * 0.045);
    for (const [i, j] of edges) g.add(makeThickEdge(pts[i], pts[j], r, mat));
    const headGeo = new THREE.SphereGeometry(r * 2.2, 12, 12);
    const headMesh = new THREE.Mesh(headGeo, mat);
    headMesh.position.copy(pts[0]);
    g.add(headMesh);
  } else {
    const pos = [];
    for (const [i, j] of edges) pos.push(pts[i].x, pts[i].y, pts[i].z, pts[j].x, pts[j].y, pts[j].z);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.add(new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.7 })));
  }
  return g;
}

function buildUnitFrustum(colorHex) {
  const g = new THREE.Group();
  const d = 1.0, w = 0.72, h = 0.44;
  const pts = [
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(-w, -h, d),
    new THREE.Vector3(w, -h, d),
    new THREE.Vector3(w, h, d),
    new THREE.Vector3(-w, h, d),
  ];
  const edges = [[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]];
  const mat = new THREE.MeshBasicMaterial({ color: colorHex });
  for (const [i, j] of edges) g.add(makeThickEdge(pts[i], pts[j], 0.048, mat));
  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.10, 12, 12), mat);
  g.add(headMesh);
  g.matrixAutoUpdate = false;
  return g;
}

function updateLiveHead(liveC2w, liveTrail) {
  if (!liveC2w || liveC2w.length !== 16) {
    if (activeCamObj) activeCamObj.visible = false;
    if (liveTrailObj) liveTrailObj.visible = false;
    return;
  }
  if (!activeCamObj) {
    activeCamObj = buildUnitFrustum(0xfde047);
    mapGroup.add(activeCamObj);
  }
  activeCamObj.visible = true;
  const M = new THREE.Matrix4().fromArray(liveC2w).transpose();
  const head = new THREE.Vector3(M.elements[12], M.elements[13], M.elements[14]);
  M.scale(new THREE.Vector3(activeCamScale, activeCamScale, activeCamScale));
  activeCamObj.matrix.copy(M);

  // Live dashed/bright trail from latest solved keyframe to current PnP camera head
  if (liveTrail && liveTrail.length >= 2) {
    const arr = new Float32Array(liveTrail.length * 3);
    for (let i = 0; i < liveTrail.length; i++) {
      arr[i * 3] = liveTrail[i][0];
      arr[i * 3 + 1] = liveTrail[i][1];
      arr[i * 3 + 2] = liveTrail[i][2];
    }
    if (liveTrailObj) {
      mapGroup.remove(liveTrailObj);
      disposeObject(liveTrailObj);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    const mat = new THREE.LineDashedMaterial({ color: 0xfde047, dashSize: 0.08, gapSize: 0.04 });
    liveTrailObj = new THREE.Line(geo, mat);
    liveTrailObj.computeLineDistances();
    mapGroup.add(liveTrailObj);
  } else if (liveTrailObj) {
    liveTrailObj.visible = false;
  }

  if (followMode && hasFramedOnce && lastHeadPos) {
    const delta = new THREE.Vector3().subVectors(head, lastHeadPos);
    if (delta.length() < lastSceneRadius * 1.5) {
      controls.target.add(delta);
      camera.position.add(delta);
    }
  }
  lastHeadPos = head.clone();
}

function rebuildTrajectory(traj, latestC2w, camC2wList) {
  if (trajObj) { mapGroup.remove(trajObj); disposeObject(trajObj); trajObj = null; }
  if (startMarker) { mapGroup.remove(startMarker); disposeObject(startMarker); startMarker = null; }
  while (camsGroup.children.length) {
    const c = camsGroup.children.pop();
    disposeObject(c);
  }
  if (!traj || traj.length === 0) {
    updateLiveHead(null, []);
    return;
  }

  // Deduplicate near-identical points so TubeGeometry tangent frames stay well-defined
  const pts = [];
  for (const p of traj) {
    const v = new THREE.Vector3(p[0], p[1], p[2]);
    if (pts.length === 0 || pts[pts.length - 1].distanceTo(v) > 1e-4) pts.push(v);
  }
  const box = new THREE.Box3().setFromPoints(pts);
  const sz = box.getSize(new THREE.Vector3());
  const span = Math.max(1.2, sz.length());
  const tubeR = Math.max(0.015, Math.min(0.14, span * 0.0085));

  if (pts.length >= 2) {
    const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal', 0.25);
    const segs = Math.min(600, Math.max(24, pts.length * 4));
    const geo = new THREE.TubeGeometry(curve, segs, tubeR, 8, false);
    const count = geo.attributes.position.count;
    const radial = 9;
    const cols = new Float32Array(count * 3);
    for (let i = 0; i <= segs; i++) {
      const [r, g, b] = turboRGB(i / segs);
      for (let j = 0; j < radial; j++) {
        const idx = (i * radial + j) * 3;
        if (idx + 2 < cols.length) { cols[idx] = r; cols[idx + 1] = g; cols[idx + 2] = b; }
      }
    }
    geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
    trajObj = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true }));
    mapGroup.add(trajObj);
  }

  // Start green sphere
  startMarker = new THREE.Mesh(
    new THREE.SphereGeometry(tubeR * 2.1, 14, 14),
    new THREE.MeshBasicMaterial({ color: 0x46ff73 })
  );
  startMarker.position.copy(pts[0]);
  mapGroup.add(startMarker);

  // Update active frustum scale for smooth 8Hz live PnP updates
  activeCamScale = Math.max(0.14, Math.min(1.2, span * 0.075));
  if (latestC2w) updateLiveHead(latestC2w, []);

  // Optional keyframe camera frustums (off by default, togglable)
  if (camC2wList && camC2wList.length) {
    const cScale = Math.max(0.09, Math.min(0.6, span * 0.045));
    for (const c of camC2wList) camsGroup.add(buildCameraFrustum(c, cScale, 0x38bdf8, false));
  }
}

async function fetchAndUpdatePoints() {
  const resp = await fetch('/api/points', { cache: 'no-store' });
  if (!resp.ok) return;
  const buf = await resp.arrayBuffer();
  if (buf.byteLength < 4) return;
  const dv = new DataView(buf);
  const n = dv.getUint32(0, true);
  if (pointsObj) { mapGroup.remove(pointsObj); disposeObject(pointsObj); pointsObj = null; }
  if (n === 0) return;

  const xyz = new Float32Array(buf, 4, n * 3);
  const rgb = new Uint8Array(buf, 4 + n * 12, n * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(xyz, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(rgb, 3, true));
  geo.computeBoundingSphere();

  if (geo.boundingSphere) {
    lastSceneCenter.copy(geo.boundingSphere.center);
    lastSceneRadius = Math.max(1.5, geo.boundingSphere.radius);
    grid.position.set(lastSceneCenter.x, lastSceneCenter.y, lastSceneCenter.z - lastSceneRadius * 0.45);
  }

  const effPtSize = Math.max(0.008, Math.min(0.18, lastSceneRadius * 0.0065 * pointSizeScale));
  const mat = new THREE.PointsMaterial({ size: effPtSize, vertexColors: true, sizeAttenuation: true });
  pointsObj = new THREE.Points(geo, mat);
  mapGroup.add(pointsObj);

  if (!hasFramedOnce) {
    hasFramedOnce = true;
    setView('3d');
  }
}

function setView(mode) {
  const c = lastHeadPos && followMode && mode !== 'fit' ? lastHeadPos : lastSceneCenter;
  const r = Math.max(1.8, lastSceneRadius);
  controls.target.copy(c);
  if (mode === 'top') {
    camera.position.set(c.x - 0.01, c.y, c.z + r * 2.15);
  } else if (mode === 'fit') {
    controls.target.copy(lastSceneCenter);
    camera.position.set(lastSceneCenter.x - r * 1.45, lastSceneCenter.y - r * 1.25, lastSceneCenter.z + r * 1.15);
  } else {
    camera.position.set(c.x - r * 1.25, c.y - r * 1.05, c.z + r * 0.95);
  }
  controls.update();
}

function drawTimeline(st) {
  const wrapEl = document.getElementById('timeline-wrap');
  const total = Math.max(st.kf_accepted, st.window);
  if (st.kf_accepted <= 0 && st.submaps <= 0) { wrapEl.style.display = 'none'; return; }
  wrapEl.style.display = 'flex';
  const cv = document.getElementById('timeline-canvas');
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(120, cv.clientWidth);
  const h = 20;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  // Track background
  ctx.fillStyle = 'rgba(255,255,255,0.07)';
  ctx.fillRect(0, 3, w, h - 6);

  // Buffered keyframes fill
  const kfX = (st.kf_accepted / Math.max(1, total)) * w;
  ctx.fillStyle = 'rgba(56,189,248,0.22)';
  ctx.fillRect(0, 3, kfX, h - 6);

  // Staggered submap bars
  const ranges = st.submap_ranges || [];
  const palette = ['#38bdf8', '#22c55e', '#a78bfa', '#f472b6', '#fb923c', '#2dd4bf'];
  ranges.forEach(([s, e], i) => {
    const x0 = (s / Math.max(1, total)) * w;
    const x1 = ((e + 1) / Math.max(1, total)) * w;
    const row = i % 2;
    ctx.fillStyle = palette[i % palette.length];
    ctx.globalAlpha = 0.82;
    ctx.fillRect(x0, row === 0 ? 3 : 11, Math.max(3, x1 - x0), 6);
  });
  ctx.globalAlpha = 1.0;

  // Gold anchor ticks
  const ancs = st.anchor_fidxs || [];
  ctx.fillStyle = '#fde047';
  for (const idx of ancs) {
    const x = (idx / Math.max(1, total)) * w;
    ctx.fillRect(x - 1, 1, 2, h - 2);
  }
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 4000);
}

let stateInFlight = false;
async function pollState() {
  if (stateInFlight) return;
  stateInFlight = true;
  try {
    const resp = await fetch('/api/state', { cache: 'no-store' });
    if (!resp.ok) return;
    const st = await resp.json();

    document.getElementById('status-text').textContent = st.status;
    const dot = document.getElementById('status-dot');
    dot.className = 'dot ' + (st.paused ? 'paused' : (st.solving !== 'idle' ? 'solving' : 'live'));

    document.getElementById('m-kf').textContent = st.kf_accepted;
    document.getElementById('m-sm').textContent = st.submaps;
    document.getElementById('m-anc').textContent = st.anchors;
    document.getElementById('m-pts').textContent = st.num_points >= 1000 ? (st.num_points / 1000).toFixed(0) + 'k' : st.num_points;
    document.getElementById('m-pnp').textContent = st.pnp_inliers > 0 ? st.pnp_inliers : '—';
    document.getElementById('m-pace').textContent = st.sec_per_kf > 0 ? st.sec_per_kf.toFixed(2) + 's/kf' : (st.min_dt.toFixed(2) + 's');
    document.getElementById('m-vram').textContent = st.vram_gib > 0 ? st.vram_gib.toFixed(1) + 'G' : '—';

    // Pause & Record button labels
    const pBtn = document.getElementById('btn-pause');
    pBtn.textContent = st.paused ? 'Resume' : 'Pause';
    pBtn.classList.toggle('warn', st.paused);

    const rBtn = document.getElementById('btn-rec');
    rBtn.textContent = st.recording ? `Stop Rec (${st.rec_frames}f)` : 'Rec';
    rBtn.classList.toggle('danger', !!st.recording);

    // PiP badge & motion parallax bar
    const badge = document.getElementById('pip-badge');
    if (st.paused) { badge.textContent = 'PAUSED'; badge.className = 'paused'; }
    else if (st.filter_reason === 'ok') { badge.textContent = 'MOVING'; badge.className = ''; }
    else { badge.textContent = st.filter_reason.toUpperCase(); badge.className = 'static'; }

    const ratio = Math.min(1.5, st.parallax / Math.max(0.005, st.parallax_thresh));
    document.getElementById('flow-val').textContent = (st.parallax * 100).toFixed(1) + '% / ' + (st.parallax_thresh * 100).toFixed(1) + '%';
    const fill = document.getElementById('flow-fill');
    fill.style.width = Math.min(100, ratio * 100) + '%';
    fill.style.background = ratio >= 1.0 ? '#22c55e' : '#38bdf8';

    // Init banner visibility
    const initTarget = Math.min(st.window, Math.max(8, st.overlap));
    const banner = document.getElementById('init-banner');
    if (st.submaps === 0) {
      banner.style.display = 'block';
      document.getElementById('init-sub').textContent = st.solving === 'loading'
        ? 'Loading LoopMap weights on GPU...'
        : (st.solving !== 'idle' ? st.status : `Collecting keyframes: ${st.kf_accepted} / ${initTarget} (or tap Solve)`);
      document.getElementById('init-fill').style.width = Math.min(100, (st.kf_accepted / Math.max(1, initTarget)) * 100) + '%';
    } else {
      banner.style.display = 'none';
    }

    drawTimeline(st);

    if (st.saved_msg && st.saved_msg !== lastSavedMsg) {
      lastSavedMsg = st.saved_msg;
      showToast(st.saved_msg);
    }

    if (st.map_version !== lastMapVersion) {
      lastMapVersion = st.map_version;
      if (st.submaps === 0) { hasFramedOnce = false; lastHeadPos = null; }
      const mapResp = await fetch('/api/map', { cache: 'no-store' });
      if (mapResp.ok) {
        const mp = await mapResp.json();
        rebuildTrajectory(mp.traj, mp.latest_c2w, mp.cam_c2w);
      }
      await fetchAndUpdatePoints();
    }

    // Always update live PnP camera frustum + dashed live trail at ~8 Hz!
    if (st.submaps > 0 && st.live_c2w) {
      updateLiveHead(st.live_c2w, st.live_trail || []);
    }
  } catch (_) {}
  finally { stateInFlight = false; }
}

// Live camera PiP refresh loop (~5 fps, pauses when collapsed)
let pipInFlight = false;
const pipImg = document.getElementById('pip-img');
const pipBox = document.getElementById('pip-box');
async function pollLiveFrame() {
  if (pipInFlight || pipBox.classList.contains('collapsed')) return;
  pipInFlight = true;
  try {
    const resp = await fetch('/api/live_frame?t=' + Date.now(), { cache: 'no-store' });
    if (resp.status === 200) {
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const old = pipImg.dataset.url;
      pipImg.src = url;
      pipImg.dataset.url = url;
      if (old) URL.revokeObjectURL(old);
    }
  } catch (_) {}
  finally { pipInFlight = false; }
}

document.getElementById('pip-hdr').addEventListener('click', () => pipBox.classList.toggle('collapsed'));
document.getElementById('btn-follow').addEventListener('click', (e) => {
  followMode = !followMode;
  e.target.classList.toggle('active', followMode);
});
document.getElementById('btn-3d').addEventListener('click', () => setView('3d'));
document.getElementById('btn-top').addEventListener('click', () => setView('top'));
document.getElementById('btn-fit').addEventListener('click', () => setView('fit'));
document.getElementById('btn-cams').addEventListener('click', (e) => {
  camsGroup.visible = !camsGroup.visible;
  e.target.classList.toggle('active', camsGroup.visible);
});
document.getElementById('btn-pt-minus').addEventListener('click', () => {
  pointSizeScale = Math.max(0.3, pointSizeScale * 0.78);
  if (pointsObj) pointsObj.material.size = Math.max(0.006, Math.min(0.25, lastSceneRadius * 0.0065 * pointSizeScale));
});
document.getElementById('btn-pt-plus').addEventListener('click', () => {
  pointSizeScale = Math.min(4.0, pointSizeScale * 1.28);
  if (pointsObj) pointsObj.material.size = Math.max(0.006, Math.min(0.25, lastSceneRadius * 0.0065 * pointSizeScale));
});
document.getElementById('btn-solve').addEventListener('click', async () => {
  await fetch('/api/solve', { method: 'POST' });
  showToast('Solving buffered keyframes...');
});
document.getElementById('btn-pause').addEventListener('click', async () => {
  await fetch('/api/pause', { method: 'POST' });
  pollState();
});
document.getElementById('btn-rec').addEventListener('click', async () => {
  await fetch('/api/record', { method: 'POST' });
  setTimeout(pollState, 150);
});
document.getElementById('btn-save').addEventListener('click', async () => {
  await fetch('/api/finish', { method: 'POST' });
  showToast('Flushing & saving PLY + trajectory...');
});
document.getElementById('btn-reset').addEventListener('click', async () => {
  if (!confirm('Reset the live 3D map and start a fresh walk?')) return;
  await fetch('/api/reset', { method: 'POST' });
  showToast('Map reset');
});

window.addEventListener('resize', () => {
  camera.aspect = wrap.clientWidth / wrap.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
});

setInterval(pollState, 125);
setInterval(pollLiveFrame, 200);
pollState();
pollLiveFrame();

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();
</script>
</body>
</html>
"""
