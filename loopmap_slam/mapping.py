"""Stitched point cloud filtering (world-ray sky mask, voxel dedup, SOR) and PLY export."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial import cKDTree

from loopmap_slam.alignment import Submap
from loopmap_slam.sim3 import Sim3


def write_ply_binary(path: str | Path, points: np.ndarray, colors_u8: np.ndarray) -> None:
    """Write an XYZRGB binary little-endian PLY file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32)
    cols = np.asarray(colors_u8, dtype=np.uint8)
    n = len(pts)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    buf = np.empty(n, dtype=dtype)
    buf["x"], buf["y"], buf["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    buf["r"], buf["g"], buf["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        buf.tofile(f)


def build_clean_pointcloud(
    submaps: Sequence[Submap],
    global_submap_poses: Sequence[Sim3],
    images_chw_f32: Sequence[np.ndarray],
    *,
    world_sim3: Sim3 | None = None,
    max_pts: int = 500_000,
    voxel_size: float = 0.06,
    filter_sky: bool = True,
    max_depth: float = 26.0,
    run_sor: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse submap depth maps into a deduplicated, outlier-cleaned XYZRGB point cloud."""
    if not submaps:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    sim3_s, sim3_R, sim3_t = world_sim3 if world_sim3 is not None else (1.0, np.eye(3), np.zeros(3))
    rng = np.random.default_rng(seed)
    per_sm = max(2000, int((max_pts * 1.6) / max(1, len(submaps))))
    all_pts, all_cols = [], []
    k_sky = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for sm, (s_m, R_m, t_m) in zip(submaps, global_submap_poses):
        s_tot = sim3_s * s_m
        R_tot = sim3_R @ R_m
        t_tot = sim3_s * (sim3_R @ t_m) + sim3_t
        per_fr = max(200, per_sm // max(1, len(sm.frame_indices)))
        H, W = sm.depth.shape[1], sm.depth.shape[2]
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

        for loc_i, glob_i in enumerate(sm.frame_indices):
            v = sm.valid_mask[loc_i].copy()
            d_w = sm.depth[loc_i] * s_tot
            if world_sim3 is not None:
                v &= (d_w > 0.35) & (d_w < max_depth)
            else:
                v &= d_w > 1e-3

            rgb_u8 = np.clip(images_chw_f32[glob_i].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            if filter_sky:
                bgr = rgb_u8[:, :, ::-1]
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                h_deg = hsv[:, :, 0].astype(np.float32) * 2.0
                sat = hsv[:, :, 1].astype(np.float32) / 255.0
                val = hsv[:, :, 2].astype(np.float32) / 255.0
                Ki = sm.intrinsics[loc_i]
                xn = (uu - Ki[0, 2]) / max(Ki[0, 0], 1e-3)
                yn = (vv - Ki[1, 2]) / max(Ki[1, 1], 1e-3)
                R_wc = R_tot @ sm.c2w[loc_i, :3, :3]
                # Use world +Z if aligned to Z-up frame, else camera -Y ("up" in OpenCV frame)
                up_axis = R_wc[2] if world_sim3 is not None else -R_wc[1]
                ray_up = (up_axis[0] * xn + up_axis[1] * yn + up_axis[2]) / np.sqrt(xn * xn + yn * yn + 1.0)
                blue_sky = (h_deg >= 175.0) & (h_deg <= 255.0) & (sat > 0.12) & (val > 0.30) & (ray_up > -0.06)
                haze_sky = (val > 0.70) & (sat < 0.25) & (ray_up > 0.02)
                far_thr = max_depth * 0.45 if world_sim3 is not None else float(np.percentile(d_w[v], 85)) if v.any() else 1e9
                up_far = (ray_up > 0.12) & (d_w > far_thr)
                sky = cv2.dilate((blue_sky | haze_sky | up_far).astype(np.uint8), k_sky) > 0
                v &= ~sky

            ys, xs = np.where(v)
            if len(xs) == 0:
                continue
            if len(xs) > per_fr:
                sel = rng.choice(len(xs), size=per_fr, replace=False)
                xs, ys = xs[sel], ys[sel]
            p_loc = sm.points[loc_i, ys, xs].astype(np.float64)
            p_w = s_tot * (p_loc @ R_tot.T) + t_tot[None, :]
            all_pts.append(p_w.astype(np.float32))
            all_cols.append(rgb_u8[ys, xs])

    if not all_pts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    pts = np.vstack(all_pts)
    cols = np.vstack(all_cols)
    keep = np.isfinite(pts).all(axis=1)
    pts, cols = pts[keep], cols[keep]

    # Uniform voxel deduplication before SOR (prevents density bias at stationary spots)
    eff_vox = voxel_size if world_sim3 is not None else max(float(np.linalg.norm(pts.std(0))) * 0.0025, 1e-4)
    if len(pts) > 10_000 and eff_vox > 0:
        q = np.floor(pts / eff_vox).astype(np.int64)
        perm = rng.permutation(len(pts))
        pts, cols, q = pts[perm], cols[perm], q[perm]
        qv = np.ascontiguousarray(q).view([("x", np.int64), ("y", np.int64), ("z", np.int64)]).ravel()
        _, uid = np.unique(qv, return_index=True)
        pts, cols = pts[uid], cols[uid]

    if run_sor and len(pts) > 5_000:
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=11, workers=-1)
        md = dists[:, 1:].mean(axis=1)
        med = float(np.median(md))
        mad = float(np.median(np.abs(md - med))) * 1.4826
        thr = max(eff_vox * 4.5, min(float(np.percentile(md, 96.0)), med + 3.5 * max(mad, 1e-4)))
        pts, cols = pts[md <= thr], cols[md <= thr]

    if len(pts) > max_pts:
        sel = rng.choice(len(pts), size=max_pts, replace=False)
        pts, cols = pts[sel], cols[sel]
    return pts, cols
