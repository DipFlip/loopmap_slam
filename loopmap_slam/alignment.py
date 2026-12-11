"""Compact Submap representation (float16 depth, on-the-fly 3D backprojection) and dense Sim(3) registration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from loopmap_slam.sim3 import Sim3, rot_angle_deg, umeyama_sim3


@dataclass
class Submap:
    """Memory-compact local LoopMap submap reconstruction.

    Stores depth as float16 (~7x less host RAM than caching full float32 3D pointmaps)
    and backprojects requested pixels on demand using LoopMap's exact integer pixel-center
    pinhole convention.
    """

    idx: int
    frame_indices: list[int]  # global keyframe indices covered by this submap
    c2w: np.ndarray           # (W, 4, 4) float32 camera-to-world in local submap frame
    intrinsics: np.ndarray    # (W, 3, 3) float32 pixel intrinsics at submap resolution
    depth: np.ndarray         # (W, H, W_img) float16 z-depth
    valid_mask: np.ndarray    # (W, H, W_img) bool mask rejecting borders, far tail, depth jumps

    def backproject_pixels(self, local_idx: int, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Backproject pixel coordinates ``(ys, xs)`` to ``(N, 3)`` float64 points in local submap frame."""
        d = self.depth[local_idx, ys, xs].astype(np.float64)
        K = self.intrinsics[local_idx].astype(np.float64)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        skew = K[0, 1]
        y_n = (ys.astype(np.float64) - cy) / fy
        x_n = (xs.astype(np.float64) - cx - skew * y_n) / fx
        p_cam = np.column_stack([x_n * d, y_n * d, d])
        R = self.c2w[local_idx, :3, :3].astype(np.float64)
        t = self.c2w[local_idx, :3, 3].astype(np.float64)
        return (p_cam @ R.T) + t[None, :]


def compute_valid_depth_mask(depth: np.ndarray, *, border_px: int = 6, max_rel_jump: float = 0.05) -> np.ndarray:
    """Fast 2D depth-discontinuity, border, and far-tail mask per frame."""
    d_f32 = depth.astype(np.float32, copy=False)
    N, H, W = d_f32.shape
    valid = np.isfinite(d_f32) & (d_f32 > 1e-4)
    if H > 2 * border_px and W > 2 * border_px:
        valid[:, :border_px, :] = False
        valid[:, -border_px:, :] = False
        valid[:, :, :border_px] = False
        valid[:, :, -border_px:] = False

    for i in range(N):
        d = d_f32[i]
        v = valid[i]
        if int(v.sum()) < 100:
            continue
        d_hi = float(np.percentile(d[v], 88.0))
        v &= d <= d_hi
        denom = np.maximum(d, 1e-4)
        rel = np.zeros_like(d)
        rel[1:, :] = np.maximum(rel[1:, :], np.abs(d[1:, :] - d[:-1, :]) / denom[1:, :])
        rel[:-1, :] = np.maximum(rel[:-1, :], np.abs(d[:-1, :] - d[1:, :]) / denom[:-1, :])
        rel[:, 1:] = np.maximum(rel[:, 1:], np.abs(d[:, 1:] - d[:, :-1]) / denom[:, 1:])
        rel[:, :-1] = np.maximum(rel[:, :-1], np.abs(d[:, :-1] - d[:, 1:]) / denom[:, :-1])
        v &= rel < max_rel_jump
        valid[i] = v
    return valid


def align_submaps_dense(
    sub_a: Submap,
    sub_b: Submap,
    shared_pairs: list[tuple[int, int]],
    *,
    pts_per_frame: int = 400,
    seed: int = 42,
) -> tuple[Sim3, float, float]:
    """Align sub_b -> sub_a via trimmed 3D-3D IRLS Sim(3) over overlapping pixels + camera centers.

    Returns ``(T_a_b, med_rel_err, rot_err_deg)``.
    """
    rng = np.random.default_rng(seed)
    pa_list, pb_list = [], []
    ca_list, cb_list = [], []
    Ra_list, Rb_list = [], []

    for ia, ib in shared_pairs:
        mask = sub_a.valid_mask[ia] & sub_b.valid_mask[ib]
        ys, xs = np.where(mask)
        if len(xs) >= 40:
            if len(xs) > pts_per_frame:
                sel = rng.choice(len(xs), size=pts_per_frame, replace=False)
                xs, ys = xs[sel], ys[sel]
            pa_list.append(sub_a.backproject_pixels(ia, ys, xs))
            pb_list.append(sub_b.backproject_pixels(ib, ys, xs))
        ca_list.append(sub_a.c2w[ia, :3, 3].astype(np.float64))
        cb_list.append(sub_b.c2w[ib, :3, 3].astype(np.float64))
        Ra_list.append(sub_a.c2w[ia, :3, :3].astype(np.float64))
        Rb_list.append(sub_b.c2w[ib, :3, :3].astype(np.float64))

    ca = np.asarray(ca_list, dtype=np.float64)
    cb = np.asarray(cb_list, dtype=np.float64)

    if pa_list:
        pa_pts = np.vstack(pa_list)
        pb_pts = np.vstack(pb_list)
        rep = max(1, len(pa_pts) // (max(1, len(ca)) * 6))
        pa_all = np.vstack([pa_pts, np.repeat(ca, rep, axis=0)])
        pb_all = np.vstack([pb_pts, np.repeat(cb, rep, axis=0)])
    else:
        pa_all, pb_all = ca, cb

    src, dst = pb_all, pa_all
    s, R, t = umeyama_sim3(src, dst)
    for keep_frac in (0.78, 0.68):
        pred = s * (src @ R.T) + t[None, :]
        errs = np.linalg.norm(pred - dst, axis=1)
        thresh = float(np.percentile(errs, keep_frac * 100.0))
        inl = errs <= max(thresh, 1e-6)
        if int(inl.sum()) >= 30:
            s, R, t = umeyama_sim3(src[inl], dst[inl])

    if pa_list:
        pred_p = s * (pb_pts @ R.T) + t[None, :]
        p_errs = np.linalg.norm(pred_p - pa_pts, axis=1)
        rms_rad = float(np.sqrt(np.mean(np.sum((pa_pts - pa_pts.mean(0)) ** 2, axis=1))))
        med_rel_err = float(np.median(p_errs) / max(rms_rad, 1e-4))
    else:
        pred_c = s * (cb @ R.T) + t[None, :]
        med_rel_err = float(np.median(np.linalg.norm(pred_c - ca, axis=1)))

    rot_errs = [rot_angle_deg(Ra, R @ Rb) for Ra, Rb in zip(Ra_list, Rb_list)]
    return (s, R, t), med_rel_err, float(np.median(rot_errs))


def align_submap_to_anchor_consensus(
    anc_sm: Submap,
    sm: Submap,
    shared_pairs: list[tuple[int, int]],
    *,
    pts_per_frame: int = 450,
    seed: int = 42,
) -> tuple[Sim3, float, float, int]:
    """Frame-level consensus dense IRLS Sim(3) registration of a local submap to an anchor solve.

    When >= 3 shared anchor frames exist, scores per-frame Sim(3) hypotheses against all shared
    frames to reject isolated outlier anchor poses before fitting the final trimmed IRLS Sim(3).
    Returns ``(T_anc_sm, med_rel_err, rot_err_deg, num_inlier_frames)``.
    """
    if len(shared_pairs) <= 2:
        T, rel_e, rot_e = align_submaps_dense(anc_sm, sm, shared_pairs, pts_per_frame=pts_per_frame, seed=seed)
        return T, rel_e, rot_e, len(shared_pairs)

    hyps: list[Sim3] = []
    for k, pair in enumerate(shared_pairs):
        T_k, rel_k, _ = align_submaps_dense(anc_sm, sm, [pair], pts_per_frame=300, seed=seed + 17 * k)
        if np.isfinite(T_k[0]) and 0.05 < T_k[0] < 50.0 and rel_k < 0.35:
            hyps.append(T_k)

    if len(hyps) < 2:
        T, rel_e, rot_e = align_submaps_dense(anc_sm, sm, shared_pairs, pts_per_frame=pts_per_frame, seed=seed)
        return T, rel_e, rot_e, len(shared_pairs)

    ca = np.array([anc_sm.c2w[ia, :3, 3] for ia, _ in shared_pairs], dtype=np.float64)
    cb = np.array([sm.c2w[ib, :3, 3] for _, ib in shared_pairs], dtype=np.float64)
    Ra = [anc_sm.c2w[ia, :3, :3].astype(np.float64) for ia, _ in shared_pairs]
    Rb = [sm.c2w[ib, :3, :3].astype(np.float64) for _, ib in shared_pairs]

    ca_span = float(np.max(np.linalg.norm(ca - ca.mean(0), axis=1)))
    anc_depths = [
        float(np.median(anc_sm.depth[ia][anc_sm.valid_mask[ia]].astype(np.float32)))
        for ia, _ in shared_pairs
        if int(anc_sm.valid_mask[ia].sum()) > 20
    ]
    pos_tol = max(0.18 * ca_span, 0.12 * (float(np.median(anc_depths)) if anc_depths else 1.0), 1e-3)

    best_inliers: list[int] = []
    best_score = -1.0
    for s_h, R_h, t_h in hyps:
        pred_c = s_h * (cb @ R_h.T) + t_h[None, :]
        c_errs = np.linalg.norm(pred_c - ca, axis=1)
        r_errs = np.array([rot_angle_deg(ra, R_h @ rb) for ra, rb in zip(Ra, Rb)])
        inl = [i for i in range(len(shared_pairs)) if r_errs[i] < 10.0 and c_errs[i] < pos_tol]
        score = (float(len(inl)) - 0.01 * float(np.mean(r_errs[inl]))) if inl else 0.0
        if score > best_score:
            best_score = score
            best_inliers = inl

    inlier_pairs = [shared_pairs[i] for i in best_inliers] if len(best_inliers) >= 2 else shared_pairs
    T, rel_e, rot_e = align_submaps_dense(anc_sm, sm, inlier_pairs, pts_per_frame=pts_per_frame, seed=seed)
    return T, rel_e, rot_e, len(inlier_pairs)
