"""Motion-aware interlaced global anchor selection and self-supervised gap checking."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from loopmap_slam.alignment import Submap
from loopmap_slam.sim3 import Sim3, rot_angle_deg, sim3_compose, sim3_inv


def select_motion_aware_anchors(
    submaps: Sequence[Submap],
    step_rot_deg: np.ndarray,
    step_norm_trans: np.ndarray,
    sharpness: np.ndarray,
    *,
    max_anchors: int = 120,
    extra_frames: Sequence[int] | None = None,
) -> list[int]:
    """Select interlaced global anchor frames spaced evenly by causal visual turnover.

    Concentrates anchor frames through rapid rotations/turns and saves budget on straight
    segments, snaps each pick to the sharpest frame in +/-1, and guarantees every submap
    has at least 2 anchors when budget allows.
    """
    if not submaps:
        return []
    n_seen = max(sm.frame_indices[-1] for sm in submaps) + 1
    if n_seen <= 1:
        return [0]
    if n_seen <= max_anchors:
        return list(range(n_seen))

    raw_motion = (step_rot_deg[: n_seen - 1] / 25.0) + (step_norm_trans[: n_seen - 1] / 0.25)
    du = np.minimum(raw_motion, 3.0) + 0.20
    U = np.concatenate([[0.0], np.cumsum(du)])

    picked_set: set[int] = set()
    protected: set[int] = set()
    if extra_frames:
        for gi in extra_frames:
            if 0 <= gi < n_seen:
                picked_set.add(int(gi))
                protected.add(int(gi))

    n_target = max(1, min(max_anchors, n_seen))
    n_motion = max(1, n_target - len(picked_set))
    targets = np.linspace(0.0, float(U[-1]), n_motion)

    for tv in targets:
        i0 = int(np.argmin(np.abs(U - tv)))
        cands = [j for j in range(max(0, i0 - 1), min(n_seen, i0 + 2)) if j not in picked_set]
        if not cands:
            cands = [j for j in range(max(0, i0 - 3), min(n_seen, i0 + 4)) if j not in picked_set]
        if cands:
            best = max(cands, key=lambda j: float(sharpness[j]))
            picked_set.add(best)

    # Guarantee at least 2 anchor frames inside every submap
    for sm in submaps:
        fidxs = sm.frame_indices
        in_sm = [g for g in fidxs if g in picked_set]
        if len(in_sm) < 2 and len(fidxs) >= 4:
            for frac in (0.3, 0.7):
                if len(in_sm) >= 2:
                    break
                k0 = int(round(frac * (len(fidxs) - 1)))
                cands = [
                    fidxs[k]
                    for k in range(max(1, k0 - 1), min(len(fidxs) - 1, k0 + 2))
                    if fidxs[k] not in picked_set
                ]
                if cands:
                    best = max(cands, key=lambda j: float(sharpness[j]))
                    picked_set.add(best)
                    in_sm.append(best)

    picked = sorted(picked_set)
    # Fill unused anchor budget (e.g. after dense-turn collisions) by splitting the largest U-gaps
    while len(picked) < n_target:
        best_gap = -1.0
        best_frame = -1
        for a, b in zip(picked[:-1], picked[1:]):
            if b - a <= 1:
                continue
            gap = float(U[b] - U[a])
            if gap > best_gap:
                mid_u = 0.5 * (float(U[a]) + float(U[b]))
                i0 = a + 1 + int(np.argmin(np.abs(U[a + 1 : b] - mid_u)))
                lo = max(a + 1, i0 - 1)
                hi = min(b, i0 + 2)
                cand = max(range(lo, hi), key=lambda j: float(sharpness[j]))
                best_gap = gap
                best_frame = cand
        if best_frame < 0:
            break
        picked_set.add(best_frame)
        picked = sorted(picked_set)

    # Trim smallest-turnover interior frames if extra_frames/submap guarantees pushed above budget
    while len(picked) > max_anchors:
        best_drop = None
        best_span = float("inf")
        for idx in range(1, len(picked) - 1):
            if picked[idx] in protected:
                continue
            span = float(U[picked[idx + 1]] - U[picked[idx - 1]])
            if span < best_span:
                best_span = span
                best_drop = idx
        if best_drop is None:
            break
        picked.pop(best_drop)
    return picked


def check_anchor_odom_consistency(
    anchor_poses: Sequence[Sim3 | None],
    anchor_rel_errs: Sequence[float],
    anchor_rot_errs: Sequence[float],
    odom_edges: Sequence[tuple[int, int, Sim3, float]],
    *,
    max_rot_diff_deg: float = 15.0,
    max_scale_ratio: float = 1.38,
    max_rel_err: float = 0.14,
    max_rot_err_deg: float = 10.0,
) -> tuple[list[tuple[int, int, float, float]], list[bool]]:
    """Compare consecutive interlaced anchor poses against sequential dense odometry.

    Returns:
      snapped_gaps: consecutive submap pairs ``(i, j, rot_diff_deg, scale_ratio)`` whose
        anchor transform strongly disagrees with local odometry (indicating a sparse anchor
        overlap break).
      valid_mask: per-submap boolean mask (False for isolated or high-residual anchor fits).
    """
    M = len(anchor_poses)
    snapped_gaps: list[tuple[int, int, float, float]] = []
    bad_incident = [0] * M
    total_incident = [0] * M

    for i, j, T_ij_odom, _ in odom_edges:
        if i >= M or j >= M or anchor_poses[i] is None or anchor_poses[j] is None:
            continue
        T_ij_anc = sim3_compose(sim3_inv(anchor_poses[i]), anchor_poses[j])  # type: ignore[arg-type]
        r_diff = rot_angle_deg(T_ij_anc[1], T_ij_odom[1])
        s_ratio = max(
            T_ij_anc[0] / max(T_ij_odom[0], 1e-6),
            T_ij_odom[0] / max(T_ij_anc[0], 1e-6),
        )
        total_incident[i] += 1
        total_incident[j] += 1
        if r_diff > max_rot_diff_deg or s_ratio > max_scale_ratio:
            snapped_gaps.append((i, j, r_diff, s_ratio))
            bad_incident[i] += 1
            bad_incident[j] += 1

    valid_mask = [True] * M
    for m in range(M):
        if anchor_poses[m] is None or anchor_rel_errs[m] > max_rel_err or anchor_rot_errs[m] > max_rot_err_deg:
            valid_mask[m] = False
        elif total_incident[m] == 2 and bad_incident[m] == 2:
            valid_mask[m] = False
    return snapped_gaps, valid_mask
