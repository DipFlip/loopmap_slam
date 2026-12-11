"""Sparse Sim(3) pose graph optimizer fusing sequential odometry, global anchors, and loop bridges."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from loopmap_slam.sim3 import Sim3, sim3_compose, sim3_inv


def optimize_anchor_backed_graph(
    num_submaps: int,
    anchor_poses: Sequence[Sim3 | None],
    anchor_weights: Sequence[float],
    odom_edges: Sequence[tuple[int, int, Sim3, float]],
    *,
    loop_edges: Sequence[tuple[int, int, Sim3, float]] = (),
    init_fallback: Sequence[Sim3] | None = None,
    w_odom: float = 0.35,
    w_anchor: float = 2.0,
    w_loop: float = 1.6,
    max_nfev: int = 55,
) -> list[Sim3]:
    """Optimize submap Sim(3) poses fusing sequential odometry, anchor priors, and loop bridges.

    - When verified global anchors are present (Tier 1), they fix gauge and eliminate global drift
      while sequential odometry smooths seams and bridges any gated submaps.
    - When anchors are absent/rejected on very long runs (Tier 2), submap 0 fixes gauge while
      odometry + verified loop-closure bridges close multi-kilometer loops cleanly.
    """
    active_odom = [e for e in odom_edges if e[0] < num_submaps and e[1] < num_submaps]
    active_loops = [e for e in loop_edges if e[0] < num_submaps and e[1] < num_submaps]
    anchored_ids = [
        m for m in range(num_submaps)
        if m < len(anchor_poses) and anchor_poses[m] is not None and anchor_weights[m] > 0.0
    ]

    if num_submaps <= 1 or (not anchored_ids and not active_loops):
        if init_fallback is not None and len(init_fallback) >= num_submaps:
            return list(init_fallback[:num_submaps])
        out: list[Sim3] = [(1.0, np.eye(3), np.zeros(3))]
        for i, j, T_ij, _ in active_odom:
            if j == len(out) and i < len(out):
                out.append(sim3_compose(out[i], T_ij))
        while len(out) < num_submaps:
            out.append((1.0, np.eye(3), np.zeros(3)))
        return out

    # Build clean initial guess
    init_poses: list[Sim3 | None] = [
        anchor_poses[m] if (m < len(anchor_poses) and anchor_poses[m] is not None and anchor_weights[m] > 0.0) else None
        for m in range(num_submaps)
    ]
    if not anchored_ids:
        if init_fallback is not None and len(init_fallback) >= num_submaps:
            init_poses = list(init_fallback[:num_submaps])
        else:
            init_poses[0] = (1.0, np.eye(3), np.zeros(3))

    for i, j, T_ij, _ in active_odom:
        if init_poses[i] is not None and init_poses[j] is None:
            init_poses[j] = sim3_compose(init_poses[i], T_ij)  # type: ignore[arg-type]
    for i, j, T_ij, _ in reversed(active_odom):
        if init_poses[j] is not None and init_poses[i] is None:
            init_poses[i] = sim3_compose(init_poses[j], sim3_inv(T_ij))  # type: ignore[arg-type]
    for m in range(num_submaps):
        if init_poses[m] is None:
            init_poses[m] = (1.0, np.eye(3), np.zeros(3))

    # If no unary anchor priors exist, pin submap 0 as a strong gauge prior and boost odom weight
    pin_zero = len(anchored_ids) == 0
    eff_w_odom = 1.0 if pin_zero else w_odom

    t_norms = [float(np.linalg.norm(e[2][2])) for e in active_odom if np.linalg.norm(e[2][2]) > 1e-4]
    t_scale = float(np.median(t_norms)) if t_norms else 1.0

    n_vars = num_submaps * 7
    x0 = np.zeros(n_vars, dtype=np.float64)
    for m in range(num_submaps):
        s, R, t = init_poses[m]  # type: ignore[misc]
        off = m * 7
        x0[off : off + 3] = t
        x0[off + 3 : off + 6] = Rotation.from_matrix(R).as_rotvec()
        x0[off + 6] = np.log(max(s, 1e-6))

    n_res = 7 * len(active_odom) + 7 * len(active_loops) + 7 * len(anchored_ids) + (7 if pin_zero else 0)
    J_sp = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    for i, j, _, _ in active_odom:
        J_sp[row : row + 7, i * 7 : (i + 1) * 7] = 1
        J_sp[row : row + 7, j * 7 : (j + 1) * 7] = 1
        row += 7
    for i, j, _, _ in active_loops:
        J_sp[row : row + 7, i * 7 : (i + 1) * 7] = 1
        J_sp[row : row + 7, j * 7 : (j + 1) * 7] = 1
        row += 7
    for m in anchored_ids:
        J_sp[row : row + 7, m * 7 : (m + 1) * 7] = 1
        row += 7
    if pin_zero:
        J_sp[row : row + 7, 0:7] = 1
        row += 7

    s0_pin, R0_pin, t0_pin = init_poses[0]  # type: ignore[misc]

    def unpack(x: np.ndarray) -> list[Sim3]:
        poses: list[Sim3] = []
        for m in range(num_submaps):
            off = m * 7
            t = x[off : off + 3]
            R = Rotation.from_rotvec(x[off + 3 : off + 6]).as_matrix()
            s = float(np.exp(np.clip(x[off + 6], -5.0, 5.0)))
            poses.append((s, R, t))
        return poses

    def residuals(x: np.ndarray) -> np.ndarray:
        poses = unpack(x)
        out = np.empty(n_res, dtype=np.float64)
        r = 0
        for i, j, (s_ij, R_ij, t_ij), ew in active_odom:
            si, Ri, ti = poses[i]
            sj, Rj, tj = poses[j]
            s_pred = sj / si
            R_pred = Ri.T @ Rj
            t_pred = (1.0 / si) * (Ri.T @ (tj - ti))
            w = eff_w_odom * ew
            out[r : r + 3] = w * ((t_pred - t_ij) / t_scale)
            out[r + 3 : r + 6] = w * (2.0 * Rotation.from_matrix(R_ij.T @ R_pred).as_rotvec())
            out[r + 6] = w * (2.0 * np.log(max(s_pred / max(s_ij, 1e-6), 1e-6)))
            r += 7

        for i, j, (s_ij, R_ij, t_ij), ew in active_loops:
            si, Ri, ti = poses[i]
            sj, Rj, tj = poses[j]
            s_pred = sj / si
            R_pred = Ri.T @ Rj
            t_pred = (1.0 / si) * (Ri.T @ (tj - ti))
            w = w_loop * ew
            out[r : r + 3] = w * ((t_pred - t_ij) / t_scale)
            out[r + 3 : r + 6] = w * (2.0 * Rotation.from_matrix(R_ij.T @ R_pred).as_rotvec())
            out[r + 6] = w * (2.0 * np.log(max(s_pred / max(s_ij, 1e-6), 1e-6)))
            r += 7

        for m in anchored_ids:
            sm_a, Rm_a, tm_a = anchor_poses[m]  # type: ignore[misc]
            sm, Rm, tm = poses[m]
            w = w_anchor * anchor_weights[m]
            out[r : r + 3] = w * ((tm - tm_a) / t_scale)
            out[r + 3 : r + 6] = w * (2.0 * Rotation.from_matrix(Rm_a.T @ Rm).as_rotvec())
            out[r + 6] = w * (2.0 * np.log(max(sm / max(sm_a, 1e-6), 1e-6)))
            r += 7

        if pin_zero:
            s0, R0, t0 = poses[0]
            out[r : r + 3] = 10.0 * ((t0 - t0_pin) / t_scale)
            out[r + 3 : r + 6] = 10.0 * Rotation.from_matrix(R0_pin.T @ R0).as_rotvec()
            out[r + 6] = 10.0 * np.log(max(s0 / max(s0_pin, 1e-6), 1e-6))
            r += 7
        return out

    sol = least_squares(
        residuals,
        x0,
        jac_sparsity=J_sp,
        method="trf",
        loss="soft_l1",
        f_scale=0.18,
        max_nfev=max_nfev,
    )
    return unpack(sol.x)
