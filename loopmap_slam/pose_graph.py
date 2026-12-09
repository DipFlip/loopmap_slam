"""Sparse Sim(3) pose graph optimizer fusing sequential odometry and global anchors."""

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
    w_odom: float = 0.35,
    w_anchor: float = 2.0,
    max_nfev: int = 50,
) -> list[Sim3]:
    """Optimize submap Sim(3) poses balancing verified global anchors and local odometry.

    Verified global anchors (higher weight) eliminate drift, while sequential dense odometry
    edges smooth submap seams and cleanly bridge any gated/unanchored submaps.
    """
    init_poses: list[Sim3 | None] = [
        anchor_poses[m] if (anchor_poses[m] is not None and anchor_weights[m] > 0.0) else None
        for m in range(num_submaps)
    ]
    active_odom = [e for e in odom_edges if e[0] < num_submaps and e[1] < num_submaps]

    # Propagate initialization into any unanchored/gated submaps via sequential odometry
    for i, j, T_ij, _ in active_odom:
        if init_poses[i] is not None and init_poses[j] is None:
            init_poses[j] = sim3_compose(init_poses[i], T_ij)  # type: ignore[arg-type]
    for i, j, T_ij, _ in reversed(active_odom):
        if init_poses[j] is not None and init_poses[i] is None:
            init_poses[i] = sim3_compose(init_poses[j], sim3_inv(T_ij))  # type: ignore[arg-type]
    for m in range(num_submaps):
        if init_poses[m] is None:
            init_poses[m] = (1.0, np.eye(3), np.zeros(3))

    anchored_ids = [m for m in range(num_submaps) if anchor_poses[m] is not None and anchor_weights[m] > 0.0]
    if not anchored_ids or num_submaps <= 1:
        return [p for p in init_poses]  # type: ignore[misc]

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

    n_res = 7 * len(active_odom) + 7 * len(anchored_ids)
    J_sp = lil_matrix((n_res, n_vars), dtype=int)
    row = 0
    for i, j, _, _ in active_odom:
        J_sp[row : row + 7, i * 7 : (i + 1) * 7] = 1
        J_sp[row : row + 7, j * 7 : (j + 1) * 7] = 1
        row += 7
    for m in anchored_ids:
        J_sp[row : row + 7, m * 7 : (m + 1) * 7] = 1
        row += 7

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
            w = w_odom * ew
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
