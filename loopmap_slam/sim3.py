"""Sim(3) / SE(3) transforms, trajectory alignment, and submap pose stitching."""

from __future__ import annotations

from typing import Sequence

import numpy as np

Sim3 = tuple[float, np.ndarray, np.ndarray]  # (scale, R_3x3, t_3)


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Closed-form Umeyama Sim(3) fit: dst ~= s * (src @ R.T) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    var_s = float(np.mean(np.sum(xc * xc, axis=1)))
    cov = (yc.T @ xc) / max(len(src), 1)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def kabsch_se3(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Rigid SE(3) Kabsch fit (unit scale): dst ~= (src @ R.T) + t."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xc = src - mu_s
    yc = dst - mu_d
    U, _, Vt = np.linalg.svd((yc.T @ xc) / max(len(src), 1))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    t = mu_d - (R @ mu_s)
    return 1.0, R, t


def sim3_compose(T1: Sim3, T2: Sim3) -> Sim3:
    """Compose T1 o T2 where T=(s, R, t): x -> s * R @ x + t."""
    s1, R1, t1 = T1
    s2, R2, t2 = T2
    return (s1 * s2, R1 @ R2, s1 * (R1 @ t2) + t1)


def sim3_inv(T: Sim3) -> Sim3:
    """Invert Sim(3) transform."""
    s, R, t = T
    inv_s = 1.0 / max(s, 1e-12)
    Rt = R.T
    return (inv_s, Rt, -inv_s * (Rt @ t))


def project_so3(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto the nearest proper rotation matrix."""
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Geodesic angular distance in degrees between two rotation matrices."""
    tr = float(np.trace(R1.T @ R2))
    return float(np.rad2deg(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))))


def stitch_global_poses(
    num_frames: int,
    submaps: Sequence,
    global_submap_poses: Sequence[Sim3],
) -> tuple[np.ndarray, np.ndarray]:
    """Blend overlapping submap camera poses into a single global (N, 4, 4) trajectory."""
    t_acc: list[list[np.ndarray]] = [[] for _ in range(num_frames)]
    R_acc: list[list[np.ndarray]] = [[] for _ in range(num_frames)]
    K_acc: list[list[np.ndarray]] = [[] for _ in range(num_frames)]

    for sm, (s_m, R_m, t_m) in zip(submaps, global_submap_poses):
        for loc_i, glob_i in enumerate(sm.frame_indices):
            if glob_i >= num_frames:
                continue
            c_loc = sm.c2w[loc_i, :3, 3].astype(np.float64)
            R_loc = sm.c2w[loc_i, :3, :3].astype(np.float64)
            t_acc[glob_i].append(s_m * (R_m @ c_loc) + t_m)
            R_acc[glob_i].append(R_m @ R_loc)
            K_acc[glob_i].append(sm.intrinsics[loc_i].astype(np.float64))

    c2w_out = np.zeros((num_frames, 4, 4), dtype=np.float64)
    c2w_out[:, 3, 3] = 1.0
    K_out = np.zeros((num_frames, 3, 3), dtype=np.float64)
    for i in range(num_frames):
        if t_acc[i]:
            c2w_out[i, :3, 3] = np.mean(t_acc[i], axis=0)
            c2w_out[i, :3, :3] = project_so3(np.mean(R_acc[i], axis=0))
            K_out[i] = np.mean(K_acc[i], axis=0)
        else:
            c2w_out[i, :3, :3] = np.eye(3)
            K_out[i] = np.eye(3)
    return c2w_out, K_out
