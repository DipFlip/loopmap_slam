"""CPU unit tests for Sim(3) math, frame filtering, consensus alignment, anchors, and pose graph."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from loopmap_slam.alignment import Submap, align_submap_to_anchor_consensus, compute_valid_depth_mask
from loopmap_slam.anchors import check_anchor_odom_consistency, select_motion_aware_anchors
from loopmap_slam.filtering import is_imu_moving, is_valid_frame
from loopmap_slam.pose_graph import optimize_anchor_backed_graph
from loopmap_slam.sim3 import rot_angle_deg, sim3_compose, sim3_inv, stitch_global_poses, umeyama_sim3


def _make_synthetic_submap(idx: int, fidxs: list[int], T_world_sub, rng: np.random.Generator, outlier_local: int | None = None) -> Submap:
    """Create a synthetic submap whose points and poses transform cleanly under T_world_sub."""
    s_w, R_w, t_w = T_world_sub
    inv_s, inv_R, inv_t = sim3_inv(T_world_sub)
    H, W = 32, 48
    n = len(fidxs)
    c2w = np.zeros((n, 4, 4), dtype=np.float64)
    c2w[:, 3, 3] = 1.0
    K = np.broadcast_to(np.array([[40.0, 0, 24.0], [0, 40.0, 16.0], [0, 0, 1.0]]), (n, 3, 3)).copy()
    depth = np.full((n, H, W), 3.0, dtype=np.float32)
    points = np.zeros((n, H, W, 3), dtype=np.float32)

    # Fixed 3D scene points in world frame
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.5, 1.5, W), indexing="ij")
    for k, gi in enumerate(fidxs):
        ang = 0.08 * gi
        R_g = Rotation.from_euler("z", ang).as_matrix()
        t_g = np.array([0.4 * gi, 0.2 * np.sin(ang), 0.0])
        if outlier_local is not None and k == outlier_local:
            R_g = Rotation.from_euler("xyz", [0.8, -0.7, 1.5]).as_matrix()
            t_g = t_g + np.array([15.0, -12.0, 6.0])
        # Transform world -> submap local
        c2w[k, :3, :3] = inv_R @ R_g
        c2w[k, :3, 3] = inv_s * (inv_R @ t_g) + inv_t

        p_cam = np.stack([xx, yy, np.full_like(xx, 3.0)], axis=-1)
        p_world = p_cam @ R_g.T + t_g[None, None, :]
        p_sub = inv_s * (p_world @ inv_R.T) + inv_t[None, None, :]
        points[k] = p_sub.astype(np.float32)

    return Submap(idx, fidxs, c2w, K, depth, points, compute_valid_depth_mask(depth, border_px=2))


def test_sim3_roundtrip():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(60, 3))
    R_gt = Rotation.from_euler("xyz", [0.3, -0.5, 1.1]).as_matrix()
    t_gt = np.array([2.5, -1.3, 0.7])
    s_gt = 1.75
    dst = s_gt * (src @ R_gt.T) + t_gt
    s, R, t = umeyama_sim3(src, dst)
    assert abs(s - s_gt) < 1e-6
    assert rot_angle_deg(R, R_gt) < 1e-4
    assert np.linalg.norm(t - t_gt) < 1e-6

    T = (s, R, t)
    s_id, R_id, t_id = sim3_compose(T, sim3_inv(T))
    assert abs(s_id - 1.0) < 1e-6
    assert rot_angle_deg(R_id, np.eye(3)) < 1e-4
    assert np.linalg.norm(t_id) < 1e-6


def test_frame_filtering_and_imu_gate():
    rng = np.random.default_rng(1)
    # Textured frame passes
    textured = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    ok, reason, sharp = is_valid_frame(textured)
    assert ok and reason == "ok" and sharp > 10.0

    # Solid YUV-zero green frame (0, 153, 0) fails
    green = np.zeros((120, 160, 3), dtype=np.uint8)
    green[:, :, 1] = 153
    ok_g, _, _ = is_valid_frame(green)
    assert not ok_g

    # Black covered lens fails
    black = np.zeros((120, 160, 3), dtype=np.uint8)
    ok_b, _, _ = is_valid_frame(black)
    assert not ok_b

    # IMU gate
    still_gyro = np.zeros((20, 3))
    still_accel = np.tile([0.0, 0.0, 9.81], (20, 1))
    assert not is_imu_moving(still_gyro, still_accel)
    moving_gyro = np.full((20, 3), 0.15)
    assert is_imu_moving(moving_gyro, still_accel)


def test_frame_consensus_rejects_outlier_anchor():
    rng = np.random.default_rng(7)
    T_true = (1.4, Rotation.from_euler("xyz", [0.2, -0.1, 0.7]).as_matrix(), np.array([1.0, -2.0, 0.5]))
    fidxs = [0, 1, 2, 3]
    anc = _make_synthetic_submap(-1, fidxs, (1.0, np.eye(3), np.zeros(3)), rng, outlier_local=2)
    sm = _make_synthetic_submap(0, fidxs, T_true, rng)
    pairs = [(0, 0), (1, 1), (2, 2), (3, 3)]

    T_est, rel_e, rot_e, n_inl = align_submap_to_anchor_consensus(anc, sm, pairs, seed=42)
    assert n_inl == 3
    assert abs(T_est[0] - T_true[0]) < 1e-2
    assert rot_angle_deg(T_est[1], T_true[1]) < 0.5
    assert np.linalg.norm(T_est[2] - T_true[2]) < 1e-2
    assert rel_e < 0.02 and rot_e < 0.5


def test_motion_aware_anchors_concentrate_on_turns():
    # 100 frames: straight (0..49) with 1 deg/frame, sharp turn (50..79) with 25 deg/frame, straight (80..99)
    n = 100
    step_rot = np.ones(n - 1) * 1.0
    step_rot[50:80] = 25.0
    step_tr = np.ones(n - 1) * 0.05
    sharp = np.ones(n) * 100.0
    submaps = [Submap(i, list(range(i * 20, min(n, i * 20 + 25))), np.empty((0, 4, 4)), np.empty((0, 3, 3)), np.empty((0, 1, 1)), np.empty((0, 1, 1, 3)), np.empty((0, 1, 1), dtype=bool)) for i in range(4)]

    picked = select_motion_aware_anchors(submaps, step_rot, step_tr, sharp, max_anchors=30)
    assert len(picked) <= 30
    in_turn = sum(1 for g in picked if 50 <= g <= 80)
    in_straight = sum(1 for g in picked if g < 50)
    # Turn covers 30 frames vs 50 straight frames, yet must receive significantly more anchors
    assert in_turn > in_straight


def test_anchor_consistency_and_pose_graph_bridges_gated_submap():
    # 6 submaps along +X with 1m steps; submap 3 has a corrupted anchor pose
    gt_poses = [(1.0, np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(6)]
    odom_edges = [(i, i + 1, (1.0, np.eye(3), np.array([1.0, 0.0, 0.0])), 1.0) for i in range(5)]

    a_poses = list(gt_poses)
    a_poses[3] = (1.0, Rotation.from_euler("z", 1.2).as_matrix(), np.array([3.0, 8.0, 0.0]))
    a_rel = [0.01] * 6
    a_rot = [0.5] * 6

    snapped, valid = check_anchor_odom_consistency(a_poses, a_rel, a_rot, odom_edges)
    assert len(snapped) == 2
    assert not valid[3]
    assert all(valid[i] for i in (0, 1, 2, 4, 5))

    weights = [1.0 if ok else 0.0 for ok in valid]
    opt = optimize_anchor_backed_graph(6, a_poses, weights, odom_edges)
    # Submap 3 should be cleanly bridged back to [3, 0, 0]
    assert np.linalg.norm(opt[3][2] - np.array([3.0, 0.0, 0.0])) < 1e-2
    assert rot_angle_deg(opt[3][1], np.eye(3)) < 0.5
