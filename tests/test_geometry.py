"""CPU unit tests for Sim(3), compact backprojection, keyframe selection, anchors, and pose graph."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from loopmap_slam.alignment import Submap, align_submap_to_anchor_consensus, compute_valid_depth_mask
from loopmap_slam.anchors import check_anchor_odom_consistency, select_motion_aware_anchors
from loopmap_slam.filtering import KeyframeSelector, is_imu_moving, is_valid_frame
from loopmap_slam.pose_graph import optimize_anchor_backed_graph
from loopmap_slam.sim3 import rot_angle_deg, sim3_compose, sim3_inv, umeyama_sim3


def _make_synthetic_submap(
    idx: int,
    fidxs: list[int],
    T_world_sub,
    outlier_local: int | None = None,
) -> Submap:
    """Create a synthetic compact float16-depth submap whose backprojected points obey T_world_sub."""
    inv_s, inv_R, inv_t = sim3_inv(T_world_sub)
    H, W = 32, 48
    n = len(fidxs)
    c2w = np.zeros((n, 4, 4), dtype=np.float32)
    c2w[:, 3, 3] = 1.0
    K = np.broadcast_to(np.array([[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32), (n, 3, 3)).copy()
    # Depth scales inversely with T_world_sub's scale (points in submap frame = inv_s * world)
    depth = np.zeros((n, H, W), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

    for k, gi in enumerate(fidxs):
        ang = 0.08 * gi
        R_g = Rotation.from_euler("z", ang).as_matrix()
        t_g = np.array([0.4 * gi, 0.2 * np.sin(ang), 0.0])
        if outlier_local is not None and k == outlier_local:
            R_g = Rotation.from_euler("xyz", [0.8, -0.7, 1.5]).as_matrix()
            t_g = t_g + np.array([15.0, -12.0, 6.0])
        c2w[k, :3, :3] = (inv_R @ R_g).astype(np.float32)
        c2w[k, :3, 3] = (inv_s * (inv_R @ t_g) + inv_t).astype(np.float32)
        # Non-planar depth field scaled into submap frame so Sim(3) is fully constrained
        d_world = 3.0 + 0.4 * np.sin(0.12 * xx) + 0.3 * np.cos(0.15 * yy)
        depth[k] = (d_world * inv_s).astype(np.float32)

    return Submap(idx, fidxs, c2w, K, depth.astype(np.float16), compute_valid_depth_mask(depth, border_px=2))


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
    textured = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    ok, reason, sharp = is_valid_frame(textured)
    assert ok and reason == "ok" and sharp > 10.0

    # Grayscale frame also supported
    ok_gray, _, _ = is_valid_frame(textured[:, :, 0])
    assert ok_gray

    green = np.zeros((120, 160, 3), dtype=np.uint8)
    green[:, :, 1] = 153
    assert not is_valid_frame(green)[0]

    black = np.zeros((120, 160, 3), dtype=np.uint8)
    assert not is_valid_frame(black)[0]

    still_gyro = np.zeros((20, 3))
    still_accel = np.tile([0.0, 0.0, 9.81], (20, 1))
    assert not is_imu_moving(still_gyro, still_accel)
    assert is_imu_moving(np.full((20, 3), 0.15), still_accel)


def test_keyframe_selector_skips_static_and_accepts_motion():
    # Build a crisp non-periodic textured canvas and shift it horizontally
    rng = np.random.default_rng(7)
    canvas = np.full((240, 480, 3), 30, dtype=np.uint8)
    for _ in range(180):
        cx, cy = int(rng.integers(10, 470)), int(rng.integers(10, 230))
        r = int(rng.integers(6, 22))
        col = tuple(int(c) for c in rng.integers(80, 245, size=3))
        if rng.random() < 0.5:
            cv2.circle(canvas, (cx, cy), r, col, -1)
        else:
            cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), col, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)

    sel = KeyframeSelector(min_parallax_frac=0.04, min_dt=0.1)
    f0 = canvas[:, 0:320]
    assert sel.should_accept(f0, 0.0)[0]
    # Identical static frame later -> skipped
    assert not sel.should_accept(f0, 0.5)[0]
    # Tiny 1px jitter -> skipped
    assert not sel.should_accept(canvas[:, 1:321], 1.0)[0]
    # Meaningful 24px shift (~6% of diagonal) -> accepted
    assert sel.should_accept(canvas[:, 24:344], 1.5)[0]

    # Slower GPU compute feedback (e.g. 0.5 s/kf on an edge GPU) automatically raises min_dt & parallax
    sel.update_compute_budget(0.50)
    assert sel.min_dt >= 0.55
    assert sel.min_parallax_frac > sel.base_parallax_frac
    # Frame only 0.2s later is now skipped to maintain realtime pacing
    assert not sel.should_accept(canvas[:, 60:380], 1.7)[0]


def test_frame_consensus_rejects_outlier_anchor():
    T_true = (1.4, Rotation.from_euler("xyz", [0.2, -0.1, 0.7]).as_matrix(), np.array([1.0, -2.0, 0.5]))
    fidxs = [0, 1, 2, 3]
    anc = _make_synthetic_submap(-1, fidxs, (1.0, np.eye(3), np.zeros(3)), outlier_local=2)
    sm = _make_synthetic_submap(0, fidxs, T_true)
    pairs = [(0, 0), (1, 1), (2, 2), (3, 3)]

    T_est, rel_e, rot_e, n_inl = align_submap_to_anchor_consensus(anc, sm, pairs, seed=42)
    assert n_inl == 3
    assert abs(T_est[0] - T_true[0]) < 1.5e-2
    assert rot_angle_deg(T_est[1], T_true[1]) < 0.5
    assert np.linalg.norm(T_est[2] - T_true[2]) < 2e-2
    assert rel_e < 0.02 and rot_e < 0.5


def test_motion_aware_anchors_concentrate_on_turns():
    n = 100
    step_rot = np.ones(n - 1) * 1.0
    step_rot[50:80] = 25.0
    step_tr = np.ones(n - 1) * 0.05
    sharp = np.ones(n) * 100.0
    submaps = [
        Submap(i, list(range(i * 20, min(n, i * 20 + 25))), np.empty((0, 4, 4)), np.empty((0, 3, 3)), np.empty((0, 1, 1), dtype=np.float16), np.empty((0, 1, 1), dtype=bool))
        for i in range(4)
    ]
    picked = select_motion_aware_anchors(submaps, step_rot, step_tr, sharp, max_anchors=30)
    assert len(picked) <= 30
    in_turn = sum(1 for g in picked if 50 <= g <= 80)
    in_straight = sum(1 for g in picked if g < 50)
    assert in_turn > in_straight


def test_anchor_consistency_and_pose_graph_bridges_gated_submap():
    gt_poses = [(1.0, np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(6)]
    odom_edges = [(i, i + 1, (1.0, np.eye(3), np.array([1.0, 0.0, 0.0])), 1.0) for i in range(5)]

    a_poses = list(gt_poses)
    a_poses[3] = (1.0, Rotation.from_euler("z", 1.2).as_matrix(), np.array([3.0, 8.0, 0.0]))
    snapped, valid = check_anchor_odom_consistency(a_poses, [0.01] * 6, [0.5] * 6, odom_edges)
    assert len(snapped) == 2
    assert not valid[3]
    assert all(valid[i] for i in (0, 1, 2, 4, 5))

    weights = [1.0 if ok else 0.0 for ok in valid]
    opt = optimize_anchor_backed_graph(6, a_poses, weights, odom_edges)
    assert np.linalg.norm(opt[3][2] - np.array([3.0, 0.0, 0.0])) < 1e-2
    assert rot_angle_deg(opt[3][1], np.eye(3)) < 0.5


def test_loop_bridge_pose_graph_closes_drifted_loop_without_anchors():
    # 4-corner square loop with 10% scale/yaw drift in odometry, closed by one verified loop edge (0 -> 4)
    # True square corners: (0,0) -> (10,0) -> (10,10) -> (0,10) -> (0,0)
    R90 = Rotation.from_euler("z", np.pi / 2).as_matrix()
    R90_drift = Rotation.from_euler("z", np.pi / 2 + 0.05).as_matrix()  # ~3 deg error per corner
    odom_edges = [
        (0, 1, (1.0, R90_drift, np.array([10.0, 0.0, 0.0])), 1.0),
        (1, 2, (1.0, R90_drift, np.array([10.0, 0.0, 0.0])), 1.0),
        (2, 3, (1.0, R90_drift, np.array([10.0, 0.0, 0.0])), 1.0),
        (3, 4, (1.0, R90_drift, np.array([10.0, 0.0, 0.0])), 1.0),
    ]
    # True loop edge: node 4 returns exactly to node 0 with identity transform
    loop_edges = [(0, 4, (1.0, np.eye(3), np.zeros(3)), 2.0)]
    opt = optimize_anchor_backed_graph(5, [None] * 5, [0.0] * 5, odom_edges, loop_edges=loop_edges)
    # Closure error at node 4 should shrink from ~2.5m drift down to < 0.05m
    assert np.linalg.norm(opt[4][2] - opt[0][2]) < 0.1
    assert rot_angle_deg(opt[4][1], opt[0][1]) < 1.0


def test_live_ui_binary_points_and_zup_transform():
    import struct
    from loopmap_slam.live_ui import _c2w_to_zup, _pack_points_binary

    pts = np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 4.0]], dtype=np.float32)
    cols = np.array([[255, 10, 20], [0, 128, 250]], dtype=np.uint8)
    blob = _pack_points_binary(pts, cols)
    assert len(blob) == 4 + 2 * 12 + 2 * 3
    assert struct.unpack("<I", blob[:4])[0] == 2
    pts_back = np.frombuffer(blob[4 : 4 + 24], dtype="<f4").reshape(2, 3)
    cols_back = np.frombuffer(blob[28:], dtype=np.uint8).reshape(2, 3)
    assert np.allclose(pts_back, pts)
    assert np.array_equal(cols_back, cols)

    c2w = np.eye(4, dtype=np.float64)[None]
    c2w[0, :3, 3] = [0.0, -1.0, 2.0]
    zup = _c2w_to_zup(c2w)
    assert np.allclose(zup[0, :3, 3], [2.0, 0.0, 1.0])
    assert abs(np.linalg.det(zup[0, :3, :3]) - 1.0) < 1e-9


def test_camera_calibration_yaml_and_rectifier_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path
    from loopmap_slam.calib import CameraCalibration, load_camera_rectifier

    K = np.array([[600.0, 0.0, 640.0], [0.0, 600.0, 360.0], [0.0, 0.0, 1.0]])
    D = np.array([-0.32, 0.11, 0.0, 0.0, -0.02])
    cal = CameraCalibration(width=1280, height=720, K=K, D=D, model="plumb_bob", reproj_rmse_px=0.42)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cam.yaml"
        cal.save_yaml(p)
        rect = load_camera_rectifier(p)
        img = np.full((720, 1280, 3), 128, dtype=np.uint8)
        out = rect(img)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert int(out.min()) > 100  # border-free crop has zero black edges


def test_anchor_snaps_broken_odometry_double_room_on_short_run():
    # 5-submap walk where odometry edge 1->2 suffered a catastrophic 4m + 45deg jump ("double room"),
    # while the global anchor correctly aligns all 5 submaps cleanly.
    gt = [(1.0, np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(5)]
    bad_R = Rotation.from_euler("z", np.deg2rad(45.0)).as_matrix()
    odom_edges = [
        (0, 1, (1.0, np.eye(3), np.array([1.0, 0.0, 0.0])), 1.2),
        (1, 2, (1.0, bad_R, np.array([5.0, 0.0, 0.0])), 1.0),  # broken odometry edge!
        (2, 3, (1.0, np.eye(3), np.array([1.0, 0.0, 0.0])), 1.2),
        (3, 4, (1.0, np.eye(3), np.array([1.0, 0.0, 0.0])), 1.2),
    ]
    snapped, valid = check_anchor_odom_consistency(gt, [0.02] * 5, [1.0] * 5, odom_edges)
    assert len(snapped) == 1 and snapped[0][:2] == (1, 2)
    # Single broken edge on 4 odom edges must NOT discard a valid global anchor pass
    assert all(valid)
    opt = optimize_anchor_backed_graph(5, gt, [1.5] * 5, odom_edges)
    for m in range(5):
        assert np.linalg.norm(opt[m][2] - gt[m][2]) < 0.05
        assert rot_angle_deg(opt[m][1], gt[m][1]) < 1.0


def test_live_pnp_tracker_recovers_camera_motion():
    from types import SimpleNamespace
    from loopmap_slam.live_ui import LivePnPTracker, _R_ZUP_CV

    # Build a crisp textured planar wall at Z=2.0m, render frame 0 at origin and frame 1 shifted +0.12m in X
    H, W = 180, 320
    fx = fy = 260.0
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    rng = np.random.default_rng(11)
    canvas = np.full((H, W + 80, 3), 25, dtype=np.uint8)
    for _ in range(220):
        x, y = int(rng.integers(5, W + 75)), int(rng.integers(5, H - 5))
        r = int(rng.integers(4, 14))
        col = tuple(int(c) for c in rng.integers(80, 250, size=3))
        cv2.circle(canvas, (x, y), r, col, -1)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)

    # Shifting camera +0.12m in OpenCV +X shifts a Z=2.0m plane by du = -fx * 0.12 / 2.0 = -15.6 px (slice +16 px right)
    dx_m = 0.12
    du_px = int(round(fx * dx_m / 2.0))
    img0 = canvas[:, 0:W]
    img1 = canvas[:, du_px : du_px + W]

    sm = Submap(
        idx=0,
        frame_indices=[0],
        c2w=np.eye(4, dtype=np.float32)[None],
        intrinsics=K[None],
        depth=np.full((1, H, W), 2.0, dtype=np.float16),
        valid_mask=np.ones((1, H, W), dtype=bool),
    )
    fake_slam = SimpleNamespace(
        submaps=[sm],
        global_poses=[(1.0, np.eye(3), np.zeros(3))],
        anchor_u8=[img0],
    )
    tracker = LivePnPTracker(track_width=W)
    tracker.anchor_to_latest_submap(fake_slam)
    c2w_zup, trail, inliers = tracker.track_frame(img1)
    assert c2w_zup is not None and inliers >= 30
    T = np.asarray(c2w_zup, dtype=np.float64).reshape(4, 4)
    # OpenCV +X maps to Z-up -Y via _R_ZUP_CV
    expected_zup = _R_ZUP_CV @ np.array([du_px * 2.0 / fx, 0.0, 0.0])
    assert np.linalg.norm(T[:3, 3] - expected_zup) < 0.025
    assert len(trail) >= 2
