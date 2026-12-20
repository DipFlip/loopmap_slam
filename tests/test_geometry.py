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
    assert len(blob) == 28 + 2 * 6 + 2 * 3
    n, x0, y0, z0, x1, y1, z1 = struct.unpack("<I6f", blob[:28])
    assert n == 2
    bmin = np.array([x0, y0, z0], dtype=np.float32)
    bmax = np.array([x1, y1, z1], dtype=np.float32)
    q = np.frombuffer(blob[28 : 28 + 12], dtype="<u2").reshape(2, 3)
    pts_back = bmin + (q.astype(np.float32) / 65535.0) * np.maximum(bmax - bmin, 1e-5)
    cols_back = np.frombuffer(blob[28 + 12 :], dtype=np.uint8).reshape(2, 3)
    assert np.allclose(pts_back, pts, atol=1e-3)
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


def test_keyframe_selector_blocks_static_flicker_and_allows_rapid_turn_burst():
    import cv2

    rng = np.random.default_rng(7)
    base = np.full((180, 240, 3), 35, dtype=np.uint8)
    for _ in range(90):
        cx, cy = int(rng.integers(10, 230)), int(rng.integers(10, 170))
        rad = int(rng.integers(4, 14))
        col = tuple(int(c) for c in rng.integers(80, 240, size=3))
        cv2.circle(base, (cx, cy), rad, col, -1)

    sel = KeyframeSelector(min_parallax_frac=0.075, min_dt=0.25)
    sel.update_compute_budget(0.9)  # pushes min_dt > 1.0s
    assert sel.min_dt > 0.9

    ok0, _ = sel.should_accept(base, 0.0)
    assert ok0

    # Mild brightness flicker + sensor noise while stationary must NOT leak a false keyframe
    flicker = np.clip(base.astype(np.int16) + 8 + rng.integers(-4, 5, base.shape), 0, 255).astype(np.uint8)
    ok_flick, _ = sel.should_accept(flicker, 1.5)
    assert not ok_flick

    # Large rapid camera shift at dt=0.30s (< min_dt=1.03s) MUST trigger overlap burst
    sel_burst = KeyframeSelector(min_parallax_frac=0.075, min_dt=0.25)
    sel_burst.update_compute_budget(0.9)
    assert sel_burst.should_accept(base, 0.0)[0]
    big_shift = np.roll(base, shift=50, axis=1)
    ok_burst, _ = sel_burst.should_accept(big_shift, 0.30)
    assert ok_burst


def test_anchors_use_full_budget_with_static_prefix_and_fast_tail():
    submaps = [
        Submap(i, list(range(i * 5, i * 5 + 16)), np.zeros((16, 4, 4), np.float32), np.zeros((16, 3, 3), np.float32), np.ones((16, 4, 4), np.float16), np.ones((16, 4, 4), bool))
        for i in range(12)
    ]
    n_seen = submaps[-1].frame_indices[-1] + 1  # 71 frames
    step_rot = np.zeros(n_seen - 1, dtype=np.float64)
    step_tr = np.zeros(n_seen - 1, dtype=np.float64)
    # First 40 frames stationary, last 30 frames fast turns
    step_rot[40:] = 45.0
    step_tr[40:] = 0.4
    sharp = np.full(n_seen, 100.0)

    # When budget >= n_seen, every frame must be selected
    anc_all = select_motion_aware_anchors(submaps, step_rot, step_tr, sharp, max_anchors=80)
    assert anc_all == list(range(n_seen))

    # When budget < n_seen, full budget must be used without dropping collisions
    anc_64 = select_motion_aware_anchors(submaps, step_rot, step_tr, sharp, max_anchors=64)
    assert len(anc_64) == 64


def test_build_clean_pointcloud_skips_gated_scale_outlier_and_deduplicates_owner():
    from loopmap_slam.mapping import build_clean_pointcloud

    H, W = 16, 16
    K = np.array([[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def make_sm(idx, fidxs, depth_val):
        n = len(fidxs)
        c2w = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
        Ks = np.repeat(K[None], n, axis=0)
        dep = np.full((n, H, W), depth_val, dtype=np.float16)
        vm = np.ones((n, H, W), dtype=bool)
        return Submap(idx, fidxs, c2w, Ks, dep, vm)

    # 4 submaps: sm 0 is gated & 5x scale-diverged; sm 1..3 are valid at scale 1.0 & depth 1.0
    submaps = [
        make_sm(0, [0, 1, 2, 3], 1.5),
        make_sm(1, [2, 3, 4, 5], 1.0),
        make_sm(2, [4, 5, 6, 7], 1.0),
        make_sm(3, [6, 7, 8, 9], 1.0),
    ]
    poses = [
        (5.0, np.eye(3), np.zeros(3)),
        (1.0, np.eye(3), np.zeros(3)),
        (1.0, np.eye(3), np.zeros(3)),
        (1.0, np.eye(3), np.zeros(3)),
    ]
    imgs = [np.full((H, W, 3), 120, dtype=np.uint8) for _ in range(10)]
    pts, _ = build_clean_pointcloud(
        submaps, poses, imgs, submap_valid=[False, True, True, True], filter_sky=False, run_sor=False
    )
    assert len(pts) > 0
    # Gated 5x ghost at z=7.5 must be completely excluded; all points stay near z=1.0
    assert float(pts[:, 2].max()) < 1.5


def test_device_resolution_and_mlx_descriptor_extraction():
    import sys
    import types
    import torch
    from loopmap_slam.config import SlamConfig
    from loopmap_slam.device import device_label, empty_device_cache, peak_memory_gib, reset_peak_memory, resolve_device, sync_device
    from loopmap_slam.loop_closure import extract_dinov3_descriptors

    cfg = SlamConfig()
    assert cfg.device == "auto"
    assert cfg.accelerate == "auto"
    assert cfg.memory_efficient == "auto"
    assert cfg.max_anchor_patches == 84_000

    assert resolve_device("cpu") == "cpu"
    assert resolve_device("MLX") == "mlx"
    assert resolve_device("mps") == "mps"
    sync_device("cpu")
    empty_device_cache("cpu")
    reset_peak_memory("cpu")
    assert peak_memory_gib("cpu") == (0.0, 0.0)
    assert "Apple Silicon MLX" in device_label("mlx")
    assert "Apple Silicon MPS" in device_label("mps")

    # Mock Apple Silicon MLX backend to verify DINOv3 VPR descriptor extraction without mlx installed
    fake_mx = types.SimpleNamespace(
        float32=np.float32,
        array=lambda a, dtype=None: np.asarray(a, dtype=dtype or np.float32),
        mean=lambda a, axis=None: np.mean(a, axis=axis),
        maximum=np.maximum,
        linalg=types.SimpleNamespace(norm=lambda a, axis=None, keepdims=False: np.linalg.norm(a, axis=axis, keepdims=keepdims)),
        eval=lambda *args: None,
    )
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]
    fake_mlx_core = types.ModuleType("mlx.core")
    for k, v in vars(fake_mx).items():
        setattr(fake_mlx_core, k, v)

    class _FakeMLXEncoder:
        def encode_chunk(self, chunk):
            # chunk: (V, H, W, 3) -> return (V, 4, 8) deterministic embeddings
            v = chunk.shape[0]
            out = np.arange(1, v * 4 * 8 + 1, dtype=np.float32).reshape(v, 4, 8)
            return out

    fake_mapper = types.SimpleNamespace(image_encoder=_FakeMLXEncoder())
    prev_mlx = sys.modules.get("mlx")
    prev_core = sys.modules.get("mlx.core")
    sys.modules["mlx"] = fake_mlx_pkg
    sys.modules["mlx.core"] = fake_mlx_core
    try:
        imgs = torch.zeros((3, 3, 32, 32), dtype=torch.float32)
        descs = extract_dinov3_descriptors(fake_mapper, imgs, "mlx")
        assert descs.shape == (3, 8)
        assert np.allclose(np.linalg.norm(descs, axis=1), 1.0, atol=1e-5)
    finally:
        if prev_mlx is None:
            sys.modules.pop("mlx", None)
        else:
            sys.modules["mlx"] = prev_mlx
        if prev_core is None:
            sys.modules.pop("mlx.core", None)
        else:
            sys.modules["mlx.core"] = prev_core
