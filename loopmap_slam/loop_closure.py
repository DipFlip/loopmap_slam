"""Free DINOv3 visual place recognition + 16-frame LoopMap loop-closure bridges for long horizons."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from loopmap_slam.alignment import Submap, align_submaps_dense, compute_valid_depth_mask
from loopmap_slam.device import sync_device
from loopmap_slam.sim3 import Sim3, rot_angle_deg, sim3_compose, sim3_inv


def extract_dinov3_descriptors(mapper, images_chw: torch.Tensor, device: str) -> np.ndarray:
    """Extract L2-normalized global descriptors using LoopMap's already-loaded image encoder.

    Supports PyTorch backends (CUDA/ROCm/XPU/MPS/CPU) and native Apple Silicon MLX.
    """
    dev = device.strip().lower()
    if dev == "mlx" or (not hasattr(mapper, "model") and hasattr(mapper, "image_encoder")):
        import mlx.core as mx

        imgs_nhwc = np.transpose(images_chw.detach().cpu().numpy().astype(np.float32), (0, 2, 3, 1))
        toks = mapper.image_encoder.encode_chunk(mx.array(imgs_nhwc, dtype=mx.float32))
        vec = mx.mean(toks.astype(mx.float32), axis=1)
        vec = vec / mx.maximum(mx.linalg.norm(vec, axis=-1, keepdims=True), 1e-12)
        mx.eval(vec)
        return np.asarray(vec, dtype=np.float32)

    with torch.no_grad():
        x = images_chw.unsqueeze(0).to(device)
        toks = mapper.model.image_encoder(x)  # (V, P, D)
        vec = toks.float().mean(dim=1)
        vec = torch.nn.functional.normalize(vec, dim=-1)
        sync_device(device)
    return vec.cpu().numpy().astype(np.float32)


def propose_loop_candidates(
    curr_sm_idx: int,
    submaps: Sequence[Submap],
    descriptors: np.ndarray,
    *,
    overlap: int = 8,
    sim_thresh: float = 0.78,
    max_candidates: int = 2,
    min_submap_gap: int = 4,
) -> list[tuple[float, int, int, int]]:
    """Propose causal loop closure candidates ``(sim_score, old_sm_idx, curr_glob_f, old_glob_f)``."""
    if curr_sm_idx < min_submap_gap:
        return []
    curr_sm = submaps[curr_sm_idx]
    max_seen = curr_sm.frame_indices[-1] + 1
    valid_descs = descriptors[:max_seen]
    mu = valid_descs.mean(axis=0, keepdims=True)

    curr_f = curr_sm.frame_indices[overlap:] if len(curr_sm.frame_indices) > overlap else curr_sm.frame_indices
    cd = descriptors[curr_f] - mu
    cd /= np.maximum(np.linalg.norm(cd, axis=1, keepdims=True), 1e-6)

    cands: list[tuple[float, int, int, int]] = []
    for j in range(0, curr_sm_idx - min_submap_gap + 1):
        old_f = submaps[j].frame_indices
        od = descriptors[old_f] - mu
        od /= np.maximum(np.linalg.norm(od, axis=1, keepdims=True), 1e-6)
        sim = cd @ od.T
        max_s = float(sim.max())
        top2 = float(np.sort(sim.max(axis=1))[-2]) if sim.shape[0] >= 2 else max_s
        if max_s >= sim_thresh and top2 >= sim_thresh - 0.05:
            ci, oi = np.unravel_index(int(np.argmax(sim)), sim.shape)
            cands.append((max_s, j, curr_f[int(ci)], old_f[int(oi)]))

    cands.sort(reverse=True, key=lambda x: x[0])
    picked: list[tuple[float, int, int, int]] = []
    for c in cands:
        if all(abs(c[1] - p[1]) >= 3 for p in picked):
            picked.append(c)
        if len(picked) >= max_candidates:
            break
    return picked


def verify_loop_bridge(
    mapper,
    get_frame_tensor,
    sm_old: Submap,
    sm_curr: Submap,
    gi_old: int,
    gi_curr: int,
    pose_old: Sim3,
    pose_curr: Sim3,
    path_dist_between: float,
    *,
    k_bridge: int = 4,
    half_window: int = 8,
    max_rel_err: float = 0.055,
    max_rot_err_deg: float = 6.5,
    max_cycle_pos_ratio: float = 0.35,
    device: str = "cuda",
) -> tuple[Sim3, float] | None:
    """Verify a candidate loop with a fast 16-frame LoopMap bridge + online cycle-consistency gate.

    Returns ``(T_old_curr, edge_weight)`` if geometrically & topologically verified, else ``None``.
    """
    loc_m = sm_curr.frame_indices.index(gi_curr)
    loc_j = sm_old.frame_indices.index(gi_old)
    h = min(half_window, len(sm_curr.frame_indices), len(sm_old.frame_indices))
    m0 = max(0, min(len(sm_curr.frame_indices) - h, loc_m - h // 2))
    j0 = max(0, min(len(sm_old.frame_indices) - h, loc_j - h // 2))
    f_m = sm_curr.frame_indices[m0 : m0 + h]
    f_j = sm_old.frame_indices[j0 : j0 + h]
    bridge_f = f_j + f_m
    if len(set(bridge_f)) < len(bridge_f):
        return None

    batch = torch.stack([get_frame_tensor(g) for g in bridge_f])
    with torch.no_grad():
        b_loop = mapper.loop(batch, max_steps=k_bridge, decode_steps=[k_bridge], adaptive_stopping=False)
        sync_device(device)
    brec = b_loop.primary
    bdep = brec.depth.cpu().numpy()
    b_sm = Submap(
        idx=-2,
        frame_indices=bridge_f,
        c2w=brec.camera_to_world.cpu().numpy().astype(np.float32),
        intrinsics=brec.intrinsics.cpu().numpy().astype(np.float32),
        depth=bdep.astype(np.float16),
        valid_mask=compute_valid_depth_mask(bdep),
    )

    pairs_j = [(k, j0 + k) for k in range(h)]
    pairs_m = [(h + k, m0 + k) for k in range(h)]
    T_b_j, rel_j, rot_j = align_submaps_dense(b_sm, sm_old, pairs_j, pts_per_frame=350, seed=700 + sm_curr.idx)
    T_b_m, rel_m, rot_m = align_submaps_dense(b_sm, sm_curr, pairs_m, pts_per_frame=350, seed=900 + sm_curr.idx)
    if max(rel_j, rel_m) > max_rel_err or max(rot_j, rot_m) > max_rot_err_deg:
        return None

    # Relative Sim(3) from sm_curr -> sm_old
    T_j_m = sim3_compose(sim3_inv(T_b_j), T_b_m)

    # Online cycle-consistency gate against current global pose graph
    pred_curr = sim3_compose(pose_old, T_j_m)
    d_pos = float(np.linalg.norm(pred_curr[2] - pose_curr[2]))
    d_rot = rot_angle_deg(pred_curr[1], pose_curr[1])
    if path_dist_between > 1e-3 and (d_pos / path_dist_between) > max_cycle_pos_ratio:
        return None
    if d_rot > 45.0:
        return None

    w = float(np.clip(0.03 / max(rel_j, rel_m, 0.015), 0.5, 2.0))
    return T_j_m, w
