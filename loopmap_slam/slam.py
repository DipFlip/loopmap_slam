"""Streaming Hierarchical Motion-Aware Interlaced LoopMap-SLAM engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from loopmap.inference import LoopMapper, inference_size_hw
from loopmap.models.memory_efficient_inference import MemoryEfficientInference

from loopmap_slam.alignment import (
    Submap,
    align_submap_to_anchor_consensus,
    align_submaps_dense,
    compute_valid_depth_mask,
)
from loopmap_slam.anchors import check_anchor_odom_consistency, select_motion_aware_anchors
from loopmap_slam.config import SlamConfig
from loopmap_slam.filtering import compute_sharpness, is_valid_frame
from loopmap_slam.mapping import build_clean_pointcloud, write_ply_binary
from loopmap_slam.pose_graph import optimize_anchor_backed_graph
from loopmap_slam.sim3 import Sim3, rot_angle_deg, sim3_compose, stitch_global_poses


@dataclass
class SlamUpdate:
    """Returned whenever a new submap or global interlaced anchor update completes."""

    submap_idx: int
    anchor_updated: bool
    num_frames: int
    latest_c2w: np.ndarray  # (4, 4) latest accepted keyframe pose in SLAM world frame
    snapped_gaps: int = 0
    gated_submaps: int = 0


def _preprocess_rgb(rgb_u8: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    """Match LoopMap's exact PIL bicubic resize and [0, 1] CHW tensor convention."""
    pil = Image.fromarray(rgb_u8).resize((size_hw[1], size_hw[0]), Image.Resampling.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class InterlacedLoopMapSLAM:
    """Strictly causal streaming monocular SLAM backed by LoopMap.

    Feed RGB frames via :meth:`add_frame` (from a live ROS 2 topic, video, or directory)
    and call :meth:`finish` at end of sequence to flush any trailing frames and perform
    a final interlaced global anchor pass.
    """

    def __init__(self, config: SlamConfig | None = None, mapper: LoopMapper | None = None):
        self.cfg = config or SlamConfig()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        if mapper is not None:
            self.mapper = mapper
        else:
            ckpt = Path(self.cfg.checkpoint)
            if ckpt.is_file():
                self.mapper = LoopMapper.from_checkpoint(ckpt, device=self.cfg.device)
            else:
                self.mapper = LoopMapper.from_pretrained(self.cfg.checkpoint, device=self.cfg.device)

        self.mapper.model.memory_efficient_inference = MemoryEfficientInference(
            chunk_tokens=self.cfg.chunk_tokens,
            host_offload_above_patches=self.cfg.host_offload_above_patches,
        )
        self._warmed_up = False

        # Image grids initialized from first valid frame
        self.submap_hw: tuple[int, int] | None = None
        self.anchor_hw: tuple[int, int] | None = None

        # Accepted keyframe storage
        self.timestamps: list[float] = []
        self.submap_tensors: list[torch.Tensor] = []  # (3, H_s, W_s) CPU float32
        self.anchor_tensors: list[torch.Tensor] = []  # (3, H_a, W_a) CPU float32
        self.sharpness: list[float] = []
        self.rejected_frames: int = 0

        # Streaming submap & graph state
        self.submaps: list[Submap] = []
        self.odom_poses: list[Sim3] = []
        self.odom_edges: list[tuple[int, int, Sim3, float]] = []
        self.global_poses: list[Sim3] = []
        self.last_anchor_poses: list[Sim3 | None] = []
        self._next_window_start: int = 0

        # Causal per-step motion accumulators (indexed by frame i -> i+1)
        self._step_rot_sum: list[float] = []
        self._step_tr_sum: list[float] = []
        self._step_cnt: list[float] = []

        # Telemetry
        self.t_submaps: float = 0.0
        self.t_anchors: float = 0.0
        self.t_align: float = 0.0
        self.t_opt: float = 0.0
        self.anchor_updates: int = 0
        self.anchor_repairs: int = 0
        self.final_anchor_count: int = 0
        self.last_snapped_gaps: int = 0
        self.last_gated_submaps: int = 0

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    def add_frame(self, rgb_u8: np.ndarray, timestamp: float, *, filter_frame: bool | None = None) -> SlamUpdate | None:
        """Ingest one RGB uint8 frame. Returns a :class:`SlamUpdate` when a submap completes."""
        do_filter = self.cfg.filter_bad_frames if filter_frame is None else filter_frame
        if do_filter:
            ok, _, sharp = is_valid_frame(
                rgb_u8,
                min_channel_std=self.cfg.min_channel_std,
                max_green_frac=self.cfg.max_green_frac,
                min_laplacian_var=self.cfg.min_laplacian_var,
            )
            if not ok:
                self.rejected_frames += 1
                return None
        else:
            sharp = compute_sharpness(rgb_u8)

        if self.submap_hw is None:
            H, W = rgb_u8.shape[:2]
            self.submap_hw = inference_size_hw(H, W, long_side=self.cfg.long_side)
            self.anchor_hw = inference_size_hw(H, W, long_side=self.cfg.anchor_long_side)

        t_sub = _preprocess_rgb(rgb_u8, self.submap_hw)
        t_anc = t_sub if self.anchor_hw == self.submap_hw else _preprocess_rgb(rgb_u8, self.anchor_hw)

        self.timestamps.append(float(timestamp))
        self.submap_tensors.append(t_sub)
        self.anchor_tensors.append(t_anc)
        self.sharpness.append(float(sharp))

        if len(self.timestamps) > 1:
            self._step_rot_sum.append(0.0)
            self._step_tr_sum.append(0.0)
            self._step_cnt.append(0.0)

        # Trigger local submap solve once W frames are available from _next_window_start
        if self.num_frames - self._next_window_start >= self.cfg.window:
            fidxs = list(range(self._next_window_start, self._next_window_start + self.cfg.window))
            self._next_window_start += self.cfg.window - self.cfg.overlap
            return self._process_window(fidxs, force_anchor=False)
        return None

    def finish(self) -> SlamUpdate | None:
        """Flush trailing buffered frames into a final submap and run a final interlaced anchor pass."""
        if self.num_frames == 0:
            return None

        update: SlamUpdate | None = None
        last_covered = self.submaps[-1].frame_indices[-1] if self.submaps else -1
        if last_covered < self.num_frames - 1:
            rem = self.num_frames - self._next_window_start
            if not self.submaps:
                fidxs = list(range(0, self.num_frames))
            elif rem < max(self.cfg.overlap + 2, 10):
                start = max(0, self.num_frames - max(self.cfg.overlap + 6, 18))
                fidxs = list(range(start, self.num_frames))
            else:
                fidxs = list(range(self._next_window_start, self.num_frames))
            update = self._process_window(fidxs, force_anchor=True)
        elif len(self.submaps) >= 4:
            # Ensure final global anchor pass ran on the completed mission
            update = self._run_global_anchor_update()
        return update

    def _ensure_warmup(self) -> None:
        if self._warmed_up or self.num_frames == 0:
            return
        n_w = min(8, self.num_frames)
        batch = torch.stack(self.submap_tensors[:n_w])
        with torch.no_grad():
            _ = self.mapper.loop(batch, max_steps=1, decode_steps=[1], adaptive_stopping=False)
            if self.cfg.device.startswith("cuda"):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
        self._warmed_up = True

    def _process_window(self, fidxs: list[int], *, force_anchor: bool) -> SlamUpdate:
        self._ensure_warmup()
        m = len(self.submaps)

        # 1. Local overlapping submap inference
        t0 = time.time()
        batch = torch.stack([self.submap_tensors[i] for i in fidxs])
        with torch.no_grad():
            looped = self.mapper.loop(
                batch,
                max_steps=self.cfg.k_submap,
                decode_steps=[self.cfg.k_submap],
                adaptive_stopping=False,
            )
            if self.cfg.device.startswith("cuda"):
                torch.cuda.synchronize()
        self.t_submaps += time.time() - t0

        rec = looped.primary
        dep_m = rec.depth.cpu().numpy()
        c2w_m = rec.camera_to_world.cpu().numpy()
        sm = Submap(
            idx=m,
            frame_indices=fidxs,
            c2w=c2w_m,
            intrinsics=rec.intrinsics.cpu().numpy(),
            depth=dep_m,
            points=rec.points.cpu().numpy(),
            valid_mask=compute_valid_depth_mask(dep_m),
        )
        self.submaps.append(sm)

        # Accumulate causal per-step motion for motion-aware anchor placement
        valid_d = dep_m[np.isfinite(dep_m) & (dep_m > 1e-3)]
        med_z = float(np.median(valid_d)) if valid_d.size else 1.0
        for k in range(len(fidxs) - 1):
            gi = fidxs[k]
            if gi < len(self._step_rot_sum):
                self._step_rot_sum[gi] += rot_angle_deg(c2w_m[k, :3, :3], c2w_m[k + 1, :3, :3])
                self._step_tr_sum[gi] += float(np.linalg.norm(c2w_m[k + 1, :3, 3] - c2w_m[k, :3, 3])) / max(med_z, 1e-3)
                self._step_cnt[gi] += 1.0

        # 2. Sequential dense overlapping-pixel odometry edge
        if m == 0:
            self.odom_poses.append((1.0, np.eye(3), np.zeros(3)))
            self.global_poses.append((1.0, np.eye(3), np.zeros(3)))
        else:
            ta0 = time.time()
            prev = self.submaps[m - 1]
            prev_map = {gi: li for li, gi in enumerate(prev.frame_indices)}
            shared = [(prev_map[gi], li) for li, gi in enumerate(fidxs) if gi in prev_map]
            T_prev_curr, rel_err, _ = align_submaps_dense(prev, sm, shared, seed=100 + m)
            odom_w = float(np.clip(0.025 / max(rel_err, 0.012), 0.6, 2.2))
            self.odom_edges.append((m - 1, m, T_prev_curr, odom_w))
            self.odom_poses.append(sim3_compose(self.odom_poses[m - 1], T_prev_curr))
            self.global_poses.append(sim3_compose(self.global_poses[m - 1], T_prev_curr))
            self.t_align += time.time() - ta0

        # 3. Periodic motion-aware interlaced global anchor update
        should_anchor = force_anchor or ((m + 1) % self.cfg.anchor_every == 0)
        if should_anchor and len(self.submaps) >= 4:
            return self._run_global_anchor_update()

        return SlamUpdate(
            submap_idx=m,
            anchor_updated=False,
            num_frames=self.num_frames,
            latest_c2w=self._latest_pose_in_world(),
        )

    def _solve_and_align_anchors(self, anc_fidxs: list[int]):
        tg0 = time.time()
        batch = torch.stack([self.anchor_tensors[i] for i in anc_fidxs])
        with torch.no_grad():
            anc_loop = self.mapper.loop(
                batch,
                max_steps=self.cfg.k_anchor,
                decode_steps=[self.cfg.k_anchor],
                adaptive_stopping=False,
            )
            if self.cfg.device.startswith("cuda"):
                torch.cuda.synchronize()
        anc_rec = anc_loop.primary
        anc_c2w = anc_rec.camera_to_world.cpu().numpy()
        anc_K = anc_rec.intrinsics.cpu().numpy()
        anc_dep = anc_rec.depth.cpu().numpy()
        anc_pts = anc_rec.points.cpu().numpy()

        H_s, W_s = self.submaps[-1].depth.shape[1], self.submaps[-1].depth.shape[2]
        H_a, W_a = anc_dep.shape[1], anc_dep.shape[2]
        if (H_a, W_a) != (H_s, W_s):
            anc_dep_rs = np.empty((len(anc_fidxs), H_s, W_s), dtype=np.float32)
            anc_pts_rs = np.empty((len(anc_fidxs), H_s, W_s, 3), dtype=np.float32)
            for k in range(len(anc_fidxs)):
                anc_dep_rs[k] = cv2.resize(anc_dep[k], (W_s, H_s), interpolation=cv2.INTER_LINEAR)
                for ch in range(3):
                    anc_pts_rs[k, :, :, ch] = cv2.resize(anc_pts[k, :, :, ch], (W_s, H_s), interpolation=cv2.INTER_LINEAR)
            anc_dep, anc_pts = anc_dep_rs, anc_pts_rs

        anc_sm = Submap(-1, anc_fidxs, anc_c2w, anc_K, anc_dep, anc_pts, compute_valid_depth_mask(anc_dep))
        self.t_anchors += time.time() - tg0

        anc_map = {gi: ai for ai, gi in enumerate(anc_fidxs)}
        a_poses: list[Sim3 | None] = []
        a_weights: list[float] = []
        a_rel_errs: list[float] = []
        a_rot_errs: list[float] = []

        for sm_i in self.submaps:
            pairs = [(anc_map[gi], li) for li, gi in enumerate(sm_i.frame_indices) if gi in anc_map]
            if pairs:
                T_G_i, rel_e, rot_e, n_inl = align_submap_to_anchor_consensus(
                    anc_sm, sm_i, pairs, pts_per_frame=450, seed=500 + sm_i.idx
                )
                a_poses.append(T_G_i)
                a_rel_errs.append(rel_e)
                a_rot_errs.append(rot_e)
                w = float(np.clip(0.03 / max(rel_e, 0.015), 0.3, 2.0))
                if n_inl < 2:
                    w *= 0.5
                a_weights.append(w)
            else:
                a_poses.append(None)
                a_rel_errs.append(1.0)
                a_rot_errs.append(180.0)
                a_weights.append(0.0)
        return a_poses, a_weights, a_rel_errs, a_rot_errs

    def _run_global_anchor_update(self) -> SlamUpdate:
        cnt = np.maximum(np.asarray(self._step_cnt, dtype=np.float64), 1.0)
        step_rot = np.asarray(self._step_rot_sum, dtype=np.float64) / cnt
        step_tr = np.asarray(self._step_tr_sum, dtype=np.float64) / cnt
        sharp_arr = np.asarray(self.sharpness, dtype=np.float64)

        anc_fidxs = select_motion_aware_anchors(
            self.submaps, step_rot, step_tr, sharp_arr, max_anchors=self.cfg.max_anchors
        )
        a_poses, a_weights, a_rel_errs, a_rot_errs = self._solve_and_align_anchors(anc_fidxs)
        self.anchor_updates += 1

        snapped_gaps, valid_mask = check_anchor_odom_consistency(a_poses, a_rel_errs, a_rot_errs, self.odom_edges)

        # Self-supervised gap repair: insert bridging frames across snapped transitions and re-solve once
        if self.cfg.enable_gap_repair and snapped_gaps:
            bridge_frames: list[int] = []
            anc_set = set(anc_fidxs)
            for gi_m, gj_m, _, _ in snapped_gaps[:3]:
                lo = self.submaps[gi_m].frame_indices[len(self.submaps[gi_m].frame_indices) // 3]
                hi = self.submaps[gj_m].frame_indices[(2 * len(self.submaps[gj_m].frame_indices)) // 3]
                for g in np.linspace(lo, hi, 4, dtype=int):
                    if int(g) not in anc_set:
                        bridge_frames.append(int(g))
            if bridge_frames:
                anc_fidxs2 = select_motion_aware_anchors(
                    self.submaps,
                    step_rot,
                    step_tr,
                    sharp_arr,
                    max_anchors=self.cfg.max_anchors,
                    extra_frames=bridge_frames,
                )
                a_poses2, a_weights2, a_rel_errs2, a_rot_errs2 = self._solve_and_align_anchors(anc_fidxs2)
                snapped_gaps2, valid_mask2 = check_anchor_odom_consistency(
                    a_poses2, a_rel_errs2, a_rot_errs2, self.odom_edges
                )
                self.anchor_repairs += 1
                if len(snapped_gaps2) <= len(snapped_gaps):
                    anc_fidxs, a_poses, a_weights, a_rel_errs, a_rot_errs, snapped_gaps, valid_mask = (
                        anc_fidxs2, a_poses2, a_weights2, a_rel_errs2, a_rot_errs2, snapped_gaps2, valid_mask2
                    )

        for idx_m, ok in enumerate(valid_mask):
            if not ok:
                a_weights[idx_m] = 0.0

        to0 = time.time()
        self.global_poses = optimize_anchor_backed_graph(
            len(self.submaps),
            a_poses,
            a_weights,
            self.odom_edges,
            w_odom=self.cfg.w_odom,
            w_anchor=self.cfg.w_anchor,
        )
        self.t_opt += time.time() - to0
        self.last_anchor_poses = a_poses
        self.final_anchor_count = len(anc_fidxs)
        self.last_snapped_gaps = len(snapped_gaps)
        self.last_gated_submaps = sum(1 for ok in valid_mask if not ok)

        return SlamUpdate(
            submap_idx=len(self.submaps) - 1,
            anchor_updated=True,
            num_frames=self.num_frames,
            latest_c2w=self._latest_pose_in_world(),
            snapped_gaps=self.last_snapped_gaps,
            gated_submaps=self.last_gated_submaps,
        )

    def _latest_pose_in_world(self) -> np.ndarray:
        sm = self.submaps[-1]
        s_m, R_m, t_m = self.global_poses[-1]
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_m @ sm.c2w[-1, :3, :3].astype(np.float64)
        c2w[:3, 3] = s_m * (R_m @ sm.c2w[-1, :3, 3].astype(np.float64)) + t_m
        return c2w

    def get_trajectory(self, mode: str = "global") -> tuple[np.ndarray, np.ndarray]:
        """Return globally stitched ``(c2w [N, 4, 4], intrinsics [N, 3, 3])``."""
        if not self.submaps:
            return np.empty((0, 4, 4), dtype=np.float64), np.empty((0, 3, 3), dtype=np.float64)
        n_cov = max(sm.frame_indices[-1] for sm in self.submaps) + 1
        if mode == "odom":
            poses = self.odom_poses
        elif mode == "direct" and self.last_anchor_poses:
            poses = [p if p is not None else self.odom_poses[i] for i, p in enumerate(self.last_anchor_poses)]
        else:
            poses = self.global_poses
        return stitch_global_poses(n_cov, self.submaps, poses)

    def get_pointcloud(
        self,
        *,
        world_sim3: Sim3 | None = None,
        max_pts: int | None = None,
        voxel_size: float | None = None,
        filter_sky: bool | None = None,
        max_depth: float | None = None,
        run_sor: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a deduplicated, outlier-cleaned XYZRGB point cloud from all submaps."""
        imgs_np = [t.numpy() for t in self.submap_tensors]
        return build_clean_pointcloud(
            self.submaps,
            self.global_poses,
            imgs_np,
            world_sim3=world_sim3,
            max_pts=self.cfg.max_map_points if max_pts is None else max_pts,
            voxel_size=self.cfg.voxel_size_m if voxel_size is None else voxel_size,
            filter_sky=self.cfg.filter_sky if filter_sky is None else filter_sky,
            max_depth=self.cfg.max_depth_scale if max_depth is None else max_depth,
            run_sor=run_sor,
        )

    def export_ply(self, out_ply: str | Path, **kwargs) -> int:
        """Export the cleaned stitched point cloud to binary PLY and return vertex count."""
        pts, cols = self.get_pointcloud(**kwargs)
        write_ply_binary(out_ply, pts, cols)
        return len(pts)
