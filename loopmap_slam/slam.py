"""Streaming Hierarchical Motion-Aware Interlaced LoopMap-SLAM engine."""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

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
from loopmap_slam.device import empty_device_cache, reset_peak_memory, resolve_device, sync_device
from loopmap_slam.filtering import KeyframeSelector, compute_sharpness, is_valid_frame
from loopmap_slam.loop_closure import (
    extract_dinov3_descriptors,
    propose_loop_candidates,
    verify_loop_bridge,
)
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
    loop_closures_added: int = 0


def _resize_rgb_u8(rgb_u8: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    """Match LoopMap's exact PIL bicubic resize and return compact writable uint8 HWC array."""
    pil = Image.fromarray(rgb_u8).resize((size_hw[1], size_hw[0]), Image.Resampling.BICUBIC)
    return np.array(pil, dtype=np.uint8, copy=True)


def _u8_hwc_to_chw_f32(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_u8).permute(2, 0, 1).to(dtype=torch.float32).div_(255.0).contiguous()


def _scale_intrinsics(K: np.ndarray, src_hw: tuple[int, int], dst_hw: tuple[int, int]) -> np.ndarray:
    """Scale pixel-center intrinsics from src_hw -> dst_hw matching LoopMap's convention."""
    sy = dst_hw[0] / float(src_hw[0])
    sx = dst_hw[1] / float(src_hw[1])
    out = K.copy().astype(np.float32)
    out[:, 0, 0] *= sx
    out[:, 0, 1] *= sx
    out[:, 1, 1] *= sy
    out[:, 0, 2] = out[:, 0, 2] * sx + 0.5 * (sx - 1.0)
    out[:, 1, 2] = out[:, 1, 2] * sy + 0.5 * (sy - 1.0)
    return out


class InterlacedLoopMapSLAM:
    """Strictly causal streaming monocular SLAM backed by LoopMap.

    - Supports arbitrary camera aspect ratios via token-budgeted interlaced global anchors.
    - Memory-compact host caches (~8x lower CPU RAM via uint8 frames + float16 depths).
    - Optional visual-motion keyframe selection (`auto_keyframe=True`) for raw 10-60 Hz streams.
    - Automatically enables free DINOv3 VPR + 16-frame LoopMap loop bridges on long horizons
      and safely rejects shattered global anchor passes.
    """

    def __init__(self, config: SlamConfig | None = None, mapper: LoopMapper | None = None):
        self.cfg = config or SlamConfig()
        self.device = resolve_device(self.cfg.device)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if mapper is not None:
            self.mapper = mapper
        else:
            ckpt = Path(self.cfg.checkpoint)
            loader = LoopMapper.from_checkpoint if ckpt.is_file() else LoopMapper.from_pretrained
            load_target = ckpt if ckpt.is_file() else self.cfg.checkpoint
            sig = inspect.signature(loader)
            if "accelerate" in sig.parameters:
                mem_opt: str | dict[str, object] = self.cfg.memory_efficient
                if self.cfg.chunk_tokens is not None or self.cfg.host_offload_above_patches is not None:
                    mem_dict: dict[str, object] = {}
                    if self.cfg.memory_efficient != "auto":
                        mem_dict["preset"] = self.cfg.memory_efficient
                    if self.cfg.chunk_tokens is not None:
                        mem_dict["chunk_tokens"] = int(self.cfg.chunk_tokens)
                    if self.cfg.host_offload_above_patches is not None:
                        mem_dict["host_offload_above_patches"] = int(self.cfg.host_offload_above_patches)
                    mem_opt = mem_dict
                self.mapper = loader(
                    load_target,
                    device=self.device,
                    accelerate=self.cfg.accelerate,
                    memory_efficient=mem_opt,
                )
            else:
                # Backward compatibility with older upstream LoopMap releases
                self.mapper = loader(load_target, device=self.device)
                if hasattr(self.mapper, "model"):
                    self.mapper.model.memory_efficient_inference = MemoryEfficientInference(
                        chunk_tokens=self.cfg.chunk_tokens or 65536,
                        host_offload_above_patches=self.cfg.host_offload_above_patches,
                    )
                    if self.device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                        for sub in (self.mapper.model.image_encoder, self.mapper.model.aggregator):
                            for mod in sub.modules():
                                if isinstance(mod, (nn.Linear, nn.Conv2d)):
                                    mod.to(torch.bfloat16)
                        empty_device_cache(self.device)

        self._kf_lock = threading.Lock()
        self._warmed_up = False
        self.reset()

    def reset(self) -> None:
        """Clear all SLAM trajectory/map state while keeping the loaded GPU model."""
        self.submap_hw: tuple[int, int] | None = None
        self.anchor_hw: tuple[int, int] | None = None
        self._eff_max_anchors: int = self.cfg.max_anchors or 120

        self._kf_selector = (
            KeyframeSelector(
                min_parallax_frac=self.cfg.min_parallax_frac,
                min_dt=self.cfg.min_keyframe_dt,
                max_dt=self.cfg.max_keyframe_dt,
            )
            if self.cfg.auto_keyframe
            else None
        )

        # Compact keyframe caches (uint8 HWC anchor images kept globally; 512px kept only while active)
        self.timestamps: list[float] = []
        self._active_submap_u8: dict[int, np.ndarray] = {}
        self.anchor_u8: list[np.ndarray] = []
        self.sharpness: list[float] = []
        self.rejected_frames: int = 0
        self.skipped_static_frames: int = 0
        self.last_parallax: float = 0.0
        self.last_filter_reason: str = "ok"
        self.last_anchor_fidxs: list[int] = []

        # Streaming submap & graph state
        self.submaps: list[Submap] = []
        self.odom_poses: list[Sim3] = []
        self.odom_edges: list[tuple[int, int, Sim3, float]] = []
        self.loop_edges: list[tuple[int, int, Sim3, float]] = []
        self.global_poses: list[Sim3] = []
        self.last_anchor_poses: list[Sim3 | None] = []
        self._last_valid_anchor_weights: list[float] = []
        self.last_anchor_valid_mask: list[bool] = []
        self._cum_path_len: list[float] = []
        self._next_window_start: int = 0

        # Lazy DINOv3 descriptors for long-horizon loop bridges
        self._frame_descs: list[np.ndarray] = []

        # Causal per-step motion accumulators (indexed by frame i -> i+1)
        self._step_rot_sum: list[float] = []
        self._step_tr_sum: list[float] = []
        self._step_cnt: list[float] = []

        # Telemetry & per-solve durations (for steady-state pacing immune to idle/rolling solves)
        self.t_submaps: float = 0.0
        self.t_anchors: float = 0.0
        self.t_loops: float = 0.0
        self.t_align: float = 0.0
        self.t_opt: float = 0.0
        self._submap_solve_s: list[float] = []
        self._anchor_solve_s: list[float] = []
        self.anchor_updates: int = 0
        self.anchor_repairs: int = 0
        self.anchor_rejected_shattered: int = 0
        self.final_anchor_count: int = 0
        self.last_snapped_gaps: int = 0
        self.last_gated_submaps: int = 0

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    @property
    def effective_max_anchors(self) -> int:
        return self._eff_max_anchors

    @property
    def steady_sec_per_kf(self) -> float:
        """Steady-state GPU seconds per new keyframe (immune to extra rolling/idle solves)."""
        if not self._submap_solve_s:
            return 0.0
        stride = max(1, self.cfg.window - self.cfg.overlap)
        sub_s = float(np.median(self._submap_solve_s[-6:]))
        sub_per_kf = sub_s / stride
        if self._anchor_solve_s:
            anc_s = float(np.median(self._anchor_solve_s[-3:]))
            anc_per_kf = anc_s / max(1, self.cfg.anchor_every * stride)
        else:
            anc_per_kf = 0.35 * sub_per_kf
        return sub_per_kf + anc_per_kf

    def filter_frame(
        self,
        rgb_u8: np.ndarray,
        timestamp: float,
        *,
        run_quality_filter: bool | None = None,
        queue_pressure: float = 0.0,
    ) -> tuple[bool, float]:
        """Thread-safe frame quality + adaptive keyframe gate for live camera capture threads.

        Returns ``(accepted, sharpness)``.
        """
        if rgb_u8.ndim == 2:
            rgb_u8 = np.repeat(rgb_u8[:, :, None], 3, axis=2)

        do_filter = self.cfg.filter_bad_frames if run_quality_filter is None else run_quality_filter
        if do_filter:
            ok, reason, sharp = is_valid_frame(
                rgb_u8,
                min_channel_std=self.cfg.min_channel_std,
                max_green_frac=self.cfg.max_green_frac,
                min_laplacian_var=self.cfg.min_laplacian_var,
            )
            if not ok:
                with self._kf_lock:
                    self.rejected_frames += 1
                    self.last_filter_reason = reason
                    self.last_parallax = 0.0
                return False, 0.0
        else:
            sharp = compute_sharpness(rgb_u8)

        if self._kf_selector is not None:
            with self._kf_lock:
                if queue_pressure > 0.15 and self.submaps:
                    self._kf_selector.update_compute_budget(
                        self._kf_selector._ema_sec_per_kf or self.cfg.min_keyframe_dt,
                        queue_pressure=queue_pressure,
                    )
                keep_kf, parallax = self._kf_selector.should_accept(rgb_u8, timestamp)
                self.last_parallax = float(parallax)
                self.last_filter_reason = "ok" if keep_kf else "static"
                if not keep_kf:
                    self.skipped_static_frames += 1
                    return False, sharp
        else:
            with self._kf_lock:
                self.last_filter_reason = "ok"
        return True, float(sharp)

    def add_frame(
        self,
        rgb_u8: np.ndarray,
        timestamp: float,
        *,
        filter_frame: bool | None = None,
        pre_filtered_sharpness: float | None = None,
    ) -> SlamUpdate | None:
        """Ingest one RGB (or grayscale) uint8 frame. Returns :class:`SlamUpdate` when a submap completes."""
        if rgb_u8.ndim == 2:
            rgb_u8 = np.repeat(rgb_u8[:, :, None], 3, axis=2)

        if pre_filtered_sharpness is not None:
            sharp = float(pre_filtered_sharpness)
        else:
            keep, sharp = self.filter_frame(rgb_u8, timestamp, run_quality_filter=filter_frame)
            if not keep:
                return None

        if self.submap_hw is None:
            H, W = rgb_u8.shape[:2]
            self.submap_hw = inference_size_hw(H, W, long_side=self.cfg.long_side)
            self.anchor_hw = inference_size_hw(H, W, long_side=self.cfg.anchor_long_side)
            if self.cfg.max_anchors is not None:
                self._eff_max_anchors = int(self.cfg.max_anchors)
            else:
                patches_per_frame = (self.anchor_hw[0] // 16) * (self.anchor_hw[1] // 16)
                self._eff_max_anchors = int(min(400, max(48, self.cfg.max_anchor_patches // max(1, patches_per_frame))))

        gi = len(self.timestamps)
        sub_img = _resize_rgb_u8(rgb_u8, self.submap_hw)
        anc_img = sub_img if self.anchor_hw == self.submap_hw else _resize_rgb_u8(rgb_u8, self.anchor_hw)

        self.timestamps.append(float(timestamp))
        self._active_submap_u8[gi] = sub_img
        self.anchor_u8.append(anc_img)
        self.sharpness.append(float(sharp))

        if gi > 0:
            self._step_rot_sum.append(0.0)
            self._step_tr_sum.append(0.0)
            self._step_cnt.append(0.0)

        if self.num_frames - self._next_window_start >= self.cfg.window:
            fidxs = list(range(self._next_window_start, self._next_window_start + self.cfg.window))
            self._next_window_start += self.cfg.window - self.cfg.overlap
            return self._process_window(fidxs, force_anchor=False)
        return None

    def flush_window(self, *, force_anchor: bool = False) -> SlamUpdate | None:
        """Solve any currently buffered keyframes immediately while allowing capture to continue."""
        if self.num_frames < 2:
            return None
        last_covered = self.submaps[-1].frame_indices[-1] if self.submaps else -1
        if last_covered >= self.num_frames - 1:
            if force_anchor and len(self.submaps) >= 4:
                return self._run_global_anchor_update()
            return None
        if not self.submaps:
            fidxs = list(range(0, self.num_frames))
        else:
            start = max(0, min(self._next_window_start, self.num_frames - max(self.cfg.overlap + 2, 10)))
            fidxs = list(range(start, self.num_frames))
        self._next_window_start = max(0, self.num_frames - self.cfg.overlap)
        return self._process_window(fidxs, force_anchor=force_anchor)

    def run_global_anchor(self) -> SlamUpdate | None:
        """Run a global interlaced anchor pass on existing submaps without creating a new submap."""
        if len(self.submaps) < 4:
            return None
        upd = self._run_global_anchor_update()
        self._update_keyframe_pacing()
        return upd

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
            update = self._run_global_anchor_update()
        return update

    def _get_submap_tensor(self, gi: int) -> torch.Tensor:
        img = self._active_submap_u8.get(gi)
        if img is not None:
            return _u8_hwc_to_chw_f32(img)
        # Re-upsample from compact anchor cache if needed (e.g. for an older loop bridge)
        assert self.submap_hw is not None
        return _u8_hwc_to_chw_f32(_resize_rgb_u8(self.anchor_u8[gi], self.submap_hw))

    def _evict_stale_submap_images(self) -> None:
        # Keep only frames that could still be needed by the next window or trailing finish()
        keep_from = max(0, self._next_window_start - max(self.cfg.overlap + 6, 18))
        stale = [k for k in self._active_submap_u8 if k < keep_from]
        for k in stale:
            del self._active_submap_u8[k]

    def _ensure_warmup(self) -> None:
        if self._warmed_up or self.num_frames == 0:
            return
        n_w = min(8, self.num_frames)
        batch = torch.stack([self._get_submap_tensor(i) for i in range(n_w)])
        with torch.no_grad():
            _ = self.mapper.loop(batch, max_steps=1, decode_steps=[1], adaptive_stopping=False)
            sync_device(self.device)
            reset_peak_memory(self.device)
        self._warmed_up = True

    def _ensure_descriptors_upto(self, n_frames: int) -> None:
        if len(self._frame_descs) >= n_frames:
            return
        t0 = time.time()
        start = len(self._frame_descs)
        chunk = 64
        for i in range(start, n_frames, chunk):
            j = min(n_frames, i + chunk)
            batch = torch.stack([_u8_hwc_to_chw_f32(self.anchor_u8[k]) for k in range(i, j)])
            vecs = extract_dinov3_descriptors(self.mapper, batch, self.device)
            for v in vecs:
                self._frame_descs.append(v)
        self.t_loops += time.time() - t0

    def _maybe_detect_loop_bridges(self, m: int) -> int:
        if not self.cfg.enable_loop_bridges or len(self.submaps) < self.cfg.loop_bridge_min_submaps:
            return 0
        max_cov = self.submaps[m].frame_indices[-1] + 1
        self._ensure_descriptors_upto(max_cov)
        descs = np.asarray(self._frame_descs, dtype=np.float32)

        t0 = time.time()
        cands = propose_loop_candidates(
            m,
            self.submaps,
            descs,
            overlap=self.cfg.overlap,
            sim_thresh=self.cfg.loop_sim_thresh,
            max_candidates=self.cfg.max_loops_per_submap,
        )
        added = 0
        for _, j, gi_curr, gi_old in cands:
            path_dist = abs(self._cum_path_len[m] - self._cum_path_len[j])
            res = verify_loop_bridge(
                self.mapper,
                self._get_submap_tensor,
                self.submaps[j],
                self.submaps[m],
                gi_old,
                gi_curr,
                self.global_poses[j],
                self.global_poses[m],
                path_dist,
                k_bridge=self.cfg.k_loop_bridge,
                max_cycle_pos_ratio=self.cfg.loop_cycle_pos_ratio,
                device=self.device,
            )
            if res is not None:
                T_j_m, ew = res
                self.loop_edges.append((j, m, T_j_m, ew))
                added += 1
        self.t_loops += time.time() - t0
        return added

    def _update_keyframe_pacing(self) -> None:
        if self._kf_selector is None or not self.submaps:
            return
        est_sec_per_kf = self.steady_sec_per_kf
        if est_sec_per_kf <= 0.0:
            return
        with self._kf_lock:
            self._kf_selector.update_compute_budget(est_sec_per_kf)

    def _process_window(self, fidxs: list[int], *, force_anchor: bool) -> SlamUpdate:
        self._ensure_warmup()
        m = len(self.submaps)

        # 1. Local overlapping submap inference
        t0 = time.time()
        batch = torch.stack([self._get_submap_tensor(i) for i in fidxs])
        with torch.no_grad():
            looped = self.mapper.loop(
                batch,
                max_steps=self.cfg.k_submap,
                decode_steps=[self.cfg.k_submap],
                adaptive_stopping=False,
            )
            sync_device(self.device)
        sub_dt = time.time() - t0
        self.t_submaps += sub_dt

        rec = looped.primary
        dep_m = rec.depth.cpu().numpy()
        c2w_m = rec.camera_to_world.cpu().numpy().astype(np.float32)
        sm = Submap(
            idx=m,
            frame_indices=fidxs,
            c2w=c2w_m,
            intrinsics=rec.intrinsics.cpu().numpy().astype(np.float32),
            depth=dep_m.astype(np.float16),
            valid_mask=compute_valid_depth_mask(dep_m),
        )
        self.submaps.append(sm)
        self._evict_stale_submap_images()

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
            self._cum_path_len.append(0.0)
        else:
            ta0 = time.time()
            prev = self.submaps[m - 1]
            prev_map = {gi: li for li, gi in enumerate(prev.frame_indices)}
            shared = [(prev_map[gi], li) for li, gi in enumerate(fidxs) if gi in prev_map]
            T_prev_curr, rel_err, rot_err = align_submaps_dense(prev, sm, shared, seed=100 + m)
            if (rel_err > 0.08 or rot_err > 8.0) and len(shared) >= 4:
                T_c, rel_c, rot_c, n_inl = align_submap_to_anchor_consensus(prev, sm, shared, seed=100 + m)
                if n_inl >= 2 and (rel_c < rel_err or rot_c < rot_err):
                    T_prev_curr, rel_err, rot_err = T_c, rel_c, rot_c
            odom_w = float(np.clip(0.025 / max(rel_err, 0.012), 0.15, 2.2))
            if rot_err > 12.0:
                odom_w *= 0.5
            self.odom_edges.append((m - 1, m, T_prev_curr, odom_w))
            self.odom_poses.append(sim3_compose(self.odom_poses[m - 1], T_prev_curr))
            self.global_poses.append(sim3_compose(self.global_poses[m - 1], T_prev_curr))
            step_d = float(np.linalg.norm(self.global_poses[m][2] - self.global_poses[m - 1][2]))
            self._cum_path_len.append(self._cum_path_len[-1] + step_d)
            align_dt = time.time() - ta0
            self.t_align += align_dt
            self._submap_solve_s.append(sub_dt + align_dt)
        if m == 0:
            self._submap_solve_s.append(sub_dt)

        # 3. Long-horizon DINOv3 loop bridges (only active once mission exceeds loop_bridge_min_submaps)
        n_loops = self._maybe_detect_loop_bridges(m)

        # 4. Periodic motion-aware interlaced global anchor update
        should_anchor = force_anchor or ((m + 1) % self.cfg.anchor_every == 0)
        if should_anchor and len(self.submaps) >= 4:
            upd = self._run_global_anchor_update()
            upd.loop_closures_added = n_loops
            self._update_keyframe_pacing()
            return upd

        self._update_keyframe_pacing()
        return SlamUpdate(
            submap_idx=m,
            anchor_updated=False,
            num_frames=self.num_frames,
            latest_c2w=self._latest_pose_in_world(),
            loop_closures_added=n_loops,
        )

    def _solve_and_align_anchors(self, anc_fidxs: list[int]):
        tg0 = time.time()
        batch = torch.stack([_u8_hwc_to_chw_f32(self.anchor_u8[i]) for i in anc_fidxs])
        with torch.no_grad():
            anc_loop = self.mapper.loop(
                batch,
                max_steps=self.cfg.k_anchor,
                decode_steps=[self.cfg.k_anchor],
                adaptive_stopping=False,
            )
            sync_device(self.device)
        anc_rec = anc_loop.primary
        anc_c2w = anc_rec.camera_to_world.cpu().numpy().astype(np.float32)
        anc_K = anc_rec.intrinsics.cpu().numpy().astype(np.float32)
        anc_dep = anc_rec.depth.cpu().numpy()

        H_s, W_s = self.submaps[-1].depth.shape[1], self.submaps[-1].depth.shape[2]
        H_a, W_a = anc_dep.shape[1], anc_dep.shape[2]
        if (H_a, W_a) != (H_s, W_s):
            anc_dep_rs = np.empty((len(anc_fidxs), H_s, W_s), dtype=np.float32)
            for k in range(len(anc_fidxs)):
                anc_dep_rs[k] = cv2.resize(anc_dep[k], (W_s, H_s), interpolation=cv2.INTER_LINEAR)
            anc_dep = anc_dep_rs
            anc_K = _scale_intrinsics(anc_K, (H_a, W_a), (H_s, W_s))

        anc_sm = Submap(
            idx=-1,
            frame_indices=anc_fidxs,
            c2w=anc_c2w,
            intrinsics=anc_K,
            depth=anc_dep.astype(np.float16),
            valid_mask=compute_valid_depth_mask(anc_dep),
        )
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
        t_anc_start = time.time()
        cnt = np.maximum(np.asarray(self._step_cnt, dtype=np.float64), 1.0)
        step_rot = np.asarray(self._step_rot_sum, dtype=np.float64) / cnt
        step_tr = np.asarray(self._step_tr_sum, dtype=np.float64) / cnt
        sharp_arr = np.asarray(self.sharpness, dtype=np.float64)

        anc_fidxs = select_motion_aware_anchors(
            self.submaps, step_rot, step_tr, sharp_arr, max_anchors=self._eff_max_anchors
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
                    max_anchors=self._eff_max_anchors,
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

        # Shattered-anchor safety gate: reject sparse long-horizon anchors that fragment across
        # multiple transitions, while never discarding dense anchors on short/medium runs where
        # 1-2 disagreements typically indicate a broken local odometry edge the anchor must repair.
        gap_frac = len(snapped_gaps) / max(1, len(self.odom_edges))
        anchor_coverage = len(anc_fidxs) / max(1, self.num_frames)
        shattered = (
            len(snapped_gaps) >= 3
            and gap_frac > self.cfg.max_anchor_gap_frac
            and anchor_coverage < 0.45
        )
        if shattered:
            self.anchor_rejected_shattered += 1
            use_anchors: list[Sim3 | None] = [None] * len(self.submaps)
            use_weights: list[float] = [0.0] * len(self.submaps)
        else:
            use_anchors = a_poses
            use_weights = [w if ok else 0.0 for w, ok in zip(a_weights, valid_mask)]

        to0 = time.time()
        self.global_poses = optimize_anchor_backed_graph(
            len(self.submaps),
            use_anchors,
            use_weights,
            self.odom_edges,
            loop_edges=self.loop_edges,
            init_fallback=self.global_poses,
            w_odom=self.cfg.w_odom,
            w_anchor=self.cfg.w_anchor,
            w_loop=self.cfg.w_loop,
        )
        self.t_opt += time.time() - to0
        self._anchor_solve_s.append(time.time() - t_anc_start)
        if not shattered:
            self.last_anchor_poses = a_poses
            self._last_valid_anchor_weights = use_weights
            self.last_anchor_valid_mask = list(valid_mask)
            self.last_anchor_fidxs = list(anc_fidxs)
        else:
            self.last_anchor_valid_mask = []
        self.final_anchor_count = len(anc_fidxs)
        self.last_snapped_gaps = len(snapped_gaps)
        self.last_gated_submaps = sum(1 for ok in valid_mask if not ok)

        return SlamUpdate(
            submap_idx=len(self.submaps) - 1,
            anchor_updated=not shattered,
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
            poses = [
                self.last_anchor_poses[i] if (i < len(self.last_anchor_poses) and self.last_anchor_poses[i] is not None) else self.global_poses[i]
                for i in range(len(self.submaps))
            ]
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
        if self.last_anchor_valid_mask:
            n_pad = max(0, len(self.submaps) - len(self.last_anchor_valid_mask))
            submap_valid: list[bool] | None = list(self.last_anchor_valid_mask[: len(self.submaps)]) + [True] * n_pad
        else:
            submap_valid = None
        return build_clean_pointcloud(
            self.submaps,
            self.global_poses,
            self.anchor_u8,
            world_sim3=world_sim3,
            submap_valid=submap_valid,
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
