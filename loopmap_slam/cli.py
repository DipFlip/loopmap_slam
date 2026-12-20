"""Command-line interface for running streaming LoopMap-SLAM on standard datasets, images, or video."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from loopmap_slam.config import SlamConfig
from loopmap_slam.device import device_label, peak_memory_gib
from loopmap_slam.io import (
    detect_input_format,
    evaluate_trajectory,
    iter_input_frames,
    iter_live_camera_frames,
    load_reference_poses,
    write_kitti_trajectory,
    write_tum_trajectory,
)
from loopmap_slam.slam import InterlacedLoopMapSLAM


def _save_plot(
    out_png: Path,
    title: str,
    rel_ts: np.ndarray,
    gt_p: np.ndarray,
    valid_mask: np.ndarray,
    ev_odom: dict,
    ev_best: dict,
    n_sub: int,
    n_anc: int,
    rt_mult: float,
    vram_gib: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), facecolor="white")
    gt_v = gt_p[valid_mask]
    ax = axes[0]
    ax.plot(gt_v[:, 0], gt_v[:, 1], "k.", ms=2.5, alpha=0.85, label="Reference GT")
    ax.plot(ev_odom["pred_p"][:, 0], ev_odom["pred_p"][:, 1], "--", color="#f97316", lw=1.3, alpha=0.75, label=f"Odom only ({ev_odom['ate_rmse_m']:.2f}m)")
    ax.plot(ev_best["pred_p"][:, 0], ev_best["pred_p"][:, 1], color="#10b981", lw=2.0, label=f"LoopMap-SLAM ({ev_best['ate_rmse_m']:.2f}m)")
    ax.set_aspect("equal")
    ax.set_title(f"Top-down XY ({n_sub} submaps, {n_anc} interlaced anchors)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(rel_ts[valid_mask], gt_v[:, 2], "k.", ms=2.2, label="Reference Z")
    ax.plot(rel_ts, ev_odom["pred_p"][:, 2], "--", color="#f97316", lw=1.2, alpha=0.75, label=f"Odom Z ({ev_odom['z_rmse_m']:.2f}m)")
    ax.plot(rel_ts, ev_best["pred_p"][:, 2], color="#10b981", lw=1.8, label=f"SLAM Z ({ev_best['z_rmse_m']:.2f}m)")
    ax.set_title("Vertical Z profile")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    ax.plot(rel_ts[valid_mask], np.linalg.norm(ev_odom["pred_p"][valid_mask] - gt_v, axis=1), "--", color="#f97316", lw=1.2, alpha=0.75, label=f"Odom med={ev_odom['ate_median_m']:.2f}m")
    ax.plot(rel_ts[valid_mask], np.linalg.norm(ev_best["pred_p"][valid_mask] - gt_v, axis=1), color="#10b981", lw=1.7, label=f"SLAM med={ev_best['ate_median_m']:.2f}m")
    ax.set_title(f"3D error ({rt_mult:.1f}x realtime, {vram_gib:.1f} GiB VRAM)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle(f"Interlaced LoopMap-SLAM — {title}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run streaming interlaced LoopMap-SLAM on datasets, video, or a live camera.")
    ap.add_argument("input", help="Dataset directory (TUM/EuRoC/KITTI/frames.csv/images), video file, or camera (/dev/video0 or 0)")
    ap.add_argument("-o", "--out", required=True, help="Output directory")
    ap.add_argument("--format", default="auto", choices=["auto", "tum", "euroc", "kitti", "frames_csv", "images", "video", "camera"])
    ap.add_argument("--checkpoint", default="facebook/loopmap", help="Local .safetensors path or HF repo ID")
    ap.add_argument("--device", default="auto", help="Accelerator: auto (default), cuda, mps, mlx, xpu, or cpu")
    ap.add_argument("--accelerate", default="auto", choices=["auto", "balanced", "sparse", "low_vram", "off"], help="LoopMap accelerated attention & fused kernel preset")
    ap.add_argument("--memory-efficient", default="auto", choices=["auto", "on", "offload", "low_vram", "off"], help="LoopMap W8A16/chunked memory preset")
    ap.add_argument("--title", default=None)
    ap.add_argument("--fps", type=float, default=0.0, help="Optional max ingest FPS (0 = all frames, pair with --auto-keyframe)")
    ap.add_argument("--duration", type=float, default=0.0, help="Live camera capture duration in seconds (0 = until Ctrl-C)")
    ap.add_argument("--ui", action="store_true", help="Launch live 3D WebUI for walking camera SLAM")
    ap.add_argument("--ui-port", type=int, default=8796, help="Port for --ui live WebUI server")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--auto-keyframe", action="store_true", help="Enable adaptive GPU-paced optical-flow keyframe selector")
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--anchor-long-side", type=int, default=384)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--k-submap", type=int, default=3)
    ap.add_argument("--k-anchor", type=int, default=6)
    ap.add_argument("--max-anchor-patches", type=int, default=84_000, help="Aspect-ratio-invariant token budget for global anchors")
    ap.add_argument("--max-anchors", type=int, default=None, help="Optional explicit anchor frame cap (overrides --max-anchor-patches)")
    ap.add_argument("--anchor-every", type=int, default=10)
    ap.add_argument("--no-loop-bridges", action="store_true", help="Disable long-horizon DINOv3 loop-closure bridges")
    ap.add_argument("--no-filter", action="store_true", help="Disable bad-frame filtering")
    ap.add_argument("--no-ply", action="store_true", help="Skip PLY point cloud export")
    ap.add_argument("--indoor", action="store_true", help="Disable sky mask & use 4cm indoor voxels")
    ap.add_argument("--drone", action="store_true", help="Use 22cm drone voxels & 95m max depth")
    ap.add_argument("--calib", default=None, help="Optional OpenCV/ROS YAML camera calibration for live undistortion")
    ap.add_argument("--ref-csv", "--ref-gt", dest="ref_gt", default=None, help="Optional GT trajectory (CSV, TUM groundtruth.txt, EuRoC CSV, or KITTI XX.txt)")
    ap.add_argument("--dt-offset", type=float, default=0.0, help="Camera timestamp offset vs --ref-gt")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    title = args.title or src.name
    fmt = detect_input_format(src) if args.format == "auto" else args.format

    # Auto-locate groundtruth.txt for TUM or state_groundtruth_estimate0 for EuRoC when --ref-gt is omitted
    ref_gt_path = Path(args.ref_gt) if args.ref_gt else None
    if ref_gt_path is None:
        if fmt == "tum" and (src / "groundtruth.txt").is_file():
            ref_gt_path = src / "groundtruth.txt"
        elif fmt == "euroc" and (src / "mav0" / "state_groundtruth_estimate0" / "data.csv").is_file():
            ref_gt_path = src / "mav0" / "state_groundtruth_estimate0" / "data.csv"

    auto_kf = args.auto_keyframe or (fmt == "camera" and args.fps <= 0.0)
    cfg = SlamConfig(
        checkpoint=args.checkpoint,
        device=args.device,
        accelerate=args.accelerate,
        memory_efficient=args.memory_efficient,
        long_side=args.long_side,
        anchor_long_side=args.anchor_long_side,
        window=args.window,
        overlap=args.overlap,
        k_submap=args.k_submap,
        k_anchor=args.k_anchor,
        max_anchor_patches=args.max_anchor_patches,
        max_anchors=args.max_anchors,
        anchor_every=args.anchor_every,
        enable_loop_bridges=not args.no_loop_bridges,
        filter_bad_frames=not args.no_filter,
        auto_keyframe=auto_kf,
        voxel_size_m=0.22 if args.drone else (0.04 if args.indoor else 0.06),
        filter_sky=not args.indoor,
        max_depth_scale=95.0 if args.drone else (15.0 if args.indoor else 26.0),
    )

    rectifier = None
    if args.calib:
        from loopmap_slam.calib import load_camera_rectifier

        rectifier = load_camera_rectifier(args.calib)

    if args.ui:
        if fmt != "camera":
            raise SystemExit("--ui currently requires a live camera source (e.g. /dev/video0 or 0).")
        from loopmap_slam.live_ui import run_live_camera_ui

        run_live_camera_ui(
            args.input,
            cfg,
            out_dir,
            port=args.ui_port,
            max_fps=args.fps,
            indoor=args.indoor,
            no_ply=args.no_ply,
            rectifier=rectifier,
        )
        return

    slam = InterlacedLoopMapSLAM(cfg)

    t_start = time.time()
    n_seen = 0
    if fmt == "camera":
        print(
            f"[live] Capturing from {args.input} (auto_keyframe={auto_kf}, "
            f"duration={'Ctrl-C' if args.duration <= 0 else f'{args.duration:.0f}s'})...",
            flush=True,
        )
        try:
            for rgb, ts, sharp, raw_seen in iter_live_camera_frames(
                args.input,
                max_fps=args.fps,
                duration_s=args.duration,
                filter_fn=lambda im, t, qp: slam.filter_frame(im, t, queue_pressure=qp),
                rectifier=rectifier,
            ):
                n_seen = raw_seen
                upd = slam.add_frame(rgb, ts, pre_filtered_sharpness=sharp)
                if upd is not None:
                    p = upd.latest_c2w[:3, 3]
                    tag = " +ANCHOR" if upd.anchor_updated else ""
                    print(
                        f"[live] submap {upd.submap_idx:02d}{tag} | kf={upd.num_frames} (raw={raw_seen}, skip={slam.skipped_static_frames}) "
                        f"| pos=({p[0]:+.2f}, {p[1]:+.2f}, {p[2]:+.2f}) | elapsed={time.time() - t_start:.1f}s",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("\n[live] Interrupted — flushing final map...", flush=True)
        n_seen = max(n_seen, slam.num_frames + slam.rejected_frames + slam.skipped_static_frames)
        slam.finish()
    else:
        for rgb, ts in iter_input_frames(src, fmt=fmt, fps=args.fps, stride=args.stride, rectifier=rectifier):
            n_seen += 1
            slam.add_frame(rgb, ts)
        slam.finish()
    wall_s = time.time() - t_start

    if slam.num_frames == 0:
        raise SystemExit(f"No valid frames accepted from {src} (format={fmt}, saw={n_seen})")

    peak_alloc, peak_res = peak_memory_gib(slam.device)

    stamps = np.asarray(slam.timestamps, dtype=np.float64)
    rel_ts = stamps - stamps[0]
    dur_s = float(rel_ts[-1] - rel_ts[0]) if len(rel_ts) > 1 else 0.0
    rt_mult = dur_s / max(wall_s, 1e-3)
    fps_eff = slam.num_frames / max(wall_s, 1e-3)

    c2w_global, K_out = slam.get_trajectory("global")
    c2w_odom, _ = slam.get_trajectory("odom")
    c2w_direct, _ = slam.get_trajectory("direct")

    # Always write standard TUM & KITTI trajectory files (compatible with evo_ape / evo_rpe)
    write_tum_trajectory(out_dir / "trajectory_tum.txt", stamps[: len(c2w_global)], c2w_global)
    write_kitti_trajectory(out_dir / "trajectory_kitti.txt", c2w_global)

    world_sim3 = None
    gt_c2w = None
    ev_odom = ev_direct = ev_global = None
    if ref_gt_path is not None and ref_gt_path.is_file():
        gt_p, gt_R, valid_gt = load_reference_poses(ref_gt_path, stamps[: len(c2w_global)], dt_offset=args.dt_offset)
        if int(valid_gt.sum()) >= 10:
            ev_odom = evaluate_trajectory(c2w_odom, gt_p, gt_R, valid_gt)
            ev_direct = evaluate_trajectory(c2w_direct, gt_p, gt_R, valid_gt)
            ev_global = evaluate_trajectory(c2w_global, gt_p, gt_R, valid_gt)
            world_sim3 = (ev_global["scale"], ev_global["R"], ev_global["t"])
            gt_c2w = np.zeros((len(c2w_global), 4, 4), dtype=np.float64)
            gt_c2w[:, 3, 3] = 1.0
            gt_c2w[:, :3, 3] = gt_p
            gt_c2w[:, :3, :3] = gt_R if gt_R is not None else np.eye(3)

    npz_kwargs: dict = dict(
        camera_to_world=c2w_global.astype(np.float32),
        intrinsics=K_out.astype(np.float32),
        stamps=stamps[: len(c2w_global)],
        rel_t=rel_ts[: len(c2w_global)],
        stop_step=cfg.k_anchor,
    )
    if world_sim3 is not None and gt_c2w is not None:
        npz_kwargs.update(gt_c2w=gt_c2w, sim3_s=world_sim3[0], sim3_R=world_sim3[1], sim3_t=world_sim3[2])
    else:
        npz_kwargs.update(sim3_s=1.0, sim3_R=np.eye(3), sim3_t=np.zeros(3))
    np.savez(out_dir / "keyframes_K_stop.npz", **npz_kwargs)

    n_ply = 0
    if not args.no_ply:
        n_ply = slam.export_ply(
            out_dir / "loopmap_metric_clean.ply",
            world_sim3=world_sim3,
            run_sor=not args.indoor,
        )

    print(f"\n=== [{title}] Interlaced LoopMap-SLAM ({fmt}) ===")
    print(f"  Device:  {device_label(slam.device)} | accelerate={cfg.accelerate}, memory={cfg.memory_efficient}")
    print(
        f"  Frames:  {slam.num_frames}/{n_seen} accepted "
        f"(filtered={slam.rejected_frames}, static_skip={slam.skipped_static_frames}) | "
        f"Submaps: {len(slam.submaps)} (W={cfg.window}, O={cfg.overlap})"
    )
    print(
        f"  Anchors: {slam.anchor_updates} updates (cap={slam.effective_max_anchors} @ {cfg.anchor_long_side}px, "
        f"repairs={slam.anchor_repairs}, gaps={slam.last_snapped_gaps}, gated={slam.last_gated_submaps}, "
        f"loops={len(slam.loop_edges)})"
    )
    print(
        f"  Timing:  {wall_s:.1f}s for {dur_s:.1f}s -> {rt_mult:.2f}x realtime ({fps_eff:.2f} eff FPS) | "
        f"sub={slam.t_submaps:.1f}s anc={slam.t_anchors:.1f}s loop={slam.t_loops:.1f}s opt={slam.t_opt:.2f}s"
    )
    print(f"  VRAM:    alloc={peak_alloc:.2f} GiB | reserved={peak_res:.2f} GiB | PLY: {n_ply:,} pts")

    def _clean(ev: dict | None):
        if ev is None:
            return None
        return {
            k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else None)
            for k, v in ev.items()
            if k not in ("R", "t", "pred_p")
        }

    if ev_global is not None and ev_odom is not None and ev_direct is not None and gt_c2w is not None:
        print(f"  Odom:    ATE={ev_odom['ate_rmse_m']:.3f}m (med={ev_odom['ate_median_m']:.3f}m) | Z={ev_odom['z_rmse_m']:.3f}m")
        print(f"  Direct:  ATE={ev_direct['ate_rmse_m']:.3f}m (med={ev_direct['ate_median_m']:.3f}m) | Z={ev_direct['z_rmse_m']:.3f}m")
        rot_str = f" | Rot={ev_global['rot_median_deg']:.2f} deg" if ev_global["rot_median_deg"] is not None else ""
        print(
            f"  Joint:   ATE={ev_global['ate_rmse_m']:.3f}m (med={ev_global['ate_median_m']:.3f}m, "
            f"p90={ev_global['ate_p90_m']:.3f}m) | Z={ev_global['z_rmse_m']:.3f}m{rot_str} | Init20={ev_global['ate_init20_m']:.2f}m"
        )
        _save_plot(
            out_dir / "comparison.png",
            title,
            rel_ts[: len(c2w_global)],
            gt_c2w[:, :3, 3],
            valid_gt,
            ev_odom,
            ev_global,
            len(slam.submaps),
            slam.final_anchor_count,
            rt_mult,
            peak_alloc,
        )

    results = {
        "title": title,
        "format": fmt,
        "data_dir": str(src),
        "ref_csv": str(ref_gt_path) if ref_gt_path else None,
        "streaming_slam": True,
        "interlaced_slam": True,
        "device": slam.device,
        "accelerate": cfg.accelerate,
        "memory_efficient": cfg.memory_efficient,
        "num_frames": slam.num_frames,
        "input_frames": n_seen,
        "rejected_frames": slam.rejected_frames,
        "skipped_static_frames": slam.skipped_static_frames,
        "duration_s": round(dur_s, 2),
        "inference_hw": list(slam.submap_hw) if slam.submap_hw else None,
        "anchor_long_side": cfg.anchor_long_side,
        "stop_step": cfg.k_anchor,
        "num_submaps": len(slam.submaps),
        "anchor_updates": slam.anchor_updates,
        "anchor_repairs": slam.anchor_repairs,
        "loop_closures": len(slam.loop_edges),
        "final_anchor_count": slam.final_anchor_count,
        "inference_s": round(wall_s, 2),
        "realtime_factor": round(rt_mult, 2),
        "effective_fps": round(fps_eff, 2),
        "timing_breakdown_s": {
            "submaps": round(slam.t_submaps, 2),
            "interlaced_anchors": round(slam.t_anchors, 2),
            "loop_bridges": round(slam.t_loops, 2),
            "odom_align": round(slam.t_align, 2),
            "pose_graph_opt": round(slam.t_opt, 2),
        },
        "peak_vram_alloc_gib": round(peak_alloc, 2),
        "peak_vram_reserved_gib": round(peak_res, 2),
    }
    if ev_global is not None:
        results["ablations"] = {
            "odom_only": _clean(ev_odom),
            "interlaced_direct": _clean(ev_direct),
            "interlaced_joint": _clean(ev_global),
        }
        results["passes"] = {str(cfg.k_anchor): _clean(ev_global)}

    (out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
