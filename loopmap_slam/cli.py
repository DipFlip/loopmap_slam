"""Command-line interface for running streaming LoopMap-SLAM on images or video."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from loopmap_slam.config import SlamConfig
from loopmap_slam.sim3 import project_so3, umeyama_sim3
from loopmap_slam.slam import InterlacedLoopMapSLAM


def _load_ref_poses(ref_csv: Path, query_stamps: np.ndarray, dt_offset: float = 0.0):
    ts, pos, quats = [], [], []
    with open(ref_csv) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames or []
        kt = "timestamp_unix" if "timestamp_unix" in cols else "timestamp"
        kx = "px" if "px" in cols else "x"
        ky = "py" if "py" in cols else "y"
        kz = "pz" if "pz" in cols else "z"
        has_q = all(k in cols for k in ("qx", "qy", "qz", "qw"))
        for row in r:
            ts.append(float(row[kt]))
            pos.append([float(row[kx]), float(row[ky]), float(row[kz])])
            if has_q:
                quats.append([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])])
    ts_arr = np.asarray(ts, dtype=np.float64)
    pos_arr = np.asarray(pos, dtype=np.float64)
    keep = np.concatenate([[True], np.diff(ts_arr) > 1e-9])
    ts_arr, pos_arr = ts_arr[keep], pos_arr[keep]
    q = np.clip(query_stamps + dt_offset, ts_arr[0], ts_arr[-1])
    p_interp = np.column_stack([np.interp(q, ts_arr, pos_arr[:, k]) for k in range(3)])
    r_interp = None
    if has_q:
        q_arr = np.asarray(quats, dtype=np.float64)[keep]
        q_arr /= np.maximum(np.linalg.norm(q_arr, axis=1, keepdims=True), 1e-8)
        r_interp = Slerp(ts_arr, Rotation.from_quat(q_arr))(q).as_matrix()
    return p_interp, r_interp


def _eval_trajectory(c2w: np.ndarray, gt_p: np.ndarray, gt_R: np.ndarray | None) -> dict:
    src = c2w[:, :3, 3]
    s, R, t = umeyama_sim3(src, gt_p)
    pred = s * (src @ R.T) + t[None, :]
    diff = pred - gt_p
    errs = np.linalg.norm(diff, axis=1)
    rot_med = rot_p90 = None
    if gt_R is not None:
        R_pred = np.einsum("ij,njk->nik", R, c2w[:, :3, :3])
        R_rel = np.einsum("nji,njk->nik", gt_R, R_pred)
        R_ext = project_so3(R_rel.mean(0))
        R_diff = np.einsum("ij,njk->nik", R_ext.T, R_rel)
        tr = np.clip((np.trace(R_diff, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
        angs = np.rad2deg(np.arccos(tr))
        rot_med = float(np.median(angs))
        rot_p90 = float(np.percentile(angs, 90))
    m = max(15, int(len(src) * 0.20))
    s20, R20, t20 = umeyama_sim3(src[:m], gt_p[:m])
    ate_init20 = float(np.sqrt(np.mean(np.sum((s20 * (src @ R20.T) + t20[None, :] - gt_p) ** 2, axis=1))))
    return {
        "ate_rmse_m": float(np.sqrt(np.mean(errs ** 2))),
        "ate_median_m": float(np.median(errs)),
        "ate_p90_m": float(np.percentile(errs, 90)),
        "xy_rmse_m": float(np.sqrt(np.mean(diff[:, 0] ** 2 + diff[:, 1] ** 2))),
        "z_rmse_m": float(np.sqrt(np.mean(diff[:, 2] ** 2))),
        "rot_median_deg": rot_med,
        "rot_p90_deg": rot_p90,
        "ate_init20_m": ate_init20,
        "scale": float(s),
        "R": R,
        "t": t,
        "pred_p": pred,
    }


def _iter_input_frames(src: Path, fps: float = 2.0, stride: int = 1):
    """Yield ``(rgb_u8, timestamp_s)`` from a frames.csv directory, image folder, or video."""
    if src.is_dir():
        fcsv = src / "frames.csv"
        if fcsv.exists():
            with open(fcsv) as f:
                rows = list(csv.DictReader(f))
            for idx, r in enumerate(rows[::stride]):
                p = src / "frames" / r["filename"]
                bgr = cv2.imread(str(p))
                if bgr is not None:
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), float(r["header_stamp"])
            return
        img_dir = src / "frames" if (src / "frames").is_dir() else src
        paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        for idx, p in enumerate(paths[::stride]):
            bgr = cv2.imread(str(p))
            if bgr is not None:
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx / max(fps, 1e-3)
        return

    cap = cv2.VideoCapture(str(src))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(vid_fps / max(fps, 1e-3)))) if stride == 1 else stride
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), idx / vid_fps
        idx += 1
    cap.release()


def _save_plot(out_png: Path, title: str, rel_ts: np.ndarray, gt_p: np.ndarray, ev_odom: dict, ev_best: dict, n_sub: int, n_anc: int, rt_mult: float, vram_gib: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), facecolor="white")
    ax = axes[0]
    ax.plot(gt_p[:, 0], gt_p[:, 1], "k-", lw=2.2, alpha=0.85, label="Reference GT")
    ax.plot(ev_odom["pred_p"][:, 0], ev_odom["pred_p"][:, 1], "--", color="#f97316", lw=1.3, alpha=0.75, label=f"Odom only ({ev_odom['ate_rmse_m']:.2f}m)")
    ax.plot(ev_best["pred_p"][:, 0], ev_best["pred_p"][:, 1], color="#10b981", lw=2.0, label=f"Interlaced SLAM ({ev_best['ate_rmse_m']:.2f}m)")
    ax.set_aspect("equal")
    ax.set_title(f"Top-down XY ({n_sub} submaps, {n_anc} interlaced anchors)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    ax.plot(rel_ts, gt_p[:, 2], "k-", lw=2.0, label="Reference Z")
    ax.plot(rel_ts, ev_odom["pred_p"][:, 2], "--", color="#f97316", lw=1.2, alpha=0.75, label=f"Odom Z ({ev_odom['z_rmse_m']:.2f}m)")
    ax.plot(rel_ts, ev_best["pred_p"][:, 2], color="#10b981", lw=1.8, label=f"Interlaced Z ({ev_best['z_rmse_m']:.2f}m)")
    ax.set_title("Vertical Z profile")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Z (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[2]
    ax.plot(rel_ts, np.linalg.norm(ev_odom["pred_p"] - gt_p, axis=1), "--", color="#f97316", lw=1.2, alpha=0.75, label=f"Odom med={ev_odom['ate_median_m']:.2f}m")
    ax.plot(rel_ts, np.linalg.norm(ev_best["pred_p"] - gt_p, axis=1), color="#10b981", lw=1.7, label=f"Interlaced med={ev_best['ate_median_m']:.2f}m")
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
    ap = argparse.ArgumentParser(description="Run streaming interlaced LoopMap-SLAM on images or video.")
    ap.add_argument("input", help="Directory with frames.csv/images, or path to a video file")
    ap.add_argument("-o", "--out", required=True, help="Output directory")
    ap.add_argument("--checkpoint", default="facebook/loopmap", help="Local .safetensors path or HF repo ID")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--title", default=None)
    ap.add_argument("--fps", type=float, default=2.0, help="Target FPS when reading video or un-timestamped images")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--anchor-long-side", type=int, default=384)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--k-submap", type=int, default=3)
    ap.add_argument("--k-anchor", type=int, default=6)
    ap.add_argument("--max-anchors", type=int, default=120)
    ap.add_argument("--anchor-every", type=int, default=10)
    ap.add_argument("--no-filter", action="store_true", help="Disable bad-frame filtering")
    ap.add_argument("--indoor", action="store_true", help="Disable sky mask & use 4cm indoor voxels")
    ap.add_argument("--drone", action="store_true", help="Use 22cm drone voxels & 95m max depth")
    ap.add_argument("--ref-csv", default=None, help="Optional reference trajectory CSV for ATE evaluation")
    ap.add_argument("--dt-offset", type=float, default=0.0, help="Camera timestamp offset vs --ref-csv")
    args = ap.parse_args()

    src = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    title = args.title or src.name

    cfg = SlamConfig(
        checkpoint=args.checkpoint,
        device=args.device,
        long_side=args.long_side,
        anchor_long_side=args.anchor_long_side,
        window=args.window,
        overlap=args.overlap,
        k_submap=args.k_submap,
        k_anchor=args.k_anchor,
        max_anchors=args.max_anchors,
        anchor_every=args.anchor_every,
        filter_bad_frames=not args.no_filter,
        voxel_size_m=0.22 if args.drone else (0.04 if args.indoor else 0.06),
        filter_sky=not args.indoor,
        max_depth_scale=95.0 if args.drone else (15.0 if args.indoor else 26.0),
    )

    slam = InterlacedLoopMapSLAM(cfg)
    frames = list(_iter_input_frames(src, fps=args.fps, stride=args.stride))
    if not frames:
        raise SystemExit(f"No readable frames found in {src}")

    t_start = time.time()
    for rgb, ts in frames:
        slam.add_frame(rgb, ts)
    slam.finish()
    wall_s = time.time() - t_start

    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3 if cfg.device.startswith("cuda") else 0.0
    peak_res = torch.cuda.max_memory_reserved() / 1024 ** 3 if cfg.device.startswith("cuda") else 0.0

    stamps = np.asarray(slam.timestamps, dtype=np.float64)
    rel_ts = stamps - stamps[0]
    dur_s = float(rel_ts[-1] - rel_ts[0]) if len(rel_ts) > 1 else 0.0
    rt_mult = dur_s / max(wall_s, 1e-3)
    fps_eff = slam.num_frames / max(wall_s, 1e-3)

    c2w_global, K_out = slam.get_trajectory("global")
    c2w_odom, _ = slam.get_trajectory("odom")
    c2w_direct, _ = slam.get_trajectory("direct")

    world_sim3 = None
    gt_c2w = None
    ev_odom = ev_direct = ev_global = None
    if args.ref_csv:
        gt_p, gt_R = _load_ref_poses(Path(args.ref_csv), stamps, dt_offset=args.dt_offset)
        ev_odom = _eval_trajectory(c2w_odom, gt_p, gt_R)
        ev_direct = _eval_trajectory(c2w_direct, gt_p, gt_R)
        ev_global = _eval_trajectory(c2w_global, gt_p, gt_R)
        world_sim3 = (ev_global["scale"], ev_global["R"], ev_global["t"])
        gt_c2w = np.zeros((len(stamps), 4, 4), dtype=np.float64)
        gt_c2w[:, 3, 3] = 1.0
        gt_c2w[:, :3, 3] = gt_p
        gt_c2w[:, :3, :3] = gt_R if gt_R is not None else np.eye(3)

    # Save trajectory + clean PLY
    npz_kwargs: dict = dict(
        camera_to_world=c2w_global.astype(np.float32),
        intrinsics=K_out.astype(np.float32),
        stamps=stamps,
        rel_t=rel_ts,
        stop_step=cfg.k_anchor,
    )
    if world_sim3 is not None and gt_c2w is not None:
        npz_kwargs.update(gt_c2w=gt_c2w, sim3_s=world_sim3[0], sim3_R=world_sim3[1], sim3_t=world_sim3[2])
    else:
        npz_kwargs.update(sim3_s=1.0, sim3_R=np.eye(3), sim3_t=np.zeros(3))
    np.savez(out_dir / "keyframes_K_stop.npz", **npz_kwargs)

    n_ply = slam.export_ply(
        out_dir / "loopmap_metric_clean.ply",
        world_sim3=world_sim3,
        run_sor=not args.indoor,
    )

    print(f"\n=== [{title}] Interlaced LoopMap-SLAM ===")
    print(f"  Frames:  {slam.num_frames} accepted ({slam.rejected_frames} filtered) | Submaps: {len(slam.submaps)} (W={cfg.window}, O={cfg.overlap})")
    print(f"  Anchors: {slam.anchor_updates} updates (repairs={slam.anchor_repairs}, final={slam.final_anchor_count} @ {cfg.anchor_long_side}px, gaps={slam.last_snapped_gaps}, gated={slam.last_gated_submaps})")
    print(f"  Timing:  {wall_s:.1f}s for {dur_s:.1f}s -> {rt_mult:.2f}x realtime ({fps_eff:.2f} eff FPS) | sub={slam.t_submaps:.1f}s anc={slam.t_anchors:.1f}s opt={slam.t_opt:.2f}s")
    print(f"  VRAM:    alloc={peak_alloc:.2f} GiB | reserved={peak_res:.2f} GiB | PLY: {n_ply:,} pts")

    def _clean(ev: dict | None):
        if ev is None:
            return None
        return {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else None) for k, v in ev.items() if k not in ("R", "t", "pred_p")}

    if ev_global is not None and ev_odom is not None and ev_direct is not None:
        print(f"  Odom:    ATE={ev_odom['ate_rmse_m']:.3f}m (med={ev_odom['ate_median_m']:.3f}m) | Z={ev_odom['z_rmse_m']:.3f}m")
        print(f"  Direct:  ATE={ev_direct['ate_rmse_m']:.3f}m (med={ev_direct['ate_median_m']:.3f}m) | Z={ev_direct['z_rmse_m']:.3f}m | Rot={ev_direct['rot_median_deg']:.2f} deg")
        print(f"  Joint:   ATE={ev_global['ate_rmse_m']:.3f}m (med={ev_global['ate_median_m']:.3f}m, p90={ev_global['ate_p90_m']:.3f}m) | Z={ev_global['z_rmse_m']:.3f}m | Rot={ev_global['rot_median_deg']:.2f} deg | Init20={ev_global['ate_init20_m']:.2f}m")
        _save_plot(out_dir / "comparison.png", title, rel_ts, gt_c2w[:, :3, 3], ev_odom, ev_global, len(slam.submaps), slam.final_anchor_count, rt_mult, peak_alloc)

    results = {
        "title": title,
        "data_dir": str(src),
        "ref_csv": args.ref_csv,
        "streaming_slam": True,
        "interlaced_slam": True,
        "num_frames": slam.num_frames,
        "rejected_frames": slam.rejected_frames,
        "duration_s": round(dur_s, 2),
        "inference_hw": list(slam.submap_hw) if slam.submap_hw else None,
        "anchor_long_side": cfg.anchor_long_side,
        "stop_step": cfg.k_anchor,
        "num_submaps": len(slam.submaps),
        "anchor_updates": slam.anchor_updates,
        "anchor_repairs": slam.anchor_repairs,
        "final_anchor_count": slam.final_anchor_count,
        "inference_s": round(wall_s, 2),
        "realtime_factor": round(rt_mult, 2),
        "effective_fps": round(fps_eff, 2),
        "timing_breakdown_s": {
            "submaps": round(slam.t_submaps, 2),
            "interlaced_anchors": round(slam.t_anchors, 2),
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
