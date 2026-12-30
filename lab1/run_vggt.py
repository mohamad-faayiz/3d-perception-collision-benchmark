#!/usr/bin/env python3
"""Part D: VGGT on the evaluation scene's TRAINING images (no poses, no intrinsics).

    python lab1/run_vggt.py --data data/lab1 --views 8 16 32 64 128 --main 64 --out results/d

D1: wall-clock and peak GPU memory for each view count (an out-of-memory is
    recorded, not fatal) -> d1_scaling.json / d1_scaling.png.
D2: Sim(3) alignment of the predicted camera centres to ground truth for the
    --main run -> ATE, rotation error, scale factor.
D3: accuracy / completeness of the aligned points at --threshold, plus the
    worst-decile points for the failure analysis.
The --main result (points, confidence, poses, sim3) is saved to vggt_main.npz
for Part E.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                     # noqa: E402
import torch                                           # noqa: E402

import feedforward as ff                               # noqa: E402
from dataset import load_eval_scene                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--views", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--main", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("results/d"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    scene = load_eval_scene(args.data)
    names = scene.train
    imgs = scene.images(names, dtype=np.uint8)
    print(f"{len(names)} training images available; GPU {torch.cuda.get_device_name()}", flush=True)

    scaling, main_res = [], None
    for n in sorted(set(args.views) | {args.main}):
        try:
            ff.run_vggt(imgs, n_views=min(n, 4), names=names)         # warm-up (kernels, allocator)
            r = ff.run_vggt(imgs, n_views=n, names=names)
            scaling.append({"n_views": n, "wall_clock_s": r.wall_clock_s, "peak_gpu_mb": r.peak_gpu_mb, "oom": False})
            print(f"  {n:4d} views: {r.wall_clock_s:6.2f} s  peak {r.peak_gpu_mb:8.0f} MB", flush=True)
            if n == args.main:
                main_res = r
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            scaling.append({"n_views": n, "wall_clock_s": None, "peak_gpu_mb": None, "oom": True})
            print(f"  {n:4d} views: OUT OF MEMORY", flush=True)
    (args.out / "d1_scaling.json").write_text(json.dumps(scaling, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = [s for s in scaling if not s["oom"]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot([s["n_views"] for s in ok], [s["wall_clock_s"] for s in ok], "o-")
    ax[0].set_xlabel("views"); ax[0].set_ylabel("forward time (s)"); ax[0].set_xscale("log", base=2)
    ax[1].plot([s["n_views"] for s in ok], [s["peak_gpu_mb"] / 1024 for s in ok], "o-")
    ax[1].axhline(torch.cuda.get_device_properties(0).total_memory / 2**30, ls="--", c="gray", label="GPU memory")
    ax[1].set_xlabel("views"); ax[1].set_ylabel("peak GPU memory (GB)"); ax[1].set_xscale("log", base=2)
    ax[1].legend()
    for s in scaling:
        if s["oom"]:
            ax[1].annotate("OOM", (s["n_views"], ax[1].get_ylim()[1] * 0.9))
    fig.suptitle(f"D1: VGGT-1B scaling ({torch.cuda.get_device_name()}, bf16)")
    fig.tight_layout(); fig.savefig(args.out / "d1_scaling.png", dpi=120)

    if main_res is None:
        print("main run failed (OOM?)"); return 1
    r = main_res
    gt_poses = scene.poses(r.view_ids)
    al = ff.align_to_ground_truth(r.poses, gt_poses)
    gt_pts = scene.gt_points(200_000, seed=0)
    geo = ff.evaluate_geometry(r, gt_pts, threshold=args.threshold, sim3=al["sim3"])
    world = ff.apply_sim3(al["sim3"], r.points)
    worst = np.argsort(-geo.dist_pred_to_gt)[: len(world) // 10]
    np.savez(args.out / "vggt_main.npz", points=r.points, points_world=world.astype(np.float32),
             confidence=r.confidence, poses=r.poses, intrinsics=r.intrinsics, sim3=al["sim3"],
             view_ids=np.array(r.view_ids), dist_pred_to_gt=geo.dist_pred_to_gt.astype(np.float32),
             worst_decile_idx=worst)
    out = {"n_views": r.n_views, "views": "evenly spaced TRAINING frames", **r.summary(),
           "memory_mb": r.memory_mb(),
           "d2": {k: (float(v) if np.isscalar(v) else np.asarray(v).tolist()) for k, v in al.items()},
           "d3": {k: float(v) for k, v in vars(geo).items() if np.isscalar(v)},
           "worst_decile_min_error_m": float(geo.dist_pred_to_gt[worst].min())}
    (args.out / "d_main.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "d2"} | {"d2": {k: v for k, v in out["d2"].items() if k != "sim3"}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
