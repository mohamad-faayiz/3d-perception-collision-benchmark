#!/usr/bin/env python3
"""Part C1: fit 3DGS on the evaluation scene's TRAINING views, score the HELD-OUT views.

    python lab1/run_splats.py --data data/lab1 --iters 30000 --out results/c

Initialisation: COLMAP SfM points of the scene (iphone/colmap/points3D.txt), kept
only if at least --min-train-obs TRAINING views observe them, so nothing about
the held-out views enters the fit. The points are cached in
<data>/eval_scene/sfm_points.npz the first time.

Writes <out>/splats.npz (the SplatModel), c1_metrics.json, and
c1_test_views.png (ground truth vs render for a few held-out views).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                     # noqa: E402

import splatting as sp                                 # noqa: E402
from dataset import load_eval_scene                    # noqa: E402

RAW = Path.home() / "acads/3D_PERCEPTION/scannetpp/data"


def read_sfm_points(colmap_dir: Path, train_names: set[str], min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP points3D observed by >= min_obs of the given training images."""
    lines = [ln for ln in (colmap_dir / "images.txt").read_text().splitlines() if not ln.startswith("#")]
    train_ids = set()
    for ln in lines[0::2]:                             # image lines alternate with keypoint lines
        f = ln.split()
        if f and Path(f[9]).stem in train_names:
            train_ids.add(int(f[0]))
    pts, cols = [], []
    for ln in (colmap_dir / "points3D.txt").read_text().splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.split()
        track = [int(x) for x in f[8::2]]             # (IMAGE_ID, POINT2D_IDX) pairs
        if sum(t in train_ids for t in track) >= min_obs:
            pts.append([float(x) for x in f[1:4]])
            cols.append([int(x) for x in f[4:7]])
    return np.asarray(pts), np.asarray(cols, np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--iters", type=int, default=30_000)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--min-train-obs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/c"))
    args = ap.parse_args()

    scene = load_eval_scene(args.data)
    es = args.data / "eval_scene"
    cache = es / "sfm_points.npz"
    if not cache.exists():
        sid = json.loads((es / "provenance.json").read_text())["scannetpp_scene"]
        p, c = read_sfm_points(RAW / sid / "iphone" / "colmap", set(scene.train), args.min_train_obs)
        np.savez(cache, points=p, colors=c, min_train_obs=args.min_train_obs)
    z = np.load(cache)
    init_p, init_c = z["points"], z["colors"]
    print(f"{len(scene.train)} train / {len(scene.test)} test views; {len(init_p):,} SfM init points", flush=True)

    train_imgs = scene.images(scene.train, dtype=np.uint8)
    model = sp.fit_splats(train_imgs, scene.poses(scene.train), scene.K, n_iterations=args.iters,
                          init_points=init_p, init_colors=init_c, downscale=args.downscale, seed=args.seed)
    del train_imgs
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "splats.npz", means=model.means, scales=model.scales, rotations=model.rotations,
             opacities=model.opacities, sh_coeffs=model.sh_coeffs, fit_time_s=model.fit_time_s,
             peak_gpu_mb=model.peak_gpu_mb)

    m = sp.novel_view_metrics(model, scene.images(scene.test, dtype=np.uint8), scene.poses(scene.test),
                              scene.K, downscale=args.downscale)
    import gsplat
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = {"psnr": m["mean_psnr"], "ssim": m["mean_ssim"], "lpips_vgg": m["mean_lpips"],
           "n_test_views": len(scene.test), "eval_resolution": m["resolution"], **model.summary(),
           "iterations": args.iters, "downscale": args.downscale, "init": f"COLMAP SfM, >= {args.min_train_obs} train obs",
           "n_init_points": int(len(init_p)), "gsplat_version": gsplat.__version__, "seed": args.seed,
           "per_view": {k: m[k] for k in ("psnr", "ssim", "lpips")}}
    (args.out / "c1_metrics.json").write_text(json.dumps(res, indent=1))

    gt, _, _ = sp._resize_views(scene.images(scene.test[:4], dtype=np.uint8), scene.K, args.downscale)
    fig, ax = plt.subplots(2, 4, figsize=(16, 6))
    for j in range(min(4, len(gt))):
        ax[0, j].imshow(gt[j]); ax[0, j].set_title(f"GT {scene.test[j]}")
        ax[1, j].imshow(m["renders"][j]); ax[1, j].set_title(f"3DGS  PSNR {m['psnr'][j]:.1f}")
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout(); fig.savefig(args.out / "c1_test_views.png", dpi=80)
    print(json.dumps({k: v for k, v in res.items() if k != "per_view"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
