#!/usr/bin/env python3
"""Parts C2 + C3: extract a surface from results/c/splats.npz and score it against
the ground-truth mesh at the lab's fixed threshold.

    python lab1/eval_splats.py --data data/lab1 --splats results/c/splats.npz --threshold 0.05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                      # noqa: E402

import splatting as sp                                  # noqa: E402
from dataset import load_eval_scene                     # noqa: E402


def load_splats(path) -> sp.SplatModel:
    z = np.load(path)
    return sp.SplatModel(z["means"], z["scales"], z["rotations"], z["opacities"], z["sh_coeffs"],
                         float(z["fit_time_s"]), float(z["peak_gpu_mb"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--splats", type=Path, default=Path("results/c/splats.npz"))
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("results/c"))
    args = ap.parse_args()

    scene = load_eval_scene(args.data)
    model = load_splats(args.splats)
    gt = scene.gt_points(200_000, seed=0)
    report = sp.surface_filter_report(model)
    surf = sp.extract_surface(model)
    res = sp.evaluate_geometry(surf, gt, threshold=args.threshold)
    raw = sp.evaluate_geometry(model.means, gt, threshold=args.threshold)       # no filtering, for contrast
    out = {"threshold_m": args.threshold, "filter": report, "n_surface_points": int(len(surf)),
           "surface": {k: float(v) for k, v in vars(res).items() if np.isscalar(v)},
           "all_gaussian_means_unfiltered": {k: float(v) for k, v in vars(raw).items() if np.isscalar(v)}}
    (args.out / "c23_geometry.json").write_text(json.dumps(out, indent=1))
    np.save(args.out / "surface_points.npy", surf.astype(np.float32))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
