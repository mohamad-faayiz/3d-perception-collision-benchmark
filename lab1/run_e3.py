#!/usr/bin/env python3
"""Part E3: does geometric fidelity rank the representations the way the task does?

    python lab1/run_e3.py --data data/lab1 --out results/e

Fidelity = reconstruction F-score at the lab threshold (5 cm) against the GT mesh,
computed the same way for all four representations:
  segmentation  the sensor points it labels (fused training depth)
  3dgs          C2 surface points (results/c/surface_points.npy)
  vggt          D3 aligned points
  tsdf          centres of observed voxels with |sdf| < half a voxel
Task = collision-classification accuracy and (1 - FNR), ground-robot definition,
from results/e/e2_results.json. find_ranking_flip lists every pair where the
representation with the better fidelity is worse at the task.

Also diagnoses the 3DGS false alarms: for each false-positive configuration,
the Gaussian with the largest kernel value there, and how far that Gaussian's
centre is from the GT surface (a floater is far from every surface).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                      # noqa: E402

import downstream as dn                                 # noqa: E402
from dataset import load_eval_scene                     # noqa: E402
from eval_splats import load_splats                     # noqa: E402
from rob498.metrics import accuracy_completeness        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out", type=Path, default=Path("results/e"))
    args = ap.parse_args()
    R, thr = args.radius, args.threshold

    scene = load_eval_scene(args.data)
    gt_pts = scene.gt_points(200_000, seed=0)

    sensor, _ = scene.fused_points(scene.train)
    tsdf = dn.TSDFOccupancy(scene.depths(scene.train), scene.poses(scene.train), scene.depth_intrinsics(),
                            voxel_size_m=0.04, robot_radius_m=R)
    ix = np.argwhere((tsdf.weight > 0) & (np.abs(tsdf.sdf) < tsdf.voxel_size_m / 2))
    tsdf_pts = tsdf.origin + (ix + 0.5) * tsdf.voxel_size_m
    vg = np.load("results/d/vggt_main.npz")["points_world"]
    surf = np.load("results/c/surface_points.npy")
    clouds = {"segmentation": sensor, "3dgs": surf, "vggt": vg, "tsdf": tsdf_pts}
    fid = {}
    for k, pts in clouds.items():
        r = accuracy_completeness(np.asarray(pts, float), gt_pts, threshold=thr)
        fid[k] = {"f_score": r.f_score, "precision": r.precision, "recall": r.recall,
                  "accuracy_median_m": r.accuracy_median, "completeness_median_m": r.completeness_median,
                  "n_points": int(len(pts))}

    e2 = json.load(open(args.out / "e2_results.json"))
    rows = e2["ground robot (floor not an obstacle)"]["rows"]
    task_acc = {k: rows[k]["accuracy"] for k in clouds}
    task_safe = {k: 1.0 - rows[k]["false_negative_rate"] for k in clouds}
    f = {k: v["f_score"] for k, v in fid.items()}
    flips = {"accuracy": dn.find_ranking_flip(f, task_acc), "1-FNR": dn.find_ranking_flip(f, task_safe)}

    # ---- 3DGS false alarms: what triggers them? ----------------------------- #
    pts = np.load(sorted(args.out.glob("test_points_seed*_r%.2f.npy" % R))[0])
    from plyfile import PlyData  # noqa: F401  (only to fail early if missing)
    import open3d as o3d
    import torch

    model = load_splats("results/c/splats.npz")
    q = dn.SplatOccupancy(model, robot_radius_m=R)
    v, fc = scene.gt_mesh()
    gt_any = dn.label_ground_truth_occupancy(pts, v, fc, R)
    fp = q.is_occupied(pts) & ~gt_any                    # alarm where even the floor is > r away
    trig = []
    p = torch.from_numpy(pts[fp].astype(np.float32)).to(q.device)
    with torch.no_grad():
        for s in range(0, len(p), q.chunk):
            d = p[s:s + q.chunk, None, :] - q.means[None]
            qq = (q.icov[:, 0] * d[..., 0] ** 2 + q.icov[:, 1] * d[..., 1] ** 2 + q.icov[:, 2] * d[..., 2] ** 2
                  + q.icov[:, 3] * d[..., 0] * d[..., 1] + q.icov[:, 4] * d[..., 0] * d[..., 2]
                  + q.icov[:, 5] * d[..., 1] * d[..., 2])
            trig.append((q.alpha * torch.exp(-0.5 * qq)).argmax(1).cpu().numpy())
    trig = np.concatenate(trig) if trig else np.zeros(0, int)
    centres = q.means.cpu().numpy()[trig]
    scn = dn._raycasting_scene(v, fc)
    dist = scn.compute_distance(o3d.core.Tensor(centres.astype(np.float32))).numpy()
    # how many kept Gaussians sit far from every surface at all?
    allc = q.means.cpu().numpy()
    dall = scn.compute_distance(o3d.core.Tensor(allc)).numpy()
    diag = {"n_false_alarms_flying_def": int(fp.sum()),
            "trigger_gaussian_dist_to_surface_m_quantiles_10_50_90": np.quantile(dist, [.1, .5, .9]).tolist()
            if len(dist) else [],
            "frac_triggers_more_than_r_from_surface": float((dist > R).mean()) if len(dist) else 0.0,
            "frac_kept_gaussians_more_than_10cm_from_surface": float((dall > 0.10).mean()),
            "frac_kept_gaussians_more_than_r_from_surface": float((dall > R).mean())}

    out = {"fidelity_f_score_at_%gcm" % (thr * 100): fid, "task_accuracy": task_acc, "task_1_minus_fnr": task_safe,
           "flips (a beats b on fidelity, loses on task)": flips, "3dgs_false_alarm_diagnosis": diag}
    (args.out / "e3_results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
