#!/usr/bin/env python3
"""Part E: collision checking with every representation, under ONE query harness.

    python lab1/run_part_e.py --data data/lab1 --radius 0.15 --seed 0 --out results/e

E1 METRIC (defined before running). The robot is a sphere of radius r that
DRIVES ON THE FLOOR. A configuration x is in collision iff the unsigned distance
from x to the ground-truth mesh, with its FLOOR triangles removed, is <= r.
Floor triangles = all three vertices labelled "floor" in the scene's ScanNet++
semantic mesh (same vertices as mesh.ply); unlabelled triangles stay obstacles.
Configurations come from sample_task_configurations (seed, r), i.e. only from
space some training camera observed. A second definition, a FLYING robot
(every surface, floor included, is an obstacle), is reported alongside.

Representations (all built from the training views only):
  segmentation  sensor points (fused training depth) labelled by the Part B
                5 cm model; obstacles = every class except "floor" (ground robot)
                or every class (flying robot)
  3dgs          results/c/splats.npz
  vggt          results/d/vggt_main.npz, mapped to metres with its D2 Sim(3)
  tsdf          baseline, fused from the training depth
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
import feedforward as ff                                # noqa: E402
import segmentation as seg                              # noqa: E402
from dataset import load_class_names, load_eval_scene  # noqa: E402
from eval_splats import load_splats                     # noqa: E402

RAW = Path.home() / "acads/3D_PERCEPTION/scannetpp"


def floor_face_mask(scene_id: str, n_faces: int) -> np.ndarray:
    from plyfile import PlyData

    ply = PlyData.read(str(RAW / "data" / scene_id / "scans" / "mesh_aligned_0.05_semantic.ply"))
    names = (RAW / "metadata" / "semantic_classes.txt").read_text().splitlines()
    floor_id = names.index("floor")
    vlab = ply["vertex"].data["label"]
    faces = np.stack(ply["face"].data["vertex_indices"])
    if len(faces) != n_faces:
        raise ValueError("semantic mesh does not match mesh.ply")
    return (vlab[faces] == floor_id).all(1)


def table(rows: dict, title: str) -> str:
    cols = ["false_negative_rate", "false_positive_rate", "recall", "precision", "accuracy",
            "query_latency_ms", "memory_mb"]
    out = [f"### {title}", "", "| representation | FNR (missed collisions) | FPR (false alarms) | recall | "
           "precision | accuracy | latency (ms/query) | memory (MB) |", "|---|" + "---|" * len(cols)]
    for name, r in rows.items():
        out.append(f"| {name} | " + " | ".join(f"{r[c]:.4f}" if c == "query_latency_ms" else f"{r[c]:.3f}"
                                               for c in cols) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--radius", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seg-ckpt", type=Path, default=Path("results/b/vox0.05/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("results/e"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    R = args.radius

    scene = load_eval_scene(args.data)
    sid = json.loads((args.data / "eval_scene" / "provenance.json").read_text())["scannetpp_scene"]
    cache = args.out / f"test_points_seed{args.seed}_r{R:.2f}.npy"
    if cache.exists():
        pts = np.load(cache)
    else:
        pts = dn.sample_task_configurations(scene, n=args.n, seed=args.seed, robot_radius_m=R)
        np.save(cache, pts)

    # ---- E1: ground truth, two robot definitions ---------------------------- #
    v, f = scene.gt_mesh()
    floor = floor_face_mask(sid, len(f))
    gt = {"ground robot (floor not an obstacle)": dn.label_ground_truth_occupancy(pts, v, f[~floor], R),
          "flying robot (every surface)": dn.label_ground_truth_occupancy(pts, v, f, R)}

    # ---- the four representations ------------------------------------------ #
    classes = load_class_names(args.data)
    floor_cls = classes.index("floor")
    model, ck = seg.load_checkpoint(args.seg_ckpt)
    sensor_pts, _ = scene.fused_points(scene.train)
    pred = seg.predict_points(model, sensor_pts, ck["voxel_size"])
    del model

    tsdf = dn.TSDFOccupancy(scene.depths(scene.train), scene.poses(scene.train), scene.depth_intrinsics(),
                            voxel_size_m=0.04, robot_radius_m=R)
    splat_model = load_splats("results/c/splats.npz")
    splat = dn.SplatOccupancy(splat_model, robot_radius_m=R)                     # max over Gaussians
    splat_sum = dn.SplatOccupancy(splat_model, robot_radius_m=R, aggregate="sum")  # the saturating reading
    z = np.load("results/d/vggt_main.npz")
    vres = ff.FeedForwardResult(points=z["points"], poses=z["poses"], intrinsics=z["intrinsics"],
                                n_views=len(z["view_ids"]), wall_clock_s=0.0, peak_gpu_mb=0.0,
                                confidence=z["confidence"], view_ids=list(z["view_ids"]))
    vggt = dn.FeedForwardOccupancy(vres, z["sim3"], robot_radius_m=R)

    results, md = {}, []
    for (gt_name, labels), obstacles in zip(gt.items(), ([c for c in range(len(classes)) if c != floor_cls],
                                                         list(range(len(classes))))):
        segq = dn.SegmentationOccupancy(sensor_pts, pred, obstacles, robot_radius_m=R)
        rows = dn.evaluate_representations([segq, splat, splat_sum, vggt, tsdf], pts, labels)
        results[gt_name] = {"gt_occupied_frac": float(labels.mean()), "rows": rows}
        md.append(table(rows, f"{gt_name}: r = {R} m, seed {args.seed}, {len(pts)} configurations, "
                              f"{labels.mean():.1%} in collision"))

    descr = "\n".join(f"- {r['description']}" for r in results[next(iter(results))]["rows"].values())
    text = "\n\n".join(md) + "\n\nWhat each representation thresholds:\n" + descr + "\n"
    (args.out / "e2_table.md").write_text(text)
    (args.out / "e2_results.json").write_text(json.dumps(results, indent=1, default=float))
    np.save(args.out / "segmentation_pred_on_sensor_points.npy", pred.astype(np.int16))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
