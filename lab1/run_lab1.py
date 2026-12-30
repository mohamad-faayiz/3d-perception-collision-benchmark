#!/usr/bin/env python3
"""Lab 1 driver.

    python lab1/run_lab1.py --data data/lab1 --out results/ --part all

`--data` is the directory fetch_data.py unpacked; lab1/dataset.py documents its
layout and loads it.

Produces results/tables.md containing the representation-comparison table that
the handout calls "the centre of the report", plus manifest.json.

Part E needs B, C, and D to have run -- it compares them. Run the earlier parts
first and cache their outputs to --out.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rob498 import report                          # noqa: E402
from rob498.config import RunManifest              # noqa: E402

PARTS = ["b", "c", "d", "e"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--part", choices=[*PARTS, "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recon-threshold", type=float, default=0.05,
                    help="One threshold for C3 and D3, so the splat and "
                         "feed-forward numbers are comparable.")
    ap.add_argument("--robot-radius", type=float, default=0.15,
                    help="Part E: radius (m) of the spherical "
                         "robot, the same for every representation and the GT.")
    args = ap.parse_args()

    if not args.data.exists():
        print(f"error: {args.data} does not exist. Run fetch_data.py. Note the "
              f"ScanNet++ subset needs you to have accepted the dataset terms, "
              f"which takes time to approve.", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = RunManifest(run_name="lab1", seed=args.seed)
    manifest.add_param("recon_threshold_m", args.recon_threshold)
    manifest.add_param("robot_radius_m", args.robot_radius)

    table = report.lab1_summary_table()
    parts = PARTS if args.part == "all" else [args.part]
    completed, failed = [], []

    for part in parts:
        print(f"\n=== Part {part.upper()} " + "=" * 50)
        try:
            _run_part(part, args, manifest, table)
            completed.append(part)
        except NotImplementedError as e:
            print(f"  not implemented: {e}")
            failed.append(part)
        except Exception:
            print("  FAILED with an exception:")
            traceback.print_exc()
            failed.append(part)

    manifest.save(args.out)
    table.conditions = manifest.conditions_line() + ", eval scene 25aa952aa3 (ScanNet++ iPhone)"
    report.write_report_bundle(args.out, [table, *EXTRA_TABLES])
    print("\n" + "=" * 62)
    print(f"completed: {completed or 'none'}   outstanding: {failed or 'none'}")
    print("\nReminder: three pipelines and a PSNR table is the failure mode this "
          "lab is built around. Part E is 40 points and it asks a different "
          "question than Parts B-D do.")
    return 0


LAB1 = Path(__file__).resolve().parent
EXTRA_TABLES: list = []          # B2 / B3 / C / D tables, written next to the summary table
ROW = {"b": 0, "c": 1, "d": 2, "e": 3}


def _ensure(script: str, outputs: list[Path], extra: list[str]) -> None:
    """Run a part's script only if its cached outputs are missing (the heavy
    work -- training, the 3DGS fit, VGGT -- lives in those scripts)."""
    import subprocess

    if all(p.exists() for p in outputs):
        print(f"  using cached {', '.join(str(p) for p in outputs)}")
        return
    cmd = [sys.executable, str(LAB1 / script), *extra]
    print("  running " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def _load_json(p: Path):
    import json
    return json.loads(Path(p).read_text())


def _run_part(part, args, manifest, table) -> None:
    import json

    import numpy as np

    sys.path.insert(0, str(LAB1))
    from rob498.report import Table

    out = args.out
    if part == "b":
        import segmentation as seg
        from dataset import load_class_names

        sizes = (0.02, 0.05, 0.10)
        for v in sizes:
            _ensure("train_segmentation.py", [out / "b" / f"vox{v:.2f}" / "best.pt"],
                    ["--data", str(args.data), "--voxel", str(v), "--epochs", "100", "--out", str(out / "b"),
                     "--seed", str(args.seed)])
        classes = load_class_names(args.data)
        val = sorted((args.data / "segmentation" / "val").glob("*.npz"))
        models, logs = {}, {}
        for v in sizes:
            models[v], _ = seg.load_checkpoint(out / "b" / f"vox{v:.2f}" / "best.pt")
            logs[v] = _load_json(out / "b" / f"vox{v:.2f}" / "log.json")
        recs = seg.voxel_size_ablation(models, val, voxel_sizes=sizes)
        b2_md = seg.ablation_report(recs, classes, out_dir=out / "b")
        b5 = next(r for r in recs if r["voxel_size_m"] == 0.05)
        res = b5["result"]
        floor = classes.index("floor")
        # B3: what the Part E task needs is floor vs. everything else (ground robot)
        ok = res.gt_labels >= 0
        pb, gb = res.pred_labels[ok] != floor, res.gt_labels[ok] != floor
        task_iou = {"floor": float(((~pb) & (~gb)).sum() / ((~pb) | (~gb)).sum()),
                    "obstacle (not floor)": float((pb & gb).sum() / (pb | gb).sum())}
        freq = np.bincount(res.gt_labels[ok], minlength=len(classes))
        top10 = [int(i) for i in np.argsort(-freq)[:10]]
        rare = [int(i) for i in np.argsort(-freq)[10:] if freq[i] > 0]
        b3 = {"miou_all_100": b5["miou"], "binary_task_iou": task_iou,
              "binary_task_miou": float(np.mean(list(task_iou.values()))),
              "subset_miou_10_most_frequent": res.subset_miou(top10, len(classes)),
              "subset_miou_rest_present": res.subset_miou(rare, len(classes)),
              "10_most_frequent": [classes[i] for i in top10]}
        (out / "b" / "b3.json").write_text(json.dumps(b3, indent=1))
        best = {v: max(logs[v], key=lambda r: r["val_miou_point"]) for v in sizes}
        t = Table("Part B1/B2 -- segmentation, 20 val scenes, point-level mIoU (100 classes, xyz only, from scratch)",
                  ["voxel (m)", "val mIoU", "best epoch / 100", "train time (min)", "latency (ms/scene)", "peak GPU (MB)"])
        for r in recs:
            v = r["voxel_size_m"]
            t.add_row([v, r["miou"], best[v]["epoch"], sum(x["epoch_s"] for x in logs[v]) / 60,
                       r["inference_latency_ms"], r["peak_memory_mb"]])
        t.conditions = manifest.conditions_line() + ", 200 train / 20 val ScanNet++ scenes (lab1/splits)"
        t.notes = b2_md
        EXTRA_TABLES.append(t)
        t3 = Table("Part B3 -- mIoU versus what the task needs (5 cm model, val)", ["quantity", "IoU"])
        t3.add_row(["mIoU, all 100 classes", b3["miou_all_100"]])
        t3.add_row(["mIoU, 10 most frequent classes", b3["subset_miou_10_most_frequent"]])
        t3.add_row(["mIoU, remaining classes present", b3["subset_miou_rest_present"]])
        t3.add_row(["task IoU: floor", task_iou["floor"]])
        t3.add_row(["task IoU: obstacle (not floor)", task_iou["obstacle (not floor)"]])
        t3.conditions = t.conditions
        EXTRA_TABLES.append(t3)
        manifest.add_result("b_val_miou_5cm", b5["miou"])
        table.rows[ROW["b"]][3] = sum(x["epoch_s"] for x in logs[0.05])   # build = training (5 cm)
        print(b2_md)
        print(json.dumps(b3, indent=1))
        return

    if part == "c":
        _ensure("run_splats.py", [out / "c" / "splats.npz", out / "c" / "c1_metrics.json"],
                ["--data", str(args.data), "--out", str(out / "c"), "--seed", str(args.seed)])
        _ensure("eval_splats.py", [out / "c" / "c23_geometry.json"],
                ["--data", str(args.data), "--threshold", str(args.recon_threshold), "--out", str(out / "c")])
        c1, c23 = _load_json(out / "c" / "c1_metrics.json"), _load_json(out / "c" / "c23_geometry.json")
        t = Table("Part C -- 3DGS on the eval scene (C1: 37 held-out views; C3: vs GT mesh)",
                  ["quantity", "value"])
        for k, v in [("PSNR (dB)", c1["psnr"]), ("SSIM", c1["ssim"]), ("LPIPS (VGG)", c1["lpips_vgg"]),
                     ("Gaussians", c1["n_gaussians"]), ("fit time (s)", c1["fit_time_s"]),
                     ("peak GPU (MB)", c1["peak_gpu_mb"]), ("model memory (MB)", c1["memory_mb"]),
                     ("C2 kept Gaussians", c23["filter"]["kept"]),
                     (f"C3 precision @ {args.recon_threshold} m", c23["surface"]["precision"]),
                     (f"C3 recall @ {args.recon_threshold} m", c23["surface"]["recall"]),
                     ("C3 F-score", c23["surface"]["f_score"]),
                     ("C3 accuracy median (m)", c23["surface"]["accuracy_median"]),
                     ("C3 completeness median (m)", c23["surface"]["completeness_median"])]:
            t.add_row([k, v])
        t.conditions = (manifest.conditions_line() + f", gsplat {c1['gsplat_version']}, {c1['iterations']} iters, "
                        f"{c1['eval_resolution'][0]}x{c1['eval_resolution'][1]}, scene 25aa952aa3")
        EXTRA_TABLES.append(t)
        table.rows[ROW["c"]][3] = c1["fit_time_s"]
        manifest.add_result("c1_psnr", c1["psnr"])
        return

    if part == "d":
        _ensure("run_vggt.py", [out / "d" / "d_main.json", out / "d" / "vggt_main.npz"],
                ["--data", str(args.data), "--threshold", str(args.recon_threshold), "--out", str(out / "d")])
        d, sc = _load_json(out / "d" / "d_main.json"), _load_json(out / "d" / "d1_scaling.json")
        t = Table("Part D -- VGGT-1B, images only (no poses, no intrinsics)",
                  ["views", "forward time (s)", "peak GPU (MB)"])
        for s in sc:
            t.add_row([s["n_views"], s["wall_clock_s"] if not s["oom"] else "OOM",
                       s["peak_gpu_mb"] if not s["oom"] else "OOM"])
        t.notes = (f"Main run ({d['n_views']} views): ATE RMSE {d['d2']['ate_rmse_m']:.3f} m, rotation error "
                   f"{d['d2']['mean_rotation_error_deg']:.2f} deg, Sim(3) SCALE {d['d2']['scale_factor']:.3f}; "
                   f"D3 @ {args.recon_threshold} m: precision {d['d3']['precision']:.3f}, recall "
                   f"{d['d3']['recall']:.3f}, F {d['d3']['f_score']:.3f}, accuracy median "
                   f"{d['d3']['accuracy_median']:.3f} m, completeness median {d['d3']['completeness_median']:.3f} m.")
        t.conditions = manifest.conditions_line() + ", bf16, evenly spaced training frames, scene 25aa952aa3"
        EXTRA_TABLES.append(t)
        table.rows[ROW["d"]][3] = d["wall_clock_s"]
        manifest.add_result("d2_scale_factor", d["d2"]["scale_factor"])
        return

    if part == "e":
        rr = f"{args.robot_radius:.2f}"
        _ensure("run_part_e.py", [out / "e" / "e2_results.json"],
                ["--data", str(args.data), "--radius", rr, "--seed", str(args.seed), "--out", str(out / "e")])
        _ensure("run_e3.py", [out / "e" / "e3_results.json"],
                ["--data", str(args.data), "--radius", rr, "--threshold", str(args.recon_threshold),
                 "--out", str(out / "e")])
        import time

        import downstream as dn
        from dataset import load_eval_scene

        scene = load_eval_scene(args.data)
        D, P = scene.depths(scene.train), scene.poses(scene.train)
        t0 = time.perf_counter()
        dn.TSDFOccupancy(D, P, scene.depth_intrinsics(), voxel_size_m=0.04, robot_radius_m=args.robot_radius)
        table.rows[ROW["e"]][3] = time.perf_counter() - t0       # TSDF fusion, depth already in memory
        e2 = _load_json(out / "e" / "e2_results.json")["ground robot (floor not an obstacle)"]["rows"]
        e3 = _load_json(out / "e" / "e3_results.json")
        fid = e3[f"fidelity_f_score_at_{args.recon_threshold * 100:g}cm"]
        for key, rep in [("segmentation", "b"), ("3dgs", "c"), ("vggt", "d"), ("tsdf", "e")]:
            row = table.rows[ROW[rep]]
            row[1] = fid[key]["f_score"]
            row[2] = e2[key]["memory_mb"]
            row[4] = e2[key]["query_latency_ms"]
            row[5] = e2[key]["accuracy"]
            row[6] = e2[key]["false_negative_rate"]
        table.notes = (f"fidelity = reconstruction F-score at {args.recon_threshold} m vs the GT mesh. task metric = "
                       f"collision-classification accuracy, ground robot of radius {args.robot_radius} m, 2,000 "
                       f"configurations in observed space (seed {args.seed}). memory = what the query holds. "
                       f"build time: B = training time (5 cm, 100 epochs), C = 3DGS fit, D = VGGT forward (64 views), "
                       f"E2 = TSDF fusion of 263 depth maps (depth already loaded). Flips found: "
                       + json.dumps(e3["flips (a beats b on fidelity, loses on task)"]))
        print((out / "e" / "e2_table.md").read_text())
        return


if __name__ == "__main__":
    raise SystemExit(main())
