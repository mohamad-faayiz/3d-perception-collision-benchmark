# Lab 1: commands, configurations and seeds for every run

Run everything from the repository root in the `rob498` environment (`environment.yml`; exact installed versions are in `requirements-lock.txt`). Hardware: one NVIDIA RTX 4090 (24 GB). The code is starter commit `539a1b0` plus the changes in this archive.

ScanNet++ data, trained weights and reconstructions are not included, because of their size and the dataset terms. The commands below regenerate them.

## Data

```bash
python scripts/build_segmentation.py --scannetpp <scannetpp root> --out data/lab1
python lab1/prepare_scannetpp.py eval-scene --scannetpp <root> --scene 25aa952aa3 --device iphone --out data/lab1
python scripts/check_data.py --data data/lab1
```

Splits: `lab1/splits/{train,val,eval_scene}.txt`, sampled with `random.Random(0)`.

## Runs

| part | command | seed | config and output |
|---|---|---|---|
| B1, B2 (5 cm) | `python lab1/train_segmentation.py --voxel 0.05 --epochs 100 --out results/b` | 0 (a) | `results/b/vox0.05/{config,log}.json` |
| B2 (2 cm) | `python lab1/train_segmentation.py --voxel 0.02 --epochs 100 --out results/b` | 0 (a) | `results/b/vox0.02/{config,log}.json` |
| B2 (10 cm) | `python lab1/train_segmentation.py --voxel 0.10 --epochs 100 --out results/b` | 0 (a) | `results/b/vox0.10/{config,log}.json` |
| C1 | `python lab1/run_splats.py --data data/lab1 --out results/c` | 0 | 30,000 iterations, downscale 2, min 2 training observations; `results/c/c1_metrics.json` |
| C2, C3 | `python lab1/eval_splats.py --data data/lab1 --out results/c` | 0 | threshold 0.05 m, 200k GT samples; `results/c/c23_geometry.json`, `c2_sensitivity.md` |
| D1–D3 | `python lab1/run_vggt.py --data data/lab1 --out results/d` | 0 (b) | views 8, 16, 32, 64, 128, main run 64, threshold 0.05 m; `results/d/*.json` |
| E1, E2 | `python lab1/run_part_e.py --data data/lab1 --radius 0.15 --seed 0 --out results/e` | 0 | 2,000 configurations; TSDF voxel 0.04 m, truncation 0.23 m; `results/e/e2_results.json` |
| E3 | `python lab1/run_e3.py --data data/lab1 --out results/e` | 0 (c) | radius 0.15 m, threshold 0.05 m; `results/e/e3_results.json` |
| tables | `python lab1/run_lab1.py --data data/lab1 --out results --part all` | 0 | `results/tables.md`, `results/manifest.json`; reuses cached runs |

(a) Seed 0 fixes the weight initialisation and scene order. Augmentation and crops use an unseeded NumPy generator (`lab1/segmentation.py`, `__getitem__`), and some CUDA kernels are non-deterministic, so retraining will not reproduce the mIoU exactly. Settings shared by all three runs: batch 4, lr 2e-3, crops of at most 150,000 voxels.

(b) The views are evenly spaced, not random. The seed affects only the subsampling to 2M points and the GT mesh samples.

(c) The test positions are the ones saved by E1/E2 in `results/e/test_points_seed0_r0.15.npy`. The report also quotes a few distances and opacities computed from these saved outputs by `lab1/verify_e3.py`.

The splat learning rates, loss and densification schedule are set in `fit_splats` in `lab1/splatting.py`. The C2 filter settings are the defaults of `surface_keep_mask` in the same file.

## Tests

```bash
pytest rob498/tests lab1/tests
```
