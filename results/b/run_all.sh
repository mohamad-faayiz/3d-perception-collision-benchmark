#!/usr/bin/env bash
# Part B: train at 5, 10 and 2 cm, 100 epochs each, same settings (B2 needs one model per voxel size)
cd "$(dirname "$0")/../.."
PY=/home/faayiz/miniforge3/envs/rob498/bin/python
for v in 0.05 0.10 0.02; do
  echo "=== voxel $v start $(date)"
  $PY -u lab1/train_segmentation.py --voxel $v --epochs 100 --out results/b > results/b/train_vox$v.out 2>&1 \
    || echo "voxel $v FAILED (see results/b/train_vox$v.out)"
  echo "=== voxel $v end $(date)"
done
