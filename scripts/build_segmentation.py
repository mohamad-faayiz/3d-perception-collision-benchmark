#!/usr/bin/env python3
"""Build data/lab1/segmentation/ from ScanNet++ semantic meshes (Part B data).

    python scripts/build_segmentation.py --scannetpp ~/acads/3D_PERCEPTION/scannetpp \
        --out data/lab1

The ARC copy of ScanNet++ ships, for every scene, only
scans/mesh_aligned_0.05_semantic.ply: mesh vertices with xyz, rgb and an
integer label (-100 = unlabelled). Those labels index the FULL class list,
metadata/semantic_classes.txt, not the top-100 benchmark list, so each label is
mapped to its top-100 index by class name. Classes outside the top 100 become
-100 (ignored), as in the ScanNet++ semantic benchmark.

The rgb in these files is the class palette (one colour per label), so it leaks
the labels: Part B trains on xyz only (Piazza @84). It is stored only because
the loader expects a colour array.

Scenes come from lab1/splits/{train,val}.txt; the evaluation scene in
lab1/splits/eval_scene.txt must not appear in either.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData

REPO = Path(__file__).resolve().parents[1]
IGNORE = -100


def read_list(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def label_map(scannetpp: Path) -> tuple[np.ndarray, list[str]]:
    """Lookup table: full semantic_classes.txt index -> top-100 index, else -100."""
    full = read_list(scannetpp / "metadata" / "semantic_classes.txt")
    top = read_list(scannetpp / "metadata" / "semantic_benchmark" / "top100.txt")
    index = {name: i for i, name in enumerate(full)}
    missing = [t for t in top if t not in index]
    if missing:
        raise ValueError(f"top-100 classes not in semantic_classes.txt: {missing}")
    lut = np.full(len(full), IGNORE, dtype=np.int64)
    for i, name in enumerate(top):
        lut[index[name]] = i
    return lut, top


def convert(ply: Path, lut: np.ndarray) -> dict[str, np.ndarray]:
    v = PlyData.read(str(ply))["vertex"].data
    coord = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    color = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)
    raw = v["label"].astype(np.int64)
    if raw.max(initial=-1) >= len(lut):
        raise ValueError(f"{ply}: label {raw.max()} beyond semantic_classes.txt ({len(lut)})")
    segment = np.where(raw >= 0, lut[np.clip(raw, 0, None)], IGNORE)
    return {"coord": coord, "color": color, "segment": segment}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scannetpp", type=Path, required=True, help="root holding data/ and metadata/")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "lab1")
    ap.add_argument("--splits", type=Path, default=REPO / "lab1" / "splits")
    args = ap.parse_args()

    lut, top = label_map(args.scannetpp)
    eval_scene = read_list(args.splits / "eval_scene.txt")[0]
    seg = args.out / "segmentation"
    seg.mkdir(parents=True, exist_ok=True)
    (seg / "classes.txt").write_text("\n".join(top) + "\n")

    for split in ("train", "val"):
        ids = read_list(args.splits / f"{split}.txt")
        if eval_scene in ids:
            raise ValueError(f"evaluation scene {eval_scene} is in the {split} split")
        (seg / split).mkdir(exist_ok=True)
        for i, sid in enumerate(ids, 1):
            dst = seg / split / f"{sid}.npz"
            if dst.exists():
                continue
            arrays = convert(args.scannetpp / "data" / sid / "scans" / "mesh_aligned_0.05_semantic.ply", lut)
            np.savez(dst, **arrays)
            kept = (arrays["segment"] >= 0).mean()
            print(f"[{split} {i}/{len(ids)}] {sid}: {len(arrays['coord']):,} pts, {kept:.0%} labelled")
    print(f"done: {seg} ({len(top)} classes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
