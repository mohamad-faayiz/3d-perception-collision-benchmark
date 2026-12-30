#!/usr/bin/env python3
"""Train the Part B segmentation model at one voxel size.

    python lab1/train_segmentation.py --data data/lab1 --voxel 0.05 --epochs 40 --out results/b

Writes <out>/vox<voxel>/{best.pt, log.json, curve.png}. best.pt holds the
weights from the epoch with the highest point-level val mIoU (early stopping).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402

import segmentation as seg                            # noqa: E402
from dataset import load_class_names                  # noqa: E402
from rob498.config import set_global_seed           # noqa: E402


def files(root: Path, split: str) -> list[Path]:
    d = root / "segmentation" / split
    return sorted([*d.glob("*.npz"), *d.glob("*.pth")])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/lab1"))
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-voxels", type=int, default=150_000)
    ap.add_argument("--max-train", type=int, default=0, help="debug: use only this many train scenes")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/b"))
    args = ap.parse_args()

    set_global_seed(args.seed)
    nc = len(load_class_names(args.data))
    tr, va = files(args.data, "train"), files(args.data, "val")
    if args.max_train:
        tr, va = tr[: args.max_train], va[:2]
    out = args.out / f"vox{args.voxel:.2f}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "data": str(args.data), "out": str(args.out),
                                                 "num_classes": nc, "n_train": len(tr), "n_val": len(va),
                                                 "gpu": torch.cuda.get_device_name()}, indent=1))
    print(f"{len(tr)} train / {len(va)} val scenes, {nc} classes, voxel {args.voxel} m", flush=True)

    train_loader = seg.make_loader(tr, args.voxel, True, args.batch, args.workers, args.max_voxels)
    val_loader = seg.make_loader(va, args.voxel, False, 1, args.workers)
    model = seg.build_model("minkowski", num_classes=nc)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters", flush=True)
    model, log = seg.train(model, train_loader, val_loader, epochs=args.epochs, num_classes=nc,
                           voxel_size=args.voxel, lr=args.lr, log_path=out / "log.json",
                           ckpt_path=out / "best.pt")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in log]
    plt.figure(figsize=(6, 4))
    plt.plot(ep, [r["train_miou_voxel"] for r in log], label="train mIoU (voxel, cropped)")
    plt.plot(ep, [r["val_miou_point"] for r in log], label="val mIoU (point)")
    b = int(np.argmax([r["val_miou_point"] for r in log]))
    plt.axvline(ep[b], ls="--", c="gray", label=f"best epoch {ep[b]}")
    plt.xlabel("epoch"); plt.ylabel("mIoU"); plt.title(f"Part B, voxel {args.voxel} m")
    plt.legend(); plt.tight_layout(); plt.savefig(out / "curve.png", dpi=120)
    print(f"best val mIoU {log[b]['val_miou_point']:.3f} at epoch {ep[b]} -> {out}/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
