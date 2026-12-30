"""Lab 1 Part B -- Learned segmentation.  [25 pts]

B1 permits starting from released weights, and says: if you do, SAY SO and
report both fine-tuned and zero-shot numbers. Do that. A fine-tuned number
presented as if trained from scratch is the kind of thing that unravels in
office hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SegmentationResult:
    """Predictions plus everything the summary table needs."""

    pred_labels: np.ndarray            # (N,) per-point predicted class
    gt_labels: np.ndarray              # (N,) per-point ground truth, -1 = ignore
    inference_latency_ms: float
    peak_memory_mb: float
    voxel_size_m: float
    from_pretrained: bool = False      # B1: you must report this

    def metrics(self, num_classes: int) -> dict:
        """PROVIDED. mIoU and per-class IoU via the shared metrics module."""
        from rob498.metrics import confusion_matrix, iou_from_confusion

        cm = confusion_matrix(self.pred_labels, self.gt_labels, num_classes)
        return iou_from_confusion(cm)

    def subset_miou(self, class_ids: list[int], num_classes: int) -> float:
        """PROVIDED. mIoU restricted to the classes your Part E task needs. [B3]

        B3 asks whether mIoU was a good proxy for what you actually needed. Run
        this with your task's classes and compare against the full mIoU. If they
        diverge -- and they usually do, because mIoU is dominated by large easy
        classes like floor and wall -- that divergence IS the answer to B3.
        """
        iou = self.metrics(num_classes)["per_class_iou"]
        sel = iou[class_ids]
        return float(np.nanmean(sel))


def voxelize(points: np.ndarray, voxel_size: float):
    """PROVIDED. Quantize points to a voxel grid.

    Returns (coords (M, 3) int32, inverse (N,) int) where `inverse` maps each
    original point to its voxel, so you can push per-voxel predictions back to
    per-point labels for evaluation.

    Evaluate at POINT level, not voxel level. Voxel-level mIoU at 10 cm looks
    much better than it is, and B2's whole finding -- which classes degrade
    fastest as resolution coarsens -- disappears if you evaluate in the same
    coarsened space you predicted in.
    """
    pts = np.asarray(points, dtype=float)
    coords = np.floor(pts / voxel_size).astype(np.int32)
    uniq, inverse = np.unique(coords, axis=0, return_inverse=True)
    # numpy 2.0.0 returned `inverse` as (N, 1) when `axis` is given; flatten so
    # the documented (N,) shape holds on every numpy version.
    return uniq, inverse.reshape(-1)


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
# ---- data: point clouds -> sparse voxel batches ----------------------------- #
IGNORE = -100


def voxel_hash(points: np.ndarray, voxel_size: float):
    """Same quantisation as :func:`voxelize` (floor(p / voxel)), but hashing the
    integer coordinates into one int64 so np.unique runs 1-D (much faster on
    million-point scenes). Returns (coords (M, 3) int32 shifted to start at 0,
    inverse (N,), first (M,) index of one representative point per voxel)."""
    c = np.floor(np.asarray(points) / voxel_size).astype(np.int64)
    c -= c.min(0)
    if c.max() >= 1 << 21:
        raise ValueError("scene too large for the 21-bit voxel hash")
    key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return c[first].astype(np.int32), inverse.reshape(-1), first


def point_features(points: np.ndarray) -> np.ndarray:
    """XYZ ONLY (Piazza @84: the stored colour is the class palette and leaks
    the labels). x, y centred on the scene, z measured from the lowest point so
    that height above the floor -- very informative for floor/ceiling -- is
    available to the network."""
    p = np.asarray(points, np.float32)
    f = p.copy()
    f[:, :2] -= p[:, :2].mean(0)
    f[:, 2] -= p[:, 2].min()
    return f


class SegVoxelDataset:
    """One item = one scene, voxelised at `voxel_size`. Scenes are read lazily
    from their files so the DataLoader workers do the I/O in parallel."""

    def __init__(self, files, voxel_size: float, train: bool, max_voxels: int = 150_000):
        self.files = list(files)
        self.voxel_size, self.train, self.max_voxels = voxel_size, train, max_voxels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from dataset import load_seg_scene

        s = load_seg_scene(self.files[i])
        p, seg = s.coord.astype(np.float32), s.segment
        rng = np.random.default_rng()
        if self.train:                                   # augmentation
            a = rng.uniform(0, 2 * np.pi)
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32)
            p = p @ R.T * rng.uniform(0.9, 1.1)
            if rng.random() < 0.5:
                p[:, 0] = -p[:, 0]
        coords, inverse, first = voxel_hash(p, self.voxel_size)
        feats, labels = point_features(p)[first], seg[first]
        item = {"name": s.name}
        if self.train and len(coords) > self.max_voxels:  # crop around a random voxel (xy)
            c = coords[rng.integers(len(coords)), :2]
            keep = np.argpartition(((coords[:, :2] - c) ** 2).sum(1), self.max_voxels)[: self.max_voxels]
            coords, feats, labels = coords[keep], feats[keep], labels[keep]
            coords = coords - coords.min(0)
        if not self.train:                               # evaluation needs the point-level map
            item.update(inverse=inverse, point_labels=seg)
        item.update(coords=coords, feats=feats, labels=labels)
        return item


def collate(items):
    """Stack scenes into one sparse batch: indices are (batch, x, y, z)."""
    import torch

    idx = [np.hstack([np.full((len(it["coords"]), 1), b, np.int32), it["coords"]])
           for b, it in enumerate(items)]
    out = {
        "indices": torch.from_numpy(np.vstack(idx)),
        "feats": torch.from_numpy(np.vstack([it["feats"] for it in items])),
        "labels": torch.from_numpy(np.concatenate([it["labels"] for it in items]).astype(np.int64)),
        "batch_size": len(items),
        "names": [it["name"] for it in items],
        "counts": [len(it["coords"]) for it in items],
    }
    if "inverse" in items[0]:
        out["inverse"] = [it["inverse"] for it in items]
        out["point_labels"] = [it["point_labels"] for it in items]
    return out


def make_loader(files, voxel_size: float, train: bool, batch_size: int = 4,
                num_workers: int = 8, max_voxels: int = 150_000):
    import torch

    ds = SegVoxelDataset(files, voxel_size, train, max_voxels)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size if train else 1, shuffle=train,
                                       num_workers=num_workers, collate_fn=collate,
                                       persistent_workers=num_workers > 0, drop_last=train)


def _sparse_input(batch, device):
    import spconv.pytorch as spconv

    ind = batch["indices"].to(device)
    # Declared grid size: at least 32 and a multiple of 16 per axis, so four
    # stride-2 downsamplings never shrink an axis to zero (a scene only a few
    # voxels thick along one axis crashed the 10 cm run). Adds no voxels.
    shape = [max(32, -(-(int(s) + 1) // 16) * 16) for s in ind[:, 1:].max(0).values]
    return spconv.SparseConvTensor(batch["feats"].to(device), ind, shape, batch["batch_size"])


# ---- model: sparse-conv U-Net (MinkowskiNet design, built with spconv) ------ #
def _make_unet(in_ch: int, num_classes: int, channels=(32, 64, 128, 256, 256), blocks: int = 2):
    import torch
    from torch import nn
    import spconv.pytorch as spconv

    class ResBlock(spconv.SparseModule):
        """Two 3x3x3 submanifold convs + identity (projected if widths differ).
        Submanifold = output only at input voxels, so sparsity is preserved."""

        def __init__(self, cin, cout, key):
            super().__init__()
            self.c1 = spconv.SubMConv3d(cin, cout, 3, bias=False, indice_key=key)
            self.b1 = nn.BatchNorm1d(cout)
            self.c2 = spconv.SubMConv3d(cout, cout, 3, bias=False, indice_key=key)
            self.b2 = nn.BatchNorm1d(cout)
            self.proj = nn.Identity() if cin == cout else nn.Linear(cin, cout, bias=False)

        def forward(self, x):
            skip = self.proj(x.features)
            y = self.c1(x)
            y = y.replace_feature(torch.relu(self.b1(y.features)))
            y = self.c2(y)
            return y.replace_feature(torch.relu(self.b2(y.features) + skip))

    def stage(cin, cout, key):
        return spconv.SparseSequential(ResBlock(cin, cout, key),
                                       *[ResBlock(cout, cout, key) for _ in range(blocks - 1)])

    class SparseUNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = channels
            self.stem = spconv.SparseSequential(
                spconv.SubMConv3d(in_ch, c[0], 3, bias=False, indice_key="subm0"),
                nn.BatchNorm1d(c[0]), nn.ReLU())
            self.enc0 = stage(c[0], c[0], "subm0")
            self.down = nn.ModuleList()
            self.enc = nn.ModuleList()
            for l in range(1, len(c)):                   # stride-2 sparse conv halves resolution
                self.down.append(spconv.SparseSequential(
                    spconv.SparseConv3d(c[l - 1], c[l], 2, stride=2, bias=False, indice_key=f"down{l}"),
                    nn.BatchNorm1d(c[l]), nn.ReLU()))
                self.enc.append(stage(c[l], c[l], f"subm{l}"))
            self.up = nn.ModuleList()
            self.dec = nn.ModuleList()
            for l in range(len(c) - 1, 0, -1):           # inverse conv restores the exact finer voxels
                self.up.append(spconv.SparseSequential(
                    spconv.SparseInverseConv3d(c[l], c[l - 1], 2, bias=False, indice_key=f"down{l}"),
                    nn.BatchNorm1d(c[l - 1]), nn.ReLU()))
                self.dec.append(stage(2 * c[l - 1], c[l - 1], f"subm{l - 1}"))
            self.head = nn.Linear(c[0], num_classes)

        def forward(self, x):
            x = self.enc0(self.stem(x))
            skips = [x]
            for down, enc in zip(self.down, self.enc):
                x = enc(down(x))
                skips.append(x)
            skips.pop()
            for up, dec in zip(self.up, self.dec):
                x = up(x)
                skip = skips.pop()                       # same voxels, same order
                x = dec(x.replace_feature(torch.cat([x.features, skip.features], 1)))
            return self.head(x.features)                 # (num_voxels, num_classes) logits

    return SparseUNet()


def build_model(architecture: str = "minkowski", num_classes: int = 20, **kwargs):
    """Build a sparse-conv net (MinkowskiNet) or point transformer (PTv3). [B1]

    "minkowski": a MinkowskiNet-style sparse residual U-Net, written with spconv
    (the MinkowskiEngine library itself is not installed). Trained FROM SCRATCH,
    no released weights. Input features are xyz only (3 channels)."""
    if architecture != "minkowski":
        raise ValueError(f"only 'minkowski' is implemented, got {architecture!r}")
    return _make_unet(kwargs.get("in_channels", 3), num_classes,
                      channels=kwargs.get("channels", (32, 64, 128, 256, 256)),
                      blocks=kwargs.get("blocks", 2))


def predict_points(model, points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Label an arbitrary (N, 3) cloud (e.g. the eval scene's sensor points):
    voxelise exactly as in training, predict per voxel, push back to points."""
    import torch

    coords, inverse, first = voxel_hash(points, voxel_size)
    batch = {"indices": torch.from_numpy(np.hstack([np.zeros((len(coords), 1), np.int32), coords])),
             "feats": torch.from_numpy(point_features(points)[first]), "batch_size": 1}
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        vox = model(_sparse_input(batch, device)).argmax(1).cpu().numpy()
    return vox[inverse]


def load_checkpoint(path, device: str = "cuda"):
    """Rebuild the network from a best.pt written by train() and load its weights."""
    import torch

    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model("minkowski", num_classes=ck["num_classes"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


def _miou(cm: np.ndarray) -> float:
    from rob498.metrics import iou_from_confusion

    return float(iou_from_confusion(cm)["miou"])


def train(model, train_loader, val_loader, epochs: int = 50, **kwargs):
    """Train and return the fitted model plus a training log.  [B1, 12 pts]

    Log per-epoch train and val mIoU and keep the curve for your report. If val
    mIoU peaks at epoch 12 and decays after, report the peak and say you
    early-stopped -- do not quietly report the last epoch.

    kwargs: num_classes, lr (2e-3), weight_decay (1e-4), voxel_size, device,
    log_path (json written after every epoch), ckpt_path (best weights).
    Returns (model loaded with the BEST-val-mIoU weights, log).
    """
    import copy
    import json
    import time
    from pathlib import Path

    import torch
    from rob498.metrics import confusion_matrix

    nc = kwargs["num_classes"]
    vs = kwargs["voxel_size"]
    device = kwargs.get("device", "cuda")
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=kwargs.get("lr", 2e-3),
                            weight_decay=kwargs.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=kwargs.get("lr", 2e-3),
                                                total_steps=epochs * len(train_loader), pct_start=0.05)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    log, best, best_state = [], -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses, cm = time.time(), [], np.zeros((nc, nc), np.int64)
        for batch in train_loader:
            logits = model(_sparse_input(batch, device))
            labels = batch["labels"].to(device)
            loss = loss_fn(logits, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
            cm += confusion_matrix(logits.argmax(1).cpu().numpy(), labels.cpu().numpy(), nc)
        res = evaluate(model, val_loader, vs)
        val_miou = float(res.metrics(nc)["miou"])
        rec = {"epoch": ep, "loss": float(np.mean(losses)), "train_miou_voxel": _miou(cm),
               "val_miou_point": val_miou, "lr": sched.get_last_lr()[0], "epoch_s": time.time() - t0}
        log.append(rec)
        if val_miou > best:
            best, best_state = val_miou, copy.deepcopy(model.state_dict())
            if kwargs.get("ckpt_path"):
                torch.save({"state_dict": best_state, "epoch": ep, "val_miou": best, "voxel_size": vs,
                            "num_classes": nc}, kwargs["ckpt_path"])
        print(f"ep {ep:3d}  loss {rec['loss']:.3f}  train mIoU {rec['train_miou_voxel']:.3f}  "
              f"val mIoU {val_miou:.3f}  best {best:.3f}  ({rec['epoch_s']:.0f}s)", flush=True)
        if kwargs.get("log_path"):
            Path(kwargs["log_path"]).write_text(json.dumps(log, indent=1))
    model.load_state_dict(best_state)
    return model, log


def evaluate(model, loader, voxel_size: float) -> SegmentationResult:
    """Run inference and package a SegmentationResult.  [B1]

    Measure latency and peak GPU memory here rather than estimating them later:
    ``torch.cuda.max_memory_allocated`` after ``reset_peak_memory_stats``, and
    ``torch.cuda.synchronize()`` before you stop the clock. Without the
    synchronize you are timing kernel launches, not kernels, and the number will
    be absurdly good.

    Predictions are made per voxel and pushed back to EVERY point through the
    voxelisation's inverse map, so mIoU is point-level. Latency = mean forward
    time per scene (voxelisation excluded), in ms.
    """
    import time

    import torch

    device = next(model.parameters()).device
    model.eval()
    preds, gts, times = [], [], []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for batch in loader:
            x = _sparse_input(batch, device)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            logits = model(x)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
            vox_pred = logits.argmax(1).cpu().numpy()
            off = 0
            for n, inv, pl in zip(batch["counts"], batch["inverse"], batch["point_labels"]):
                preds.append(vox_pred[off:off + n][inv])
                gts.append(pl)
                off += n
    return SegmentationResult(
        pred_labels=np.concatenate(preds), gt_labels=np.concatenate(gts),
        inference_latency_ms=1000.0 * float(np.mean(times)),
        peak_memory_mb=torch.cuda.max_memory_allocated(device) / 2**20,
        voxel_size_m=voxel_size, from_pretrained=False)


def voxel_size_ablation(models, loader, voxel_sizes=(0.02, 0.05, 0.10)) -> list:
    """Ablate voxel size; plot mIoU and latency against it.  [B2, 7 pts]

    `models` maps each voxel size to a model TRAINED at that voxel size. Running
    one model at voxel sizes it was not trained at measures train/test mismatch
    -- its kernels' receptive field in metres changes with the voxel -- rather
    than what the resolution costs, so train once per size. Returns one record
    per voxel size: mIoU, per-class IoU, and latency.

    B2 asks which classes degrade fastest as resolution coarsens and what they
    have in common. Sort per-class IoU by the drop from 2 cm to 10 cm and look
    at the top of that list before you write the explanation -- the answer is a
    property of the objects, and it will be obvious once you see them together.

    `loader`: a dict {voxel_size: DataLoader} (each loader voxelises at its own
    size), or a list of scene files from which a val loader is built per size.
    Every size is evaluated on the SAME scenes, at POINT level.
    """
    num_classes = None
    records = []
    for vs in voxel_sizes:
        model = models[vs]
        ld = loader[vs] if isinstance(loader, dict) else make_loader(loader, vs, train=False)
        res = evaluate(model, ld, vs)
        if num_classes is None:
            num_classes = model.head.out_features
        m = res.metrics(num_classes)
        records.append({"voxel_size_m": vs, "miou": float(m["miou"]),
                        "per_class_iou": np.asarray(m["per_class_iou"], float),
                        "inference_latency_ms": res.inference_latency_ms,
                        "peak_memory_mb": res.peak_memory_mb, "result": res})
    return records


def ablation_report(records, class_names, out_dir=None, top: int = 15) -> str:
    """B2 helper: the mIoU / latency plot and the classes that degrade fastest
    from the finest to the coarsest voxel size (sorted by IoU drop)."""
    from pathlib import Path

    recs = sorted(records, key=lambda r: r["voxel_size_m"])
    fine, coarse = recs[0], recs[-1]
    drop = fine["per_class_iou"] - coarse["per_class_iou"]
    order = [i for i in np.argsort(-np.nan_to_num(drop, nan=-np.inf)) if np.isfinite(drop[i])]
    lines = ["| voxel (m) | mIoU | latency (ms/scene) | peak GPU (MB) |", "|---|---|---|---|"]
    lines += [f"| {r['voxel_size_m']:.2f} | {r['miou']:.3f} | {r['inference_latency_ms']:.1f} | "
              f"{r['peak_memory_mb']:.0f} |" for r in recs]
    lines += ["", f"Largest IoU drop, {fine['voxel_size_m']:.2f} m -> {coarse['voxel_size_m']:.2f} m:", "",
              "| class | IoU fine | IoU coarse | drop |", "|---|---|---|---|"]
    lines += [f"| {class_names[i]} | {fine['per_class_iou'][i]:.3f} | {coarse['per_class_iou'][i]:.3f} | "
              f"{drop[i]:.3f} |" for i in order[:top]]
    text = "\n".join(lines)
    if out_dir is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        x = [r["voxel_size_m"] * 100 for r in recs]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, [r["miou"] for r in recs], "o-", c="C0", label="val mIoU (point)")
        ax.set_xlabel("voxel size (cm)"); ax.set_ylabel("mIoU", color="C0")
        ax2 = ax.twinx()
        ax2.plot(x, [r["inference_latency_ms"] for r in recs], "s--", c="C1", label="latency")
        ax2.set_ylabel("latency (ms / scene)", color="C1")
        ax.set_title("Part B2: voxel-size ablation")
        fig.tight_layout(); fig.savefig(out / "b2_ablation.png", dpi=120)
        (out / "b2_ablation.md").write_text(text + "\n")
    return text
