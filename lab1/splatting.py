"""Lab 1 Part C -- Per-scene optimization (3D Gaussian Splatting).  [20 pts]

You are not asked to write a rasterizer. Use an existing 3DGS implementation and
record its version and commit -- C1's numbers are not reproducible without it.

C3 is the part that carries the lab's argument: report accuracy and completeness
against ground truth AT THE LAB'S FIXED THRESHOLD (``--recon-threshold``, the same
one D3 uses for the feed-forward reconstruction) so the numbers are comparable, then comment on the relationship between your PSNR and your
geometric accuracy. "They are not the same ordering, and the gap is the
finding."
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SplatModel:
    """A fitted 3DGS model, in the course conventions.

    Attributes:
        means: (N, 3) Gaussian centres, world frame, metres.
        scales: (N, 3) per-axis standard deviations in METRES (linear, > 0).
        rotations: (N, 4) unit quaternions ``(qx, qy, qz, qw)``, scalar LAST,
            mapping the Gaussian's local axes into the world frame.
        opacities: (N,) in [0, 1] (after the sigmoid).
        sh_coeffs: (N, K, 3) spherical-harmonic colour coefficients.

    Rasterizers store something else: gsplat and the reference 3DGS code keep
    LOG scales, LOGIT opacities, and SCALAR-FIRST ``(w, x, y, z)`` quaternions.
    Convert when you build this object -- ``exp``, ``sigmoid``, and a roll of
    the quaternion -- because every provided function, including
    :func:`filter_floaters`, reads these fields in the units above.
    :meth:`validate` catches the common slip of passing raw log-scales.
    """

    means: np.ndarray
    scales: np.ndarray
    rotations: np.ndarray
    opacities: np.ndarray
    sh_coeffs: np.ndarray
    fit_time_s: float = float("nan")
    peak_gpu_mb: float = float("nan")

    @property
    def n_gaussians(self) -> int:
        return len(self.means)

    def validate(self) -> None:
        """PROVIDED. Raise if a field is not in the units documented above."""
        n = len(self.means)
        shapes = {"means": (self.means, (n, 3)), "scales": (self.scales, (n, 3)),
                  "rotations": (self.rotations, (n, 4)), "opacities": (self.opacities, (n,))}
        for name, (a, want) in shapes.items():
            if np.shape(a) != want:
                raise ValueError(f"SplatModel.{name} has shape {np.shape(a)}, expected {want}")
        if np.shape(self.sh_coeffs)[:1] != (n,) or np.ndim(self.sh_coeffs) != 3:
            raise ValueError(f"SplatModel.sh_coeffs has shape {np.shape(self.sh_coeffs)}, "
                             f"expected ({n}, K, 3)")
        if n and np.min(self.scales) <= 0:
            raise ValueError("SplatModel.scales must be linear standard deviations in metres "
                             "(> 0). Negative values mean log-scales were passed: apply exp().")
        if n and (np.min(self.opacities) < 0 or np.max(self.opacities) > 1):
            raise ValueError("SplatModel.opacities must be in [0, 1]. Values outside mean "
                             "logits were passed: apply a sigmoid.")
        if n and not np.allclose(np.linalg.norm(self.rotations, axis=1), 1.0, atol=1e-3):
            raise ValueError("SplatModel.rotations must be unit quaternions (qx, qy, qz, qw).")

    def memory_mb(self) -> float:
        """PROVIDED. Resident bytes of the fitted parameters held here.

        This counts the arrays a downstream consumer must keep -- means, scales,
        rotations, opacities, SH coefficients -- at their stored dtype, which is
        the representation's cost at query time (Part E). It deliberately
        excludes training-time state (Adam moments, gradient accumulators,
        densification counters), which can be several times larger: report that
        as ``peak_gpu_mb`` from the fit, and say which number the memory column
        of your summary table holds.
        """
        return sum(np.asarray(a).nbytes for a in
                   (self.means, self.scales, self.rotations,
                    self.opacities, self.sh_coeffs)) / 1024 ** 2

    def summary(self) -> dict[str, float]:
        return {"n_gaussians": self.n_gaussians, "memory_mb": self.memory_mb(),
                "fit_time_s": self.fit_time_s, "peak_gpu_mb": self.peak_gpu_mb}


def psnr(pred: np.ndarray, gt: np.ndarray, max_val: float = 1.0) -> float:
    """PROVIDED. PSNR in dB between two images in [0, max_val]."""
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {gt.shape}")
    mse = float(np.mean((pred - gt) ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(max_val ** 2 / mse))


def filter_floaters(
    model: SplatModel, opacity_threshold: float = 0.1,
    max_scale_m: float = 0.5, k_neighbors: int = 8, max_neighbor_dist_m: float = 0.3
) -> np.ndarray:
    """PROVIDED. A defensible floater filter, returning a keep mask.

    Removes Gaussians that are (a) nearly transparent, (b) implausibly large, or
    (c) isolated from any neighbour. Provided so that everyone starts from the
    same baseline -- but C2 requires you to DOCUMENT THE PROCEDURE PRECISELY, so
    if you tune these thresholds, report the values you used and what changed.

    A splat fit always produces floaters. They barely affect PSNR, because they
    are nearly invisible from the training views, and they wreck geometric
    accuracy and collision checking. That asymmetry is the mechanism behind the
    ranking flip Part E3 asks you to find -- so do not silently tune them away
    and then report that no flip exists.
    """
    from scipy.spatial import cKDTree

    model.validate()          # linear scales and [0, 1] opacities, or this is meaningless
    keep = model.opacities > opacity_threshold
    keep &= np.max(model.scales, axis=1) < max_scale_m
    if keep.sum() > k_neighbors:
        pts = model.means[keep]
        d, _ = cKDTree(pts).query(pts, k=min(k_neighbors + 1, len(pts)))
        isolated = d[:, 1:].mean(axis=1) > max_neighbor_dist_m
        idx = np.where(keep)[0]
        keep[idx[isolated]] = False
    return keep


# --------------------------------------------------------------------------- #
# YOU WRITE THESE
# --------------------------------------------------------------------------- #
def _resize_views(images, K, downscale: int):
    """Downscale (V, H, W, 3) images by an integer factor (cv2 INTER_AREA) and
    return uint8 images plus the matching intrinsics (pixel centres aligned)."""
    import cv2

    from dataset import scale_intrinsics

    imgs = np.asarray(images)
    if imgs.dtype != np.uint8:
        imgs = np.clip(np.rint(imgs * 255.0), 0, 255).astype(np.uint8)
    V, H, W = imgs.shape[:3]
    w, h = W // downscale, H // downscale
    if downscale == 1:
        return imgs, np.asarray(K, float), (W, H)
    out = np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in imgs])
    return out, scale_intrinsics(K, (W, H), (w, h)), (w, h)


def _ssim_torch(a, b, window: int = 11, sigma: float = 1.5):
    """SSIM of (B, 3, H, W) images in [0, 1] (Gaussian window, as in 3DGS)."""
    import torch
    import torch.nn.functional as F

    g = torch.exp(-((torch.arange(window, device=a.device) - window // 2) ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).float()
    w = (g[:, None] * g[None, :]).expand(a.shape[1], 1, window, window).contiguous()
    conv = lambda x: F.conv2d(x, w, padding=window // 2, groups=a.shape[1])   # noqa: E731
    mu_a, mu_b = conv(a), conv(b)
    s_aa = conv(a * a) - mu_a ** 2
    s_bb = conv(b * b) - mu_b ** 2
    s_ab = conv(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean()


def fit_splats(images, poses, intrinsics, n_iterations: int = 30_000, **kwargs) -> SplatModel:
    """Fit 3DGS to the evaluation scene.  [C1, 8 pts]

    `images` (V, H, W, 3) in [0, 1], `poses` (V, 4, 4) camera-to-world with
    OpenCV axes (``dataset.EvalScene`` provides both), `intrinsics` (3, 3). Pass the
    TRAINING views only. gsplat's ``rasterization`` wants world-to-camera
    ``viewmats``: invert the poses with ``rob498.se3.inverse``.

    C1 wants PSNR, SSIM, and LPIPS on the HELD-OUT views, the final Gaussian
    count, wall-clock fit time, and peak GPU memory. Held-out means held out --
    if the fit ever saw those views, every number in your report is optimistic
    and the comparison against the other two representations is void.

    Implementation: gsplat 1.5.3 ``rasterization`` + ``DefaultStrategy``
    (densify / prune / opacity reset), following gsplat's simple_trainer
    defaults: loss 0.8 L1 + 0.2 (1 - SSIM), one random training view per step,
    SH degree raised by one every 1000 steps up to 3, black background.

    kwargs:
        init_points (N, 3), init_colors (N, 3) uint8 -- initial Gaussians (we pass
            COLMAP SfM points seen by >= 2 TRAINING views). Without them the
            centres are drawn uniformly in the cameras' bounding box.
        downscale (2) -- images are fitted at 1/downscale resolution.
        sh_degree (3), seed (0), device ("cuda"), log_every (1000).
    """
    import math
    import time

    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from scipy.spatial import cKDTree

    from rob498.se3 import inverse

    device = kwargs.get("device", "cuda")
    ds = int(kwargs.get("downscale", 2))
    sh_degree = int(kwargs.get("sh_degree", 3))
    log_every = int(kwargs.get("log_every", 1000))
    rng = np.random.default_rng(kwargs.get("seed", 0))
    torch.manual_seed(kwargs.get("seed", 0))

    imgs, K, (W, H) = _resize_views(images, intrinsics, ds)
    poses = np.asarray(poses, float)
    gt = torch.from_numpy(imgs).to(device)                                  # (V, H, W, 3) uint8
    viewmats = torch.from_numpy(np.stack([inverse(T) for T in poses])).float().to(device)
    Kt = torch.from_numpy(K).float().to(device)[None]

    # Scene scale: how far the cameras spread (gsplat uses it to scale the means
    # learning rate and the densification thresholds).
    centres = poses[:, :3, 3]
    scene_scale = 1.1 * float(np.linalg.norm(centres - centres.mean(0), axis=1).max())

    pts = kwargs.get("init_points")
    if pts is None:
        lo, hi = centres.min(0) - 1.0, centres.max(0) + 1.0
        pts = rng.uniform(lo, hi, size=(100_000, 3))
        cols = rng.uniform(0, 1, size=(len(pts), 3))
    else:
        pts = np.asarray(pts, float)
        c = np.asarray(kwargs.get("init_colors", np.full((len(pts), 3), 128)), float)
        cols = c / 255.0 if c.max() > 1.0 else c
    N = len(pts)
    d, _ = cKDTree(pts).query(pts, k=4)                                     # init scale = mean dist to 3 NN
    init_scale = np.log(np.clip(d[:, 1:].mean(1), 1e-4, None))
    C0 = 0.28209479177387814                                                # SH band-0 constant
    K_sh = (sh_degree + 1) ** 2
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts).float()),
        "scales": torch.nn.Parameter(torch.from_numpy(np.repeat(init_scale[:, None], 3, 1)).float()),
        "quats": torch.nn.Parameter(torch.rand(N, 4)),                       # (w, x, y, z), normalised in the rasteriser
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1))),
        "sh0": torch.nn.Parameter(torch.from_numpy((cols - 0.5) / C0).float()[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, K_sh - 1, 3)),
    }).to(device)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / n_iterations))

    # Densification schedule scaled to the iteration budget (defaults assume 30k).
    f = n_iterations / 30_000
    strategy = DefaultStrategy(refine_start_iter=int(500 * f), refine_stop_iter=int(15_000 * f),
                               reset_every=max(int(3000 * f), 300), refine_every=100, verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.time()
    V = len(gt)
    for step in range(n_iterations):
        i = int(rng.integers(V))
        target = gt[i].float()[None] / 255.0
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        render, _, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            colors, viewmats[i:i + 1], Kt, W, H, sh_degree=min(step // 1000, sh_degree), packed=False)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = (render - target).abs().mean()
        ssim = _ssim_torch(render.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2))
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if log_every and (step % log_every == 0 or step == n_iterations - 1):
            p = -10 * math.log10(max(float(((render - target) ** 2).mean()), 1e-10))
            print(f"  step {step:6d}  loss {loss.item():.4f}  train-view PSNR {p:5.2f}  "
                  f"gaussians {len(params['means']):,}  {time.time() - t0:.0f}s", flush=True)
    torch.cuda.synchronize(device)
    fit_time = time.time() - t0

    with torch.no_grad():
        q = torch.nn.functional.normalize(params["quats"], dim=1)
        model = SplatModel(
            means=params["means"].cpu().numpy().astype(np.float32),
            scales=torch.exp(params["scales"]).cpu().numpy().astype(np.float32),          # log -> metres
            rotations=torch.roll(q, -1, dims=1).cpu().numpy().astype(np.float32),        # wxyz -> xyzw
            opacities=torch.sigmoid(params["opacities"]).cpu().numpy().astype(np.float32),  # logit -> [0,1]
            sh_coeffs=torch.cat([params["sh0"], params["shN"]], 1).cpu().numpy().astype(np.float32),
            fit_time_s=fit_time,
            peak_gpu_mb=torch.cuda.max_memory_allocated(device) / 2**20,
        )
    model.validate()
    return model


def render_splats(model: SplatModel, poses, intrinsics, width: int, height: int,
                  device: str = "cuda") -> np.ndarray:
    """Render (V, H, W, 3) float images in [0, 1] from a SplatModel (black background)."""
    import torch
    from gsplat import rasterization

    from rob498.se3 import inverse

    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)   # noqa: E731
    means, scales, opac, sh = t(model.means), t(model.scales), t(model.opacities), t(model.sh_coeffs)
    quats = torch.roll(t(model.rotations), 1, dims=1)                        # xyzw -> wxyz
    deg = int(round(np.sqrt(model.sh_coeffs.shape[1]))) - 1
    K = t(intrinsics)[None]
    out = []
    with torch.no_grad():
        for T in poses:
            img, _, _ = rasterization(means, quats, scales, opac, sh, t(inverse(np.asarray(T, float)))[None],
                                      K, width, height, sh_degree=deg, packed=False)
            out.append(img[0].clamp(0, 1).cpu().numpy())
    return np.stack(out)


def novel_view_metrics(model: SplatModel, images, poses, intrinsics, downscale: int = 2,
                       device: str = "cuda") -> dict:
    """C1: PSNR / SSIM / LPIPS (VGG) on HELD-OUT views, at the fitting resolution.
    Pass the TEST views only. Returns per-view lists and their means."""
    import lpips
    import torch
    from skimage.metrics import structural_similarity

    gt, K, (W, H) = _resize_views(images, intrinsics, downscale)
    pred = render_splats(model, poses, K, W, H, device)
    gtf = gt.astype(np.float32) / 255.0
    lp = lpips.LPIPS(net="vgg", verbose=False).to(device)
    to_t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].to(device) * 2 - 1   # noqa: E731
    out = {"psnr": [], "ssim": [], "lpips": []}
    with torch.no_grad():
        for p, g in zip(pred, gtf):
            out["psnr"].append(psnr(p, g))
            out["ssim"].append(float(structural_similarity(p, g, channel_axis=2, data_range=1.0)))
            out["lpips"].append(float(lp(to_t(p), to_t(g)).item()))
    out.update({f"mean_{k}": float(np.mean(v)) for k, v in list(out.items())})
    out["resolution"] = [W, H]
    out["renders"] = pred
    return out


def extract_surface(model: SplatModel, method: str = "opacity_threshold", **kwargs):
    """Extract a surface or occupancy estimate from the splats.  [C2, 6 pts]

    Returns (vertices, faces) or a point set -- state which and why.

    C2 requires the procedure documented precisely: the opacity threshold, how
    you treat ANISOTROPIC Gaussians, and how you handle floaters. The
    anisotropic question is the substantive one: a Gaussian that is long and
    thin is a legitimate surface element viewed edge-on, or an artefact
    stretched along a viewing ray, and distinguishing them is the whole problem.
    Whatever rule you adopt, state it as a predicate on the scales and show what
    it removes.

    RETURNS A POINT SET (M, 3), because C3's metric compares point sets and a
    mesher (Poisson, marching cubes on rendered depth) would add artefacts of
    its own that we would then be measuring.

    PROCEDURE ("opacity_threshold"), with s1 >= s2 >= s3 a Gaussian's sorted
    scales (metres):
      1. Floaters: :func:`filter_floaters` with opacity > `opacity_threshold`
         (0.1), max scale < `max_scale_m` (0.5 m), mean distance to 8 nearest
         kept centres <= 0.3 m.
      2. Anisotropy -- keep iff  s1 / s2 <= `needle_ratio` (10)  OR  s1 <= `needle_len_m` (0.02 m).
         A DISC (s3 << s2 ~ s1) is a surface element seen face-on or edge-on and
         is kept whatever s3 is. A NEEDLE (s1 >> s2) is what an under-
         constrained Gaussian becomes when it stretches along a viewing ray to
         cover a pixel; it is removed unless it is tiny anyway.
      3. Sampling: each kept Gaussian contributes points drawn in the plane of
         its two LARGEST axes (u1 s1 e1 + u2 s2 e2, u ~ N(0, 1) clipped to 2),
         i.e. it is treated as the disc it approximates. The count per Gaussian
         is proportional to its disc area s1 s2 (at least 1), for `n_points`
         (500k) in total, so big discs cover their area and specks do not
         dominate.
    The returned dict-free output is just the points; call
    :func:`surface_filter_report` to see what steps 1 and 2 removed.
    """
    from scipy.spatial.transform import Rotation

    if method != "opacity_threshold":
        raise ValueError(f"unknown method {method!r}")
    keep = surface_keep_mask(model, **kwargs)
    n_points = int(kwargs.get("n_points", 500_000))
    rng = np.random.default_rng(kwargs.get("seed", 0))
    means, scales, rots = model.means[keep], model.scales[keep], model.rotations[keep]
    if len(means) == 0:
        return np.zeros((0, 3))
    order = np.argsort(-scales, axis=1)                        # largest axis first
    s_sorted = np.take_along_axis(scales, order, 1)
    R = Rotation.from_quat(rots).as_matrix()                    # (qx, qy, qz, qw): scipy's order too
    e1 = np.take_along_axis(R, order[:, None, 0:1].repeat(3, 1), 2)[..., 0]   # world dir of axis 1
    e2 = np.take_along_axis(R, order[:, None, 1:2].repeat(3, 1), 2)[..., 0]
    area = s_sorted[:, 0] * s_sorted[:, 1]
    counts = np.maximum(1, np.round(n_points * area / area.sum())).astype(int)
    idx = np.repeat(np.arange(len(means)), counts)
    u = np.clip(rng.standard_normal((len(idx), 2)), -2, 2)
    return (means[idx] + (u[:, :1] * s_sorted[idx, :1]) * e1[idx]
            + (u[:, 1:] * s_sorted[idx, 1:2]) * e2[idx])


def surface_keep_mask(model: SplatModel, opacity_threshold: float = 0.1, max_scale_m: float = 0.5,
                      needle_ratio: float = 10.0, needle_len_m: float = 0.02, **_) -> np.ndarray:
    """Steps 1-2 of :func:`extract_surface`: floater filter AND anisotropy predicate."""
    keep = filter_floaters(model, opacity_threshold=opacity_threshold, max_scale_m=max_scale_m)
    s = np.sort(model.scales, axis=1)[:, ::-1]
    disc_or_small = (s[:, 0] / np.maximum(s[:, 1], 1e-12) <= needle_ratio) | (s[:, 0] <= needle_len_m)
    return keep & disc_or_small


def surface_filter_report(model: SplatModel, **kwargs) -> dict:
    """C2 bookkeeping: how many Gaussians each rule removes (report these)."""
    opac = model.opacities > kwargs.get("opacity_threshold", 0.1)
    floater = filter_floaters(model, opacity_threshold=kwargs.get("opacity_threshold", 0.1),
                              max_scale_m=kwargs.get("max_scale_m", 0.5))
    s = np.sort(model.scales, axis=1)[:, ::-1]
    needle = (s[:, 0] / np.maximum(s[:, 1], 1e-12) > kwargs.get("needle_ratio", 10.0)) & \
             (s[:, 0] > kwargs.get("needle_len_m", 0.02))
    final = surface_keep_mask(model, **kwargs)
    n = model.n_gaussians
    return {"n_gaussians": n, "removed_low_opacity": int((~opac).sum()),
            "removed_by_floater_filter_total": int((~floater).sum()),
            "needles": int(needle.sum()), "needles_surviving_floater_filter": int((needle & floater).sum()),
            "kept": int(final.sum()), "kept_frac": float(final.mean()) if n else 0.0}


def evaluate_geometry(surface_points: np.ndarray, gt_mesh_points: np.ndarray,
                      threshold: float = 0.05):
    """Accuracy and completeness against ground truth.  [C3, 6 pts]

    Call ``rob498.metrics.accuracy_completeness`` with the lab's fixed threshold
    (``--recon-threshold``), the same one D3 uses -- the point of holding it
    fixed is that the splat and feed-forward numbers become comparable -- and
    return its ``ReconResult``.

    Then answer the actual question: how does your PSNR ordering relate to your
    geometric accuracy ordering? If the model with the best PSNR does not have
    the best accuracy, say why. The mechanism is usually that view synthesis is
    rewarded for reproducing appearance from the training viewpoints and is
    indifferent to where the geometry actually sits along the ray.
    """
    from rob498.metrics import accuracy_completeness

    return accuracy_completeness(np.asarray(surface_points, float), np.asarray(gt_mesh_points, float),
                                 threshold=threshold)
