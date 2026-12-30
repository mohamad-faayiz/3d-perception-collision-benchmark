"""Lab 1 Part E -- The downstream task.  [40 pts]

THE TRAP IN THIS LAB, restated: three pipelines and a table of PSNR values,
concluding that the highest number wins, fails this part -- 40 of the lab's 100
points. The question is not which representation reconstructs best. It is which
one a robot can use.

The query harness below is PROVIDED and you should not modify it. E2 requires
the query procedure held fixed across representations so the comparison is about
the representation and not your query code. If each representation gets its own
bespoke query implementation, the comparison measures your three implementations
and the finding is worthless. What you implement is one `occupancy_query`
per representation behind a common interface.

The three representations are the ones Parts B-D built -- the segmented sensor
point cloud (B), the splats (C), and the feed-forward reconstruction (D) -- plus
a TSDF fused from the same depth, as the baseline every row is read against.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class OccupancyQuery(ABC):
    """One representation's answer to "is the point x occupied?".

    This interface is the whole lab in miniature. "Is the point x occupied?" has
    a different procedure and a different asymptotic cost for each of the three
    representations, and for a splat model the answer is not even well defined
    -- a Gaussian has support everywhere, so any occupancy answer depends on a
    threshold you chose. Implement one subclass per representation, and state in
    your report what each is really thresholding and what it costs per query.

    ROBOT RADIUS. Every subclass takes ``robot_radius_m``. With r > 0,
    ``is_occupied(x)`` asks whether a sphere of radius r centred at x touches
    the scene -- the configuration-space obstacle of a spherical robot, which is
    what collision checking needs. With r = 0 it is point occupancy. Use the SAME
    r for every representation and for :func:`label_ground_truth_occupancy`.
    """

    name: str = "unnamed"

    @abstractmethod
    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) points -> (N,) boolean occupancy."""

    @abstractmethod
    def memory_mb(self) -> float:
        """Resident size of the representation, in MB. Measure, do not estimate."""

    def describe(self) -> str:
        """One sentence on what is being thresholded. Quote it in E2 and E4."""
        return f"{self.name}: no description provided"


@dataclass
class QueryTiming:
    """Latency of a batch of queries, for the summary table's latency column."""

    total_s: float
    n_queries: int

    @property
    def per_query_ms(self) -> float:
        return 1000.0 * self.total_s / max(self.n_queries, 1)


def time_queries(q: OccupancyQuery, points: np.ndarray, repeats: int = 3) -> QueryTiming:
    """PROVIDED. Time a batch of occupancy queries, best of `repeats`.

    Best-of rather than mean, to reduce the effect of an unlucky GC pause or a
    competing job on the cluster. Say `repeats` in your report.
    """
    import time

    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        q.is_occupied(points)
        best = min(best, time.perf_counter() - t0)
    return QueryTiming(total_s=best, n_queries=len(points))


def sample_configurations(
    bounds_min: np.ndarray, bounds_max: np.ndarray, n: int = 2000, seed: int = 0
) -> np.ndarray:
    """PROVIDED. Uniformly sample (n, 3) positions in an axis-aligned box.

    Provided so that every student queries the SAME distribution of points given
    the same seed, which makes your false-negative rates comparable to a
    classmate's. Report the seed.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(bounds_min, dtype=float)
    hi = np.asarray(bounds_max, dtype=float)
    return rng.uniform(lo, hi, size=(n, 3))


def _raycasting_scene(vertices, faces):
    import open3d as o3d

    tm = o3d.t.geometry.TriangleMesh()
    tm.vertex.positions = o3d.core.Tensor(np.asarray(vertices, np.float32))
    tm.triangle.indices = o3d.core.Tensor(np.asarray(faces, np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tm)
    return scene


def observed_mask(points, poses, K, width, height, gt_mesh_vertices, gt_mesh_faces,
                  robot_radius_m: float = 0.0) -> np.ndarray:
    """PROVIDED. (N,) True where some camera saw the point.  [E1]

    A point counts as observed when it projects into at least one of the given
    camera views and lies no further from that camera than the ground-truth
    surface at that pixel, plus ``robot_radius_m``. Everything else -- behind a
    wall, inside a cabinet, outside every view -- is unobserved. No
    representation built from these images can know anything about unobserved
    space, so scoring it would measure luck, not the representation.
    """
    import open3d as o3d

    from rob498.se3 import inverse

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    pts = np.asarray(points, float)
    seen = np.zeros(len(pts), bool)
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    for T in poses:
        dirs = dirs_c @ T[:3, :3].T
        rays = np.hstack([np.broadcast_to(T[:3, 3], dirs.shape), dirs]).astype(np.float32)
        depth = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().reshape(height, width)
        pc = pts @ inverse(T)[:3, :3].T + inverse(T)[:3, 3]
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.round(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
            py = np.round(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
        ok = (z > 0) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
        dd = np.full(len(pts), -np.inf)
        dd[ok] = depth[py[ok], px[ok]]
        seen |= ok & (z <= dd + robot_radius_m)
    return seen


def sample_task_configurations(scene, n: int = 2000, seed: int = 0, robot_radius_m: float = 0.15,
                               cameras: list[str] | None = None, oversample: int = 10) -> np.ndarray:
    """PROVIDED. The (n, 3) configurations Part E is evaluated on.  [E1]

    Draws candidates with :func:`sample_configurations` in ``scene.bounds()``
    and keeps the first ``n`` that :func:`observed_mask` accepts, so everyone
    with the same seed and radius gets the same points. ``scene`` is a
    :class:`dataset.EvalScene`. Pass these points to
    :func:`label_ground_truth_occupancy` and :func:`evaluate_representations`,
    and report the seed and radius.
    """
    v, f = scene.gt_mesh()
    lo, hi = scene.bounds()
    cams = scene.names if cameras is None else cameras
    for factor in (oversample, oversample * 5):
        cand = sample_configurations(lo, hi, n=n * factor, seed=seed)
        keep = observed_mask(cand, scene.poses(cams), scene.K, scene.width, scene.height, v, f,
                             robot_radius_m)
        if keep.sum() >= n:
            return cand[keep][:n]
    raise RuntimeError(f"only {int(keep.sum())} of {n * factor} samples are in observed space")


def evaluate_representations(
    queries: list[OccupancyQuery],
    test_points: np.ndarray,
    gt_occupied: np.ndarray,
) -> dict[str, dict]:
    """PROVIDED. Run the identical evaluation across every representation.

    This is the fixed procedure E2 requires. Returns a dict keyed by
    representation name, each holding the binary rates from
    ``rob498.metrics.binary_rates`` plus latency and memory.

    Read the false-NEGATIVE rate first. For collision checking a false negative
    is a collision and a false positive is a detour, and E1 asks you to say what
    each costs. They are not symmetric and a single accuracy number hides it.
    """
    from rob498.metrics import binary_rates

    gt = np.asarray(gt_occupied).astype(bool)
    if len(gt) != len(test_points):
        raise ValueError(f"{len(gt)} labels for {len(test_points)} points")

    out: dict[str, dict] = {}
    for q in queries:
        pred = np.asarray(q.is_occupied(test_points)).astype(bool)
        if pred.shape != gt.shape:
            raise ValueError(
                f"{q.name}.is_occupied returned {pred.shape}, expected {gt.shape}")
        rates = binary_rates(pred, gt)
        timing = time_queries(q, test_points)
        out[q.name] = {
            **rates,
            "query_latency_ms": timing.per_query_ms,
            "memory_mb": q.memory_mb(),
            "description": q.describe(),
        }
    return out


def find_ranking_flip(
    fidelity: dict[str, float], task: dict[str, float], higher_is_better_task: bool = True
) -> list[tuple[str, str]]:
    """PROVIDED. Find pairs whose fidelity and task rankings disagree.  [E3]

    Args:
        fidelity: representation name -> fidelity score (higher is better).
        task: representation name -> task metric.

    Returns:
        Pairs (a, b) where a beats b on fidelity but loses on the task. A tie on
        either metric is not a flip.

    This finds the flip mechanically; it does not explain it, and E3 is graded
    on the explanation. If the list comes back empty, that is a reportable
    result -- E3 gives full credit for a well-supported negative -- but check
    first that your fidelity metric is the one that should rank things (PSNR
    ranks rendering, not geometry) before concluding no flip exists.
    """
    flips = []
    for a in fidelity:
        for b in fidelity:
            if a == b or a not in task or b not in task:
                continue
            better_fid = fidelity[a] > fidelity[b]
            worse_task = task[a] < task[b] if higher_is_better_task else task[a] > task[b]
            if better_fid and worse_task:
                flips.append((a, b))
    return flips


# --------------------------------------------------------------------------- #
# YOU WRITE THESE -- one subclass per representation
# --------------------------------------------------------------------------- #
class TSDFOccupancy(OccupancyQuery):
    """Occupancy from a TSDF baseline.  [E2]

    Fuse the TSDF from the dataset's training-view depth and poses with Open3D's
    ``open3d.pipelines.integration.UniformTSDFVolume``. That is permitted: the
    TSDF is the baseline here, not the thing assessed. The occupancy query on it
    is yours. ``extract_volume_tsdf()`` returns the dense grid -- (res**3, 2)
    rows of (tsdf, weight), x-major, tsdf normalised by ``sdf_trunc`` -- and
    trilinear interpolation of it at the query point, compared against the
    robot radius, is O(1) per query: the honest advantage of a grid, and worth
    saying out loud. (``ScalableTSDFVolume`` is the right class for extracting
    a mesh, but it does not expose its voxels for querying.)

    Three conventions bite here. ``integrate`` takes the WORLD-TO-CAMERA
    extrinsic, the inverse of the ``T_wc`` the dataset gives you. Voxels with
    weight 0 were never observed, and their tsdf of 0 is not "on the surface" --
    decide whether unobserved space is occupied, and say so. And the truncation
    distance must exceed the robot radius, or every query beyond it reads as free.
    """

    name = "tsdf"

    def __init__(self, depths, poses, intrinsics, voxel_size_m: float = 0.04,
                 robot_radius_m: float = 0.0, depth_trunc_m: float = 5.0,
                 sdf_trunc_m: float | None = None, max_resolution: int = 512, **kwargs):
        """`depths` (V, H, W) metres, `poses` (V, 4, 4) camera-to-world.

        Unobserved space (weight 0, or outside the grid) is treated as OCCUPIED:
        a robot must not plan through space it has never seen.
        """
        import open3d as o3d

        depths = np.asarray(depths, np.float32)
        poses = np.asarray(poses, float)
        K = np.asarray(intrinsics, float)
        V, H, W = depths.shape
        self.robot_radius_m = float(robot_radius_m)
        # The truncation band must be wider than the robot radius, otherwise a
        # point r away from a surface reads as "far" (tsdf clipped) and so free.
        self.sdf_trunc_m = float(sdf_trunc_m or max(3 * voxel_size_m, robot_radius_m + 2 * voxel_size_m))
        if self.sdf_trunc_m <= self.robot_radius_m:
            raise ValueError(f"sdf_trunc {self.sdf_trunc_m} m must exceed the robot radius "
                             f"{self.robot_radius_m} m")

        # Grid bounds: every back-projected depth point plus every camera centre.
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for d, T in zip(depths, poses):
            ok = (d > 0) & (d < depth_trunc_m)
            pw = (rays[ok] * d[ok, None]) @ T[:3, :3].T + T[:3, 3]
            pts = np.vstack([pw, T[:3, 3][None]])
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        lo, hi = lo - self.sdf_trunc_m, hi + self.sdf_trunc_m

        # UniformTSDFVolume is a cube of side `length` with res**3 voxels.
        res = int(np.ceil((hi - lo).max() / voxel_size_m))
        if res > max_resolution:
            raise ValueError(f"{res}^3 voxels at {voxel_size_m} m; raise voxel_size_m or max_resolution")
        self.voxel_size_m, self.res, self.origin = float(voxel_size_m), res, lo
        vol = o3d.pipelines.integration.UniformTSDFVolume(
            length=res * voxel_size_m, resolution=res, sdf_trunc=self.sdf_trunc_m,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor, origin=lo)

        cam = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        blank = o3d.geometry.Image(np.zeros((H, W, 3), np.uint8))       # NoColor still wants one
        for d, T in zip(depths, poses):
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                blank, o3d.geometry.Image(d), depth_scale=1.0, depth_trunc=depth_trunc_m,
                convert_rgb_to_intensity=False)
            vol.integrate(rgbd, cam, np.linalg.inv(T))                   # integrate wants world-to-camera

        # (res**3, 2) rows of (tsdf / sdf_trunc, weight), x-major -> [x, y, z].
        grid = np.asarray(vol.extract_volume_tsdf(), np.float32).reshape(res, res, res, 2)
        self.sdf = np.ascontiguousarray(grid[..., 0] * self.sdf_trunc_m)  # metres, clipped to +-trunc
        self.weight = np.ascontiguousarray(grid[..., 1])
        del vol, grid

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        """Trilinear interpolation of the signed distance at each point, using only
        observed corners. Occupied iff interpolated SDF <= robot radius, or no
        observed corner (unknown space). O(1) per query: 8 array lookups."""
        p = np.asarray(points, float)
        # Voxel i's centre is at origin + (i + 0.5) * voxel (Open3D's convention).
        g = (p - self.origin) / self.voxel_size_m - 0.5
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        num = np.zeros(len(p))
        den = np.zeros(len(p))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = i0 + (dx, dy, dz)
                    inside = np.all((idx >= 0) & (idx < self.res), axis=1)
                    w = (np.where(dx, f[:, 0], 1 - f[:, 0]) * np.where(dy, f[:, 1], 1 - f[:, 1])
                         * np.where(dz, f[:, 2], 1 - f[:, 2]))
                    ix, iy, iz = idx[inside].T
                    obs = np.zeros(len(p), bool)
                    obs[inside] = self.weight[ix, iy, iz] > 0
                    sdf = np.zeros(len(p))
                    sdf[inside] = self.sdf[ix, iy, iz]
                    w = w * obs
                    num += w * sdf
                    den += w
        known = den > 1e-9
        sdf = np.where(known, num / np.maximum(den, 1e-12), -np.inf)     # unknown -> occupied
        return sdf <= self.robot_radius_m

    def memory_mb(self) -> float:
        return (self.sdf.nbytes + self.weight.nbytes) / 2**20

    def describe(self) -> str:
        return (f"tsdf: trilinearly interpolated signed distance (voxel {self.voxel_size_m:.2f} m, "
                f"truncation {self.sdf_trunc_m:.2f} m) <= robot radius {self.robot_radius_m:.2f} m; "
                f"unobserved voxels count as occupied")


class SplatOccupancy(OccupancyQuery):
    """Occupancy from your 3DGS model.  [E2 -- and the crux of E3]

    State precisely what quantity you are thresholding, and why the answer is
    not well defined. A Gaussian has support everywhere, so any occupancy answer
    depends on a threshold you chose;
    accumulated opacity along a ray, density at the point, and distance to the
    nearest Gaussian centre scaled by its covariance are all defensible and they
    disagree. Pick one, define it in an equation, and note what the others would
    have given.

    The robot radius has a clean form here: a sphere of radius r swept against a
    Gaussian with covariance Sigma behaves, to second order, like a Gaussian with
    covariance ``Sigma + r**2 I``.
    """

    name = "3dgs"

    def __init__(self, model, robot_radius_m: float = 0.0, density_threshold: float | None = None,
                 filter_kwargs: dict | None = None, device: str | None = None, chunk: int = 8,
                 aggregate: str = "max", **kwargs):
        """`model` is a :class:`splatting.SplatModel`, floaters handled your way.

        QUANTITY THRESHOLDED -- each Gaussian's opacity-weighted kernel, with its
        covariance inflated by the robot radius, and the MAXIMUM over Gaussians:

            g_i(x) = alpha_i * exp( -1/2 (x - mu_i)^T (Sigma_i + r^2 I)^-1 (x - mu_i) )
            D(x)   = max_i g_i(x)        (aggregate="max", the default)
            occupied(x)  <=>  D(x) >= tau,   tau = exp(-1/2) ~ 0.61 by default,

        i.e. x is within one inflated standard deviation of a fully opaque
        Gaussian -- for a thin Gaussian, within ~r of its surface. The SUM over
        Gaussians (aggregate="sum") is the other natural reading of "density",
        but with r = 15 cm every Gaussian becomes a 15 cm blob and a million of
        them overlap: the sum exceeds tau everywhere in the room (100% occupied).
        Report both. Sigma_i = R_i diag(s_i^2) R_i^T. Floaters: the same
        filter as C2 (`splatting.surface_keep_mask`: opacity > 0.1, max scale <
        0.5 m, isolated centres removed, needles removed), so E and C2 judge the
        same Gaussians. Unobserved space reads as FREE: D is ~0 where nothing
        was fitted. Cost: O(N) per query (every Gaussian is summed; brute force
        on the GPU), N = number of kept Gaussians.

        The alternatives disagree: accumulated opacity along a ray depends on
        the viewpoint (not a property of x); distance to the nearest centre
        scaled by its covariance ignores overlap of many weak Gaussians.
        """
        import torch
        from scipy.spatial.transform import Rotation

        from splatting import surface_keep_mask

        self.robot_radius_m = float(robot_radius_m)
        self.tau = float(np.exp(-0.5) if density_threshold is None else density_threshold)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.chunk = chunk
        if aggregate not in ("max", "sum"):
            raise ValueError(f"aggregate must be 'max' or 'sum', got {aggregate!r}")
        self.aggregate = aggregate
        if aggregate == "sum":
            self.name = "3dgs-sum"
        keep = surface_keep_mask(model, **(filter_kwargs or {}))
        R = Rotation.from_quat(model.rotations[keep]).as_matrix()            # (N, 3, 3), xyzw
        S2 = model.scales[keep].astype(np.float64) ** 2
        cov = np.einsum("nij,nj,nkj->nik", R, S2, R) + self.robot_radius_m ** 2 * np.eye(3)
        inv = np.linalg.inv(cov)
        # Keep only the 6 unique entries of the symmetric inverse covariance.
        iu = np.array([inv[:, 0, 0], inv[:, 1, 1], inv[:, 2, 2],
                       2 * inv[:, 0, 1], 2 * inv[:, 0, 2], 2 * inv[:, 1, 2]], np.float32).T
        self.means = torch.from_numpy(model.means[keep].astype(np.float32)).to(self.device)
        self.icov = torch.from_numpy(iu).to(self.device)
        self.alpha = torch.from_numpy(model.opacities[keep].astype(np.float32)).to(self.device)
        self.n_kept = int(keep.sum())

    def density(self, points: np.ndarray) -> np.ndarray:
        import torch

        p = torch.from_numpy(np.asarray(points, np.float32)).to(self.device)
        out = []
        with torch.no_grad():
            for s in range(0, len(p), self.chunk):
                d = p[s:s + self.chunk, None, :] - self.means[None]          # (c, N, 3)
                q = (self.icov[:, 0] * d[..., 0] ** 2 + self.icov[:, 1] * d[..., 1] ** 2
                     + self.icov[:, 2] * d[..., 2] ** 2 + self.icov[:, 3] * d[..., 0] * d[..., 1]
                     + self.icov[:, 4] * d[..., 0] * d[..., 2] + self.icov[:, 5] * d[..., 1] * d[..., 2])
                g = self.alpha * torch.exp(-0.5 * q)
                out.append(g.max(1).values if self.aggregate == "max" else g.sum(1))
        if self.device == "cuda":
            torch.cuda.synchronize()
        return torch.cat(out).cpu().numpy() if out else np.zeros(0)

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return self.density(points) >= self.tau

    def memory_mb(self) -> float:
        return sum(t.element_size() * t.nelement() for t in (self.means, self.icov, self.alpha)) / 2**20

    def describe(self) -> str:
        return (f"{self.name}: {self.aggregate}_i a_i exp(-1/2 d^T (S_i + r^2 I)^-1 d) >= {self.tau:.2f} "
                f"over {self.n_kept:,} Gaussians kept by the C2 filter; unfitted space reads free")


class FeedForwardOccupancy(OccupancyQuery):
    """Occupancy from the VGGT reconstruction.  [E2]

    Remember D2's scale factor. If you aligned with Sim(3) to report ATE, the
    raw geometry is NOT in metres, and a collision check in the wrong units will
    look like a catastrophic failure of the representation when it is actually a
    units bug in your query. Fix the scale, then evaluate, and say in the report
    that you did -- a robot that needs metric distances cannot apply a scale it
    learns from ground truth it does not have, which is itself the finding.
    """

    name = "vggt"

    def __init__(self, result, sim3, robot_radius_m: float = 0.0, **kwargs):
        """`result` is a :class:`feedforward.FeedForwardResult`; `sim3` is
        ``align_to_ground_truth(...)["sim3"]``, which puts it in metres.

        The points are mapped to metres with the Sim(3) FIRST (scale included),
        then: occupied(x) <=> distance from x to the nearest predicted point
        <= r. Unobserved space (no points) reads FREE. KD-tree, O(log N) per
        query. NOTE: the scale comes from ground truth, which a deployed robot
        would not have."""
        from scipy.spatial import cKDTree

        from feedforward import apply_sim3

        self.robot_radius_m = float(robot_radius_m)
        self.scale = float(np.cbrt(abs(np.linalg.det(np.asarray(sim3, float)[:3, :3]))))
        self.tree = cKDTree(apply_sim3(sim3, result.points))

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        d, _ = self.tree.query(np.asarray(points, float), k=1)
        return d <= self.robot_radius_m

    def memory_mb(self) -> float:
        return (self.tree.data.nbytes + self.tree.indices.nbytes) / 2**20

    def describe(self) -> str:
        return (f"vggt: nearest predicted point (after Sim(3), scale {self.scale:.2f} from GT) "
                f"within r = {self.robot_radius_m:.2f} m; unobserved space reads free")


class SegmentationOccupancy(OccupancyQuery):
    """Occupancy from the Part B representation: the segmented sensor cloud.  [E2]

    The sensor's own points (back-projected training-view depth,
    ``dataset.EvalScene.fused_points``), labelled by your Part B model. Which
    predicted classes count as obstacles is part of your E1 definition: for a
    robot that drives on the floor the floor is not an obstacle, and this is
    the row where B3's "did mIoU measure what the task needed?" gets answered
    with a number.
    """

    name = "segmentation"

    def __init__(self, points, labels, obstacle_classes, robot_radius_m: float = 0.0,
                 **kwargs):
        """`points` (N, 3) world frame, metres; `labels` (N,) predicted classes.

        occupied(x) <=> some sensor point PREDICTED as an obstacle class lies
        within r of x. Points of non-obstacle classes (the floor, for a ground
        robot) are dropped before the tree is built. Unobserved space reads
        FREE. KD-tree, O(log N) per query."""
        from scipy.spatial import cKDTree

        self.robot_radius_m = float(robot_radius_m)
        self.obstacle_classes = sorted(int(c) for c in obstacle_classes)
        labels = np.asarray(labels)
        obs = np.isin(labels, self.obstacle_classes)
        self.n_points, self.n_obstacle = len(labels), int(obs.sum())
        pts = np.asarray(points, float)[obs]
        self.tree = cKDTree(pts if len(pts) else np.full((1, 3), np.inf))

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        d, _ = self.tree.query(np.asarray(points, float), k=1)
        return d <= self.robot_radius_m

    def memory_mb(self) -> float:
        return (self.tree.data.nbytes + self.tree.indices.nbytes) / 2**20

    def describe(self) -> str:
        return (f"segmentation: nearest sensor point predicted as one of {len(self.obstacle_classes)} obstacle "
                f"classes within r = {self.robot_radius_m:.2f} m ({self.n_obstacle:,}/{self.n_points:,} points "
                f"are obstacles); unobserved space reads free")


def label_ground_truth_occupancy(
    points: np.ndarray, gt_mesh_vertices: np.ndarray, gt_mesh_faces: np.ndarray,
    robot_radius_m: float = 0.0,
) -> np.ndarray:
    """Label sampled configurations against the ground-truth mesh.  [E1, 8 pts]

    Returns (N,) boolean, True = in collision.

    E1 asks you to define your metric formally BEFORE running anything, and this
    function is where the definition lives. Decisions to state explicitly: is a
    point inside the mesh in collision, or within `robot_radius_m` of the
    surface? What happens for a query outside the scanned volume -- collision,
    free, or excluded? Those choices move the numbers more than the choice of
    representation does, which is exactly why they belong in the report.

    A scanned room mesh is not watertight, so an inside/outside test on it
    (ray parity, or the sign of Open3D's ``compute_signed_distance``) is not
    reliable: a closed room makes all of its free space read as "inside".
    Unsigned distance to the surface, compared against ``robot_radius_m``, is
    always well defined; restricting the sampled configurations to observed
    space keeps the interiors of furniture out of the count, and
    :func:`sample_task_configurations` already does that for you.

    DEFINITION USED HERE. A configuration x is in collision iff the unsigned
    distance from x to the ground-truth mesh surface is <= robot_radius_m, i.e.
    a sphere of that radius centred at x touches some triangle. Configurations
    outside the scanned / observed volume are EXCLUDED upstream by
    sample_task_configurations, so they are never labelled here. With
    robot_radius_m = 0 almost nothing is in collision (the surface has measure
    zero), which is why a positive radius is required for a meaningful metric.
    """
    import open3d as o3d

    scene = _raycasting_scene(gt_mesh_vertices, gt_mesh_faces)
    q = o3d.core.Tensor(np.asarray(points, np.float32).reshape(-1, 3))
    dist = scene.compute_distance(q).numpy()               # unsigned, metres
    return dist <= robot_radius_m
