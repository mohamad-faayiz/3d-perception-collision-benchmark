# ROB 498/599 Lab 1: Which 3D representation can a robot use?

<p class="author">Mohamad Faayiz</p>

**Question.** A robot must decide whether a position is safe to occupy. I built three representations of one room (a segmented sensor point cloud, 3D Gaussian splats, and a feed-forward VGGT reconstruction), added a TSDF baseline, and asked all four the same 2,000 collision queries.

| representation | input | fidelity (F @ 5 cm) ↑ | memory (MB) ↓ | build time (s) ↓ | query latency (ms) ↓ | **task: missed collisions (FNR)** ↓ | **task: accuracy** ↑ |
|---|---|---|---|---|---|---|---|
| Learned segmentation (B) | depth + poses | **0.948** | 28.0 | 909 (training) | 0.020 | **0.005** | **0.917** |
| 3D Gaussian Splatting (C) | RGB + poses | 0.575 | 43.0 | 942 (fit) | 0.574 | 0.039 | 0.589 |
| Feed-forward, VGGT (D) | RGB only | 0.563 | 61.0 | 9.8 (forward) | 0.012 | 0.104 | 0.704 |
| TSDF baseline (E2) | depth + poses | 0.826 | **9.1** | **2.3** (fusion) | **0.0003** | 0.210 | 0.860 |

<p class="cond"><b>Summary table.</b> Conditions: ScanNet++ iPhone scene 25aa952aa3, one scene, seed 0, robot radius r = 0.15 m, 2,000 configurations in observed space, reconstruction threshold 5 cm, one RTX 4090. Fidelity is the reconstruction F-score against the ground-truth mesh. Memory is what the occupancy query holds (the full splat model is 366 MB). Latency is per query, best of 3 batches. 55% of configurations are in collision, so answering "occupied" every time scores 0.55 accuracy. VGGT uses a metric scale taken from ground truth.</p>

**Findings.**
1. **The segmented sensor cloud is the one I would deploy.** It misses 0.5% of collisions. Most of that advantage is the depth sensor's, not the network's.
2. **Fidelity does not predict usefulness.** The TSDF has the second-best geometry but misses the most collisions (21%). 3DGS and VGGT are nearly tied on fidelity, yet differ by 11 points in task accuracy.
3. **The two representations built without depth are not usable here.** 3DGS reports 87% of free configurations as occupied. VGGT misses 10% of collisions even after being given the true scale.

The rest of the report explains where each row comes from (Parts B–D) and why the rankings disagree (Part E).

## Data and setup

- **Part B:** 200 training and 20 validation scenes, sampled from ScanNet++ `nvs_sem_train` and `nvs_sem_val` with `random.Random(0)`. Labels are mapped to the top-100 benchmark classes; everything else is ignored (26–28% of points). The stored RGB is the label palette, so the network sees **xyz only**.
- **Parts C–E:** scene `25aa952aa3`, which is in neither Part B split. It has 300 iPhone frames: 263 for training and 37 held out (every 8th). Median |depth − mesh| is 2.0 cm.
- **Timing caveat:** the 2 cm and 10 cm segmentation runs and the 3DGS fit overlapped on one GPU, so their wall-clock times are inflated. Peak memory is measured per process and is unaffected.

## Part B: Learned segmentation

### B1. Model and training

The model is a MinkowskiNet-style sparse residual U-Net written with `spconv` 2.3.8: 5 levels (32-64-128-256-256 channels), 2 residual blocks per level, 30.2M parameters. It is **trained from scratch**, so there is no zero-shot number to report. The input is 5 cm voxels with xyz features. Training uses batches of 4 scenes, AdamW (lr 2e-3, weight decay 1e-4), a one-cycle schedule, 100 epochs, crops of at most 150k voxels, and rotation, scale and flip augmentation.

Evaluation is at **point level**: each voxel's prediction is copied back to all of its points. The result is **mIoU 0.203** over 100 classes, at 27 ms per scene and 668 MB peak GPU memory, after 15.2 min of training. Three caveats apply:
- The validation set chose the epoch (82 of 100), so 0.203 is slightly optimistic.
- Re-evaluating the same checkpoint moved mIoU from 0.198 to 0.203. I attribute this to non-deterministic sparse kernels, so differences of about 0.005 are not meaningful.
- Seed 0 fixes the weight initialisation and scene order, but the augmentation and crops draw from an **unseeded** generator. Retraining will give a similar result, not an identical one.

<div class="pair"><figure><img src="../results/b/vox0.05/curve.png"><figcaption>Figure 1. Learning curve, 5 cm model. Overfitting is mild.</figcaption></figure><figure><img src="../results/b/b2_ablation.png"><figcaption>Figure 2. Voxel size against mIoU and latency.</figcaption></figure></div>

### B2. Voxel-size ablation

One model was trained per voxel size; all were evaluated at point level on the same 20 scenes.

| voxel | val mIoU | latency (ms/scene) | peak GPU (MB) | train time (min) |
|---|---|---|---|---|
| 2 cm | 0.192 | 75.5 | 1653 | 29.8 (shared GPU) |
| 5 cm | **0.203** | 27.1 | 668 | 15.2 |
| 10 cm | 0.181 | 24.1 | 522 | 21.4 (shared GPU) |

The eight classes that lose the most IoU from 2 cm to 10 cm:

| class | tv | telephone | microwave | backpack | jacket | heater | keyboard | doorframe |
|---|---|---|---|---|---|---|---|---|
| 2 cm | 0.790 | 0.177 | 0.229 | 0.152 | 0.141 | 0.603 | 0.134 | 0.261 |
| 10 cm | 0.163 | 0.000 | 0.061 | 0.000 | 0.003 | 0.467 | 0.000 | 0.136 |
| drop | 0.627 | 0.177 | 0.167 | 0.152 | 0.139 | 0.136 | 0.134 | 0.126 |

**Most are small, or thin against a larger surface.** A telephone or keyboard fills only a few 10 cm voxels. A TV, heater or doorframe is a few centimetres deep and merges into its wall. Large surfaces lose less: table falls only from 0.706 to 0.637.

**The finest voxel is not the best.** With crops fixed at 150k voxels, a 2 cm crop covers about 1/6 of the area of a 5 cm crop, and the same network sees a 2.5× smaller neighbourhood in metres. The 2 cm model gains detail but loses context, at about 3× the latency.

### B3. Was mIoU the right proxy?

| quantity (5 cm model, validation) | IoU |
|---|---|
| mIoU, all 100 classes | 0.203 |
| mIoU, 10 most frequent classes / all other classes present | 0.700 / 0.152 |
| **task classes:** floor / obstacle (everything else) | **0.931 / 0.987** |

**No.** A ground robot needs one decision from this model: floor or obstacle. It makes that split almost perfectly (mean IoU 0.959), while the 100-class mIoU is dragged down by rare, small classes the robot never has to tell apart. Judged by mIoU alone, I would have rejected the model that turned out safest in Part E.

## Part C: 3D Gaussian Splatting

### C1. Fit and held-out quality

I used gsplat **1.5.3** with `DefaultStrategy`: 30,000 iterations at 960×720, loss 0.8·L1 + 0.2·(1 − SSIM), spherical harmonics to degree 3. Initialisation uses 18,600 COLMAP points, each seen by at least 2 training views. **No depth and no held-out view enters the fit.**

| PSNR | SSIM | LPIPS (VGG) | Gaussians | fit time | peak GPU (fit) |
|---|---|---|---|---|---|
| **18.31 dB** (median 16.1, range 7.4–33.9) | 0.872 | 0.434 | 1,625,090 | 942 s | 3,336 MB |

Held-out quality is **uneven**: 7 of 37 views exceed 25 dB and 15 fall below 15 dB, while training views reach about 29–34 dB. Figure 3 shows why. The textured chair renders almost perfectly, which rules out a pose or intrinsics bug. Views of blank walls and the door are covered by **floaters**: stray Gaussians in empty space. On a textureless wall, the optimiser can place colour almost anywhere along a ray and still match the training photo.

<figure class="wide"><img src="../results/c/c1_test_views.png"><figcaption>Figure 3. Held-out views: ground truth (top) and 3DGS (bottom). PSNR left to right: 32.2, 8.6, 21.2, 12.9 dB.</figcaption></figure>

### C2. Surface extraction

I output a **point set**, because C3 compares point sets and a mesher would add its own artefacts. With sorted scales s₁ ≥ s₂ ≥ s₃:
1. **Floaters:** the provided `filter_floaters` with default settings (opacity > 0.1, max scale < 0.5 m, mean distance to 8 neighbours ≤ 0.3 m). This removes 491,049 Gaussians, nearly all for low opacity.
2. **Anisotropy:** keep a Gaussian if s₁/s₂ ≤ 10 or s₁ ≤ 2 cm. Flat discs are valid surface elements; long needles are under-constrained. This removes 7,020 more and leaves **1,127,021 (69.4%)**.
3. **Sampling:** treat each Gaussian as the disc spanned by its two largest axes and sample in proportion to s₁s₂, giving 1.4M points.

I fixed these settings before looking at ground truth. **No setting rescues the geometry:** across five filter variants F stays between 0.560 and 0.579, and unfiltered centres give 0.599.

### C3. Geometry against ground truth (5 cm threshold)

| | precision | recall | F-score | accuracy (median / mean) | completeness (median) |
|---|---|---|---|---|---|
| 3DGS (C3) | 0.454 | **0.784** | 0.575 | 7.0 / **24.9 cm** | 2.2 cm |
| VGGT (D3) | **0.628** | 0.509 | 0.563 | 3.9 / 4.9 cm | 4.9 cm |

**Good rendering did not give good geometry.** Training views render at about 30 dB, yet 55% of the extracted points fail the 5 cm test. PSNR rewards the right colour at the right pixel and says nothing about how far along the ray that colour sits. The mean error (24.9 cm) is far above the median (7.0 cm), so the errors are not small surface noise: many points are nowhere near a surface. Part E shows that this tail decides the task result.

## Part D: Feed-forward reconstruction (VGGT-1B)

The input is **images only: no poses and no intrinsics**. I used evenly spaced training frames at 518×392 in bf16. Geometry comes from VGGT's depth head, unprojected with its own predicted cameras. The less confident half of the points is dropped and at most 2M are kept.

### D1. Scaling with view count (forward pass only)

| views | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| time (s) | 0.41 | 0.91 | 3.66 | 9.76 | 21.75 |
| peak GPU (GB) | 8.6 | 9.0 | 9.6 | 10.9 | 15.2 |

From 8 to 128 views (16×), time grows 53×, which is faster than linear, as expected when global attention compares tokens across all frames. Memory starts at about 8.5 GB for the model and then grows with views. At 128 views it needs 15 GB, so a smaller GPU could only process part of a scan at once.

### D2. Alignment and the scale factor (64 views, Sim(3) on camera centres)

| ATE RMSE | ATE median | rotation error (mean / median) | **scale factor** |
|---|---|---|---|
| 0.076 m | 0.037 m | 3.27° / 3.14° | **1.340** |

The camera path is accurate in shape, but the reconstruction is **about 25% too small**. I recovered the 1.34 factor from ground-truth poses, which a deployed robot does not have, and nothing in VGGT's output signals the error. Without the correction, every reported distance is wrong by the same unknown ratio: a true 20 cm gap reads as 15 cm. A low *aligned* ATE therefore does not mean the model recovered metric geometry. Every VGGT result in Part E uses this correction and so flatters it.

### D3. Geometry and where it fails

The metrics are in the C3 table. VGGT is **more precise but less complete** than 3DGS. Its worst 10% of points have errors of at least 9.8 cm. Of these, **63% lie on walls** (43% of all points do), at a median height of 1.92 m (0.89 m overall). The failures are the upper parts of plain white walls, where there is little texture to match. VGGT's confidence did not flag them: its median is the same for the worst points as for all points.

## Part E: The downstream task, collision checking

### E1. Task and metric, defined before running

- **Robot:** a sphere of radius r = 0.15 m, for which the floor is not an obstacle.
- **Collision:** the unsigned distance from x to the ground-truth mesh, with floor triangles removed, is ≤ r. The distance is unsigned because a scanned room is not watertight. Unlabelled triangles stay obstacles, the cautious choice.
- **Test set:** 2,000 positions from `sample_task_configurations` (seed 0). Only space seen by a training camera is sampled; unobserved space is excluded, not scored.
- **Costs:** a **false negative is a crash**; a **false positive is a detour**, or no path at all. A crash costs more, so I read the false-negative rate first. False positives still matter, because a map that calls everything occupied never crashes and never moves.

### E2. One query harness, four representations

| representation | **FNR** | **FPR** | accuracy | occupied if | query cost |
|---|---|---|---|---|---|
| segmentation (B) | **0.005** | 0.178 | **0.917** | nearest non-floor sensor point ≤ r | KD-tree, O(log N) |
| 3DGS (C) | 0.039 | 0.868 | 0.589 | D(x) ≥ 0.61 (max over Gaussians) | all N Gaussians, O(N) |
| 3DGS, sum variant | 0.000 | 1.000 | 0.550 | sum over Gaussians ≥ 0.61 | O(N) |
| VGGT (D) | 0.104 | 0.533 | 0.704 | nearest predicted point ≤ r | KD-tree, O(log N) |
| TSDF | 0.210 | **0.056** | 0.860 | interpolated distance ≤ r | grid lookup, O(1) |

**Splat occupancy is a choice, not a fact.** A Gaussian has no surface, so I inflate each covariance by the robot radius and take the strongest response:

<p class="eq">D(x) = max<sub>i</sub> α<sub>i</sub> exp(−½ (x − μ<sub>i</sub>)<sup>T</sup> (Σ<sub>i</sub> + r²I)<sup>−1</sup> (x − μ<sub>i</sub>)), &nbsp; occupied if D(x) ≥ e<sup>−1/2</sup> ≈ 0.61</p>

This means x is within one inflated standard deviation of a fully opaque Gaussian. Summing instead of taking the maximum is equally defensible, but 1.1M overlapping 15 cm blobs then mark *every* point occupied. Opacity along a ray was rejected because it depends on the viewpoint.

**Unknown space:** the TSDF treats unobserved voxels as occupied; the others read it as free. **Second definition:** for a flying robot, where the floor is also an obstacle (56.6% in collision), every FNR and FPR changes by less than 0.03 and the order is unchanged.

### E3. Where the rankings flip, and why

| | fidelity (F @ 5 cm) | task accuracy | 1 − FNR |
|---|---|---|---|
| segmentation | 0.948 (1st) | 0.917 (1st) | 0.995 (1st) |
| TSDF | 0.826 (2nd) | 0.860 (2nd) | 0.790 (**4th**) |
| 3DGS | 0.575 (3rd) | 0.589 (**4th**) | 0.961 (2nd) |
| VGGT | 0.563 (4th) | 0.704 (**3rd**) | 0.896 (3rd) |

**Flip 1: 3DGS edges out VGGT on fidelity but loses on task accuracy.** The F-score only asks whether a point is within 5 cm of a surface. A point 6 cm off and a point 60 cm off count as the same miss. A collision checker treats them very differently: the first slightly thickens a wall, the second puts an obstacle in the middle of the room.
- **The errors differ in size.** 39% of 3DGS surface points are more than 15 cm from any real surface, against **2.5%** for VGGT.
- **Those points cause the alarms.** I traced the 748 3DGS false alarms that are more than r from every surface, floor included. **88%** are triggered by a Gaussian whose centre is more than 15 cm from any surface (median 26 cm).
- **They are solid, not faint.** The triggering Gaussians have a median opacity of 1.00 and a minimum of 0.71, so a stricter opacity filter would remove very few of them.

The fidelity gap itself is small (0.013): with a stricter opacity filter, 3DGS drops to 0.560 and the order reverses. The safer claim is that *near-equal fidelity hid very different task performance*. 3DGS also misses fewer collisions than VGGT, but mainly because it calls almost everything occupied.

**Flip 2: the TSDF beats 3DGS and VGGT on fidelity but misses the most collisions.** Fidelity scores the TSDF only at its surface, where it is accurate. The collision query reads it 15 cm *away* from the surface.
- A TSDF stores distance **along the camera ray**. For a surface seen at an angle, this is longer than the true shortest distance, so clearance is overestimated.
- The misses fit this explanation: they lie a median of 11 cm from the nearest surface (10–90%: 6–14 cm). They are inside the robot's radius but read as outside it.

**Common cause.** PSNR scores images and F-score scores surface points. Collision checking depends on what a representation says about the *space around* surfaces, and neither metric measures that.

### E4. Recommendation and limits

**I would deploy the segmented sensor cloud:** 0.5% missed collisions, 17.8% false alarms, 28 MB and 0.02 ms per query. The LiDAR depth provides most of the accuracy; the network adds the floor/obstacle split. If memory or speed were critical, I would use the **TSDF with an enlarged query radius**, trading some false alarms for fewer misses. I have not tested that setting. I would not use 3DGS or VGGT alone for collision checking in this room.

**Limits.**
- One scene and one seed. This room has many blank walls, which hurts the image-based methods most.
- The inputs are unequal: B and the TSDF use depth, while 3DGS and VGGT do not. The comparison is of whole pipelines, not of representations alone.
- Test positions cover all heights in the room, but a ground robot's centre would stay near 15 cm. The rates describe a sphere anywhere in the room, not a driving robot's actual path.
- The scene is static. Moved furniture or people would need live sensing.

## Reproducibility

The code archive contains the exact command, configuration and seed for every run (`lab1/RUNS.md`), the saved configs and logs, and the package versions. Every run uses seed 0, except for the unseeded augmentation in Part B (see B1). The code builds on starter commit `539a1b0`.
