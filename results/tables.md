**Lab 1 -- representation comparison**

| representation | fidelity | memory (MB) | build time (s) | query latency (ms) | task metric | task FN rate |
|---|---|---|---|---|---|---|
| Learned segmentation (B) | 0.9484 | 28.0436 | 909.0523 | 0.0204 | 0.9175 | 0.0045 |
| 3D Gaussian Splatting (C) | 0.5754 | 42.9924 | 942.2223 | 0.5736 | 0.5885 | 0.0391 |
| Feed-forward / VGGT (D) | 0.5626 | 61.0352 | 9.7643 | 0.0118 | 0.7035 | 0.1035 |
| TSDF baseline (E2) | 0.8262 | 9.0867 | 2.3017 | 0.0003276 | 0.8595 | 0.2098 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, NVIDIA GeForce RTX 4090, eval scene 25aa952aa3 (ScanNet++ iPhone)_

fidelity = reconstruction F-score at 0.05 m vs the GT mesh. task metric = collision-classification accuracy, ground robot of radius 0.15 m, 2,000 configurations in observed space (seed 0). memory = what the query holds. build time: B = training time (5 cm, 100 epochs), C = 3DGS fit, D = VGGT forward (64 views), E2 = TSDF fusion of 263 depth maps (depth already loaded). Flips found: {"accuracy": [["3dgs", "vggt"]], "1-FNR": [["tsdf", "3dgs"], ["tsdf", "vggt"]]}

---

**Part B1/B2 -- segmentation, 20 val scenes, point-level mIoU (100 classes, xyz only, from scratch)**

| voxel (m) | val mIoU | best epoch / 100 | train time (min) | latency (ms/scene) | peak GPU (MB) |
|---|---|---|---|---|---|
| 0.02 | 0.1919 | 91 | 29.7604 | 75.4575 | 1652.6113 |
| 0.05 | 0.203 | 82 | 15.1509 | 27.1316 | 668.1855 |
| 0.1 | 0.1812 | 86 | 21.4311 | 24.0836 | 522.3521 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, NVIDIA GeForce RTX 4090, 200 train / 20 val ScanNet++ scenes (lab1/splits)_

| voxel (m) | mIoU | latency (ms/scene) | peak GPU (MB) |
|---|---|---|---|
| 0.02 | 0.192 | 75.5 | 1653 |
| 0.05 | 0.203 | 27.1 | 668 |
| 0.10 | 0.181 | 24.1 | 522 |

Largest IoU drop, 0.02 m -> 0.10 m:

| class | IoU fine | IoU coarse | drop |
|---|---|---|---|
| tv | 0.790 | 0.163 | 0.627 |
| telephone | 0.177 | 0.000 | 0.177 |
| microwave | 0.229 | 0.061 | 0.167 |
| backpack | 0.152 | 0.000 | 0.152 |
| jacket | 0.141 | 0.003 | 0.139 |
| heater | 0.603 | 0.467 | 0.136 |
| keyboard | 0.134 | 0.000 | 0.134 |
| doorframe | 0.261 | 0.136 | 0.126 |
| smoke detector | 0.116 | 0.000 | 0.116 |
| electrical duct | 0.144 | 0.029 | 0.115 |
| ceiling lamp | 0.757 | 0.645 | 0.111 |
| cabinet | 0.248 | 0.156 | 0.092 |
| whiteboard | 0.547 | 0.459 | 0.088 |
| sofa | 0.224 | 0.139 | 0.084 |
| table | 0.706 | 0.637 | 0.068 |

---

**Part B3 -- mIoU versus what the task needs (5 cm model, val)**

| quantity | IoU |
|---|---|
| mIoU, all 100 classes | 0.203 |
| mIoU, 10 most frequent classes | 0.7001 |
| mIoU, remaining classes present | 0.1523 |
| task IoU: floor | 0.931 |
| task IoU: obstacle (not floor) | 0.9871 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, NVIDIA GeForce RTX 4090, 200 train / 20 val ScanNet++ scenes (lab1/splits)_

---

**Part C -- 3DGS on the eval scene (C1: 37 held-out views; C3: vs GT mesh)**

| quantity | value |
|---|---|
| PSNR (dB) | 18.3146 |
| SSIM | 0.8719 |
| LPIPS (VGG) | 0.4338 |
| Gaussians | 1625090 |
| fit time (s) | 942.2223 |
| peak GPU (MB) | 3336.1489 |
| model memory (MB) | 365.7544 |
| C2 kept Gaussians | 1127021 |
| C3 precision @ 0.05 m | 0.4543 |
| C3 recall @ 0.05 m | 0.7845 |
| C3 F-score | 0.5754 |
| C3 accuracy median (m) | 0.0699 |
| C3 completeness median (m) | 0.0216 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, NVIDIA GeForce RTX 4090, gsplat 1.5.3, 30000 iters, 960x720, scene 25aa952aa3_

---

**Part D -- VGGT-1B, images only (no poses, no intrinsics)**

| views | forward time (s) | peak GPU (MB) |
|---|---|---|
| 8 | 0.4136 | 8632.2651 |
| 16 | 0.906 | 8949.7891 |
| 32 | 3.6556 | 9574.5161 |
| 64 | 9.7643 | 10870.2222 |
| 128 | 21.7477 | 15224.8052 |

_Conditions: seed=0, recon_threshold_m=0.05, robot_radius_m=0.15, NVIDIA GeForce RTX 4090, bf16, evenly spaced training frames, scene 25aa952aa3_

Main run (64 views): ATE RMSE 0.076 m, rotation error 3.27 deg, Sim(3) SCALE 1.340; D3 @ 0.05 m: precision 0.628, recall 0.509, F 0.563, accuracy median 0.039 m, completeness median 0.049 m.
