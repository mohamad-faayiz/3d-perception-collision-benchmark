### ground robot (floor not an obstacle): r = 0.15 m, seed 0, 2000 configurations, 55.0% in collision

| representation | FNR (missed collisions) | FPR (false alarms) | recall | precision | accuracy | latency (ms/query) | memory (MB) |
|---|---|---|---|---|---|---|---|
| segmentation | 0.005 | 0.178 | 0.995 | 0.873 | 0.917 | 0.0204 | 28.044 |
| 3dgs | 0.039 | 0.868 | 0.961 | 0.576 | 0.589 | 0.5736 | 42.992 |
| 3dgs-sum | 0.000 | 1.000 | 1.000 | 0.550 | 0.550 | 0.5733 | 42.992 |
| vggt | 0.104 | 0.533 | 0.896 | 0.673 | 0.704 | 0.0118 | 61.035 |
| tsdf | 0.210 | 0.056 | 0.790 | 0.946 | 0.860 | 0.0003 | 9.087 |

### flying robot (every surface): r = 0.15 m, seed 0, 2000 configurations, 56.6% in collision

| representation | FNR (missed collisions) | FPR (false alarms) | recall | precision | accuracy | latency (ms/query) | memory (MB) |
|---|---|---|---|---|---|---|---|
| segmentation | 0.004 | 0.183 | 0.996 | 0.876 | 0.918 | 0.0206 | 30.566 |
| 3dgs | 0.038 | 0.863 | 0.962 | 0.593 | 0.605 | 0.5621 | 42.992 |
| 3dgs-sum | 0.000 | 1.000 | 1.000 | 0.567 | 0.567 | 0.5739 | 42.992 |
| vggt | 0.101 | 0.516 | 0.899 | 0.695 | 0.720 | 0.0128 | 61.035 |
| tsdf | 0.209 | 0.028 | 0.791 | 0.974 | 0.870 | 0.0003 | 9.087 |

What each representation thresholds:
- segmentation: nearest sensor point predicted as one of 99 obstacle classes within r = 0.15 m (918,932/1,001,597 points are obstacles); unobserved space reads free
- 3dgs: max_i a_i exp(-1/2 d^T (S_i + r^2 I)^-1 d) >= 0.61 over 1,127,021 Gaussians kept by the C2 filter; unfitted space reads free
- 3dgs-sum: sum_i a_i exp(-1/2 d^T (S_i + r^2 I)^-1 d) >= 0.61 over 1,127,021 Gaussians kept by the C2 filter; unfitted space reads free
- vggt: nearest predicted point (after Sim(3), scale 1.34 from GT) within r = 0.15 m; unobserved space reads free
- tsdf: trilinearly interpolated signed distance (voxel 0.04 m, truncation 0.23 m) <= robot radius 0.15 m; unobserved voxels count as occupied
