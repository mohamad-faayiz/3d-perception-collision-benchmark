# Which 3D map can a robot trust for collision checking?

**Mohamad Faayiz | University of Michigan | ROB 498/599 · 3D Robot Perception**

I tested four ways to represent the same room by asking each map the same question at 2,000 positions. Would a robot with a 15 cm radius hit an obstacle here? The segmented depth cloud missed **0.5% of collisions**. The TSDF had the second-highest surface reconstruction score, yet missed **21.0%**.

[Full report (PDF)](REPORT.pdf) · [Experiment commands](lab1/RUNS.md) · [Results tables](results/tables.md)

![Four held-out camera views above their Gaussian splat renderings. The chair remains recognizable, while the plain wall and door are obscured by stray Gaussians.](results/c/c1_test_views.png)

*Top row: held-out iPhone images. Bottom row: 3D Gaussian Splatting renders from the same camera poses. The first chair view reaches 32.2 dB PSNR, while the blank wall in the second view reaches 8.6 dB. Stray Gaussians in free space also explain many of the collision checker's false alarms.*

## Collision-checking results

All four pipelines used the same positions in observed space in ScanNet++ scene `25aa952aa3`. Ground truth came from the distance to the nearest non-floor mesh surface. A missed collision means an occupied position was labeled free. A false alarm means a free position was labeled occupied.

| Pipeline | Sensor inputs | Surface F-score at 5 cm ↑ | Missed collisions ↓ | False alarms ↓ | Accuracy ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Segmented point cloud | Depth + poses | **0.948** | **0.5%** | 17.8% | **91.7%** |
| 3D Gaussian Splatting | RGB + poses | 0.575 | 3.9% | 86.8% | 58.9% |
| VGGT-1B | RGB¹ | 0.563 | 10.4% | 53.3% | 70.4% |
| TSDF fusion | Depth + poses | 0.826 | 21.0% | **5.6%** | 86.0% |

¹ VGGT predicted cameras and depth from images. Before collision checking, I scaled its reconstruction by **1.34×** using ground-truth camera poses. These rates describe one static room, with queries sampled at multiple heights.

**Where the errors came from.** Of 748 Gaussian-splat false alarms more than 15 cm from every surface, 88% were triggered by a Gaussian whose center was itself more than 15 cm from a surface. The TSDF showed the opposite problem: its missed collisions lay a median of 11 cm from the nearest surface, inside the robot radius. This is consistent with an oblique camera ray overestimating clearance. [Failure analysis](lab1/REPORT_final.md) · [Per-pipeline collision metrics](results/e/e2_table.md)

## Segmentation: choosing a voxel size

I trained a sparse 3D U-Net on 200 ScanNet++ scenes and evaluated it on 20 validation scenes. The **5 cm** model had the highest validation mIoU of the three settings and took **27 ms per scene**, compared with 76 ms at 2 cm. Its mean IoU was **20.3% across 100 semantic classes** and **95.9% for the floor/obstacle split** used by the collision checker. Measured depth supplied the obstacle geometry.

![Validation mIoU peaks at 5 cm voxels, while inference latency drops sharply from 2 cm to 5 cm.](results/b/b2_ablation.png)

[Training curve for the 5 cm model](results/b/vox0.05/curve.png) · [Voxel-size results](results/b/b2_ablation.md) · [Segmentation implementation](lab1/segmentation.py)

## VGGT: the cost of adding camera views

Increasing the input from **8 to 128 views** raised forward-pass time from **0.41 s to 21.75 s** on an RTX 4090 and peak GPU memory from **8.6 GB to 15.2 GB**. The collision benchmark used the 64-view reconstruction.

![VGGT forward-pass time and peak GPU memory at 8, 16, 32, 64, and 128 input views.](results/d/d1_scaling.png)

[Scaling measurements](results/d/d1_scaling.json) · [VGGT reconstruction code](lab1/feedforward.py)

## Reproduce the experiments

From the repository root, set up the environment and run the code checks:

```bash
conda env create -f environment.yml
conda activate rob498
python -m pip install -e .
python scripts/check_env.py --gpu
make test
```

For a full run, prepare the ScanNet++ data using the [dataset guide](lab1/DATA.md), then follow the [run log](lab1/RUNS.md) for segmentation, splatting, VGGT and collision checking in order. The archive includes metrics, plots, split lists and sampled test positions. The full runs also require the dataset, GPU dependencies and model weights.

The [collision checker](lab1/downstream.py) defines each map's occupancy query. The [evaluation script](lab1/run_part_e.py) applies all four to the same test positions. This project builds on the University of Michigan ROB 498/599 [course starter code](https://github.com/bucherb/rob-3d-perception-lab), commit `539a1b0`. The [original starter notes](STARTER.md) describe the shared utilities.
