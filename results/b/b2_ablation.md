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
