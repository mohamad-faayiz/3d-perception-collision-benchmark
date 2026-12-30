C2 filter sensitivity (threshold 5 cm, 1,625,090 Gaussians, GT = 200k mesh samples, seed 0)

| setting | kept | acc median (m) | comp median (m) | precision | recall | F |
|---|---|---|---|---|---|---|
| default: opacity > 0.1, max scale 0.5 m, needle ratio 10 | 69.4% | 0.070 | 0.022 | 0.454 | 0.784 | 0.575 |
| max scale 0.10 m | 69.2% | 0.064 | 0.022 | 0.465 | 0.767 | 0.579 |
| max scale 0.05 m | 68.4% | 0.055 | 0.025 | 0.488 | 0.711 | 0.579 |
| opacity > 0.5 | 61.4% | 0.079 | 0.022 | 0.436 | 0.781 | 0.560 |
| opacity > 0.5 + max 0.10 m | 61.2% | 0.072 | 0.022 | 0.448 | 0.767 | 0.566 |
| no filter, Gaussian centres only | 100% | 0.035 | 0.031 | 0.547 | 0.661 | 0.599 |

Reported numbers use the DEFAULT row (chosen before looking at GT); the rest is sensitivity only.
