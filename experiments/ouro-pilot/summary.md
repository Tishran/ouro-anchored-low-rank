# Ouro replication and numerical linear algebra experiments

Pass-four held-out perplexity was 9.618 for dense, 18.004 for anchor-only, and 31.760 for the best observed anchored low-rank arm.

The pilot used 256 calibration, 32 validation and 32 test articles, with 64 decode steps each. The 24 physical layers were fit and tested at fixed depth. Raw repeated timings, per-article metrics and projection plots are in `pilot/`.

## Method-note fits

Each layer and pass used 2,048 calibration rows and 512 held-out rows sampled across all respective articles. Input-space and projection-output-space fits use separate objectives. All linear algebra used FP32. Fit timing excludes trace capture and separately recorded weight QR and output-coordinate transforms. Full SVD time is shared across its four rank prefixes. CUR includes the cost of randomized pivot selection. These are calibration and diagnostic costs.

Median held-out relative RMS projection error across the 24 layers, rank 32, pass four.

| Objective | Arm | Full SVD | Power (16) | Randomized | CUR |
|---|---|---:|---:|---:|---:|
| input | direct | 0.5760 | 0.5764 | 0.5790 | 0.7027 |
| input | anchored | 0.5146 | 0.5146 | 0.5164 | 0.5871 |
| output | direct | 0.5615 | 0.5616 | 0.5629 | 0.6774 |
| output | anchored | 0.5045 | 0.5047 | 0.5060 | 0.5720 |

Block power reached 99% of exact same-rank calibration energy by iteration 16 in 1151/1152 fits. Per-site spectral gaps and iteration counts are in `method/convergence.csv`. The known-spectrum check reproduced the squared singular-value ratio per normal-operator iteration.

## Whole-loop dynamics

Eight held-out tokens were probed in FP32 with fixed pass-specific historical KV. The whole-loop Jacobian acts on the current token's boundary state. Radius estimates use 32-step Arnoldi with Ritz residuals. The successive-update ratios measure the actual path across different pass-specific maps. A local Jacobian probe cannot establish global contraction or explain low rank causally.

| Pass | Median Ritz radius | Relative Ritz residual | Observed increment ratio |
|---|---:|---:|---:|
| 2 | 1.718 | 0.0008599 | 1.842 |
| 3 | 1.113 | 8.504e-06 | 0.485 |
| 4 | 1.064 | 0.0003014 | 0.508 |

Dense held-out perplexity with actual extended-depth caches was 9.618 at 4 passes, 10.090 at 5 passes, 10.164 at 6 passes.

The SVD, CUR and power comparisons measure local held-out projection error. The standard pilot CSVs contain the end-to-end rollout and eager timing results for its original weighted factors.

## Measurements and plots

- [Held-out pass-four rollout](pilot/test-pass4.csv) and [per-article metrics](pilot/test-pass4-paired.csv).
- [Per-layer projection error](pilot/projection.csv) and rank sweeps on [validation](pilot/rank-error-validation.png) and [test](pilot/rank-error-test.png).
- Original PyTorch hook benchmark at [batch one](pilot/timing-batch1.csv) and [batch four](pilot/timing-batch4.csv).
- [Subspace solver comparisons](method/site-medians.csv), [projection-error plot](method/projection-methods.png), and [convergence by layer, pass and rank](method/convergence.csv).
- [Loop Jacobian measurements](method/jacobian.csv) and [depth comparison](method/depth-summary.csv).
- [Matched PyTorch in-forward follow-up](forward/summary.md).
