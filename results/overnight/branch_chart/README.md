# Two normal branches inside a tangent cell

A local quadratic chart uses one Gaussian around its fitted normal mean. If a K-means cell contains two nearby curves, that Gaussian can spread probability between them. This test replaces it with up to two conditional Gaussians, each with a quadratic mean and a bounded constant variance. The tangent distribution and K-means partition stay fixed. Sampling reuses the normal Gaussian draw to select a branch and recover a standard Gaussian inside it through its conditional quantile. The resulting model has an exact likelihood and uses zero neural evaluations.

The study covers six regimes, five fit seeds per regime, and K in {2, 4, 8, 16, 32}. Each fit uses 8,192 points and two separate 4,096-point training-only validation draws. The first chooses one or two normals in each cell. The second chooses K by exact mixture log density. Every arm uses the same initial Gaussian draws and 16 independent audit clouds of 2,048 points. At fixed K, the chart arms also share component routes and tangent samples.

| Fixed K=8 | One-normal width error | Adaptive width error | Paired change with 95% interval |
| --- | ---: | ---: | ---: |
| Thin moons | 0.182 | 0.176 | −0.0061 [−0.0127, −0.0012] |
| Broad moons | 0.0639 | 0.0560 | −0.0079 [−0.0120, −0.0044] |
| Thin ring of modes | 0.0242 | 0.0242 | 0.0000 [0.0000, 0.0000] |
| Broad ring of modes | 0.0284 | 0.0284 | 0.0000 [0.0000, 0.0000] |
| Nearby arcs | 1.419 | 0.051 | −1.368 [−1.382, −1.355] |
| Crossing arcs | 1.481 | 0.580 | −0.901 [−0.932, −0.865] |

Width error is Wasserstein-1 between nearest-support distance distributions, divided by noise scale. On nearby arcs, the primary comparison also improved global SW2 from 0.03596 to 0.03488. Every adaptive fit selected eight tangent cells with sixteen total normal branches. The one-normal and full-GMM arms both selected 32 cells. At those selected counts, adaptive width error was 0.051 versus 0.538 for one normal and 0.066 for full GMM EM. Its mean global SW2 was slightly higher than both, with paired intervals spanning zero. All 40 branch fits used by the selected nearby-arcs arm converged within the cap.

Crossing arcs expose a remaining trade-off. At K=8 the adaptive arm lowered width error and increased global SW2 by 0.00143 [0.00057, 0.00224]. The validation rule still selected 32 tangent cells in all four arms. At that count, adding two or three normal branches lowered width error from 0.111 to 0.056 and increased SW2 from 0.03731 to 0.03743. In both rings at K=8 the adaptive rule chose zero extra normals. At the selected counts for broad moons, the adaptive rule increased width error from 0.0241 to 0.0330.

All arms use zero neural evaluations. Each split cell adds five parameters and one Gaussian CDF/inverse-CDF pair at sampling. Of 1,860 candidate cell fits, 412 reached the 60-update cap and 401 were still outside convergence tolerance at that point. Thirty-two candidate fits touched a variance floor. Six of 150 full-GMM fits exhausted the same cap. The archive includes convergence flags, per-cell train-only branch decisions, fit times, and pointwise paired bootstrap intervals. The model holds branch probabilities constant as the tangent coordinate varies.

Run from the project root with the archived confirmation clouds in `overnight/confirm`.

```bash
MPLBACKEND=Agg MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python branch_chart_audit.py --threads 2
```

[Figure](comparison.pdf) · [Frozen protocol](protocol.json) · [Complete paired results](results.json)
