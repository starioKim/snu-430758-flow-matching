# Local quadratic charts on thin 3D surfaces

This audit tests whether the local-chart approach still helps when the tangent has two coordinates. The three targets are a unit sphere, two concentric spheres of radii .92 and 1.08, and two intersecting unit spheres with centers .55 on either side of the origin. Each target samples its surfaces uniformly, mixes them with equal weights, and adds isotropic Gaussian noise with standard deviation .02.

At fixed `K = 8` and `16`, the affine and quadratic models share the same K-means partition and local PCA frame. The quadratic models use a Gaussian tangent and a conditional Gaussian normal whose mean includes both squared terms and the tangent cross term. The adaptive variant fits an optional second conditional normal and chooses it using held-out training log density in each cell. A matched full-covariance Gaussian mixture runs EM from the affine initialization. All four methods use zero neural evaluations. The adaptive branches have constant mixture weights within a cell.

Five independent fit seeds each use 8,192 training points and 4,096 independent validation points. The 16 evaluation clouds each contain 2,048 fresh points. All methods share the initial Gaussian draws. The crossed bootstrap resamples fit seeds and evaluation clouds and retains pairing. The primary contrast is adaptive branching versus one quadratic normal at `K = 8` on the concentric shells. The full protocol was saved before fitting.

Support error is Wasserstein-1 between distributions of distance to the exact nearest sphere, divided by .02. The sphere centers and radii are used to generate data and calculate these audit distances. The fitted models receive only points. The coverage score compares the masses in 24 equal-area angular bins per nearest sphere. The nearest-sphere labels can be ambiguous around intersections. The real–real reference uses independent samples from the same target.

| Target | Cells | Affine | One quadratic | Adaptive quadratic | Full GMM | Adaptive minus one quadratic, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single sphere | 8 | 4.338 | .395 | .277 | 4.492 | −.117 [−.143, −.092] |
| Single sphere | 16 | 1.941 | .138 | .127 | 1.987 | −.012 [−.018, −.005] |
| Concentric shells | 8 | 2.723 | 1.516 | .201 | 2.941 | −1.315 [−1.330, −1.300] |
| Concentric shells | 16 | 1.645 | 1.437 | .046 | 1.786 | −1.391 [−1.403, −1.378] |
| Crossing spheres | 8 | 6.195 | 4.221 | 2.827 | 5.695 | −1.394 [−1.510, −1.292] |
| Crossing spheres | 16 | 4.320 | 2.606 | 1.411 | 3.634 | −1.195 [−1.361, −1.005] |

The table reports support-distance W₁/σ. With eight cells on concentric shells, adaptive branching raises SW₂ by .00121 [.00106, .00138] and coverage TV by .00363 [.00164, .00594] relative to the one-quadratic model. At 16 cells the adaptive local error is .046, with a real–real reference of .022, and the paired SW₂ and coverage intervals span zero. All 120 candidate conditional fits on the shells converged. The validation rule repeatedly selects two normals even on the single sphere at eight cells, so the component count reflects density approximation.

Crossing spheres retain the trade-off at both counts. At eight cells, the adaptive model reduces local error from 4.221 to 2.827 while raising SW₂ from .0420 to .0806, with paired change +.0386 [.0278, .0521]. Coverage TV also rises by .0094 [.0037, .0160]. At 16 cells, SW₂ rises by .0126 [.0049, .0223]. Six of the 30 full-GMM fits reach their EM cap without convergence, all on crossing spheres. The archive includes convergence and variance-floor flags for each conditional fit.

The [comparison figure](comparison.pdf) shows held-out means and crossed 95% bootstrap intervals at both component counts for concentric and crossing surfaces. Dashed lines mark the independent real–real support-distance references. Rebuild the figure from the saved results with `python plot_surface_charts.py` from the repository root.

Recompute the experiments from the repository root. This command uses two CPU threads and writes to a fresh directory.

```bash
MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python surface_chart_audit.py --output /tmp/flow_matching_surface_audit
```

[Protocol](protocol.json) · [Paired results and diagnostics](results.json)
