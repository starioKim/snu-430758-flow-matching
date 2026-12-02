# Does a quadratic chart reduce the number of mixture components?

Each component starts from a Gaussian tangent coordinate and adds a conditionally Gaussian normal coordinate. The quadratic model fits the normal mean as \(a+bu+c(u^2-1)\). Its triangular map gives a closed-form density and uses zero neural evaluations. The affine and quadratic maps share the same K-means assignment, component weights, PCA frame and tangent scale. The fitted \(c=0\) control reproduced the full affine samples to within \(4.5\times10^{-15}\). Full-covariance EM starts from the same affine fit and can move the components.

Five regimes each use five fit seeds, five candidate component counts, and 16 audit clouds of 2,048 points. Each fit sees 8,192 training points. It chooses its component count using log density on a separate 4,096-point training draw. The primary comparison uses eight components in both arms. Its 95% intervals resample the fit seeds and audit clouds jointly.

| Audit distribution | Affine width error | Quadratic width error | Paired change with 95% interval |
| --- | ---: | ---: | ---: |
| Thin moons | 0.969 | 0.182 | −0.786 [−0.800, −0.772] |
| Broad moons | 0.0505 | 0.0639 | +0.0134 [+0.0101, +0.0166] |
| Thin ring of modes | 0.02418 | 0.02423 | +0.00004 [−0.00013, +0.00023] |
| Broad ring of modes | 0.02848 | 0.02844 | −0.00005 [−0.00017, +0.00009] |
| Nearby thin arcs | 1.415 | 1.419 | +0.0036 [+0.0004, +0.0066] |

Width error is the Wasserstein-1 distance between distributions of nearest-support distances, divided by target noise \(\sigma\). On thin moons, eight quadratic components also lower global SW2 from 0.04213 to 0.04079. Sixteen affine components still give lower width error and SW2 than eight quadratic components. The training-only density rule chooses fewer than 32 quadratic components in three of the five thin-moon fits, but the selected quadratic runs have worse average width error than the selected affine runs.

The nearby-arcs case separates curvature from assignment. When a cell receives both branches, its single normal Gaussian can spread mass into the intervening gap. At the selected 32 components, width error was 0.558 for affine maps, 0.538 for quadratic maps and 0.066 for EM. Four of the five selected EM fits on nearby arcs reached the 60-iteration cap, so the result describes the capped EM baseline. The quadratic model also assumes constant normal variance and extrapolates its parabola beyond the fitted patch.

At fixed K, each affine–quadratic pair has identical routed Gaussian starts within every component. The density-selected pair shares the global Gaussian cloud and also shares the routed starts when both arms select the same K. Different component counts or refitted EM weights change the routing. The result JSON contains per-seed routing hashes and library and BLAS versions.

Run from the project root with the archived confirmation clouds in `overnight/confirm`.

```bash
MPLBACKEND=Agg MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python quadratic_chart_audit.py --threads 2
```

[Figure](comparison.pdf) · [Frozen protocol](protocol.json) · [Complete paired results](results.json)
