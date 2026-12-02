# Can a train-only support recover the solver ordering?

Euler and midpoint each use four calls to the same OT-16 flow model. The local score compares two distributions of distances to a support, one from generated points and one from independent real points on the same audit cloud. Positive midpoint-minus-Euler means Euler has lower local width error. Global sliced Wasserstein is computed independently of any support.

The fitted support uses 8,192 training points per regime. Exact log density on a separate 4,096-point training draw chooses K from {2, 4, 8, 16, 32}. A cell uses a quadratic patch over its 1st to 99th tangent percentiles when its tangent-to-normal variance ratio is at least four. Other cells use their centers. The model fits sampled coordinates. Audit targets appear after the fit is locked, and analytic support distances enter the final comparison.

The selected fit has 32 quadratic patches for thin moons, 16 centroid points for broad moons, and eight centroid points in each ring. Each patch is stored as a dense, bounded grid. A derivative bound certifies at most 0.0002 raw-coordinate error in any nearest-node distance. It also bounds numerical error in the width-score difference by 0.0004 raw units. The fit and per-solver blind scores are written before the exact support is used for comparison. Shared Gaussian starts and teacher hashes are verified. Original discovery endpoints match their archived samples bit for bit on replay.

## Original cohorts

| Regime | Discovery exact → train-only gap | Confirmation exact → train-only gap |
| --- | ---: | ---: |
| Thin moons | +0.470 → +0.464 | +0.719 → +0.711 |
| Broad moons | +0.093 → +0.069 | +0.090 → +0.067 |
| Thin ring | +1.556 → +1.555 | +0.557 → +0.556 |
| Broad ring | −0.017 → −0.018 | +0.007 → +0.006 |

The table divides raw width gaps by the known noise scale after comparison. The mean solver order matches in all eight cases. Both intervals span zero for the broad-ring confirmation. Thin and broad moons favor midpoint on global SW2 and Euler on width under either support. Thin rings favor Euler on both scores. For broad moons, the train-only support overestimates the average real-target radius by about 60% and shrinks the width-score gap by about 25%.

## Fresh confirmation with 20 new model seeds

| Regime | Train-only width gap, 95% interval | Exact width gap, 95% interval | Global SW2 gap, 95% interval |
| --- | ---: | ---: | ---: |
| Thin moons | +0.528 [0.441, 0.607] | +0.534 [0.446, 0.614] | −0.00439 [−0.00680, −0.00191] |
| Thin ring | +1.165 [0.810, 1.530] | +1.169 [0.815, 1.535] | +0.01005 [0.00817, 0.01202] |

Both methods agree on the local solver order in all 320 thin-moon seed–cloud pairs and 319 of 320 thin-ring pairs. Across all ten regime–cohort comparisons, their mean orders agree in ten and their intervals resolve the same direction in nine. Intervals are conditional on the frozen support fits and resample both model seeds and audit clouds.

Using eight patches for fresh thin moons gives nearly the same width gap as the selected 32-patch fit, +0.531. Forcing 32 centers on the fresh thin ring retains a positive gap of +0.942, but underestimates the mean real-target radius by 39%. These fixed-count checks separate robustness of the solver ordering from sensitivity of the metric scale.

## Reproduction

From the project root, provide the discovery, confirmation and [Fresh20 sample archives](../fresh20/). The sampler receipts include teacher hashes. For legacy discovery archives without these hashes, pass a complete rebuilt `methods` directory with `--discovery-replay` to verify its samples against the legacy arrays.

```bash
MPLBACKEND=Agg MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python surrogate_support_audit.py all --threads 2
```

[Frozen support fit](fit_lock.json) · [Paired comparisons](comparison.json) · [Figure](comparison.pdf)
