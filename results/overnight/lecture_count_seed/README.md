# Lecture Figure 2 recipe reconstruction

This diagnostic starts from the recovered marker coordinates in `results/overnight/lecture_figure/lecture_figure_coordinates.npz`. That archive derives from the supplied Lecture 11 PDF, page 21. Its checksum and extraction procedure are in the adjacent lecture-figure audit. The diagnostic does not use the original lecture code.

```bash
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python lecture_count_seed_diagnostic.py
python lecture_recipe_reconstruction.py
```

## Raster evidence

Using the raster coordinates directly and exact continuous time, the strict distance test would reproduce 27, 12, and 3 only for respective cutoffs in (3.6380, 3.7101], (3.8477, 3.9985], and (3.3541, 4.1231] pixels. The intervals have no common value. Matching the rounding of all printed costs instead places an isotropic cutoff of 0.03 data units at 4.7090–4.7139 pixels. Permitting up to 10% horizontal scaling changes the compatible cost range to 4.4041–5.0311 pixels. The first panel's continuous count interval still ends at or below 4.0811 pixels across that range. This rules out an explanation by a common continuous-time scaling alone for these digitized points.

One common raster rule does match all three counts. It tests times j/43 for j=1,…,42, using the cost-compatible isotropic scale. This is a descriptive match found by a grid search. It remains exact in 19 of 256 marker jitter trials and does not identify the lecture's convention. The regenerated, unrounded point clouds give a stronger check below.

## Regenerated points and counts

We screened seeds 0–9999, 13 scalar normal-stream offsets and both point-major and axis-major layouts using both standardized sorted marginals, allowing independent reflection and axis permutation. We then performed joint one-to-one point alignment for the best 32 marginal matches per tested RNG mode. NumPy PCG64 seed 11 at offset zero aligns all 64 Gaussian points to 0.342 pixel RMS per coordinate under independently fitted axis scales. The best joint alignment among retained RandomState and CPU PyTorch candidates exceeds 35 pixels RMS. The scan also recovered the known seed, layout, and offset of a perturbed positive control.

```python
rng = np.random.default_rng(11)
source = rng.standard_normal((64, 2))
target = moons(rng, 64, 0.025)
target = 1.6 * (target - target.mean(axis=0))
```

The existing `flow.moons` generator draws 64 uniform angles, then 64 integer mode indicators, then isotropic Gaussian jitter. The upper and lower arcs have 34 and 30 points. Fitting the geometric radius and jitter from the raster gives 1.599724 and 0.024902 before rounding to the constants above. The source-only fit of a common isotropic pixel scale gives 157.175 pixels per data unit. It predicts both clouds to 0.343 and 0.556 pixel RMS. Regenerated pairings match 62, 60 and 64 of 64 traced raster edges. Full OT, OT in consecutive groups of 16, and identity pairing give the reconstructed costs listed below in the order used on the slide.

| Pairing | Regenerated mean squared cost | Printed | Near-meetings, 48 interior samples | Near-meetings, continuous time |
| --- | ---: | ---: | ---: | ---: |
| Independent | 4.807573 | 4.81 | 27 | 35 |
| OT-16 | 0.993355 | 0.99 | 12 | 15 |
| Full OT | 0.748414 | 0.75 | 3 | 5 |

The sampled rule uses the interior of a 50-point uniform grid, `np.linspace(0, 1, 50)[1:-1]`, and the stated threshold of 0.03. A grid of 51 interior points also gives the same counts. We use the 48-point rule for the ensemble. This is one compatible convention inferred by comparing the stated counts, with no claim it is the original time grid.

## Independent ensemble

The same reconstructed point recipe and fixed count convention were applied to 500 independent draws, using child generators from NumPy SeedSequence root 318521. All three methods share the two clouds within each draw. Intervals resample whole paired draws 10,000 times. Bootstrap intervals below are for the mean, rather than variability between single draws.

| Pairing | Mean squared cost | Mean near-meetings [95% interval] | Empirical rank range of the figure's near count |
| --- | ---: | ---: | ---: |
| Independent | 4.5205 | 30.514 [29.996, 31.032] | 26.2–32.6% |
| OT-16 | 1.1766 | 12.746 [12.424, 13.068] | 38.8–48.2% |
| Full OT | 0.7267 | 2.666 [2.518, 2.814] | 50.8–71.4% |

Relative to independent pairing, the ratio of OT-16's mean cost reduction to full OT's mean reduction is 88.14% [87.85%, 88.42%]. Seed 11 recovers 93.97% using unrounded costs and ranks at the 98.8th percentile of individual draw ratios. The near-count rank ranges show the fractions strictly below and at or below the figure's counts to represent tied counts explicitly.

`diagnostic.json` logs the common scale and timing checks and RNG search. `regenerated_recipe.json` and `regenerated_clouds.npz` contain the source-only pixel calibration and point/assignment reconstruction. `independent_ensemble.json` and `independent_ensemble_draw_metrics.npz` record the bootstrap summaries and raw draw-level costs and counts.
