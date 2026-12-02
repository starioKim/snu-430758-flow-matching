# Affine prior controls

The controls compare full and spherical within-cluster covariance and vary the number of clusters. Run from the project root after preparing the shared confirmation starts and targets.

```bash
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLBACKEND=Agg
python structural_prior_audit.py run
python structural_prior_audit.py collect
```

Slurm CPU array 51857 ran the four regimes separately using `run --regime` and the project's documented Python environment. It used no GPU. Each of the five fresh fitting seeds sees 16,384 unlabeled training samples. K-means is fit separately for each cluster count in {1, 2, 4, 8, 16, 32}. Both covariance families use the same assignments, empirical weights and component means. Spherical covariance uses the trace per dimension of the full empirical covariance. Both share the same trace-scaled ridge. Per seed and covariance family, we choose the cluster count with the highest mean log density on 4,096 separately drawn training-distribution points. No audit samples, latent labels, or known component parameters enter that choice.

The affine sampler routes the first Gaussian coordinate through the Gaussian CDF and mixture weights. The inverse CDF turns its residual within the selected interval back into a Gaussian coordinate. The local mean and Cholesky factor then map the Gaussian point into the component. This incurs routing and affine work and uses zero neural evaluations. The full-covariance eight-cluster branch matches all 20 existing affine prior instances on the same audit starts to a maximum absolute difference of 1.96e-7.

Each fitted prior is scored against 16 shared, independent audit clouds of 2,048 points. Intervals resample the five training seeds and audit clouds while keeping comparisons paired. The selected full-minus-spherical result combines both families' selection rules. Within a fixed cluster count, it varies covariance alone. An independent draw from the known target generator provides a target-to-target comparison. This reference does not influence fitting or selection, and does not represent an error bound.

| Target | Selected K, all seeds and families | SW2, full / spherical | Support-distance W1, full / spherical | Target-to-target SW2 / W1 |
| --- | ---: | ---: | ---: | ---: |
| Thin moons | 32 | 0.0331 / 0.0342 | 0.0288 / 0.9129 | 0.0329 / 0.0187 |
| Thick moons | 16 | 0.0316 / 0.0316 | 0.0250 / 0.0245 | 0.0277 / 0.0234 |
| Thin ring | 8 | 0.0972 / 0.0972 | 0.0237 / 0.0237 | 0.0934 / 0.0240 |
| Thick ring | 8 | 0.0494 / 0.0494 | 0.0274 / 0.0274 | 0.0483 / 0.0265 |

The ring's good eight-component affine result matches the structure of the synthetic target. Its spherical prior performs comparably to full covariance. For thin moons, the best density score occurs at the largest tested cluster count, so the search does not establish an optimal resolution. At that count, the paired full-minus-spherical support-distance change is -0.8841 with a 95% interval of [-0.8945, -0.8723]. The two families' projection scores differ by 0.0011. These controls evaluate the effect of the source prior alone.
