# When does a tangent-dependent branch probability help?

Each model uses the same K-means tangent cells and Gaussian tangent draws. Within a split cell, either a constant probability or a logistic function of the clipped tangent coordinate chooses between two quadratic normal branches. Both fits start from the same split at the median normal residual. A separate training validation draw decides whether each cell keeps two branches. The fit and full-GMM control use K=8 and K=16. All methods use zero neural calls.

The three sampled laws share the same arc geometry and noise. The outer arc is equally likely everywhere in the stationary law. The two varying laws change its prevalence with angle, with only 8.07% of target samples on the outer arc in the rare law. Generated and target samples are assigned to the nearest exact arc only for evaluation. The primary score measures conditional outer-arc prevalence error across 24 bins of **observed** polar angle. Nearest-arc labels disagreed with the known target labels on one of 32,768 target points in each law. Every evaluated angle bin contained generated points.

| Target law | K | Constant MAE | Logistic MAE | Paired change with 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 8 | 0.06735 | 0.06814 | +0.00079 [−0.00019, +0.00168] |
| Stationary | 16 | 0.06990 | 0.06528 | −0.00462 [−0.00719, −0.00192] |
| Angle-varying | 8 | 0.15708 | 0.07623 | −0.08086 [−0.08655, −0.07560] |
| Angle-varying | 16 | 0.08592 | 0.05956 | −0.02636 [−0.03139, −0.02166] |
| Rare angle-varying | 8 | 0.04743 | 0.03858 | −0.00885 [−0.01068, −0.00705] |
| Rare angle-varying | 16 | 0.03548 | 0.03301 | −0.00247 [−0.00423, −0.00077] |

At K=8 the logistic gate follows the rare arc's angular profile more closely and reduces joint branch–angle TV from 0.13049 to 0.12642. It also increases average outer mass from 8.28% to 8.95%, moving it farther above the 8.07% target. The paired difference in absolute mass error spans zero at K=8. At K=16 the absolute mass error increases by 0.00211 [0.00055, 0.00374]. The K=8 width difference spans zero. In this primary comparison both models activated the two-normal option in all 40 cells across the five seeds. The fitted logistic gate encountered its probability constraint in 36 of those cells during training.

The single-normal control shows why branch occupancy and width belong together. Its rare K=8 prevalence MAE is 0.03538, and its width error is 0.879 compared with 0.063 for the logistic fit. Nearest-arc assignment counts points in the gap as members of one arc. On the rare K=16 law, full GMM EM gives lower prevalence MAE and marginal mass error than either two-normal chart, while its width error is 0.200 versus 0.048 for the logistic model. The gate constrains each local probability to the interval from 0.05 to 0.95. This can limit the fidelity of rare conditional troughs. The stationary law is constant in the sampled angle, while noisy observed-angle bins can still fluctuate.

All 720 conditional candidate fits met the stopping tolerance. Both gate families selected the same split cells in all 30 fits. Intervals separately resample five fit seeds and 16 audit clouds. The archive contains both the forced two-branch comparison and each model's validation-selected version. Each split cell adds one coefficient and a sigmoid when using the logistic gate instead of constant weights.

Run from the project root.

```bash
MPLBACKEND=Agg MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 \
  python gated_branch_audit.py --threads 2
```

[Angular profiles](profiles.pdf) · [Frozen protocol](protocol.json) · [Complete paired results](results.json)
