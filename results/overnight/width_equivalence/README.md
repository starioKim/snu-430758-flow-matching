# How close are the matched-time width estimates?

The original comparison uses four Euler calls on thin moons. It subtracts OT-64 width error from longer-trained OT-16 width error. Width is the Wasserstein-1 distance between generated and real nearest-support radii, divided by the target noise scale. The CPU and A6000 fits share ten seed labels and twelve audit clouds, so the two results are shown separately.

The tolerance for this retrospective check is the median width score between two independent real clouds of 2,048 points, the original audit cloud size. A new seed generates 2,048 independent real-cloud pairs. The median is **0.02104** with an order-statistic interval of **[0.02053, 0.02141]**. This gives a reference for typical finite-cloud variation on thin moons. The 95th percentile across individual real-cloud pairs is 0.03936.

| Matched training time | OT-16 and OT-64 mean seconds | Width difference and archived paired 95% interval | Symmetric margin needed to contain the interval |
| --- | ---: | ---: | ---: |
| CPU process time | 15.536 and 15.473 | −0.05325 [−0.13177, +0.02286] | Above 0.13177, or about 6.26 times the real-cloud reference |
| A6000 training-loop wall time | 17.829 and 17.758 | −0.06019 [−0.13699, +0.01278] | Above 0.13699, or about 6.51 times the real-cloud reference |

Both intervals cross zero and extend beyond the symmetric reference tolerance. The A6000 interval allows OT-16 to improve width by more than the reference scale, with its upper endpoint below the positive tolerance. The CPU interval also allows a worsening beyond the tolerance. These conclusions persist at both endpoints of the median calibration interval. Both archived intervals extend beyond four times the reference and fit inside eight times the reference. Those wider margins describe sensitivity to the chosen scale.

This is a retrospective containment check of existing paired bootstrap intervals. Its scope is four-call width on thin moons. The archived global projection differences favor OT-64 on both devices, with paired mean SW2 increases of 0.00401 on CPU and 0.00358 on A6000 for OT-16.

Run `python course_width_equivalence.py` from the project root. The script reads the archived CPU and A6000 summaries and simulates calibration draws only. [Calibration pairs and interval calculations](summary.json)
