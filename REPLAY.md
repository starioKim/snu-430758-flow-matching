# Result and seed index

| Report item | Exact inputs, settings, and results |
| --- | --- |
| Abstract, §1 and Fig. 1, one versus two midpoint steps | [CPU plot and median distances](plot_moon_steps.py) use the first `midpoint_width` checkpoint (seed 18013) and the first 2,048-point test set in the [moon archive](results/overnight/moon_reference_inputs.tar.gz). The [solver scores](results/overnight/moon_flow_reference.json) cover all nine seeds and 16 sets. [Aggregate comparisons](results/overnight/course_report_checks.json) under `midpoint_step_comparison` give the ratios of means, paired changes and number of seeds showing both effects. |
| §2 and Fig. 2, Lecture 11 costs, stroke matches, counts, and 500-draw ensemble | [Recipe and independent draws](results/overnight/lecture_count_seed/README.md), [regenerated points and strokes](results/overnight/lecture_count_seed/regenerated_recipe.json), [grid enumeration](results/overnight/lecture_count_seed/grid_bounds.json), [ensemble settings and results](results/overnight/lecture_count_seed/independent_ensemble.json). Matrices and starts are in the same directory. |
| §3 and Table 1, 20-seed OT comparison | [Model settings](regimes_config.json), [seed and audit protocol with paired scores](results/overnight/fresh20/coupling.json) under `confirmation`, [path RMS](results/overnight/course_trajectory_audit.json), and [real-cloud references, adjusted intervals, and four-seed ring subsets](results/overnight/course_report_checks.json). |
| Fig. 3, ring-width scores by seed | [Per-seed paired widths, medians, and four-seed subsets](results/overnight/course_report_checks.json). |
| Supplemental CPU-matched OT timing | [Moons](results/overnight/course_cost_moons_002.json) and [ring](results/overnight/course_cost_ring8_002.json) contain the timing seeds, fit budgets, paired fit and cloud seeds, and per-cell scores. |
| §3, four-call Euler to midpoint change | [Fixed-solver results](results/overnight/fresh20/fixed_solver.json) contain midpoint minus Euler under `regimes.moons_002.sw2.right_minus_left`. Multiply by −1 and reverse interval endpoints to express the .0044 [.0019, .0068] reduction. |
| §4 and Fig. 4, train/evaluation interaction and RK4 convergence | [Training protocol](results/overnight/moon_rollout_factorial.json), [fine solver, same-start RMS, and quantile decomposition](results/overnight/moon_flow_reference.json), [weight blend](results/overnight/moon_solver_weights.json), and [conditional width](results/overnight/moon_local_width.json). The reference uses 256 RK4 steps, or 1,024 velocity calls. The two-call and four-call midpoint samples use one and two steps, respectively. |
| §5 and Table 2, loss ablation, projection error, width, and angular mass | [Projection-only controls](results/overnight/moon_projection_control.json), [velocity controls](results/overnight/moon_flow_reference_velocity.json), [fine reference](results/overnight/moon_flow_reference.json), [angular sensitivity](results/overnight/moon_angular_resolution.json), and [coverage controls](results/overnight/moon_rollout_factorial.json). The optional coverage loss compares branch probability and cumulative position along curves fit on training samples. The .10 width margin and .003 four-bin gain come from the [earlier validation rule](results/overnight/moon_midpoint_secondary.json). |
| §5, held-out Fashion-MNIST | [Frozen PCA preprocessing and official test split](results/overnight/fashion/midpoint_mass.json), [Euler, midpoint and velocity comparisons](results/overnight/course_fashion_crossed.json), [25 checkpoints and evaluation inputs](results/overnight/course_fashion_inputs.tar.gz). Each model uses 6,500 updates and five paired seeds. For the RK4 width gains, negate the `pca_anchor_radius_w1` differences under `paired_contrasts` for `euler_radius_minus_velocity` and `radius_only_minus_velocity` at `rk4_1024`, reversing the interval endpoints. For each seed, average the four held-out sets. Pixel scores use 128 fixed projections of decoded samples against real pixels. |

The two metrics for each of the two synthetic targets form the four-comparison family in the adjusted Table 1 analysis. Other paired intervals are pointwise. The real-cloud reference uses two independent 2,048-point samples per pair and the same directions as model evaluation. The four-seed sensitivity holds the 16 evaluation clouds fixed and enumerates all 4,845 subsets. The middle 95% of subset means spans 2.10 to 6.10. The OT-16 and OT-64 medians are 2.23 and 1.59. The median of paired gaps is .639 [.529, .937], and 19 of 20 paired gaps favor OT-64.

At equal updates, both coverage-penalized arms clear the original four-bin thresholds. At matched time, Euler and midpoint pay width costs of .159 [.140, .177] and .127 [.106, .147]. Their four-bin TV improvements are .0045 [.0009, .0083] and .0041 [.0015, .0071]. Both width costs exceed .10 and both angular lower bounds fall short of .003. With eight angular bins, the equal-update Euler angular lower bound falls to .0026. [Coverage controls](results/overnight/moon_rollout_factorial.json) · [Bin sensitivity](results/overnight/moon_angular_resolution.json)

## CPU evidence and report figures

Run the [quick start](README.md#cpu-quick-start) first. The following commands regenerate the additional evidence files:

```bash
python lecture_recipe_reconstruction.py
python course_report_checks.py --out /tmp/course_report_checks.json
fashion=$(mktemp -d)
tar -xzf results/overnight/course_fashion_inputs.tar.gz -C "$fashion"
python course_fashion_solver_check.py --crossed --work "$fashion" --pack "$fashion/evaluation.npz" --out "$fashion/scores.json"
```

The Fashion pack contains the shared latent starts, training anchors, and held-out projected quantiles/radii. The solver audit verifies each checkpoint hash and checks the coarse scores against the prior evaluation before reporting fine scores.

## Refit and complete replay

The [20-seed CPU protocol](results/overnight/fresh20/README.md) documents training and evaluation. For timing-matched CPU fits, use the locked update counts:

```bash
for regime in moons_002 ring8_002; do
  python course_cost_control.py --regime "$regime" \
    --budget-receipt "results/overnight/course_cost_${regime}.json" \
    --work "reproduction/cpu_time/${regime}" --out "reproduction/cpu_time/${regime}.json"
done
```

To refit any submitted thin-moon arm on CPU at its locked update count, use the same extracted inputs as the quick start. This reproduces the training protocol, so the A6000's measured wall time stays in the original results.

```bash
python course_moon_cpu_refit.py --arm midpoint_width --seed 18013 \
  --audit-pack "$inputs/factorial/clouds/audit.npz" --out /tmp/moon_cpu_refit.json
```

Use `--help` for the fit arms and the respective protocols above for the seed lists. To refit Fashion-MNIST, first prepare the training array from the official image files and the bundled split indices. The loader verifies the published dataset checksum. With `fashion` set as above:

```bash
python course_fashion_controls.py --training-pack "$fashion/training.npz" --prepare-from "$fashion"
new_fits=$(mktemp -d)
for seed in 3331 3343 3347 3359 3361; do
  for arm in velocity euler_projection euler_radius global radius_only; do
    python course_fashion_controls.py --work "$new_fits" --training-pack "$fashion/training.npz" \
      --seed "$seed" --arm "$arm"
  done
done
```

The published A6000 replay also covers calibration, endpoint archives and precision diagnostics. It uses the following commands.

The 99 archived moon checkpoints share the same frozen starts, targets, and projections. The CPU verification in the README covers the central two-call and RK4 width and projection scores. The GPU commands below also generate endpoint archives, conditional widths, angular sensitivity, and additional precision diagnostics, and reproduce the original A6000 calibration conditions.

```bash
mkdir -p reproduction
moon_replay=$(mktemp -d "$PWD/reproduction/reference.XXXXXX")
tar -xzf results/overnight/moon_reference_inputs.tar.gz -C "$moon_replay"
export FLOW_PYTHON="$(command -v python)"
moon_audit="$moon_replay/factorial/clouds/audit.npz"

replay_moon_reference() (
  set -e
  source_args=(--source-work "$1" --source-receipt "$2" --audit-pack "$moon_audit")
  python course_moon_flow_reference.py freeze --work "$3" "${source_args[@]}"
  sbatch --wait --array=0-2%3 course_moon_flow_reference.slurm "$3" "${source_args[@]}"
  python course_moon_flow_reference.py combine --work "$3" "${source_args[@]}" --out "$3/reference.json"
)
replay_moon_reference "$moon_replay/factorial" results/overnight/moon_rollout_factorial.json "$moon_replay/width_eval"
replay_moon_reference "$moon_replay/velocity" "$moon_replay/velocity/fit_manifest.json" "$moon_replay/velocity_eval"
replay_moon_reference "$moon_replay/projection" "$moon_replay/projection/fit_manifest.json" "$moon_replay/projection_eval"
python course_moon_reference_velocity.py report --work "$moon_replay/velocity" \
  --velocity-reference "$moon_replay/velocity_eval/reference.json" \
  --factorial-reference "$moon_replay/width_eval/reference.json" --out "$moon_replay/velocity_comparison.json"
python course_moon_projection_analysis.py --projection-fits "$moon_replay/projection/fit_manifest.json" \
  --projection-reference "$moon_replay/projection_eval/reference.json" \
  --width-reference "$moon_replay/width_eval/reference.json" --out "$moon_replay/projection_analysis.json"
python course_moon_solver_weights.py --reference-work "$moon_replay/width_eval" \
  --reference-receipt "$moon_replay/width_eval/reference.json" --audit-pack "$moon_audit" \
  --out "$moon_replay/weight_sweep.json"
for study in local_width angular_resolution; do
  python "course_moon_${study}.py" --reference-work "$moon_replay/width_eval" \
    --velocity-work "$moon_replay/velocity_eval" --audit-pack "$moon_audit" \
    --reference-receipt "$moon_replay/width_eval/reference.json" \
    --velocity-receipt "$moon_replay/velocity_comparison.json" --out "$moon_replay/${study}.json"
done
```

For refitting on A6000, each fit driver has a `freeze` command and can be run with its matching Slurm file. The [research archive](https://github.com/starioKim/snu-430758-flow-matching/tree/research-archive#moon-rollout-factorial-replay) documents the refit and timing options. The 18 completed GPU allocations contributing to the published thin-moon endpoint experiments total about **1.03 A6000-hours**, including timing fits and integration. This sum covers the runs underlying this report. The lecture reproduction, 20-seed OT fits, matched-CPU controls, and Fashion-MNIST inference were CPU work. [Slurm accounting rows](results/overnight/report_gpu_allocations.psv)
