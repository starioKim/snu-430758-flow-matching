# Local Geometry in Few-Step Flow Matching

430.758 Generative Diffusion Models, Track D. The [four-page report](paper/overnight_report.pdf) reconstructs Lecture 11 Figure 2, compares coupling groups at fixed compute, and tests why matching training and sampling solvers preserves width on thin moons. The [earlier report](paper/report.pdf) documents the original two-moons experiment and its four-regime extension.

## Quick start for the report

Use Python 3.11 or newer. From the repository root, these commands verify Lecture 11's grid and counts, rebuild the report figures, and recompute Euler, midpoint, and RK4 scores on one archived seed and cloud. The CPU check reads the same starts and target points as the nine-seed audit and compares the recomputed values with its archived rows. [Python dependencies](requirements.txt)

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
inputs=$(mktemp -d)
tar -xzf results/overnight/moon_reference_inputs.tar.gz -C "$inputs"
python course_lecture_grid_bounds.py --output "$inputs/lecture_grid.json"
cmp "$inputs/lecture_grid.json" results/overnight/lecture_count_seed/grid_bounds.json
python check_report_cpu.py "$inputs"
python plot_course_results.py cost-matched
python plot_course_results.py rollout-reference
```

For all seeds and clouds, the [full replay](#moon-reference-replay) verifies the same checkpoints and runs the integrations on RTX A6000 hardware.

## Paired study of local fidelity

The figures rebuild directly from archived results. The main synthetic comparison uses 20 paired fit seeds and 16 held-out clouds per target. Path diagnostics use a subset of the same starts and check their stability against finer RK4 grids.

| Report item | Archived inputs and replay from the repository root |
| --- | --- |
| Section 2 · Lecture 11 reproduction | [Reconstructed recipe and repeated draws](results/overnight/lecture_count_seed/README.md), `python lecture_recipe_reconstruction.py`. [Bounds for compatible near-meeting grids](results/overnight/lecture_count_seed/grid_bounds.json), `python course_lecture_grid_bounds.py`. Both use the archived marker coordinates. |
| Table 1 · OT scores and path geometry | [Twenty-seed coupling audit](results/overnight/fresh20/coupling.json), `scores` and `same_start_endpoint_rmse_to_rk4` under each confirmation target. [Trajectory audit](results/overnight/course_trajectory_audit.json), `trajectory_geometry_by_prefix.256.normal_chord_rmse`. [Fit and replay commands](results/overnight/fresh20/README.md) and `python course_trajectory_audit.py --threads 2`. |
| Figure 1 · CPU time match | [Thin moons](results/overnight/course_cost_moons_002.json) and [thin ring](results/overnight/course_cost_ring8_002.json). Run `python plot_course_results.py cost-matched`. |
| Figure 2 · The same two velocities at different weights | [Weight sweep](results/overnight/moon_solver_weights.json) and [fine reference](results/overnight/moon_flow_reference.json). Run `python plot_course_results.py rollout-reference`. |
| Section 5 · Width along the arcs | [Conditional width audit](results/overnight/moon_local_width.json). [Replay from evaluated endpoints](#moon-reference-replay). |
| Section 6 · Projection, width, and angular mass | [Factorial fits](results/overnight/moon_rollout_factorial.json), [fine reference](results/overnight/moon_flow_reference.json), [matched-time contrasts](results/overnight/moon_flow_reference_velocity.json), [width-loss ablation](results/overnight/moon_projection_control.json), and [angular bin sensitivity](results/overnight/moon_angular_resolution.json). [Replay from exact checkpoints](#moon-reference-replay). |

`cd paper && tectonic overnight_report.tex` builds the report. Run `python plot_lecture_recipe.py` from the repository root to draw the [reconstructed pairings](paper/figures/lecture_recipe.pdf). The [figure digitization archive](results/overnight/lecture_figure/README.md) documents how to recreate the coordinates from Lecture 11.

The [clean refit receipts](results/overnight/course_replays.json) give the scope and equality checks for the fresh teacher cohorts and the refitted course controls. The [clean PDF and figure replay receipts](results/overnight/clean_archive_figures.json) identify the earlier report snapshots they checked. For byte comparisons of the current report, build from `paper` with Tectonic 0.17.0, Times New Roman and `SOURCE_DATE_EPOCH=1796237400 tectonic overnight_report.tex`.

### Synthetic training and fixed audit

Use the Python environment below. Prepare the draw seeds and train the same base field for the solver and learned-correction comparisons:

```bash
python overnight_evaluation.py prepare --root overnight
python overnight_teachers.py --device cpu --output reproduction/overnight/teachers_cpu
python overnight_baselines.py --device cpu --teachers reproduction/overnight/teachers_cpu --groups 1 16 64
python overnight_fixed.py --output results/overnight/fixed_comparison.json
python cluster_flow.py --device cpu --groups 16 64 --weights overnight/cluster_weights
python overnight_evaluation.py select --root overnight --include 'fm_*' 'mixture_*' 'cluster_*' --selection overnight/cluster_selection.json
python overnight_evaluation.py audit --root overnight --selection overnight/cluster_selection.json --summary overnight/cluster_summary.json
```

Confirm the settings frozen by that selection with new seeds, keeping the original quality limits:

```bash
python overnight_evaluation.py prepare --root overnight/confirm --seed 841073 --audit-clouds 16 --model-seeds 103 127 151 181 211
python overnight_teachers.py --device cpu --output reproduction/overnight/confirm_teachers_cpu --seeds 103 127 151 181 211
python overnight_baselines.py --device cpu --teachers reproduction/overnight/confirm_teachers_cpu --groups 1 16 64 --data overnight/confirm/data --output overnight/confirm/methods --seeds 103 127 151 181 211
python coupling_solver_audit.py
python cluster_flow.py --device cpu --groups 16 64 --data overnight/confirm/data --output overnight/confirm/methods --weights overnight/confirm/cluster_weights --seeds 103 127 151 181 211
python overnight_evaluation.py audit --root overnight/confirm --confirm --selection overnight/cluster_selection.json --summary overnight/confirm/cluster_summary.json
python structural_prior_audit.py run
python structural_prior_audit.py collect
```

The plotted comparisons use five paired training seeds and 2,048 samples per evaluation cloud. Selection uses three clouds. The primary fixed comparison uses 12 audit clouds. Confirmation uses 16 fresh clouds. The methods receive the generated Gaussian start files. The evaluator alone reads its held-out target files. [Frozen settings and audit arrays of metrics](results/overnight/cluster/) identify the chosen models and the errors for every seed–cloud pair.

The [independent synthetic replay](results/overnight/full_synthetic_replay.json) refits all 120 unconditional fields across discovery and confirmation from an extracted archive. It reproduces the frozen choices and per-seed/cloud scores within 2.8e−17. The [larger confirmation](results/overnight/fresh20/) uses 20 new seeds per coupling group on the two thin targets. The [train-only support audit](results/overnight/surrogate_support/) finds the same mean solver ordering as the exact support in all ten regime–cohort comparisons. Its distance calibration is weaker on thick moons.

The [fixed coupling comparisons](results/overnight/coupling_solver_audit.json) answer the proposal's original question using the three pairing groups under two- and four-call Euler and 512-call RK4. They report paired intervals for each group difference and the fraction of the full OT gain recovered by OT-16. Endpoint RMSE to RK4 uses the same starting points and the same velocity checkpoint and measures numerical discrepancy.

Run `python course_report_controls.py` after preparing the confirmation samplers above and the [20-seed sample archives](results/overnight/fresh20/README.md). It regenerates the [report controls](results/overnight/course_report_controls.json), including joint pass rates at the frozen limits, midpoint and Euler endpoint RMSE, and the local and unconditional flows with matching OT group size and solver.

The [paired cutoff audit](results/overnight/course_tolerance_audit.json) varies either tolerance separately or both together, and includes an exploratory real-to-real reference calibrated on independent selection draws. Run `python plot_course_results.py tolerance` to rebuild the [four-call pass rate figure](paper/figures/course_tolerance.pdf) at fixed updates. The [trajectory audit](results/overnight/course_trajectory_audit.json) measures perpendicular chord deviation and path-length excess with the same frozen teacher files and Gaussian starts. The [time-change intervention](results/overnight/course_clock_audit.json) reparameterizes each continuous path and compares the same four Euler calls. The [clock selection study](results/overnight/course_clock_policy.json) locks the candidate selected on discovery models before scoring the 20 new seeds. With the fresh and discovery archives in place, run:

```bash
python course_tolerance_audit.py
python course_trajectory_audit.py --threads 2
python course_clock_audit.py
python course_clock_policy.py
python course_clock_grid_check.py
python course_error_decomposition.py
python course_defect_audit.py
```

The [clock grid check](results/overnight/course_clock_grid_check.json) holds the physical evaluation times fixed and compares derivative weights with exact physical-time increments.

The [quantile decomposition](results/overnight/course_error_decomposition.json) separates the projection shift induced by a coarse solver from the data residual of its RK4 reference. The [Euler defect audit](results/overnight/course_defect_audit.json) evaluates Euler on the RK4 path to separate accumulated step defects from the feedback created when Euler evaluates the field away from that path.

The [covariance sensitivity scores](results/overnight/structural_prior/sensitivity.json) compare local models at fixed cell means, frequencies, and covariance traces. Run `python plot_course_results.py covariance` to rebuild the [covariance figure](paper/figures/course_covariance_control.pdf).

The [fresh thickness study](results/overnight/course_thickness_audit.json) compares midpoint and Euler in raw and normalized width units on thin and broad targets. The [design](results/overnight/course_thickness_design.json) fixes the fit seeds, audit draws, and paired contrasts. To rerun it:

```bash
thickness_root=reproduction/overnight/course_thickness
mapfile -t thickness_seeds < <(python -c 'import json; print(*json.load(open("results/overnight/course_thickness_design.json"))["model_seeds"], sep="\n")')
python overnight_evaluation.py prepare --root "$thickness_root" --seed 2862193 --audit-clouds 16 --model-seeds "${thickness_seeds[@]}"
for regime in moons_002 moons_012 ring8_002 ring8_012; do
  python overnight_teachers.py --device cpu --output "$thickness_root/teachers" --regime "$regime" --groups 16 --seeds "${thickness_seeds[@]}"
  python overnight_baselines.py --device cpu --teachers "$thickness_root/teachers" --regimes "$regime" --groups 16 --data "$thickness_root/data" --output "$thickness_root/methods" --seeds "${thickness_seeds[@]}" --settings euler_4 midpoint_4 --timing-repetitions 0
done
python course_thickness_audit.py --root "$thickness_root" --out "$thickness_root/result.json"
```

The [training-only support audit for the coupling comparison](results/overnight/course_surrogate_coupling.json) reuses the support fitted on training draws to compare OT-16 and OT-64 with each of the two four-call solvers. Run `python course_surrogate_coupling.py` after preparing the [frozen support fit and fresh samples](results/overnight/surrogate_support/README.md).

The [moon](results/overnight/course_cost_moons_002.json) and [ring](results/overnight/course_cost_ring8_002.json) cost controls give OT-16 additional training updates based on CPU time measured on separate calibration seeds. To rerun the published update counts on new CPU timings:

```bash
for regime in moons_002 ring8_002; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python course_cost_control.py --regime "$regime" \
      --budget-receipt "results/overnight/course_cost_${regime}.json" \
      --work "reproduction/overnight/course_cost_replay/${regime}" \
      --out "reproduction/overnight/course_cost_replay/${regime}.json"
done
```

The four-call thin-moon width intervals extend outside a symmetric margin equal to the median width discrepancy between independently sampled real clouds. `python course_width_equivalence.py` reproduces the retrospective calibration of that reference scale and the containment checks. [Methods and result](results/overnight/width_equivalence/README.md)

The [fixed-update horizon study](results/overnight/course_fit_horizon.json) compares 6,500, 9,300 and 13,000 OT-16 updates with OT-64 on eight additional thin-moon fit seeds. Each run uses the full cosine schedule for its update count. To keep a separate local study, pick a new `--work` directory.

```bash
horizon_root=reproduction/overnight/course_fit_horizon
horizon_source=12573d84316d47d6a8db23d95872d852ec54a547
python course_fit_horizon.py freeze --work "$horizon_root" --source-commit "$horizon_source"
for shard in 0 1; do
  python course_fit_horizon.py fit --work "$horizon_root" --source-commit "$horizon_source" --shard "$shard"
done
python course_fit_horizon.py audit --work "$horizon_root" --source-commit "$horizon_source" --threads 2 \
  --out "$horizon_root/result.json"
```

The [analytic population-field audit](results/overnight/population_flow_audit.json) evaluates the exact Gaussian-component conditional velocity, integrating over the arcs by quadrature. It uses independent and shared endpoint noise with the same marginals. Both give the four-call moons reversal and worse scores for midpoint on the thin ring. Run `python population_flow_audit.py` after preparing the synthetic audit clouds. The audit checks quadrature and RK4 convergence on fixed selection inputs before scoring the held-out clouds.

### A6000 training and inference timing

The A6000 controls calibrate OT-16 and OT-64 on one RTX A6000 with one host CPU thread. The fit timer covers the synchronized training loop, including CPU Hungarian assignments, input transfers, fused CUDA Adam, and EMA updates. Three separate seeds set the longer OT-16 budget, then ten paired fits per target audit three arms. A realized mean wall-time difference of at most 5% qualifies as time-matched. CPU scoring reuses the same held-out starts, targets, and metrics as the CPU training study.

The longer OT-16 and OT-64 fits average 17.83 and 17.76 seconds on thin moons and 15.80 and 15.86 seconds on the thin ring. At two calls, OT-64 has lower projection and width errors on both targets. At four calls, the moon projection gap persists and the width difference is unresolved. On the ring, OT-16 has lower projection error and higher width error. Rebuild the CPU and A6000 comparison with `python plot_course_results.py a6000`. [Thin moons audit](results/overnight/a6000/moons_002.json) · [Thin ring audit](results/overnight/a6000/ring8_002.json) · [Comparison figure](paper/figures/course_a6000_cost_matched.pdf)

```bash
mkdir -p reproduction/overnight
a6000_work=$(mktemp -d "$PWD/reproduction/overnight/a6000.XXXXXX")
FLOW_PYTHON="$(command -v python)" sbatch --wait --output "$a6000_work/slurm-%j.log" course_a6000.slurm "$a6000_work"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for regime in moons_002 ring8_002; do
  python course_a6000.py score --regime "$regime" --work "$a6000_work"
done
```

The job also measures serial sample latency for three paired checkpoints per target at batch sizes 1, 32, 256, and 2,048. It reports device-resident timings and timings with pageable CPU inputs and returned CPU outputs. At batch size 2,048, the median of the six OT-64 host-to-host latency medians is .916 ms at two calls and 1.743 ms at four. Request intervals resample forward and reverse timing blocks. [Thin moons latency](results/overnight/a6000/moons_002_latency.json) · [Thin ring latency](results/overnight/a6000/ring8_002_latency.json)

The benchmark checkpoint pairs are included. To repeat latency measurements inside an A6000 allocation using one host CPU thread:

```bash
for regime in moons_002 ring8_002; do
  checkpoints="results/overnight/a6000/checkpoints/$regime"
  pairs=()
  for seed in 1213 1237 1289; do
    pairs+=(--pair "$checkpoints/ot16_time_matched/seed$seed.pt" "$checkpoints/ot64/seed$seed.pt")
  done
  python course_a6000_latency.py "${pairs[@]}" --calls 2 4 --out "$a6000_work/${regime}_latency.json"
done
```

### Width and angular coverage

`course_moon_coverage.py` uses the frozen training-only moon support patches to order the two arcs. It adds the error in soft branch frequencies and branch-conditional arclength CDFs to the projected and width losses. The nine combinations of width weights `.01, .02, .04` and coverage weights `.25, 1, 3` are tested on three development seeds and eight validation clouds. Validation measures angular mass in four bins on each arc. It selects by angular coverage under limits on the projection and width errors and the angular mass of both controls. Eight new seeds and 16 new clouds test the locked configuration. Three separate timing seeds set update counts for the longer velocity and width controls.

The mixed-Euler validation sweep finds zero eligible settings. Its frozen `.04` width and `1` coverage fallback reduces width error against velocity at about 39 seconds per fit. Its projection error and angular-bin TV both rise. `python plot_moon_coverage.py` reconstructs the weight grid and held-out scores. [Mixed-Euler receipt](results/overnight/moon_coverage.json) · [Validation and held-out figure](paper/figures/course_moon_coverage.pdf)

```bash
mkdir -p reproduction/overnight
moon_work=$(mktemp -d "$PWD/reproduction/overnight/moon_coverage.XXXXXX")
export FLOW_PYTHON="$(command -v python)"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python course_moon_coverage.py freeze --work "$moon_work"
dev_job=$(sbatch --parsable --array=0-2 --output "$moon_work/dev-%A_%a.log" course_moon_coverage.slurm development "$moon_work")
sbatch --wait --kill-on-invalid-dep=yes --dependency="afterok:$dev_job" \
  --output "$moon_work/confirm-%j.log" course_moon_coverage.slurm confirm "$moon_work"
```

The solver-aligned follow-up uses one midpoint step for the endpoint objective in `course_moon_midpoint.py`. It compares `.02` and `.04` width weights with zero, `.25`, and `1` coverage weights. It uses a separate validation cohort with timing-calibrated budgets and a separate confirmation cohort. Repeat the command block with `course_moon_midpoint.py`, `course_moon_midpoint.slurm`, and a fresh work directory. The result records which validation gates were met and which held-out intervals meet the frozen criteria.

Three midpoint settings pass validation. The locked `.04/1` recipe improves projection, width, and angular TV against mixed-Euler width at matched time. Compared with matched midpoint width-only at `.04`, it improves angular TV by .00594 and increases normalized width error by .19687. The secondary `.04/.25` recipe reduces angular TV by .00405 and adds .10030 width [.07883, .11999] versus that midpoint width-only control. Its interval extends outside the prespecified ±.10 width margin. [Midpoint receipt](results/overnight/moon_midpoint.json) · [Secondary receipt](results/overnight/moon_midpoint_secondary.json) · [Midpoint tuning figure](paper/figures/course_moon_midpoint.pdf)

```bash
python plot_moon_coverage.py --input results/overnight/moon_midpoint.json --output paper/figures/course_moon_midpoint.pdf
```

After the midpoint validation lock exists, the secondary rule checks the same-width midpoint-only control. It selects among eligible `.04` width candidates with width within `.10` and angular TV at least `.003` lower on validation. It uses the same audit seeds, clouds, and selected-arm update count. The separate allocation's measured fit times are recorded with the paired audit. Here `midpoint_work` is the work directory of the solver-aligned study.

```bash
secondary_work=$(mktemp -d "$PWD/reproduction/overnight/moon_retention.XXXXXX")
python course_moon_midpoint_secondary.py freeze --primary "$midpoint_work" --work "$secondary_work"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
srun --partition=a6000 --gres=gpu:a6000:1 --cpus-per-task=1 --mem=8G --time=00:20:00 \
  "$FLOW_PYTHON" course_moon_midpoint_secondary.py fit --primary "$midpoint_work" --work "$secondary_work"
# Run after the primary midpoint confirmation produces result.json.
python course_moon_midpoint_secondary.py audit --primary "$midpoint_work" --work "$secondary_work"
```

#### Moon rollout factorial replay

With the [training-only support bank](results/overnight/surrogate_support/README.md), compare Euler and midpoint training at two calls, with fixed width weight and coverage either zero or `.25`. Both solvers evaluate every fitted field. At zero coverage, the primary comparison subtracts the midpoint-minus-Euler training effect under Euler evaluation from the same effect under midpoint evaluation. The held-out width interaction is −8.144 [−8.599, −7.754], favoring solver alignment on average. With four angular bins per arc, adding `.25` coverage clears the `.10` absolute width-change margin and `.003` minimum angular TV gain at equal updates with aligned solvers. Both criteria fail against longer width-only fits at comparable wall time. The margins carry over from the earlier midpoint validation rule. [Paired results](results/overnight/moon_rollout_factorial.json) · [Midpoint validation rule](results/overnight/moon_midpoint_secondary.json) · [Fixed-loss contrasts](paper/figures/course_moon_fixed_loss.pdf)

```bash
mkdir -p reproduction/overnight
factorial_work=$(mktemp -d "$PWD/reproduction/overnight/moon_rollout_factorial.XXXXXX")
export FLOW_PYTHON="$(command -v python)"
python course_moon_rollout_factorial.py freeze --work "$factorial_work"
sbatch --wait --array=0-2 course_moon_rollout_factorial.slurm "$factorial_work"
python course_moon_rollout_factorial.py combine --work "$factorial_work" --out "$factorial_work/result.json"
```

To replay the archived update counts, append `--budget-receipt results/overnight/moon_rollout_factorial.json` to the `sbatch` command. `python plot_course_results.py rollout-factorial` rebuilds `paper/figures/course_moon_fixed_loss.pdf` from the archived scores.

#### Moon reference replay

The [checkpoint bundle](results/overnight/moon_reference_inputs.tar.gz) contains 63 factorial fits, 18 velocity-only fits, 18 projection-only fits, and their exact shared Gaussian starts, targets, and projection directions. The evaluator checks each checkpoint and the cloud pack before integration. It evaluates both two-call rules and RK4 with 128 and 256 steps on all 16 clouds of 2,048 points. Its float64 check uses every 32nd start from clouds 0, 5, 10, and 15. Both zero-coverage width arms also run Euler and midpoint at 4, 8, and 16 calls. The [reference receipt](results/overnight/moon_flow_reference.json) contains per-seed and per-cloud values, matched-start RMS, and the signed width and squared projection decompositions.

Run the following from the repository root with the project Python environment active. The score and weight JSON files go to a fresh work directory. Device and job provenance can differ across runs.

```bash
mkdir -p reproduction/overnight
moon_replay=$(mktemp -d "$PWD/reproduction/overnight/moon_reference_replay.XXXXXX")
tar -xzf results/overnight/moon_reference_inputs.tar.gz -C "$moon_replay"
export FLOW_PYTHON="$(command -v python)"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
moon_audit="$moon_replay/factorial/clouds/audit.npz"

replay_moon_reference() {
  local source=$1 receipt=$2 work=$3
  local inputs=(--source-work "$source" --source-receipt "$receipt" --audit-pack "$moon_audit")
  python course_moon_flow_reference.py freeze --work "$work" "${inputs[@]}"
  sbatch --wait --array=0-2%3 course_moon_flow_reference.slurm "$work" "${inputs[@]}"
  python course_moon_flow_reference.py combine --work "$work" "${inputs[@]}" --out "$work/reference.json"
}
replay_moon_reference "$moon_replay/factorial" results/overnight/moon_rollout_factorial.json "$moon_replay/width_eval"
replay_moon_reference "$moon_replay/velocity" "$moon_replay/velocity/fit_manifest.json" "$moon_replay/velocity_eval"
replay_moon_reference "$moon_replay/projection" "$moon_replay/projection/fit_manifest.json" "$moon_replay/projection_eval"
python course_moon_projection_analysis.py --projection-fits "$moon_replay/projection/fit_manifest.json" \
  --projection-reference "$moon_replay/projection_eval/reference.json" \
  --width-reference "$moon_replay/width_eval/reference.json" --out "$moon_replay/projection_analysis.json"
python course_moon_solver_weights.py --reference-work "$moon_replay/width_eval" \
  --reference-receipt "$moon_replay/width_eval/reference.json" --audit-pack "$moon_audit" \
  --out "$moon_replay/weight_sweep.json"
python course_moon_reference_velocity.py report --work "$moon_replay/velocity" \
  --velocity-reference "$moon_replay/velocity_eval/reference.json" \
  --factorial-reference "$moon_replay/width_eval/reference.json" --out "$moon_replay/velocity_comparison.json"
python course_moon_local_width.py --reference-work "$moon_replay/width_eval" \
  --velocity-work "$moon_replay/velocity_eval" --audit-pack "$moon_audit" \
  --reference-receipt "$moon_replay/width_eval/reference.json" \
  --velocity-receipt "$moon_replay/velocity_comparison.json" --out "$moon_replay/local_width.json"
python course_moon_angular_resolution.py --reference-work "$moon_replay/width_eval" \
  --velocity-work "$moon_replay/velocity_eval" --audit-pack "$moon_audit" \
  --reference-receipt "$moon_replay/width_eval/reference.json" \
  --velocity-receipt "$moon_replay/velocity_comparison.json" --out "$moon_replay/angular_resolution.json"
```

The [conditional width audit](results/overnight/moon_local_width.json) reuses the checked endpoints. It assigns generated and real points to four bins per nearest arc. Within each of those eight bins it compares the normalized unsigned distance distributions and weights the errors by real bin frequencies. Angular TV separately accounts for occupancy. The receipt stores pointwise paired intervals for each bin, all bin counts, and per-seed/cloud scores for the combined measure.

The [angular resolution audit](results/overnight/moon_angular_resolution.json) recomputes two-call occupancy TV with 2, 4, 8, and 16 bins per arc on the same endpoints. Each four-bin score and contrast reproduces its original receipt. With eight bins, matched-time Euler and midpoint endpoint training raise angular TV by .0259 and .0292, respectively. At eight bins, applying the original .003 floor to the equal-update Euler coverage contrast falls short with a lower bound of .0026. The receipt includes paired intervals and score matrices at all four resolutions.

To refit the velocity-only controls, use the audited factorial inputs extracted above. Each shard uses two separate timing fits to target 27.75 seconds before fitting the audit seeds. The archived long fits use 17,300 or 17,400 updates and average 27.80 seconds. Their [paired scores](results/overnight/moon_flow_reference_velocity.json) compare both equal-update and matched-time controls with endpoint training at two calls and under fine RK4.

```bash
velocity_work=$(mktemp -d "$PWD/reproduction/overnight/moon_velocity_refit.XXXXXX")
python course_moon_reference_velocity.py freeze --work "$velocity_work" --factorial-work "$moon_replay/factorial"
sbatch --wait --array=0-2%3 course_moon_reference_velocity.slurm "$velocity_work"
python course_moon_reference_velocity.py combine --work "$velocity_work"
```

The [projection-only ablation](results/overnight/moon_projection_control.json) removes the width term at fixed updates. To refit its 18 checkpoints, use a fresh directory and the frozen audit pack from the commands above.

```bash
projection_work=$(mktemp -d "$PWD/reproduction/overnight/moon_projection_refit.XXXXXX")
python course_moon_projection_control.py freeze --work "$projection_work" --audit-pack "$moon_audit"
sbatch --wait --array=0-2%3 course_moon_projection_control.slurm --work "$projection_work" --audit-pack "$moon_audit"
python course_moon_projection_control.py combine --work "$projection_work" --audit-pack "$moon_audit"
```

### Held-out digit features

The [synthetic bridge](results/overnight/synthetic_endpoint_bridge.json) fits the same projected endpoint loss on thin moons and the thin ring. It fixes the longer velocity baseline from fit timings before preparing the test clouds. Omit the budget receipt to recalibrate the update counts on a new CPU.

```bash
python synthetic_endpoint_bridge.py --threads 1 \
  --budget-receipt results/overnight/synthetic_endpoint_bridge.json \
  --work reproduction/overnight/synthetic_endpoint_bridge_replay \
  --output reproduction/overnight/synthetic_endpoint_bridge_replay/result.json
python course_image_scope.py
```

The [paired image scope audit](results/overnight/course_image_scope.json) uses the archived native-pixel and decoded PCA outputs with the same raw test images in each CNN panel.

The [width repair](results/overnight/synthetic_width_repair.json) adds a sorted distance-profile loss to the projected rollout loss. The nearest-node support is fitted on separate training draws. Development scores select the width strength, and paired held-out fits compare analytic width, projection error, and angular mass error.

```bash
python synthetic_width_repair.py --threads 1 \
  --budget-receipt results/overnight/synthetic_width_repair.json \
  --work reproduction/overnight/synthetic_width_repair_replay \
  --output reproduction/overnight/synthetic_width_repair_replay/result.json
python synthetic_width_transfer.py --threads 1 --work reproduction/overnight/synthetic_width_transfer_replay \
  --output reproduction/overnight/synthetic_width_transfer_replay/result.json
```

The [transfer audit](results/overnight/synthetic_width_transfer.json) holds the moon-selected weight fixed on thin rings and wider moons at equal updates. Its OT-64 comparison regenerates the exact primary thin-moon test inputs using the published width result.

The [patch-mass follow-up](results/overnight/synthetic_mass_balance.json) improves the fitted patch occupancy score. The interval for its exact angular mass change at matched CPU time spans zero. Run `python synthetic_mass_balance.py --budget-receipt results/overnight/synthetic_mass_balance.json` to replay the published longer width-only control.

The [angular transport follow-up](results/overnight/synthetic_angular_transport.json) builds two ordered chains from training-patch centers and learns a monotone coordinate map within each chain. The method improves angular mass, width, and projection scores at two midpoint calls on fresh thin moons, with additional CPU work at inference. After replaying the width checkpoints above, run:

```bash
width_replay=reproduction/overnight/synthetic_width_repair_replay
angular_replay=reproduction/overnight/synthetic_angular_transport_replay
angular_cost=reproduction/overnight/synthetic_angular_cost_replay
python synthetic_angular_transport.py --width-work "$width_replay" \
  --work "$angular_replay" --output "$angular_replay/result.json"
python synthetic_angular_cost_control.py --width-work "$width_replay" \
  --angular-work "$angular_replay" --angular-receipt "$angular_replay/result.json" \
  --work "$angular_cost" --output "$angular_cost/result.json"
```

The [end-to-end latency control](results/overnight/synthetic_angular_cost_control.json) finds that raw four-call Euler runs faster than corrected two-call midpoint on the tested CPU batches. Euler gives better width, with unresolved differences in projection and angular mass scores.

The [conditional-quantile control](results/overnight/synthetic_conditional_quantiles.json) tests a signed-normal correction and a zero-neural-call sampler fitted to the same two ordered chains. After the angular replay above:

```bash
quantile_replay=reproduction/overnight/synthetic_conditional_quantiles_replay
atlas_replay=reproduction/overnight/synthetic_atlas_replay
python synthetic_conditional_quantiles.py --width-work "$width_replay" \
  --angular-work "$angular_replay" --angular-receipt "$angular_replay/result.json" \
  --work "$quantile_replay" --output "$quantile_replay/result.json"
python synthetic_atlas_replay.py --width-work "$width_replay" \
  --angular-work "$angular_replay" --angular-receipt "$angular_replay/result.json" \
  --conditional-work "$quantile_replay" --conditional-receipt "$quantile_replay/result.json" \
  --work "$atlas_replay" --output "$atlas_replay/result.json"
```

The [atlas stability check](results/overnight/synthetic_atlas_replay.json) independently refits the training patches and quantile model five times on thin moons. The unchanged ordering checks admit all five refits and reject the ring banks.

The [broader-moons atlas control](results/overnight/synthetic_atlas_broad_moons.json) keeps the same atlas checks and bin count. Rebuild it after the width-transfer replay with `python synthetic_atlas_broad_moons.py --width-work reproduction/overnight/synthetic_width_transfer_replay --work reproduction/overnight/synthetic_atlas_broad_replay --output reproduction/overnight/synthetic_atlas_broad_replay/result.json`.

The [native MNIST loss control](results/overnight/direct_pixel/mnist_pca_endpoint_comparison.json) keeps the field in 784 dimensions and changes the auxiliary endpoint projections. The [official reserve](results/overnight/direct_pixel/mnist_pca_endpoint_reserve.json) uses the 784 rows outside the earlier archived test clouds. Starting from a clean copy:

```bash
bash replay_image_study.sh mnist --with-direct
image_archive=reproduction/overnight/image_study_cpu2
python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" --fit-objective global
python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" --fit-objective global --pca-endpoint-loss
for arm in global global_pca32; do
  python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" \
    --replay-from "$image_archive/mnist_direct_pixel_${arm}"
done
python course_pixel_endpoint_scope.py --dataset-kind mnist --archive-root "$image_archive" \
  --out "$image_archive/mnist_endpoint_comparison.json"
python course_pixel_reserve.py --dataset-kind mnist --archive-root "$image_archive" \
  --out "$image_archive/mnist_endpoint_reserve.json"
```

Use `fashion` in place of `mnist` throughout to replay Fashion-MNIST. The [matched controls](results/overnight/direct_pixel/fashion_pca_endpoint_comparison.json) and [official reserve](results/overnight/direct_pixel/fashion_pca_endpoint_reserve.json) use the same evaluation design.

The [rank-matched MNIST controls](results/overnight/direct_pixel/mnist_endpoint_rank_control.json) use two fixed random rank-32 bases, the same variance-normalization rule, and the same minibatch assignments as the PCA comparison. The training-only gradient probe is for the first active rollout of one seed. Run these controls after the MNIST image replay:

```bash
for basis in 248981 591647; do
  python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" \
    --fit-objective global --random-endpoint-subspace "$basis"
  python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" \
    --replay-from "$image_archive/mnist_direct_pixel_global_random32_seed${basis}"
done
python direct_pixel_transfer.py --dataset-kind mnist --archive-root "$image_archive" \
  --fit-objective global --pca-endpoint-loss --seeds 233 \
  --out "$image_archive/mnist_direct_pixel_global_pca32_gradient"
python course_pixel_endpoint_scope.py --rank-control --archive-root "$image_archive" \
  --out "$image_archive/mnist_rank_comparison.json"
python course_pixel_reserve.py --dataset-kind mnist --rank-control --archive-root "$image_archive" \
  --out "$image_archive/mnist_rank_reserve.json"
```

The [MNIST radius penalty](results/overnight/mnist/radius_repair.json) excludes the anchor bank and radius-scale calibration rows from flow fitting. A separate training split selects the strength. The audit scores decoded samples with the two frozen CNNs and with raw pixel projections. After the MNIST image replay:

```bash
python mnist_radius_repair.py --threads 1 --dataset "$image_archive/datasets/mnist.npz" \
  --split-reference "$image_archive/mnist_confirm_cpu_global" \
  --evaluator "$image_archive/mnist_decoded_features" \
  --second-evaluator "$image_archive/mnist_decoded_features_second" \
  --budget-receipt results/overnight/mnist/radius_repair.json \
  --work reproduction/overnight/mnist_radius_repair_replay \
  --output reproduction/overnight/mnist_radius_repair_replay/result.json
```

The [MNIST reserve replay](results/overnight/mnist/radius_repair_reserve.json) reuses these models on the additional 784 images. The [Fashion radius transfer](results/overnight/fashion/radius_transfer.json) uses the MNIST-selected weight and a fresh set of fit seeds. Both decoded CNN scores improve at matched fit time, and predicted-class mass error increases.

```bash
python course_radius_transfer.py mnist-reserve --archive-root "$image_archive" \
  --mnist-fit-work reproduction/overnight/mnist_radius_repair_replay \
  --work "$image_archive/mnist_radius_reserve_replay" \
  --output "$image_archive/mnist_radius_reserve_replay/result.json"
python course_radius_transfer.py fashion --archive-root "$image_archive" \
  --budget-receipt results/overnight/fashion/radius_transfer.json \
  --work "$image_archive/fashion_radius_replay" \
  --output "$image_archive/fashion_radius_replay/result.json"
```

#### Fashion-MNIST coverage replay

The Fashion-MNIST coverage study first adds a soft class-frequency penalty to mixed-Euler endpoint training. The validation fallback worsens radius error against both time-matched controls on the held-out reserve. The solver-aligned follow-up uses the actual midpoint endpoint, hard class counts with straight-through gradients, and the training classifier's predictions on 2,048 separate real images as its frequency target. It tunes the coverage coefficient on disjoint official training images. Both audits use two frozen classifiers and share the official-test inputs within each cohort. [Soft-frequency sweep](results/overnight/fashion/mass_radius.json) · [Midpoint hard-count sweep](results/overnight/fashion/midpoint_mass.json)

For the selected midpoint setting, radius to training anchors in 32D PCA on the 784-image reserve has error .262 against .562 for matched global and .243 for matched radius-only. Measured against the reserve's true class frequencies, the two CNN class TV changes from midpoint radius-only are −.00714 [−.01582, .00153] and +.00357 [−.00434, .01378]. The held-out joint criterion fails. At the same weights and number of updates, changing from mixed Euler to midpoint training reduces radius error from .507 to .262 and raises raw-pixel projection error. [Paired score matrices and intervals](results/overnight/fashion/midpoint_mass.json)

```bash
bash replay_image_study.sh fashion
image_archive=reproduction/overnight/image_study_cpu2
fashion_soft="$image_archive/fashion_mass_radius_replay"
fashion_midpoint="$image_archive/fashion_midpoint_mass_replay"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python fashion_mass_radius.py --threads 1 --archive-root "$image_archive" \
  --budget-receipt results/overnight/fashion/mass_radius.json \
  --work "$fashion_soft" --output "$fashion_soft/result.json"
python fashion_midpoint_mass.py --threads 1 --archive-root "$image_archive" \
  --classifier-work "$fashion_soft" --budget-receipt results/overnight/fashion/midpoint_mass.json \
  --work "$fashion_midpoint" --output "$fashion_midpoint/result.json"
```

```bash
for objective in velocity global local; do
  python digit_transfer.py --device cpu --fit-objective "$objective" --split-seed 195137 --generation-seed 529714 --seeds 103 127 151 181 211 --out "reproduction/overnight/digits_split2_$objective"
done
python overnight_digits_compare.py --output results/overnight/digits/comparison.json
```

The [saved comparison](results/overnight/digits/comparison.json) gives the model-seed bootstrap at a fixed held-out split, with separate metrics for sliced projections and distances to training anchors. The latter measure fidelity in the retained PCA coordinates. Each sampling pipeline uses the same latent starts within the split.

For the official MNIST run, the script downloads the Keras-format data and verifies its pinned SHA256. Each run fits PCA and the reference classifier on the training partition and saves its selection policy before opening the official test set.

```bash
for objective in velocity global local; do
  python mnist_transfer.py --device cuda --groups 16 --fit-objective "$objective"
done
python compare_mnist_objectives.py --output results/overnight/mnist/comparison.json
python plot_mnist_transfer.py
```

### A6000 timing on the frozen synthetic comparison

After the confirmation runs, use one GPU to time the same samplers on resident Gaussian inputs. The profiler verifies its outputs against the corresponding held-out run archive and includes the mixture's CDF routing and affine transform.

```bash
python overnight_time.py --device cuda --root overnight/confirm --confirm --selection overnight/cluster_selection.json --teachers reproduction/overnight/confirm_teachers_cpu --seeds 103 127 151 181 211 --caps 2 3 4 8 --output overnight/confirm/cluster_timing_gpu.json
```

### Additional checks

- [Sample and projection counts](results/overnight/sample_size_robustness.json) vary both counts on nested draws with fixed fields. Recompute after the confirmation fits with `python overnight_sample_sizes.py --regimes moons_002 moons_012 ring8_002 ring8_012`.
- [The local mixture on MNIST](results/overnight/cluster_transfer/mnist_confirmation/summary.json) repeats the train-selected affine and conditional flow comparison on disjoint test images. Run `python cluster_image_transfer.py --dataset mnist --mnist-complement --device cpu` after the frozen complement baseline fits.
- [Measured and analytic kernel sensitivity](results/overnight/mmd_width_sensitivity/sensitivity.pdf) separates noise power, dimension and bandwidth in a Gaussian width control. Regenerate with `python mmd_width_sensitivity.py`.
- [Local endpoint corrections](results/overnight/mnist_postsolve/confirmation/summary.json) compare trace-only, full covariance, and an optional coordinate-quantile correction at two calls to the frozen field. `python mnist_postsolve.py --help` lists the replay options for a specified velocity and global checkpoint archive.
- [Matched training time](results/overnight/mnist/compute_matched_velocity.json) compares the 6,500-step endpoint objective with 10,800 ordinary velocity updates, selected from a prior timing ratio. `python compare_mnist_compute.py --plan` reproduces the update calculation. The [sample gallery from the earlier MNIST cohort](results/overnight/mnist/mnist_fixed_examples.pdf) can be regenerated with `python plot_mnist_transfer.py --replot results/overnight/mnist/mnist_fixed_examples.npz`.
- [The full Gaussian mixture fit](results/overnight/cluster_transfer/mnist_em/summary.json) starts EM at the same fitted full-covariance affine prior and keeps its selected component count. Use `python mnist_gmm_control.py` after the complement prior fit.
- [The Fashion-MNIST confirmation](results/overnight/fashion/gradient_confirmation.json) repeats the gradient cap and projection on five fresh fits and official test images outside the first audit. The loader uses pinned [Fashion-MNIST release](https://github.com/zalandoresearch/fashion-mnist) checksums.
- [Exact sorted CPU correction timings](results/overnight/mnist_postsolve/exact_cpu_timing.json) compare implementations on the same frozen models. `python mnist_postsolve.py --device cpu --sort-by-prototype` uses the sorted implementation for batches of at least 1,024.
- [Affine mixture CPU timing](results/overnight/cluster_transfer/exact_cpu_timing.json) verifies the same CPU batching change on frozen priors. Recompute after both MNIST cluster fits with `python benchmark_cluster_cpu.py`.

The complement fit uses the array's seven preset objectives. Run this after the original Fashion-MNIST sweep has written `reproduction/overnight/fashion_velocity/split_indices.npz`.

```bash
sbatch --wait --array=0-6%3 overnight_mnist_cpu.slurm fashion fashion_confirm_cpu --seeds 349 367 389 401 419 --generation-seed 881351 --audit-repeats 3 --audit-exclude-split reproduction/overnight/fashion_velocity/split_indices.npz
```

### Tests after decoding to pixels

From an extracted archive, `bash replay_image_study.sh fashion` rebuilds the official split, three matched CPU flow fits, clustered sampler, two CNN evaluators, and decoded-image comparison. Use `mnist` for the other dataset and `--with-direct` to include the pixel-space velocity control. The script places its checkpoints and scores under `reproduction/overnight/image_study_cpu2` and accepts `--dry-run` to print the commands.

The [clean image replay](results/overnight/image_release_replay.json) runs both commands with `--with-direct` from a fresh extraction. It reproduces all 30 complement flow checkpoints, all 10 direct pixel checkpoints, and all four CNN checkpoints byte for byte. The decoded MNIST feature scores differ by at most 7.43e−8. Fashion, pixel completion, and direct-pixel scores match exactly.

The [decoded-image audits](results/overnight/decoded_features/) compare the frozen samplers with real images and with their PCA reconstructions. Each image evaluator is trained only on raw training images. The two evaluator seeds check sensitivity to the choice of CNN features, and the pixel score uses a fixed set of image-space projections.

The [residual completion tests](results/overnight/pixel_completion/) keep the same retained latent samples and add a train-only pixel residual in the orthogonal PCA complement. The local conditional mean improves both CNN-feature metrics against raw images on MNIST and Fashion-MNIST under both evaluators. Global residual noise lowers pixel sliced Wasserstein distance while worsening both CNN-feature metrics. The audit records clipping-induced shifts in the retained PCA scores.

The [decoded generator comparison](results/overnight/decoded_features/) adds a 784D pixel-space flow with the same OT group, network width, and update count. At two calls, it has higher CNN-feature errors than the 32D flow on both datasets. Raising the solver to 128 calls improves the frozen pixel field and leaves a substantial gap. The [solver figure](results/overnight/direct_pixel/solver_comparison.pdf) shows both frozen CNNs. Fitting a nonlinear residual flow slightly improves the fitted local Gaussian in most contrasts. Its two-call samples have higher errors than the zero-call local conditional mean under both CNNs. The [matched latency measurement](results/overnight/decoded_end_to_end_timing/) includes routing and decoding from pregenerated Gaussian noise through clipped pixels at batch sizes 1, 32, and 1,024.

The [coverage audit](results/overnight/pixel_completion/) compares real-to-generated and generated-to-real nearest distances using equally sized banks. Local mean improves both directions relative to PCA-only and local Gaussian. Class-matched coverage improves by 3.8–5.3 percentage points over PCA-only and remains 7.3–15.4 points below independent real banks. These intervals describe reweighting of the fixed three clouds and their shared real controls.

The [direct pixel objective controls](results/overnight/direct_pixel/) use identical minibatch assignments for velocity and endpoint training in raw pixels. The endpoint term increases both CNN-feature errors in both domains at two calls and at 128 calls. A .35 gradient norm cap activates on roughly 97% of rollout updates and reduces the harm while leaving higher CNN-feature errors than velocity training. Add `--fit-objective global` or `--fit-objective global --cap-global-rollout` to `direct_pixel_transfer.py` to reproduce the two endpoint arms. Replay the second CNN and solver audit from each output folder, then run `python compare_direct_pixel_objectives.py --dataset-kind "$kind" --include-capped`.

`python direct_pixel_covariance.py --dataset-kind "$kind"` applies an invertible Gaussian covariance map from the training set. It preserves all 784 coordinates and uses the same native Gaussian audit starts. Fashion-MNIST's first CNN gives an SW2 change from .638 to .483 and a radius error change from 1.216 to 1.352 at two calls. Both trends repeat with the second CNN. MNIST's radius error also increases. The comparison changes the pixel-space prior, regression coordinates, and assignment metric together.

`python direct_pixel_covariance_factorial.py --dataset-kind "$kind"` separates regression coordinates from the prior and assignment. With the covariance source, raw jitter, and identical raw-coordinate OT assignments held fixed, whitening the regression worsens both CNN-feature metrics in both domains. Using the covariance source and raw regression reduces Fashion-MNIST's first-CNN errors from .638/1.216 to .318/.608 relative to the native isotropic control. The raw source comparison also changes its induced OT assignments. Both arms keep all 784 coordinates.

```bash
kind=fashion
python mnist_decoded_features.py --dataset-kind "$kind" --image-sw2
python mnist_decoded_features.py --dataset-kind "$kind" --image-sw2 --cnn-seed 712117 --output "reproduction/overnight/${kind}_decoded_features_second"
python pixel_completion.py --dataset "$kind" --output "reproduction/overnight/${kind}_pixel_completion"
python evaluate_pixel_completion.py --dataset-kind "$kind" --completion "reproduction/overnight/${kind}_pixel_completion"
python plot_pixel_completion.py --replot results/overnight/pixel_completion/fixed_examples.npz
python direct_pixel_transfer.py --dataset-kind "$kind" --device cpu
python direct_pixel_transfer.py --dataset-kind "$kind" --device cpu --replay-from "reproduction/overnight/${kind}_direct_pixel_velocity"
python direct_pixel_solver_audit.py --dataset-kind "$kind"
python plot_direct_pixel_solver.py
python residual_pixel_flow.py --dataset "$kind" --output "reproduction/overnight/${kind}_residual_pixel_flow"
python evaluate_pixel_completion.py --dataset-kind "$kind" --completion "reproduction/overnight/${kind}_residual_pixel_flow" --output "reproduction/overnight/${kind}_residual_flow_features.json"
python audit_completion_coverage.py --dataset-kind "$kind" --residual-flow
```

### Curved local components

The [quadratic chart study](results/overnight/quadratic_chart/) fits a curved conditional normal mean within each cluster, with zero neural evaluations. At eight components, the chart cuts thin-moon width error from .969 to .182. Sixteen affine components still score better. The quadratic component cannot separate nearby branches assigned to the same cell. Recompute the five-regime study after preparing `overnight/confirm` with `python quadratic_chart_audit.py --threads 2`.

The [conditional branch study](results/overnight/branch_chart/) uses training-only likelihood to choose one or two normal branches per cell. On nearby arcs at eight cells, local error falls from 1.419 to .051. At crossing arcs the local improvement comes with higher SW2 at eight cells, and training-only selection still chooses 32 cells. Recompute the six-regime comparison with `python branch_chart_audit.py --threads 2`.

The [3D surface study](results/overnight/surface_charts/) fits quadratic means with two tangent coordinates. At 16 cells on nearby shells, adaptive branching reduces normalized support error from 1.437 to .046, with independent real draws at .022. Crossing spheres show higher SW2 despite lower local error. The [figure](results/overnight/surface_charts/comparison.pdf) can be rebuilt with `python plot_surface_charts.py`.

The [tangent-dependent gate study](results/overnight/gated_branch/) lets branch weights vary along a patch. On the rare, angle-dependent target at eight cells, the arc fraction error across angle bins falls from .0474 to .0386 while the total rare-arc mass error grows from .0082 to .0107. The stationary-weight control has no clear benefit at eight cells. Run `python gated_branch_audit.py --threads 2` to rebuild the profiles and paired scores.

## Run the project

Use Python 3.11 or newer. For GPU training install a CUDA build of PyTorch appropriate for the driver. The archived training used PyTorch 2.10.0+cu128 on an RTX A6000. The CPU path and all plotting commands use the same source.

```bash
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

The repository includes the original 15 EMA checkpoints and evaluation outputs for all 75 fits. [config.json](config.json) fixes the architecture, seeds, and solver budgets. [regimes_config.json](regimes_config.json) defines the four extended conditions. From the repository root, each command generates one report figure without retraining.

| Report figure | Command |
| --- | --- |
| 1. Pairings | `python analyze.py --figure pairing` |
| 2. Held-out solver decision map | `python plot_regimes.py --figure decisions` |
| 3. OT-16 versus OT-64 at fixed evaluation counts | `python plot_regimes.py --figure contrasts` |
| 4. Distance from the target support | `python plot_regimes.py --figure fidelity` |

Run `python plot_regimes.py --figure samples` for the supplementary held-out sample gallery. `python analyze_regimes.py` recomputes the decision map inputs and the full per-seed metrics in `results/regimes_summary.json`. `python benchmark_regimes.py` recomputes the finite-cloud results in `results/regime_pairing.json`.

## Repeat the four-regime experiment

From the repository root:

```bash
sbatch --wait regimes.slurm --output reproduction/regimes
python analyze_regimes.py --regimes reproduction/regimes --output reproduction/regimes_summary.json
python plot_regimes.py --results reproduction/regimes --summary reproduction/regimes_summary.json --figures reproduction/figures
```

The Slurm job uses one A6000 and trains all 60 models sequentially. For a local run, replace the first command with `python train_regimes.py --device cuda --output reproduction/regimes`, or choose `--device cpu`. Each regime writes a resolved config, separate selection and audit clouds, and sampled outputs for every solver budget under `runs/`. The audit freezes settings selected on the selection cloud. The reported timings for these regimes are estimates using the original A6000 timing profile pooled by solver and number of evaluations, with the same architecture and inference batch size.

## Repeat the original two-moons experiment

The extended results use the original timing profile in `results/latency.json`. Its provenance and the initial sample-quality evaluation can be reproduced separately:

```bash
python benchmark.py --output reproduction
python train.py --device cuda --output reproduction
python analyze.py --results reproduction --figures reproduction/figures
```

Use `--device cpu` for CPU training. On a cluster with the `a6000` partition, the GPU training command can be replaced with `sbatch --wait train.slurm --output reproduction`. Submit from the repository root with Python and the dependencies on the job's path. `FLOW_PYTHON` can point to a specific interpreter.

To repeat both training and latency measurements on the same GPU:

```bash
sbatch --wait latency.slurm reproduction/timed
python benchmark.py --output reproduction/timed
python analyze.py --results reproduction/timed --figures reproduction/timed/figures
python analyze_timing.py --results reproduction/timed --figure reproduction/timed/figures/latency.pdf
```

Latency measures serial, synchronized wall time with inputs and outputs on the GPU. Each timing condition has five randomized blocks of 12 requests. Raw timing and per-seed fit costs are in `results/latency.json`. Retraining for timing produced the same evaluation arrays as the original run. `python analyze.py` and `python analyze_timing.py` regenerate the original figures and summary values.

`results/pairing.csv` stores the 500 paired point-cloud draws at each of three scales. The examples used for Figure 1 are archived as `pairing_*.npz`. Each `results/runs/` archive contains the shared-start outputs from each solver and reference trajectories. Its companion JSON contains the config hash, fit time, and training-loss samples. Evaluation starts, target samples, and projections are in `results/evaluation.npz`. The recorded CPU and GPU environments are `results/benchmark_environment.json` and `results/training_environment.json`. Small floating-point differences can occur across devices and library builds.

## Build the report

```bash
cd paper
tectonic overnight_report.tex
```

The reports use the unmodified [NeurIPS 2026 style](https://neurips.cc/Conferences/2026/CallForPapers). The XeTeX build uses Times New Roman or TeX Gyre Termes. Set the author through `\ProjectAuthor` in `paper/overnight_report.tex`. The earlier study builds from `paper/report.tex`.
