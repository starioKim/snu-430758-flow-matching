# CPU replay for Table 1 and the four-call solver comparison

Run this Bash block from the repository root with Python 3.11 or newer. It trains 120 models across two targets, three pairings and 20 seeds. For each target, the bootstrap pairs methods by training seed and test set (16 sets of 2,048 points).

The first `prepare` command rebuilds the discovery index. The coupling audit checks it against the bundled [coupling results](coupling.json), reuses the `discovery` block and recomputes all `confirmation` scores.

```bash
(
set -e
python -m pip install -r requirements.txt
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SLURM_CPUS_PER_TASK=1
mkdir -p reproduction
work=$(mktemp -d "$PWD/reproduction/fresh20.XXXXXX")
regimes=(moons_002 ring8_002)
seeds=(431 449 467 487 503 521 541 557 577 593 613 631 647 661 677 691 709 727 743 761)

python overnight_evaluation.py prepare --root "$work/discovery"
python overnight_evaluation.py prepare --root "$work" --seed 923017 \
  --audit-clouds 16 --model-seeds "${seeds[@]}"
python overnight_teachers.py --device cpu --output "$work/teachers" \
  --regime "${regimes[@]}" --groups 1 16 64 --seeds "${seeds[@]}"
python overnight_baselines.py --device cpu --teachers "$work/teachers" \
  --regimes "${regimes[@]}" --groups 1 16 64 --seeds "${seeds[@]}" \
  --data "$work/data" --output "$work/methods" --timing-repetitions 0 \
  --settings euler_2 euler_4 midpoint_4 rk4_512

python coupling_solver_audit.py --root "$work/discovery" --confirm "$work" \
  --reuse-discovery results/overnight/fresh20/coupling.json \
  --regimes "${regimes[@]}" --output "$work/coupling.json"
python overnight_fixed.py --root "$work" --regimes "${regimes[@]}" \
  --output "$work/fixed_solver.json"
python course_trajectory_audit.py --threads 2 --fresh-root "$work" \
  --teachers "$work/teachers" --coupling-archive "$work/coupling.json" \
  --output "$work/course_trajectory_audit.json"
echo "Results in $work"
)
```

## Reading the results

Compare the three files in the printed directory with the linked results. Replace `TARGET` with `moons_002` or `ring8_002`. Group keys `1`, `16` and `64` denote independent pairing, OT-16 and OT-64.

| Report quantity | File and JSON fields |
| --- | --- |
| Table 1 Euler errors | In [coupling.json](coupling.json), open `confirmation.regimes.TARGET.scores`. Read `sw2.euler_2.groups`, `sw2.euler_4.groups` and `support_w1_sigma.euler_4.groups` for means and pointwise 95% intervals. |
| Table 1 path RMS | In [course_trajectory_audit.json](../course_trajectory_audit.json), read `regimes.TARGET.trajectory_geometry_by_prefix.256.normal_chord_rmse.groups`. Each set contributes its first 256 paths, integrated with 128 RK4 steps (512 calls). |
| Four-call OT-16 midpoint minus Euler | In [fixed_solver.json](fixed_solver.json), read `regimes.moons_002.sw2.right_minus_left` and `regimes.moons_002.support_w1_sigma.right_minus_left`. The reported changes are −0.0044 [−0.0068, −0.0019] in SW₂ and +0.534 [0.446, 0.614] in width error. |
