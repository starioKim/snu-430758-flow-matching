#!/usr/bin/env bash
#SBATCH --job-name=ot-methods
#SBATCH --partition=debug
#SBATCH --nodelist=aisys-303-cxl00
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
regimes=(moons_002 moons_012 ring8_002 ring8_012)
python_bin="${FLOW_PYTHON:-python}"
device="${1:-cpu}"
teachers="${2:-reproduction/overnight/teachers_cpu}"
work="${3:-overnight}"
regime="${regimes[$SLURM_ARRAY_TASK_ID]}"
common=(--device "$device" --regimes "$regime" --data "$work/data" --output "$work/methods")
if (( $# > 3 )); then
    common+=("${@:4}")
fi

"$python_bin" -u learned_schedule.py "${common[@]}" --teachers "$teachers"
"$python_bin" -u field_mesh.py "${common[@]}" --teachers "$teachers"
"$python_bin" -u distill_solver.py "${common[@]}" --teachers "$teachers" --weights-output "$work/distill_weights" --variants local rollout marginal geometry --updates 2000 --pool-points 16384 --teacher-steps 128
"$python_bin" -u terminal_transport.py "${common[@]}" --teachers "$teachers" --groups 16 64 --checkpoints "$work/terminal_weights" --strengths 0.5 0.75 1.0 --updates 1200 --train-points 16384
"$python_bin" -u joint_rollout.py "${common[@]}" --groups 16 --weights "$work/joint_weights" --objectives global local
