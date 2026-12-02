#!/usr/bin/env bash
#SBATCH --job-name=ot-pilot
#SBATCH --partition=debug
#SBATCH --nodelist=aisys-303-cxl00
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
regimes=(moons_002 ring8_002)
regime="${regimes[$SLURM_ARRAY_TASK_ID]}"
python_bin="${FLOW_PYTHON:-python}"
teachers=reproduction/overnight/teachers_cpu
work=overnight/pilot
methods="$work/methods"
seeds=(17 29)

"$python_bin" -u overnight_baselines.py --device cpu --teachers "$teachers" --regimes "$regime" --groups 1 16 64 --seeds "${seeds[@]}" --data "$work/data" --output "$methods" --timing-repetitions 3
"$python_bin" -u distill_solver.py --device cpu --teachers "$teachers" --regimes "$regime" --groups 16 64 --seeds "${seeds[@]}" --data "$work/data" --output "$methods" --weights-output "$work/distill_weights" --updates 1200 --pool-points 8192 --teacher-steps 128 --timing-repeats 3
"$python_bin" -u terminal_transport.py --device cpu --teachers "$teachers" --regimes "$regime" --groups 16 --seeds "${seeds[@]}" --data "$work/data" --output "$methods" --checkpoints "$work/terminal_weights" --strengths 0.5 0.75 1.0 --updates 900 --train-points 8192 --skip-timing
"$python_bin" -u joint_rollout.py --device cpu --regimes "$regime" --groups 16 --seeds "${seeds[@]}" --data "$work/data" --output "$methods" --weights "$work/joint_weights" --objectives velocity global local --updates 2200 --warmup 400 --ramp 300 --timing-repetitions 3
