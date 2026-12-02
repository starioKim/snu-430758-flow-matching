#!/usr/bin/env bash
#SBATCH --job-name=ot-classical
#SBATCH --partition=debug
#SBATCH --nodelist=aisys-303-cxl00
#SBATCH --array=0-3%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=01:20:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
regimes=(moons_002 moons_012 ring8_002 ring8_012)
exec "${FLOW_PYTHON:-python}" -u overnight_baselines.py --device cpu --teachers reproduction/overnight/teachers_cpu --regimes "${regimes[$SLURM_ARRAY_TASK_ID]}" --groups 1 16 64 --data overnight/data --output overnight/methods "$@"
