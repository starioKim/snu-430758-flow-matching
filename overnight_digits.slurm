#!/usr/bin/env bash
#SBATCH --job-name=ot-digits-confirm
#SBATCH --partition=debug
#SBATCH --nodelist=aisys-303-cxl00
#SBATCH --array=0-2%3
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=01:10:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
objectives=(velocity global local)
objective="${objectives[$SLURM_ARRAY_TASK_ID]}"
exec "${FLOW_PYTHON:-python}" -u digit_transfer.py --device cpu --fit-objective "$objective" --split-seed 195137 --generation-seed 529714 --seeds 103 127 151 181 211 --out "reproduction/overnight/digits_split2_$objective"
