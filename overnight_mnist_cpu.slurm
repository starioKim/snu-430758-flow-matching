#!/usr/bin/env bash
#SBATCH --job-name=ot-image-cpu
#SBATCH --partition=debug
#SBATCH --nodelist=aisys-303-cxl00
#SBATCH --array=0-4%3
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=00:55:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
dataset_kind="${1:?Pass mnist or fashion}"
run_stem="${2:?Pass an archive name}"
shift 2
objectives=(velocity global local spherical anisotropic capped_anisotropic protected_anisotropic)
objective="${objectives[$SLURM_ARRAY_TASK_ID]}"
exec "${FLOW_PYTHON:-python}" -u mnist_transfer.py --device cpu --dataset-kind "$dataset_kind" \
  --groups 16 --fit-objective "$objective" --out "reproduction/overnight/${run_stem}_$objective" "$@"
