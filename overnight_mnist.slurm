#!/usr/bin/env bash
#SBATCH --job-name=ot-mnist
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=aisys-303-cluster08
#SBATCH --array=0-2%1
#SBATCH --cpus-per-task=3
#SBATCH --mem=10G
#SBATCH --time=01:20:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
dataset_kind="${1:-mnist}"
if (( $# > 0 )); then
    shift
fi
objectives=(velocity global local spherical anisotropic)
objective="${objectives[$SLURM_ARRAY_TASK_ID]}"
run_stem="${FLOW_IMAGE_RUN_STEM:-$dataset_kind}"
exec "${FLOW_PYTHON:-python}" -u mnist_transfer.py --device cuda --dataset-kind "$dataset_kind" \
  --fit-objective "$objective" --groups 16 --out "reproduction/overnight/${run_stem}_$objective" "$@"
