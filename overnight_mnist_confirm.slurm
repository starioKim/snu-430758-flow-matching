#!/usr/bin/env bash
#SBATCH --job-name=ot-mnist-confirm
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=aisys-303-cluster08
#SBATCH --array=0-4%1
#SBATCH --cpus-per-task=3
#SBATCH --mem=10G
#SBATCH --time=01:20:00
#SBATCH --output=slurm-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
objectives=(velocity global local spherical anisotropic)
objective="${objectives[$SLURM_ARRAY_TASK_ID]}"
exec "${FLOW_PYTHON:-python}" -u mnist_transfer.py --device cuda --fit-objective "$objective" --groups 16 \
  --out "reproduction/overnight/mnist_confirm_$objective" --seeds 233 257 281 307 331 \
  --generation-seed 763931 --audit-repeats 3 \
  --audit-exclude-split reproduction/overnight/mnist_velocity/split_indices.npz "$@"
