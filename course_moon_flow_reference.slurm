#!/usr/bin/env bash
#SBATCH --job-name=moon-flow-reference
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
work="${1:?Supply the frozen reference work directory}"
shift
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${FLOW_PYTHON:-python}" -u course_moon_flow_reference.py solve --work "$work" \
    --shard "${SLURM_ARRAY_TASK_ID:?Use one task per frozen shard}" "$@"
