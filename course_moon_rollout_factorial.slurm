#!/usr/bin/env bash
#SBATCH --job-name=moon-rollout-factorial
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
work="${1:?Supply the frozen study directory}"
shift
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "${FLOW_PYTHON:-python}" -u course_moon_rollout_factorial.py fit --work "$work" \
    --shard "${SLURM_ARRAY_TASK_ID:?Use one array task for each frozen shard}" "$@"
