#!/usr/bin/env bash
#SBATCH --job-name=flow-coverage
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:15:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
phase="${1:?Supply the study phase}"
work="${2:?Supply the study directory}"
python_bin="${FLOW_PYTHON:-python}"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
options=()
if [[ "$phase" == development ]]; then
    options+=(--seed-index "${SLURM_ARRAY_TASK_ID:?Use one array task per development seed}")
fi
"$python_bin" -u course_moon_coverage.py "$phase" --work "$work" "${options[@]}"
