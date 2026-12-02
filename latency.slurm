#!/usr/bin/env bash
#SBATCH --job-name=ot-latency
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=slurm-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
output="${1:-reproduction/timed}"
python_bin="${FLOW_PYTHON:-python}"
"$python_bin" -u train.py --device cuda --save-weights --output "$output"
"$python_bin" -u time_sampler.py --runs "$output/runs" --output "$output/latency.json"
