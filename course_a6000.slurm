#!/usr/bin/env bash
#SBATCH --job-name=flow-a6000
#SBATCH --partition=a6000
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
work="${1:?Supply a new work directory}"
python_bin="${FLOW_PYTHON:-python}"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for regime in moons_002 ring8_002; do
    "$python_bin" -u course_a6000.py train --regime "$regime" --work "$work"
done
for regime in moons_002 ring8_002; do
    pairs=()
    for seed in 1213 1237 1289; do
        pairs+=(--pair "$work/$regime/ot16_time_matched/seed$seed.pt" "$work/$regime/ot64/seed$seed.pt")
    done
    "$python_bin" -u course_a6000_latency.py "${pairs[@]}" --calls 2 4 --out "$work/$regime/latency.json"
done
