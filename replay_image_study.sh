#!/usr/bin/env bash
# Recreate the official image study in an isolated local CPU archive.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash replay_image_study.sh mnist|fashion [--threads N] [--with-direct] [--dry-run]

Install requirements.txt with Python 3.11 or newer first. FLOW_PYTHON can name
the Python interpreter. The official data loaders download and verify the data.

The CPU pipeline uses two threads by default and stores its checkpoints and
receipts in reproduction/overnight/image_study_cpu2. Completed stages are
reused. --with-direct also fits and scores the 784D velocity control.
--dry-run prints the command sequence without creating files.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    mnist|fashion) kind=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

threads=2
with_direct=false
dry_run=false
while (( $# > 0 )); do
    case "$1" in
        --threads)
            (( $# >= 2 )) || fail 'Pass a positive integer after --threads.'
            threads=$2
            shift 2
            ;;
        --with-direct) with_direct=true; shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument $1" ;;
    esac
done
[[ "$threads" =~ ^[1-9][0-9]*$ ]] || fail '--threads must be a positive integer.'

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python=${FLOW_PYTHON:-python}
work="reproduction/overnight/image_study_cpu${threads}"
initial="$work/${kind}_velocity"
complement="$work/${kind}_confirm_cpu"
cluster="$work/${kind}_confirm_cluster"
cnn="$work/${kind}_decoded_features"
completion="$work/${kind}_pixel_completion"
direct="$work/${kind}_direct_pixel_velocity"

if [[ "$kind" == mnist ]]; then
    dataset="$work/datasets/mnist.npz"
    initial_generation=193177
    initial_seeds=(103 127 151 181 211)
    complement_generation=763931
    complement_seeds=(233 257 281 307 331)
    cluster_data=(--mnist-complement --mnist-data "$dataset")
else
    dataset="$work/datasets/fashion_mnist"
    initial_generation=118669
    initial_seeds=(233 257 281 307 331)
    complement_generation=881351
    complement_seeds=(349 367 389 401 419)
    cluster_data=(--fashion-data "$dataset" --sort-by-prototype)
fi

# configure_device reads this variable for Torch threads, including outside Slurm.
export SLURM_CPUS_PER_TASK="$threads"
export MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" OMP_NUM_THREADS="$threads"
export VECLIB_MAXIMUM_THREADS="$threads"

print_command() {
    printf '  %q' "$@"
    printf '\n'
}

stage() {
    local title=$1 receipt=$2
    shift 2
    if "$dry_run"; then
        printf '\n%s\n' "$title"
        print_command "$python" -u "$@"
    elif [[ -s "$receipt" ]]; then
        printf '\nReuse %s (%s)\n' "$title" "$receipt"
    else
        printf '\n%s\n' "$title"
        "$python" -u "$@"
        [[ -s "$receipt" ]] || fail "Completed command did not produce $receipt"
    fi
}

alias_mnist_cpu_archive() {
    local objective=$1
    local alias="$work/mnist_confirm_$objective" target="mnist_confirm_cpu_$objective"
    if "$dry_run"; then
        print_command ln -s "$target" "$alias"
    elif [[ -L "$alias" ]]; then
        [[ "$(readlink "$alias")" == "$target" ]] || fail "Archive alias points elsewhere: $alias"
    elif [[ -e "$alias" ]]; then
        fail "Archive alias already names a real path: $alias"
    else
        ln -s "$target" "$alias"
    fi
}

if ! "$dry_run"; then
    command -v "$python" >/dev/null || fail "Cannot find the Python interpreter $python"
    [[ ! -L "$work" ]] || fail "Use a local reproduction directory at $work"
    mkdir -p -- "$work/datasets"
fi

fit_options=(--device cpu --dataset-kind "$kind" --dataset "$dataset" --groups 16
             --width 128 --depth 3 --components 32 --fit-updates 6500 --batch 256 --jitter 0.04
             --split-seed 610714 --selection-repeats 3 --eval-points 1024 --directions 128 --anchor-points 2048
             --rollout-warmup 800 --rollout-ramp 600 --rollout-budgets 1 2 4 --endpoint-batch 128
             --rollout-projections 32 --bandwidth-neighbors 12 --bandwidth-calibration-points 2048
             --global-weight 1.0 --local-weight 0.35)

stage 'Fit initial velocity and freeze six audit clouds' "$initial/summary.json" \
    mnist_transfer.py "${fit_options[@]}" --fit-objective velocity --out "$initial" \
    --generation-seed "$initial_generation" --seeds "${initial_seeds[@]}" --audit-repeats 6

for objective in velocity global capped_anisotropic; do
    out="${complement}_$objective"
    stage "Fit complement $objective and score three audit clouds" "$out/summary.json" \
        mnist_transfer.py "${fit_options[@]}" --fit-objective "$objective" --out "$out" \
        --generation-seed "$complement_generation" --seeds "${complement_seeds[@]}" --audit-repeats 3 \
        --audit-exclude-split "$initial/split_indices.npz"
done

if [[ "$kind" == mnist ]]; then
    # source_plan expects these names for MNIST cluster provenance. Alias only inside this CPU archive.
    alias_mnist_cpu_archive velocity
    alias_mnist_cpu_archive global
fi

baselines=(--velocity-baseline "${complement}_velocity" --global-baseline "${complement}_global"
           --old-mnist-split "$initial/split_indices.npz" --old-fashion-split "$initial/split_indices.npz")

stage 'Fit the density-selected cluster prior and local field' "$cluster/summary.json" \
    cluster_image_transfer.py --dataset "$kind" --device cpu --group 16 "${cluster_data[@]}" \
    "${baselines[@]}" --output "$cluster"

stage 'Fit and replay the first frozen CNN evaluator' "$cnn/summary.json" \
    mnist_decoded_features.py --dataset-kind "$kind" --dataset "$dataset" --archive-root "$work" \
    --threads "$threads" --image-sw2 --cnn-seed 381347 --output "$cnn"

stage 'Fit and replay the independent second CNN evaluator' "${cnn}_second/summary.json" \
    mnist_decoded_features.py --dataset-kind "$kind" --dataset "$dataset" --archive-root "$work" \
    --threads "$threads" --image-sw2 --cnn-seed 712117 --output "${cnn}_second"

stage 'Fit and export pixel completion' "$completion/summary.json" \
    pixel_completion.py --dataset "$kind" --data "$dataset" --cluster "$cluster" \
    "${baselines[@]}" --output "$completion"

for suffix in '' _second; do
    scores="$work/${kind}_completion_features${suffix}.json"
    stage "Score pixel completion with $(basename -- "${cnn}${suffix}")" "$scores" \
        evaluate_pixel_completion.py --dataset-kind "$kind" --dataset "$dataset" --archive-root "$work" \
        --cluster "$cluster" --completion "$completion" --evaluator "${cnn}${suffix}" \
        --threads "$threads" --output "$scores"
done

if "$with_direct"; then
    stage 'Fit the direct 784D velocity control and score it with the first CNN' "$direct/summary.json" \
        direct_pixel_transfer.py --dataset-kind "$kind" --dataset "$dataset" --archive-root "$work" \
        --device cpu --threads "$threads" --evaluator "$cnn" --out "$direct"

    stage 'Replay the direct pixel checkpoint with the second CNN' "${direct}_second/summary.json" \
        direct_pixel_transfer.py --dataset-kind "$kind" --dataset "$dataset" --archive-root "$work" \
        --device cpu --threads "$threads" --first-evaluator "$cnn" --evaluator "${cnn}_second" \
        --replay-from "$direct" --out "${direct}_second"
fi

if ! "$dry_run"; then
    printf '\nImage study receipts are in %s\n' "$work"
fi
