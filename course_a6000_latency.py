"""Time uniform Euler sampling on CUDA with paired, alternating request blocks."""

import argparse
import hashlib
import os
import platform
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from flow import ROOT, write_json


GROUPS = (16, 64)
DEFAULT_BATCHES = (1, 32, 256, 2048)
DEFAULT_SEED = 947831


def start_points(path, count, seed):
    if path is None:
        points = np.random.default_rng(seed).standard_normal((count, 2), dtype=np.float32)
    else:
        with np.load(path, allow_pickle=False) as archive:
            points = archive["audit"]
        if points.ndim not in (2, 3) or points.shape[-1] != 2 or points.size < 2 * count:
            raise ValueError("Audit starts must contain enough two-dimensional points for the largest batch.")
        points = np.ascontiguousarray(points.reshape(-1, 2)[:count], dtype=np.float32)
    if not np.isfinite(points).all():
        raise ValueError("Starting points must be finite.")
    return points


def measure(samplers, synchronize, *, blocks, requests, warmups, rng):
    """Warm every condition and reverse each randomized order in the next block."""
    contexts = tuple(samplers)
    conditions = tuple(samplers[contexts[0]])
    samples = {context: {condition: [] for condition in conditions} for context in contexts}
    for context in contexts:
        for sample in samplers[context].values():
            for _ in range(warmups):
                sample()
            synchronize()

    for block in range(blocks):
        if block % 2 == 0:
            context_order = [contexts[i] for i in rng.permutation(len(contexts))]
            condition_order = [conditions[i] for i in rng.permutation(len(conditions))]
        else:
            context_order.reverse()
            condition_order.reverse()
        for context in context_order:
            for condition in condition_order:
                sample = samplers[context][condition]
                durations = []
                synchronize()
                for _ in range(requests):
                    started = perf_counter_ns()
                    sample()
                    synchronize()
                    durations.append((perf_counter_ns() - started) / 1e6)
                samples[context][condition].append(durations)
    return samples


def summarize_requests(durations, batch_size):
    quartile, median, upper_quartile, p90 = np.quantile(durations, [.25, .5, .75, .9])
    return {
        "p50_ms": float(median), "p90_ms": float(p90), "iqr_ms": [float(quartile), float(upper_quartile)],
        "samples_per_second_at_p50": float(1000 * batch_size / median), "requests_ms_by_block": durations,
    }


def paired_latency(candidate, reference, bootstrap_order):
    left = np.median(candidate, axis=1)
    right = np.median(reference, axis=1)
    difference = left - right
    ratio = left / right
    return {
        "median_candidate_minus_reference_ms": float(np.median(difference)),
        "difference_ci95_ms": np.quantile(np.median(difference[bootstrap_order], axis=1), [.025, .975]).tolist(),
        "median_candidate_over_reference": float(np.median(ratio)),
        "ratio_ci95": np.quantile(np.median(ratio[bootstrap_order], axis=1), [.025, .975]).tolist(),
    }


def summarize(samples, calls, blocks, seed):
    rng = np.random.default_rng(seed)
    block_pairs = np.arange(blocks).reshape(-1, 2)
    resampled_pairs = rng.integers(0, len(block_pairs), size=(10_000, len(block_pairs)))
    bootstrap_order = block_pairs[resampled_pairs].reshape(-1, blocks)
    comparisons = {(16, budget, 64, budget) for budget in calls}
    comparisons.update((group, budget, group, 2) for group in GROUPS for budget in calls if budget != 2)
    comparisons.update((16, budget, 64, 2) for budget in calls if budget != 2)
    comparisons.update((64, budget, 16, 2) for budget in calls if budget != 2)
    records = []
    for (pair, size, mode), conditions in samples.items():
        contrasts = {
            f"ot{left}_{a}_vs_ot{right}_{b}": paired_latency(conditions[left, a], conditions[right, b], bootstrap_order)
            for left, a, right, b in sorted(comparisons)
        }
        if mode == "host_to_host":
            resident = samples[pair, size, "device_resident"]
            contrasts.update({f"ot{group}_{budget}_host_vs_resident": paired_latency(
                conditions[group, budget], resident[group, budget], bootstrap_order)
                for group, budget in conditions})
        records.append({
            "pair": pair, "batch_size": size, "mode": mode,
            "conditions": {f"ot{group}_{budget}": summarize_requests(durations, size)
                           for (group, budget), durations in conditions.items()},
            "paired_contrasts": contrasts,
        })
    return records


def profile_pairs(pairs, *, starts=None, device="cuda", width=128, depth=3, calls=(2, 4),
                  batch_sizes=DEFAULT_BATCHES, blocks=12, requests=12, warmups=8, seed=DEFAULT_SEED):
    """Return a timing receipt for an ordered series of (OT-16, OT-64) checkpoint pairs."""
    pairs = tuple(tuple(Path(path).resolve(strict=True) for path in pair) for pair in pairs)
    calls = tuple(calls)
    batch_sizes = tuple(batch_sizes)
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Supply at least one (OT-16, OT-64) checkpoint pair.")
    if not {2, 4} <= set(calls) <= {2, 3, 4} or len(calls) != len(set(calls)):
        raise ValueError("Benchmark two and four Euler calls, optionally including three calls.")
    if not batch_sizes or len(batch_sizes) != len(set(batch_sizes)) or min(batch_sizes) < 1:
        raise ValueError("Batch sizes must be positive and unique.")
    if blocks < 4 or blocks % 2 or min(requests, warmups) < 1:
        raise ValueError("Use an even number of blocks (at least four) and positive requests and warmups.")

    import torch

    from overnight_baselines import integrate
    from train import Velocity, synchronize

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The latency benchmark requires one CUDA device.")
    starts = Path(starts).resolve(strict=True) if starts is not None else None
    points = start_points(starts, max(batch_sizes), seed)
    host = torch.from_numpy(points)
    gpu = host.to(device)
    edges = {budget: np.linspace(0, 1, budget + 1).tolist() for budget in calls}
    checkpoints, samplers = [], {}
    for index, pair in enumerate(pairs):
        receipt, models = {}, {}
        for group, path in zip(GROUPS, pair, strict=True):
            model = Velocity(width, depth)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models[group] = model.to(device).eval()
            receipt[f"ot{group}"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        checkpoints.append(receipt)
        for size in batch_sizes:
            resident, roundtrip = {}, {}
            for group, model in models.items():
                for budget in calls:
                    run = partial(integrate, model, solver_names=("euler",) * budget, edges=edges[budget])
                    resident[group, budget] = partial(run, gpu[:size])
                    roundtrip[group, budget] = partial(host_request, run, host[:size], device)
            samplers[index, size, "device_resident"] = resident
            samplers[index, size, "host_to_host"] = roundtrip

    order_seed, bootstrap_seed = seed + 1, seed + 2
    samples = measure(samplers, partial(synchronize, device), blocks=blocks, requests=requests,
                      warmups=warmups, rng=np.random.default_rng(order_seed))
    properties = torch.cuda.get_device_properties(device)
    return {
        "environment": {"gpu": properties.name, "compute_capability": [properties.major, properties.minor],
                        "cuda_build": torch.version.cuda, "torch": torch.__version__, "numpy": np.__version__,
                        "host": platform.node(),
                        "torch_threads": torch.get_num_threads(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                        "float32_matmul_precision": torch.get_float32_matmul_precision()},
        "checkpoints_by_pair": checkpoints,
        "settings": {"calls": list(calls), "batch_sizes": list(batch_sizes), "blocks": blocks,
                     "requests_per_block": requests, "warmups_per_condition": warmups,
                     "order_seed": order_seed, "bootstrap_seed": bootstrap_seed, "bootstrap_draws": 10_000,
                     "width": width, "depth": depth, "solver": "uniform Euler", "dtype": "float32",
                     "starts_file": str(starts) if starts else None, "starts_seed": seed if starts is None else None,
                     "largest_batch_starts_sha256": hashlib.sha256(points.tobytes()).hexdigest()},
        "scope": {
            "device_resident": "Synchronized serial wall time from CUDA input to CUDA output, including Python dispatch.",
            "host_to_host": "Synchronized serial wall time from existing pageable CPU input through CUDA sampling to CPU output.",
            "intervals": "Median paired block differences and ratios; bootstrap resamples consecutive forward/reverse block pairs.",
            "sampling": "All conditions reuse the same nested Gaussian starts. Startup, checkpoint loading and initial warmups are outside timing.",
        },
        "records": summarize(samples, calls, blocks, bootstrap_seed),
    }


def host_request(run, start, device):
    return run(start.to(device)).cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, metavar=("OT16_PT", "OT64_PT"), type=Path, action="append", required=True)
    parser.add_argument("--starts", type=Path, help="Optionally use the audit array from a starts.npz archive.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--calls", nargs="+", type=int, choices=(2, 3, 4), default=(2, 4))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=DEFAULT_BATCHES)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduction/overnight/course_a6000_latency.json")
    args = parser.parse_args()
    options = vars(args).copy()
    output = options.pop("out")
    pairs = options.pop("pair")
    write_json(output, profile_pairs(pairs, **options))
