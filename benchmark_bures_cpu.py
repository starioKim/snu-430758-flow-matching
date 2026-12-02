"""Benchmark exact CPU implementations of frozen local Bures endpoint correction."""

import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from digit_transfer import coarse, rng_for
from flow import ROOT, read_config, write_json
from mnist_postsolve import EndpointCorrection, load_network, predict, sha256
from prototype_affine import sorted_affine


_METHODS = ("gather", "grouped", "sorted")
_FULL_STRENGTH = {name: (name, 1.0) for name in _METHODS}
_CPU = torch.device("cpu")
_DEFAULT_BATCHES = (1, 128, 1024, 4096)


class GroupedBures(nn.Module):
    """Apply the archived dense matrices once per occupied prototype."""

    def __init__(self, correction, sorted_groups=False):
        super().__init__()
        if correction.mapping.device.type != "cpu" or correction.mapping.ndim != 3 or correction.centers is None:
            raise ValueError("Grouped Bures requires a CPU local matrix correction.")
        self.correction = correction
        self.sorted_groups = sorted_groups

    def apply_group(self, points, cell):
        correction = self.correction
        return linear(points - correction.source_mean[cell], correction.mapping[cell], correction.target_mean[cell])

    def forward(self, endpoints):
        route = self.correction.route(endpoints)
        if not self.sorted_groups:
            output = torch.empty_like(endpoints)
            for cell in torch.unique(route).tolist():
                members = torch.nonzero(route == cell).flatten()
                states = endpoints.index_select(0, members)
                output.index_copy_(0, members, self.apply_group(states, cell))
            return output

        return sorted_affine(endpoints, route, self.correction.mapping,
                             self.correction.target_mean, self.correction.source_mean)


def load_bures(archive, folder, objective, seed, group):
    protocol = read_config(folder / "protocol.json")
    provenance = read_config(archive / "summary.json")
    expected = provenance["protocol"]
    if protocol.get("fit_objective") != objective or group not in protocol["groups"] or any(
        protocol[key] != expected[key] for key in ("dataset_sha256", "components", "width", "depth", "seeds")
    ):
        raise ValueError(f"Incompatible field protocol for {archive}/{objective} and {folder}.")
    stem = archive / objective / f"seed{seed}"
    checkpoint_path = folder / "weights" / f"group{group}_seed{seed}.pt"
    checkpoint_sha = sha256(checkpoint_path)
    if read_config(stem.with_suffix(".json"))["teacher_sha256"] != checkpoint_sha:
        raise ValueError(f"Frozen Bures parameters at {stem} used a different field.")
    map_path = stem.with_suffix(".npz")
    with np.load(map_path) as data:
        prefix = "local_bures_"
        state = {key.removeprefix(prefix): torch.from_numpy(data[key]) for key in data.files if key.startswith(prefix)}
    correction = EndpointCorrection(state["source_mean"], state["target_mean"], state["mapping"], state["centers"])
    correction.load_state_dict(state)
    dimension = protocol["components"]
    if correction.mapping.shape != (len(correction.centers), dimension, dimension):
        raise ValueError(f"Unexpected local matrix dimensions at {map_path}.")
    field = load_network(checkpoint_path, SimpleNamespace(**protocol), _CPU)
    return field, correction, {"checkpoint_sha256": checkpoint_sha, "correction_npz_sha256": sha256(map_path)}


def interleaved_timings(calls, warmups, repetitions, rng):
    records = {name: [] for name in calls}
    for step in range(warmups + repetitions):
        for name in rng.permutation(list(calls)):
            start = perf_counter_ns()
            calls[name]()
            elapsed = perf_counter_ns() - start
            if step >= warmups:
                records[name].append(elapsed / 1e6)
    baseline = np.asarray(records["gather"])
    return {name: {
        "median_ms": float(np.median(values)),
        "q25_ms": float(np.quantile(values, 0.25)),
        "q75_ms": float(np.quantile(values, 0.75)),
        "median_paired_speedup_vs_gather": float(np.median(baseline / values)),
    } for name, values in records.items()}


def replay_errors(calls):
    baseline = calls["gather"]()
    errors = {}
    for name, call in calls.items():
        observed = call()
        if not torch.equal(observed, call()):
            raise ValueError(f"Non-deterministic CPU replay for {name}.")
        torch.testing.assert_close(observed, baseline, rtol=1e-5, atol=3e-6)
        error = (observed - baseline).double()
        errors[name] = {"max_abs": error.abs().max().item(), "rmse": error.square().mean().sqrt().item()}
    return errors


@torch.inference_mode()
def benchmark(field, correction, starts, batches, warmups, repetitions, timing_seed, seed):
    variants = {"gather": correction, "grouped": GroupedBures(correction),
                "sorted": GroupedBures(correction, sorted_groups=True)}
    rows = {}
    for batch in batches:
        initial = starts[:batch]
        endpoint = coarse(field, initial, "midpoint", 2)

        def end_to_end(method):
            return predict(coarse(field, initial, "midpoint", 2), variants, method, _FULL_STRENGTH)

        calls = {
            "correction_only": {name: lambda method=name: predict(endpoint, variants, method, _FULL_STRENGTH)
                                for name in _METHODS},
            "end_to_end": {name: lambda method=name: end_to_end(method) for name in _METHODS},
        }
        rows[batch] = {"starts_sha256": hashlib.sha256(initial.numpy().tobytes()).hexdigest(),
                       "baseline_gathered_matrix_bytes": batch * initial.shape[1] ** 2 * initial.element_size(),
                       "prototype_counts": torch.bincount(correction.route(endpoint),
                                                         minlength=len(correction.centers)).tolist()}
        for scope, functions in calls.items():
            rng = rng_for(seed, batch, timing_seed)
            rows[batch][scope] = {"replay_errors": replay_errors(functions),
                                  "timings": interleaved_timings(functions, warmups, repetitions, rng)}
    return rows


def summarize(seeds, batches):
    result = {}
    for batch in batches:
        result[batch] = {}
        for scope in ("correction_only", "end_to_end"):
            rows = [item["batches"][batch][scope] for item in seeds.values()]
            result[batch][scope] = {
                method: {
                    "median_seed_ms": float(np.median([row["timings"][method]["median_ms"] for row in rows])),
                    "median_seed_paired_speedup_vs_gather": float(np.median([
                        row["timings"][method]["median_paired_speedup_vs_gather"] for row in rows
                    ])),
                    "max_abs_replay_error": max(row["replay_errors"][method]["max_abs"] for row in rows),
                } for method in _METHODS
            }
    return result


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    results = {}
    for archive, velocity, global_run in args.case:
        provenance = read_config(archive / "summary.json")
        dimension, group = provenance["protocol"]["components"], provenance["group"]
        if dimension in results:
            raise ValueError(f"Duplicate PCA dimension {dimension}.")
        seeds = provenance["seeds"] if args.seeds is None else args.seeds
        if not set(seeds).issubset(provenance["seeds"]):
            raise ValueError(f"Some timing seeds are absent from {archive}.")
        results[dimension] = {"correction_archive": str(archive), "group": group, "objectives": {}}
        for objective, folder in (("velocity", velocity), ("global", global_run)):
            cases = {}
            for seed in seeds:
                field, correction, fingerprints = load_bures(archive, folder, objective, seed, group)
                starts = torch.from_numpy(rng_for(seed, 73319, args.timing_seed).standard_normal(
                    (max(args.batches), dimension), dtype=np.float32))
                rows = benchmark(field, correction, starts, args.batches, args.warmups, args.repetitions,
                                 args.timing_seed, seed)
                cases[seed] = {**fingerprints, "batches": rows}
                print(f"D{dimension} {objective} seed {seed}: {len(rows)} batches verified", flush=True)
            results[dimension]["objectives"][objective] = {
                "field_archive": str(folder), "per_seed": cases, "summary": summarize(cases, args.batches),
            }
    write_json(args.out, {
        "methods": {
            "gather": "Archived per-endpoint dense matrix gather and batched matrix-vector product.",
            "grouped": "Mask/index rows for each occupied prototype, then apply its dense map with a matrix multiply.",
            "sorted": "Stable-sort prototype IDs and find contiguous groups, then apply each dense map.",
        },
        "protocol": {
            "cpu": cpu_name(), "torch": torch.__version__, "threads": args.threads, "interop_threads": 1,
            "dtype": "float32", "base_solver": "midpoint", "nfe": 2, "correction_strength": 1.0,
            "warmups_per_method": args.warmups, "repetitions_per_method": args.repetitions,
            "method_order": "Independently permuted within each paired timing repetition.",
            "timing_seed": args.timing_seed, "batches": args.batches, "atol": 3e-6, "rtol": 1e-5,
        },
        "results": results,
    })


def parse_args(argv=None):
    base = Path("reproduction/overnight")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, action="append", nargs=3,
                        metavar=("CORRECTIONS", "VELOCITY", "GLOBAL"))
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/mnist_postsolve/exact_cpu_timing.json")
    parser.add_argument("--batches", nargs="+", type=int, default=_DEFAULT_BATCHES)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=24)
    parser.add_argument("--timing-seed", type=int, default=347126)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if min(*args.batches, args.repetitions, args.threads) < 1 or min(args.warmups, args.timing_seed) < 0:
        parser.error("Batches, repetitions, and threads must be positive. Warmups and timing seed must be nonnegative.")
    repeated_seeds = args.seeds is not None and len(set(args.seeds)) != len(args.seeds)
    if len(set(args.batches)) != len(args.batches) or repeated_seeds:
        parser.error("Batch sizes and seeds must be distinct.")
    if args.case is None:
        args.case = [
            (base / "mnist_postsolve_low_rank_confirm", base / "mnist_confirm_velocity", base / "mnist_confirm_global"),
            (base / "mnist64_postsolve_confirm", base / "mnist64_confirm_cpu_velocity", base / "mnist64_confirm_cpu_global"),
        ]
    return args


if __name__ == "__main__":
    main(parse_args())
