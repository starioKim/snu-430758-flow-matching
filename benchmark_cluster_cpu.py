"""Benchmark the archived zero-call mixture and its exact sorted CPU backend."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmark_bures_cpu import cpu_name, interleaved_timings, replay_errors
from cluster_flow import ClusterPrior
from cluster_image_transfer import sample
from digit_transfer import coarse, rng_for
from flow import ROOT, read_config, write_json
from mnist_postsolve import load_network, sha256
from mnist_transfer import MNIST_SHA256
from prototype_affine import SORTED_BATCH_MINIMUM


CPU = torch.device("cpu")
BATCHES = (1, 128, 1024, 4096)
METHODS = ("gather", "sort_option", "global_m2")


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_clouds(archive, global_archive, receipt, lock):
    provenance = read_config(global_archive / "cloud_provenance.json")
    if provenance["dataset_sha256"] != MNIST_SHA256:
        raise ValueError(f"Unexpected dataset for {global_archive}.")
    files = {"selection": lock["selection_inputs_sha256"], "audit": receipt["audit_inputs_sha256"]}
    clouds = {}
    with np.load(global_archive / "split_indices.npz") as indices:
        for split, checksum in files.items():
            path = archive / f"{split}_inputs.npz"
            if sha256(path) != checksum:
                raise ValueError(f"Changed {split} input archive at {path}.")
            with np.load(path) as data:
                starts, ordered = data[f"{split}_starts"], data[f"{split}_clouds"]
                original = indices[f"{split}_cloud_indices"]
                if not np.array_equal(ordered, original) or not np.array_equal(data[f"{split}_cloud_indices"], original):
                    raise ValueError(f"The {split} cloud order differs at {path}.")
            starts_sha = digest(starts)
            if starts_sha != receipt["starts_sha256"][split] or starts_sha != provenance[f"{split}_starts_sha256"]:
                raise ValueError(f"The ordered {split} starts at {path} differ from the global run.")
            if starts.shape != (ordered.size, receipt["components"]) or starts.dtype != np.float32:
                raise ValueError(f"Unexpected {split} start shape or dtype at {path}.")
            clouds[split] = (torch.from_numpy(starts), ordered, starts_sha)
    return clouds


def load_checkpoints(archive, global_archive, receipt, lock, seed, audit_digest):
    group = receipt["group"]
    global_path = global_archive / "weights" / f"group{group}_seed{seed}.pt"
    baseline_receipt = read_config(global_archive / "audit_clouds" / f"group{group}_seed{seed}.json")
    global_hash = sha256(global_path)
    if baseline_receipt["starts_sha256"] != audit_digest or baseline_receipt["checkpoint_sha256"] != global_hash:
        raise ValueError(f"The global midpoint hash or audit starts differ for seed {seed}.")
    protocol = SimpleNamespace(**receipt["original_baseline_protocol"])
    model = load_network(global_path, protocol, CPU)

    prior_path = archive / "weights" / f"seed{seed}.pt"
    prior_hash = sha256(prior_path)
    frozen = lock["choices_by_seed"][str(seed)]
    if prior_hash != frozen["weights_sha256"]:
        raise ValueError(f"The cluster checkpoint hash differs for seed {seed}.")
    state = torch.load(prior_path, map_location="cpu", weights_only=True)
    name = state["winner"]
    if name != frozen["winner"]:
        raise ValueError(f"The train-selected density family changed for seed {seed}.")
    parameters = state["priors"][name]
    gathered = ClusterPrior(**parameters).eval()
    sorted_prior = ClusterPrior(**{key: value.clone() for key, value in parameters.items()}).eval()
    sorted_prior.sort_by_prototype = True
    probabilities = gathered.probabilities
    if probabilities.dtype != parameters["probabilities"].dtype or not torch.equal(probabilities, parameters["probabilities"]):
        raise ValueError(f"The archived probability vector changed for seed {seed}.")
    if len(probabilities) != frozen["families"][name]["k"] or not (probabilities > 0).all() or not torch.isclose(
        probabilities.sum(), probabilities.new_tensor(1), atol=1e-12, rtol=0,
    ):
        raise ValueError(f"Invalid mixture probabilities for seed {seed}.")
    for key in parameters:
        if not torch.equal(getattr(gathered, key), getattr(sorted_prior, key)):
            raise ValueError(f"Prior parameter {key} changed for seed {seed}.")
    return model, gathered, sorted_prior, {
        "chosen_family": name, "components": len(probabilities), "probabilities": probabilities.tolist(),
        "probabilities_sha256": digest(probabilities.numpy()), "prior_checkpoint_sha256": prior_hash,
        "global_checkpoint_sha256": global_hash,
    }


def mixture_calls(gathered, sorted_prior, starts):
    return {"gather": lambda: sample(gathered, None, starts), "sort_option": lambda: sample(sorted_prior, None, starts)}


def verify_cloud_outputs(clouds, gathered, sorted_prior):
    result = {}
    for name, (starts, ordered, starts_sha) in clouds.items():
        calls = mixture_calls(gathered, sorted_prior, starts)
        errors = replay_errors(calls)
        base_points, base_routes = gathered.route(starts)
        sorted_points, sorted_routes = sorted_prior.route(starts)
        if not torch.equal(base_points, sorted_points) or not torch.equal(base_routes, sorted_routes):
            raise ValueError(f"The {name} mixture routing or Gaussian residual changed.")
        difference = (calls["sort_option"]() - calls["gather"]()).abs().reshape(*ordered.shape, -1)
        counts = [torch.bincount(route, minlength=len(gathered.probabilities)).tolist()
                  for route in base_routes.reshape(ordered.shape)]
        result[name] = {"starts_sha256": starts_sha, "ordered_cloud_ids_sha256": digest(ordered),
                        "rows_per_cloud": ordered.shape[1], "route_counts_by_cloud": counts,
                        "max_abs_difference_by_cloud": difference.amax((1, 2)).tolist(), "replay_errors": errors}
    return result


@torch.inference_mode()
def benchmark(model, gathered, sorted_prior, clouds, dimension, seed, args):
    checked_clouds = verify_cloud_outputs(clouds, gathered, sorted_prior)
    starts = torch.from_numpy(rng_for(seed, 48973, args.timing_seed).standard_normal(
        (max(args.batches), dimension), dtype=np.float32))
    rows = {}
    for batch in args.batches:
        initial = starts[:batch]
        calls = mixture_calls(gathered, sorted_prior, initial)
        errors = replay_errors(calls)
        active = batch >= SORTED_BATCH_MINIMUM
        if not active and errors["sort_option"]["max_abs"] != 0:
            raise ValueError(f"The small-batch gather fallback changed output at batch {batch}.")
        calls["global_m2"] = lambda: coarse(model, initial, "midpoint", 2)
        reference = calls["global_m2"]()
        if not torch.isfinite(reference).all() or not torch.equal(reference, calls["global_m2"]()):
            raise ValueError(f"Unstable global midpoint output at batch {batch}.")
        rng = rng_for(seed, batch, args.timing_seed)
        rows[batch] = {
            "sort_backend_active": active, "starts_sha256": digest(initial.numpy()),
            "baseline_gathered_matrix_bytes": batch * dimension**2 * initial.element_size(),
            "replay_errors": errors,
            "end_to_end": interleaved_timings(calls, args.warmups, args.repetitions, rng),
        }
    return checked_clouds, rows


def summarize(cases, batches):
    result = {}
    for batch in batches:
        rows = [record["batches"][batch] for record in cases.values()]
        timings = [record["end_to_end"] for record in rows]
        result[batch] = {
            "sort_backend_active": rows[0]["sort_backend_active"],
            "median_seed_ms": {method: float(np.median([row[method]["median_ms"] for row in timings]))
                               for method in METHODS},
            "median_seed_paired_speedup_vs_gather": float(np.median([
                row["sort_option"]["median_paired_speedup_vs_gather"] for row in timings
            ])),
            "median_seed_global_over_sort_option": float(np.median([
                row["global_m2"]["median_ms"] / row["sort_option"]["median_ms"] for row in timings
            ])),
            "max_abs_replay_error": max(row["replay_errors"]["sort_option"]["max_abs"] for row in rows),
        }
    return result


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    results = {}
    for archive, global_archive in args.case:
        report = read_config(archive / "summary.json")
        lock_path = archive / "locked_protocol.json"
        lock = read_config(lock_path)
        if report["dataset"] != "mnist" or sha256(lock_path) != report["frozen_lock_sha256"]:
            raise ValueError(f"Invalid MNIST mixture archive at {archive}.")
        if not lock["prior_choice_uses_inner_train_density_only"]:
            raise ValueError(f"Expected a train-density-selected mixture at {archive}.")
        for file, expected in report["baseline_archive_sha256"]["global"].items():
            if sha256(global_archive / file) != expected:
                raise ValueError(f"The archived global baseline at {global_archive} has a different {file}.")
        dimension = report["components"]
        seeds = report["seeds"] if args.seeds is None else args.seeds
        if dimension in results or not set(seeds).issubset(lock["seeds"]):
            raise ValueError(f"Duplicate dimension or incompatible benchmark seeds at {archive}.")
        clouds = load_clouds(archive, global_archive, report, lock)
        cases = {}
        for seed in seeds:
            model, gathered, sorted_prior, weights = load_checkpoints(
                archive, global_archive, report, lock, seed, clouds["audit"][2],
            )
            checked_clouds, rows = benchmark(model, gathered, sorted_prior, clouds, dimension, seed, args)
            cases[seed] = {**weights, "verified_clouds": checked_clouds, "batches": rows}
            print(f"D{dimension} seed {seed}: {len(rows)} batches plus archived cloud order verified", flush=True)
        results[dimension] = {"cluster_archive": str(archive), "global_archive": str(global_archive),
                              "group": report["group"], "per_seed": cases, "summary": summarize(cases, args.batches)}
    write_json(args.out, {
        "method_calls": {"gather": 0, "sort_option": 0, "global_m2": 2},
        "protocol": {
            "cpu": cpu_name(), "torch": torch.__version__, "threads": args.threads, "interop_threads": 1,
            "dtype": "float32", "batches": args.batches, "sort_batch_minimum": SORTED_BATCH_MINIMUM,
            "warmups_per_method": args.warmups, "repetitions_per_method": args.repetitions,
            "timing": "End-to-end on common fresh Gaussian starts, with method order permuted within each repeat.",
            "quality_check": "Row-wise backend replay on original ordered selection and audit clouds and each timing batch.",
            "timing_seed": args.timing_seed, "replay_atol": 3e-6, "replay_rtol": 1e-5,
        },
        "results": results,
    })


def parse_args(argv=None):
    base = Path("reproduction/overnight")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, nargs=2, action="append", metavar=("CLUSTER", "GLOBAL"))
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/cluster_transfer/exact_cpu_timing.json")
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=24)
    parser.add_argument("--timing-seed", type=int, default=347126)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if min(*args.batches, args.repetitions, args.threads) < 1 or min(args.warmups, args.timing_seed) < 0:
        parser.error("Use positive batch sizes, repetitions and thread count, and nonnegative warmups and timing seed.")
    repeated_seeds = args.seeds is not None and len(set(args.seeds)) != len(args.seeds)
    if len(set(args.batches)) != len(args.batches) or repeated_seeds:
        parser.error("Batch sizes and seeds must be distinct.")
    if args.case is None:
        args.case = [(base / "mnist_confirm_cluster", base / "mnist_confirm_global"),
                     (base / "mnist64_cluster_confirm", base / "mnist64_confirm_cpu_global")]
    return args


if __name__ == "__main__":
    main(parse_args())
