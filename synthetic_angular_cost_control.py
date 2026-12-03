"""Compare angular correction against extra solver calls on the frozen audit."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs
from synthetic_angular_transport import (
    BOOTSTRAP_SEED, CLOUDS, DRAWS, POINTS, Support, correct, load_fields, measures, reference_scores,
)
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import AUDIT_SEEDS, REGIME, WidthProfile
from train import Velocity, solve


BASELINE = "midpoint_2"
CORRECTED = "midpoint_2_within_chain"
VELOCITY = "long_velocity_midpoint_2"
INTEGRATORS = {"midpoint_4": ("midpoint", 2), "euler_4": ("euler", 4),
               "euler_5": ("euler", 5), "euler_6": ("euler", 6)}
ARMS = {BASELINE: ("midpoint", 1), CORRECTED: ("midpoint", 1), **INTEGRATORS, VELOCITY: ("midpoint", 1)}
WARMUP_BLOCKS, TIMED_BLOCKS = 4, 24
TIMING_SEED = 2190427


def velocity_fields(args, width, config):
    receipts = width["audit"]["fits"]["velocity_time_matched"]
    updates = width["timing_lock"]["update_counts"]["velocity"]
    if tuple(row["identity"]["seed"] for row in receipts) != AUDIT_SEEDS:
        raise ValueError("The matched velocity archive uses different fit seeds.")
    settings = config["experiment"]
    fields, hashes = {}, {}
    for row in receipts:
        identity = row["identity"]
        seed = identity["seed"]
        checkpoint = args.width_work / row["checkpoint"]
        if (identity["objective"] != "velocity" or identity["config_sha256"] != config_hash(config)
                or identity["updates"] != updates or identity["width_strength"] != 0 or identity["group"] != 16
                or file_digest(checkpoint) != row["checkpoint_sha256"]):
            raise ValueError(f"The matched velocity checkpoint changed for seed {seed}.")
        field = Velocity(settings["width"], settings["depth"]).eval()
        field.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        fields[seed], hashes[seed] = field, row["checkpoint_sha256"]
    return fields, hashes, updates


def fixed_map(args, calibration, seed):
    path = args.angular_work / "maps" / f"midpoint_2-{seed}.npz"
    if file_digest(path) != calibration["map_receipts"]["midpoint_2"][str(seed)]["map_sha256"]:
        raise ValueError(f"The frozen midpoint transport map changed for seed {seed}.")
    with np.load(path, allow_pickle=False) as a:
        support = Support([a["path0"], a["path1"]])
        tables = []
        for name in ("source", "target"):
            curves = [(a[f"{name}_coordinates_{k}"], a[f"{name}_midranks_{k}"]) for k in range(2)]
            tables.append((curves, a[f"{name}_mass"], {}))
    return support, *tables


def samplers(field, long_velocity, angular_map):
    def apply(name, starts):
        selected = long_velocity if name == VELOCITY else field
        samples = solve(selected, starts, *ARMS[name])
        return correct(samples, *angular_map, "within_chain")[0] if name == CORRECTED else samples

    return apply


def measure_blocks(apply, starts, seed):
    rng = np.random.default_rng([TIMING_SEED, seed])
    timings = {name: [] for name in ARMS}
    for block in range(-WARMUP_BLOCKS, TIMED_BLOCKS):
        batch = starts[block % len(starts)]
        for name in rng.permutation(tuple(ARMS)):
            before = perf_counter_ns()
            apply(name, batch)
            elapsed = (perf_counter_ns() - before) / 1e6
            if block >= 0:
                timings[name].append(elapsed)
    return timings


def timing_summary(by_seed):
    base = np.asarray([by_seed[seed][CORRECTED] for seed in AUDIT_SEEDS])
    bootstrap = np.random.default_rng(TIMING_SEED + 1).integers(len(AUDIT_SEEDS), size=(DRAWS, len(AUDIT_SEEDS)))
    results = {}
    for method in ARMS:
        duration = np.asarray([by_seed[seed][method] for seed in AUDIT_SEEDS])
        seed_ratios = np.median(duration / base, axis=1)
        results[method] = {
            "median_seed_ms": float(np.median(np.median(duration, axis=1))),
            "paired_time_ratio_to_corrected": float(np.median(seed_ratios)),
            "seed_resampled_ratio_ci95": np.quantile(np.median(seed_ratios[bootstrap], axis=1), [.025, .975]).tolist(),
            "ratio_by_seed": seed_ratios.tolist(),
            "faster_blocks": int((duration < base).sum()),
            "blocks": int(duration.size),
        }
    return {
        "by_method": results,
        "integrators_at_or_below_corrected_median_time": [
            name for name in INTEGRATORS if results[name]["paired_time_ratio_to_corrected"] <= 1
        ],
    }


def score_summary(rows, angular):
    weights = bootstrap_weights(len(AUDIT_SEEDS), CLOUDS, DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    matrices = {name: {metric: np.stack([row[metric] for row in values]) for metric in values[0]}
                for name, values in rows.items()}
    means = {name: {metric: summarize(values, weights) for metric, values in by_metric.items()}
             for name, by_metric in matrices.items()}
    # Anchor the new comparison to both previous midpoint-2 report controls.
    audit = angular["results"]["midpoint_2"]["means"]
    max_error = 0.0
    for new, old in ((BASELINE, "identity"), (CORRECTED, "within_chain")):
        for name, item in means[new].items():
            discrepancy = abs(item["mean"] - audit[old][name]["mean"])
            max_error = max(max_error, discrepancy)
            if discrepancy > 2e-6:
                raise ValueError(f"The archived midpoint-2 control did not replay for {new}/{name}.")
    contrasts = {name: {metric: summarize(values - matrices[CORRECTED][metric], weights)
                        for metric, values in by_metric.items()} for name, by_metric in matrices.items()
                 if name != CORRECTED}
    return {"arms": means, "paired_minus_corrected": contrasts, "original_midpoint_control_max_abs_mean_error": max_error}


def run(args):
    angular = read_config(args.angular_receipt)
    width = read_config(args.width_receipt)
    lock_path = args.angular_work / "calibration_lock.json"
    audit_path = args.angular_work / "audit_inputs.npz"
    if (angular["status"] != "audited" or angular["design"]["fit_seeds"] != list(AUDIT_SEEDS)
            or angular["calibration_lock_sha256"] != file_digest(lock_path)
            or angular["audit_inputs_sha256"] != file_digest(audit_path)
            or angular["design"]["source_sha256"] != file_digest(args.width_receipt)):
        raise ValueError("The original angular study or its audit inputs changed.")
    calibration = read_config(lock_path)
    design = {
        "original_angular_receipt_sha256": file_digest(args.angular_receipt),
        "source_width_receipt_sha256": file_digest(args.width_receipt),
        "script_sha256": file_digest(Path(__file__)),
        "audit_inputs_sha256": angular["audit_inputs_sha256"], "fit_seeds": list(AUDIT_SEEDS),
        "audit_clouds": CLOUDS, "points_per_cloud": POINTS,
        "arms": {name: {"solver": list(recipe), "neural_calls": (2 if recipe[0] == "midpoint" else 1) * recipe[1]}
                 for name, recipe in ARMS.items()},
        "timing": {"scope": "Starts to endpoints on CPU, including within-chain correction in its own call. "
                            "Projection metrics and reference data are outside each timed call.",
                   "threads": 2, "warmup_blocks": WARMUP_BLOCKS, "timed_blocks": TIMED_BLOCKS,
                   "batch": POINTS, "block_seed": TIMING_SEED,
                   "pairing": "One common audit start batch per block, cyclic across the 12 clouds, randomized method order.",
                   "match_rule": "Median across per-seed median ratios from common timed blocks ≤ 1."},
        "quality_uncertainty": "Pointwise crossed seed/cloud intervals on the exact original angular-study audit.",
    }
    frozen_json(args.work / "design_lock.json", design)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    settings = config["experiment"]
    fields, hashes = load_fields(args, width, config, WidthProfile(config))
    if {str(seed): sha for seed, sha in hashes.items()} != angular["checkpoint_sha256_by_seed"]:
        raise ValueError("Width teachers do not match the original angular audit.")
    velocity, velocity_hashes, velocity_updates = velocity_fields(args, width, config)
    with np.load(audit_path, allow_pickle=False) as inputs:
        starts = torch.from_numpy(inputs["starts"])
        real = inputs["real"]
    if tuple(starts.shape) != (CLOUDS, POINTS, 2) or real.shape != tuple(starts.shape):
        raise ValueError("Unexpected frozen audit shape.")
    theta = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(theta), np.sin(theta)))
    reference = reference_scores(real, settings, directions)
    rows, timings = {name: [] for name in ARMS}, {}
    for seed in AUDIT_SEEDS:
        apply = samplers(fields[seed], velocity[seed], fixed_map(args, calibration, seed))
        timings[seed] = measure_blocks(apply, starts, seed)
        for name in ARMS:
            samples = apply(name, starts.reshape(-1, 2))
            rows[name].append(measures(samples, reference, settings, directions))
        print(f"Scored all seven locked recipes for seed {seed}.", flush=True)
    write_json(args.output, {
        "design": design, "design_sha256": file_digest(args.work / "design_lock.json"), "torch": torch.__version__,
        "width_checkpoint_sha256_by_seed": hashes, "long_velocity_checkpoint_sha256_by_seed": velocity_hashes,
        "long_velocity_updates": velocity_updates, "timing": timing_summary(timings),
        "quality": score_summary(rows, angular),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angular-work", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--width-work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_repair")
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--angular-receipt", type=Path, default=ROOT / "results/overnight/synthetic_angular_transport.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_angular_cost_control.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run(args)
