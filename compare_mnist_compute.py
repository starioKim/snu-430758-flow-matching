"""Compare the standard and fit-time-matched CPU velocity models with global rollout on MNIST."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_mnist_objectives import expected_split, read_matrices, verify_artifacts, verify_protocol
from flow import ROOT, read_config, write_json
from mnist_transfer import acquire, read_exclusion
from overnight_evaluation import bootstrap_weights, summarize


BASE = ROOT / "reproduction/overnight"
GROUP = 16
SETTING = "midpoint_2"
METRICS = ("sw2", "nn_radius_w1")
STANDARD_UPDATES = 6500
UPDATE_ROUNDING = 100
PAIRS = (("velocity", "velocity_long"), ("velocity", "global"), ("global", "velocity_long"))


def load_reports(directories):
    reports = {}
    for name, directory in directories.items():
        report = read_config(directory / "summary.json")
        if report["protocol"] != read_config(directory / "protocol.json"):
            raise ValueError(f"Protocol receipts disagree for {directory}.")
        reports[name] = report
    return reports


def verify_matched_training(reports):
    # The short arms use the same training stream length, so their average OT costs can match exactly.
    protocol = verify_protocol({name: reports[name] for name in ("velocity", "global")})
    if (protocol.get("dataset_kind") or "mnist") != "mnist" or protocol["device"] != "cpu":
        raise ValueError("This comparator requires the CPU protocol for official MNIST.")
    if protocol["fit_updates"] != STANDARD_UPDATES or protocol["groups"] != [GROUP]:
        raise ValueError(f"Reference runs must use {STANDARD_UPDATES} updates and OT-{GROUP}.")
    if not protocol.get("audit_exclusion_sha256"):
        raise ValueError("Expected the archived official-test complement protocol.")
    for name, report in reports.items():
        other = report["protocol"]
        allowed = {"fit_objective", "slurm_job"}
        if name == "velocity_long":
            allowed.add("fit_updates")
            if other["fit_objective"] != "velocity" or other["fit_updates"] <= STANDARD_UPDATES:
                raise ValueError("The longer run must use plain velocity with additional updates.")
        unmatched = [key for key in sorted((protocol.keys() | other.keys()) - allowed)
                     if protocol.get(key) != other.get(key)]
        if unmatched:
            raise ValueError(f"Comparable protocol fields differ for {name}: {unmatched}.")
    return protocol


def fit_seconds(reports, seeds):
    times = {}
    for name, report in reports.items():
        by_seed = report["fit_costs"][str(GROUP)]
        values = np.array([by_seed[str(seed)]["train_seconds"] for seed in seeds], dtype=float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"Expected finite positive CPU fit times for {name}.")
        times[name] = values
    return times


def training_plan(times):
    velocity_time = float(times["velocity"].mean())
    rollout_time = float(times["global"].mean())
    ratio = rollout_time / velocity_time
    unrounded = STANDARD_UPDATES * ratio
    return {
        "rule": "Standard updates × (mean global rollout CPU fit seconds / mean velocity CPU fit seconds), "
                "rounded to nearest 100 updates.",
        "baseline_updates": STANDARD_UPDATES,
        "baseline_velocity_mean_fit_seconds": velocity_time,
        "baseline_global_mean_fit_seconds": rollout_time,
        "global_to_velocity_fit_time_ratio": ratio,
        "unrounded_velocity_updates": unrounded,
        "planned_velocity_updates": int(round(unrounded / UPDATE_ROUNDING) * UPDATE_ROUNDING),
    }


def interval(point, samples):
    return {"mean": float(point), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def run(dataset, directories, draws, bootstrap_seed):
    if draws < 2 or bootstrap_seed < 0:
        raise ValueError("Use at least two bootstrap draws and a nonnegative seed.")
    reports = load_reports(directories)
    protocol = verify_matched_training(reports)
    seeds = protocol["seeds"]
    times = fit_seconds(reports, seeds)
    plan = training_plan(times)
    if reports["velocity_long"]["protocol"]["fit_updates"] != plan["planned_velocity_updates"]:
        raise ValueError(f"Long velocity archive must use the timing rule's {plan['planned_velocity_updates']} updates.")

    digest = acquire(dataset)
    if digest != protocol["dataset_sha256"]:
        raise ValueError("Official MNIST cache differs from the verified training receipts.")
    excluded = read_exclusion(directories["velocity"], protocol)
    for name, directory in directories.items():
        if not np.array_equal(read_exclusion(directory, reports[name]["protocol"]), excluded):
            raise ValueError(f"Official test exclusions differ for {directory}.")
    indices, starts = expected_split(dataset, protocol, excluded)
    grid = verify_artifacts(directories, indices, starts)
    solver = grid.get(SETTING, {})
    if (solver.get("base"), solver.get("nfe")) != (["midpoint", 2], 2):
        raise ValueError("Expected exactly two calls to the midpoint sampler.")

    shape = indices["audit_cloud_indices"].shape
    matrices = {name: read_matrices(directory, GROUP, seeds, grid, starts["audit_starts_sha256"], shape)[SETTING]
                for name, directory in directories.items()}
    weights = bootstrap_weights(len(seeds), shape[0], draws, np.random.default_rng(bootstrap_seed))
    sampled_times = {name: weights[0] @ values for name, values in times.items()}
    methods = {
        name: {
            "archive": directory.name,
            "fit_objective": reports[name]["protocol"]["fit_objective"],
            "fit_updates": reports[name]["protocol"]["fit_updates"],
            "slurm_job": reports[name]["protocol"].get("slurm_job"),
            "fit_seconds": {**interval(times[name].mean(), sampled_times[name]),
                            "by_seed": dict(zip(seeds, times[name].tolist(), strict=True))},
            "audit": {metric: {**summarize(matrices[name][metric], weights),
                               "by_seed_and_cloud": matrices[name][metric].tolist()} for metric in METRICS},
        } for name, directory in directories.items()
    }
    contrasts = {
        f"{candidate}_minus_{reference}": {
            "audit": {metric: summarize(matrices[candidate][metric] - matrices[reference][metric], weights)
                      for metric in METRICS},
            "fit_seconds_difference": interval(times[candidate].mean() - times[reference].mean(),
                                               sampled_times[candidate] - sampled_times[reference]),
            "fit_time_ratio_candidate_to_reference": interval(times[candidate].mean() / times[reference].mean(),
                                                             sampled_times[candidate] / sampled_times[reference]),
        } for reference, candidate in PAIRS
    }
    return {
        "plan": plan,
        "protocol": {key: value for key, value in protocol.items()
                     if key not in {"fit_updates", "fit_objective", "slurm_job"}},
        "group": GROUP,
        "solver": {"setting": SETTING, **solver},
        "cloud_provenance": starts,
        "audit_cloud_count": shape[0],
        "audit_images_per_cloud": shape[1],
        "previously_evaluated_images_excluded": len(excluded),
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "uncertainty": "Paired crossed resampling over model seeds and disjoint official audit clouds. "
                       "Time contrasts resample paired seeds.",
        "timing_scope": "Observed CPU fit wall time including loss setup and train minibatch assignment. "
                        "The cosine schedule spans each run's full update count.",
        "methods": methods,
        "contrasts": contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--velocity", type=Path, default=BASE / "mnist_confirm_cpu_velocity")
    parser.add_argument("--global-rollout", type=Path, default=BASE / "mnist_confirm_cpu_global")
    parser.add_argument("--velocity-long", type=Path, default=BASE / "mnist_confirm_cpu_velocity_time_matched")
    parser.add_argument("--dataset", type=Path, default=BASE / "datasets/mnist.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/mnist/compute_matched_velocity.json")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=225108)
    parser.add_argument("--plan", action="store_true", help="Print the time-based update plan using the two short runs.")
    args = parser.parse_args()
    directories = {"velocity": args.velocity, "global": args.global_rollout}
    if args.plan:
        reports = load_reports(directories)
        protocol = verify_matched_training(reports)
        print(json.dumps(training_plan(fit_seconds(reports, protocol["seeds"])), indent=2))
    else:
        directories["velocity_long"] = args.velocity_long
        write_json(args.output, run(args.dataset, directories, args.draws, args.bootstrap_seed))
