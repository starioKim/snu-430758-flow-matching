"""Compare the three coupling groups at fixed Euler and RK4 call counts."""

import argparse
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import (
    bootstrap_weights,
    cloud_metrics,
    confirm_index,
    resampled,
    select_regimes,
    summarize,
    targets_for,
)


GROUPS = (1, 16, 64)
SOLVERS = ("euler_2", "euler_4", "rk4_512")


def load_group(root, regime, target, group, solvers=SOLVERS):
    if "rk4_512" not in solvers:
        raise ValueError("Endpoint RMSE requires the 512-call RK4 reference.")
    seed_metrics = {solver: [] for solver in solvers}
    endpoint_errors = {solver: [] for solver in solvers if solver != "rk4_512"}
    for seed in regime["training_seeds"]:
        samples = {}
        teachers = set()
        for solver in solvers:
            archive = root / "methods" / f"fm_{group}_{solver}" / regime["name"] / f"seed{seed}.npz"
            receipt = read_config(archive.with_suffix(".json"))
            identity = (receipt["method"], receipt["teacher_group"], receipt["nfe"], receipt["starts_sha256"])
            if identity != ("baseline", group, int(solver.split("_")[-1]), target["starts_sha256"]):
                raise ValueError(f"Sampler receipt does not match {archive}.")
            teachers.add(receipt["teacher_sha256"])
            with np.load(archive) as pack:
                cloud = pack["audit"]
            samples[solver] = cloud.astype(np.float64)
            metrics = cloud_metrics(cloud, target, regime)
            seed_metrics[solver].append(metrics)
        if len(teachers) != 1:
            raise ValueError(f"Solvers did not use the same teacher in {regime['name']}, OT-{group}, seed {seed}.")
        for solver in endpoint_errors:
            difference = samples[solver] - samples["rk4_512"]
            endpoint_errors[solver].append(np.sqrt(np.mean(np.sum(difference**2, axis=-1), axis=-1)))
    return {
        solver: {metric: np.stack([row[metric] for row in rows]) for metric in rows[0]}
        for solver, rows in seed_metrics.items()
    }, {solver: np.stack(rows) for solver, rows in endpoint_errors.items()}


def mean_stat(mean, draws):
    return {"mean": float(mean), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def captured_gain(independent, small, large, weights):
    numerator = independent - small
    denominator = independent - large
    sampled_denominator = resampled(denominator, weights)
    fraction = None
    if np.min(sampled_denominator) > 0:
        fraction = mean_stat(numerator.mean() / denominator.mean(), resampled(numerator, weights) / sampled_denominator)
    return {"fraction": fraction, "total_ot64_gain": summarize(denominator, weights)}


def gap_change(coarse, fine, weights):
    # Apply absolute value to the mean gap, retaining pairing inside each bootstrap draw.
    return mean_stat(abs(fine.mean()) - abs(coarse.mean()),
                     np.abs(resampled(fine, weights)) - np.abs(resampled(coarse, weights)))


def audit(root, protocol, draws, seed, requested=None):
    reports = {}
    for regime in select_regimes(protocol, requested):
        name = regime["name"]
        target = targets_for(root, regime, "audit")
        weights = bootstrap_weights(len(regime["training_seeds"]), len(target["targets"]),
                                    draws, np.random.default_rng(seed))
        groups = {group: load_group(root, regime, target, group) for group in GROUPS}
        pairs = [("ot16_minus_ot64", 16, 64), ("ot1_minus_ot64", 1, 64)]
        solver_reports = {}
        crossing = {}
        for metric in ("sw2", "support_w1_sigma"):
            values = {solver: {group: groups[group][0][solver][metric] for group in GROUPS}
                      for solver in SOLVERS}
            solver_reports[metric] = {
                solver: {
                    "groups": {str(group): summarize(matrix, weights) for group, matrix in row.items()},
                    "contrasts": {label: summarize(row[left] - row[right], weights) for label, left, right in pairs},
                    "ot16_fraction_of_ot64_gain": captured_gain(row[1], row[16], row[64], weights),
                    "per_seed_and_cloud": {str(group): matrix.tolist() for group, matrix in row.items()},
                }
                for solver, row in values.items()
            }
            crossing[metric] = {
                solver: {label: gap_change(values[solver][left] - values[solver][right],
                                           values["rk4_512"][left] - values["rk4_512"][right], weights)
                         for label, left, right in pairs}
                for solver in SOLVERS[:-1]
            }
        reports[name] = {
            "scores": solver_reports,
            "rk4_minus_euler_absolute_gap_change": crossing,
            "same_start_endpoint_rmse_to_rk4": {
                str(group): {solver: summarize(matrix, weights) for solver, matrix in groups[group][1].items()}
                for group in GROUPS
            },
        }
    return {"protocol": protocol, "regimes": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight")
    parser.add_argument("--confirm", type=Path, default=ROOT / "overnight/confirm")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/coupling_solver_audit.json")
    parser.add_argument("--reuse-discovery", type=Path,
                        help="Keep the discovery block from this result while recomputing confirmation.")
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=273901)
    parser.add_argument("--regimes", nargs="+", help="Restrict the fixed comparisons to listed prepared regimes.")
    args = parser.parse_args()
    discovery = read_config(args.root / "index.json")
    confirmation = read_config(args.confirm / "index.json")
    confirm_index(discovery, confirmation)
    if args.reuse_discovery is None:
        discovery_result = audit(args.root, discovery, args.bootstrap_draws, args.bootstrap_seed, args.regimes)
    else:
        archived = read_config(args.reuse_discovery)
        discovery_result = archived["discovery"]
        requested_names = {r["name"] for r in select_regimes(discovery, args.regimes)}
        if (discovery_result["protocol"] != discovery or set(discovery_result["regimes"]) != requested_names
                or archived["bootstrap_draws"] != args.bootstrap_draws or archived["bootstrap_seed"] != args.bootstrap_seed):
            raise ValueError("The saved discovery result uses a different protocol or bootstrap.")
    write_json(args.output, {
        "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_seed": args.bootstrap_seed,
        "discovery": discovery_result,
        "confirmation": audit(args.confirm, confirmation, args.bootstrap_draws, args.bootstrap_seed, args.regimes),
    })


if __name__ == "__main__":
    main()
