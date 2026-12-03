"""Separate the learned endpoint bias and coarse solver shift in quantile scores."""

import argparse
from pathlib import Path

import numpy as np

from course_clock_audit import GROUPS, REGIMES, load_samples
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, select_regimes, summarize, targets_for
from regimes import target_distance


SOLVERS = ("euler_4", "midpoint_4")
DRAWS = 10_000
SEED = 712481


def quantiles(samples, target, regime):
    projection = np.sort(samples @ target["directions"], axis=1)
    distances = np.stack([target_distance(cloud, regime["target_kind"]) for cloud in samples])
    width = np.sort(distances / regime["sigma"], axis=1)
    return projection, width


def decompose(archived, coarse, targets):
    q_fine, r_fine = archived
    q_coarse, r_coarse = coarse
    projection_bias = q_fine - targets["projections"]
    projection_shift = q_coarse - q_fine
    distribution_sq = {
        "fine_bias": np.square(projection_bias).mean(axis=(1, 2)),
        "coarse_shift": np.square(projection_shift).mean(axis=(1, 2)),
        "shift_bias_interaction": 2 * (projection_shift * projection_bias).mean(axis=(1, 2)),
    }
    observed_sq = np.square(q_coarse - targets["projections"]).mean(axis=(1, 2))
    if not np.allclose(sum(distribution_sq.values()), observed_sq, rtol=0, atol=1e-12):
        raise ValueError("Squared projection decomposition failed.")
    distribution_sq["coarse_error"] = observed_sq

    width_bias = r_fine - targets["support"]
    width_shift = r_coarse - r_fine
    linear = np.sign(width_bias) * width_shift
    crossing = np.abs(width_bias + width_shift) - np.abs(width_bias) - linear
    if crossing.min() < -1e-12:
        raise ValueError("Absolute width crossing term must be nonnegative.")
    width = {
        "fine_bias": np.abs(width_bias).mean(axis=1),
        "signed_shift": linear.mean(axis=1),
        "overshoot": crossing.mean(axis=1),
        "coarse_error": np.abs(r_coarse - targets["support"]).mean(axis=1),
        "mean_distance_minus_true": (r_coarse - targets["support"]).mean(axis=1),
    }
    return {"sw2_squared": distribution_sq, "width_w1": width}


def solver_audit(root, regime, group, targets, weights):
    name = regime["name"]
    rows = {solver: [] for solver in SOLVERS}
    for seed in regime["training_seeds"]:
        reference_id = root / "methods" / f"fm_{group}_rk4_512" / name / f"seed{seed}.json"
        hashes = targets["starts_sha256"], read_config(reference_id)["teacher_sha256"]
        reference = load_samples(root, name, group, seed, "rk4_512", 512, *hashes)
        q_reference = quantiles(reference, targets, regime)
        for solver in SOLVERS:
            samples = load_samples(root, name, group, seed, solver, 4, *hashes)
            rows[solver].append(decompose(q_reference, quantiles(samples, targets, regime), targets))
    stacked = {
        solver: {metric: {term: np.stack([row[metric][term] for row in seed_rows]) for term in terms}
                 for metric, terms in seed_rows[0].items()}
        for solver, seed_rows in rows.items()
    }
    return {
        "per_solver": {
            solver: {metric: {term: summarize(values, weights) for term, values in terms.items()}
                     for metric, terms in metrics.items()}
            for solver, metrics in stacked.items()
        },
        "midpoint_minus_euler": {
            metric: {term: summarize(matrix - stacked["euler_4"][metric][term], weights)
                     for term, matrix in terms.items()}
            for metric, terms in stacked["midpoint_4"].items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_error_decomposition.json")
    args = parser.parse_args()
    protocol = read_config(args.root / "index.json")
    reports = {}
    for regime in select_regimes(protocol, REGIMES):
        targets = targets_for(args.root, regime, "audit")
        weights = bootstrap_weights(len(regime["training_seeds"]), len(targets["targets"]), DRAWS,
                                    np.random.default_rng(SEED))
        reports[regime["name"]] = {
            str(group): solver_audit(args.root, regime, group, targets, weights) for group in GROUPS
        }
        print(f"Decomposed paired scores for {regime['name']}.", flush=True)
    write_json(args.out, {
        "protocol": protocol,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "projection_identity": "Mean squared target error = fine bias squared + coarse quantile shift squared "
                               "+ 2 times their inner product.",
        "width_identity": "Width absolute error = fine absolute residual + signed quantile shift "
                          "+ nonnegative crossing term. Width uses normalized support distances.",
        "regimes": reports,
    })


if __name__ == "__main__":
    main()
