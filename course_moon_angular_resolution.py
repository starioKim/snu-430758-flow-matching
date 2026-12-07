"""Replay thin-moon angular total variation at four bin resolutions on CPU."""

import argparse
from pathlib import Path

import numpy as np

from course_moon_local_width import ARMS, CONTROL, RESULTS, SECTORS, audited_samples
from flow import ROOT, config_hash, read_config, write_json
from overnight_conditional import sha256, support_coordinates
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs


BINS_PER_ARC = (2, 4, 8, 16)
METRIC = "true_angular_bin_mass_tv"
MINIMUM_COVERAGE_GAIN = .003


def angular_counts(clouds, sigma, bins_per_arc):
    return np.stack([
        np.bincount(support_coordinates(cloud, "moons", sigma, bins_per_arc)[0], minlength=2 * bins_per_arc)
        for cloud in clouds
    ])


def score_arm(work, receipt, arm, solvers, seeds, shape, sigma, target_counts):
    scores = {solver: {bins: [] for bins in BINS_PER_ARC} for solver in solvers}
    for seed, entry in zip(seeds, receipt["endpoint_receipts"][arm], strict=True):
        for solver, clouds in audited_samples(work, arm, seed, entry, shape, solvers).items():
            for bins, real_counts in target_counts.items():
                difference = angular_counts(clouds, sigma, bins) - real_counts
                scores[solver][bins].append(np.abs(difference).sum(axis=-1) / (2 * shape[1]))
    for solver, by_resolution in scores.items():
        archived = receipt["scores"][arm][solver][METRIC]["by_seed_and_cloud"]
        if not np.array_equal(by_resolution[SECTORS], archived):
            raise ValueError(f"Four-bin TV cells differ from the archived endpoint scores for {arm}/{solver}.")
    return {solver: {bins: np.stack(rows) for bins, rows in by_resolution.items()}
            for solver, by_resolution in scores.items()}


def paired_scores(left, right, weights, archived, label):
    contrasts = {}
    for bins in BINS_PER_ARC:
        values = left[bins] - right[bins]
        contrasts[bins] = {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}
    replayed = contrasts[SECTORS]
    if (not np.isclose(replayed["mean"], archived["mean"], rtol=0., atol=1e-12)
            or not np.allclose(replayed["ci95"], archived["ci95"], rtol=0., atol=1e-12)
            or ("by_seed_and_cloud" in archived
                and not np.array_equal(replayed["by_seed_and_cloud"], archived["by_seed_and_cloud"]))):
        raise ValueError(f"Four-bin paired result differs from the published comparison for {label}.")
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-work", type=Path, required=True)
    parser.add_argument("--velocity-work", type=Path, required=True)
    parser.add_argument("--audit-pack", type=Path, required=True)
    parser.add_argument("--reference-receipt", type=Path, default=RESULTS / "moon_flow_reference.json")
    parser.add_argument("--velocity-receipt", type=Path, default=RESULTS / "moon_flow_reference_velocity.json")
    parser.add_argument("--factorial-receipt", type=Path, default=RESULTS / "moon_rollout_factorial.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "moon_angular_resolution.json")
    args = parser.parse_args()

    reference = read_config(args.reference_receipt)
    velocity = read_config(args.velocity_receipt)
    factorial = read_config(args.factorial_receipt)
    plan = reference["protocol"]
    factorial_plan = factorial["protocol"]
    common = ("regime", "config_sha256", "fit_seed_shards")
    shared_reference = (*common, "audit_sha256", "audit_shape", "solver_and_steps", "bootstrap_seed", "bootstrap_draws")
    audit_sha = sha256(args.audit_pack)
    reference_sha = sha256(args.reference_receipt)
    factorial_sha = sha256(args.factorial_receipt)
    if (plan["regime"] != "moons_002"
            or any(plan[key] != velocity["protocol"][key] for key in shared_reference)
            or any(plan[key] != factorial_plan[key] for key in common)
            or audit_sha != plan["audit_sha256"] or audit_sha != factorial["audit_sha256"]
            or reference_sha != velocity["factorial_reference_sha256"]
            or factorial_sha != plan["source_receipt_sha256"]):
        raise ValueError("Expected the linked thin-moon receipts and their common frozen audit pack.")
    with np.load(args.audit_pack, allow_pickle=False) as pack:
        real = pack["target"]
    shape = tuple(plan["audit_shape"])
    if real.shape != shape or not np.isfinite(real).all():
        raise ValueError("Unexpected or nonfinite target samples.")
    config = dict(regime_configs(ROOT / "regimes_config.json"))[plan["regime"]]
    if config_hash(config) != plan["config_sha256"]:
        raise ValueError("The regime configuration differs from the archived fits.")
    sigma = config["experiment"]["data_noise"]
    seeds = [seed for shard in plan["fit_seed_shards"] for seed in shard]
    target_counts = {bins: angular_counts(real, sigma, bins) for bins in BINS_PER_ARC}
    streams = {"velocity": plan, "coverage": factorial_plan}
    weights = {
        name: bootstrap_weights(len(seeds), len(real), stream["bootstrap_draws"],
                                np.random.default_rng(stream["bootstrap_seed"]))
        for name, stream in streams.items()
    }

    scores = {CONTROL: score_arm(args.velocity_work, velocity, CONTROL, tuple(ARMS.values()), seeds, shape,
                                 sigma, target_counts)}
    contrasts = {}
    for width, solver in ARMS.items():
        coverage = width.replace("_width", "_coverage")
        longer = f"{width}_time_matched"
        for arm in (width, coverage, longer):
            scores[arm] = score_arm(args.reference_work, reference, arm, (solver,), seeds, shape, sigma, target_counts)

        label = f"{width}_minus_{CONTROL}"
        archived = velocity["paired_contrasts"][label]["paired_width_training_minus_velocity_by_solver"][solver][METRIC]
        contrasts[label] = paired_scores(scores[width][solver], scores[CONTROL][solver], weights["velocity"],
                                         archived, label)

        for comparator in (width, longer):
            label = f"{coverage}_minus_{comparator}"
            archived = factorial["paired_contrasts"][label][solver][METRIC]
            comparison = paired_scores(scores[coverage][solver], scores[comparator][solver], weights["coverage"],
                                       archived, label)
            for result in comparison.values():
                result["clears_minimum_coverage_gain"] = result["ci95"][1] <= -MINIMUM_COVERAGE_GAIN
            contrasts[label] = comparison

    write_json(args.out, {
        "metric": "Total variation between empirical masses in equal angular bins on the nearest true semicircle.",
        "audit": "Retrospective bin-resolution check on the frozen two-call endpoints and real clouds.",
        "bins_per_arc": BINS_PER_ARC, "audit_shape": shape, "fit_seeds": seeds,
        "audit_sha256": audit_sha, "reference_receipt_sha256": reference_sha,
        "factorial_receipt_sha256": factorial_sha, "velocity_receipt_sha256": sha256(args.velocity_receipt),
        "intervals": "Pointwise paired 95% crossed bootstrap over shared fit seeds and real clouds.",
        "bootstrap": {name: {"draws": stream["bootstrap_draws"], "seed": stream["bootstrap_seed"]}
                      for name, stream in streams.items()},
        "minimum_coverage_angular_tv_gain": MINIMUM_COVERAGE_GAIN,
        "four_bin_replay": "All angular TV cells and reported paired comparisons agree with the archived receipts.",
        "scores_by_seed_and_cloud": {arm: {solver: {bins: rows.tolist() for bins, rows in by_resolution.items()}
                                          for solver, by_resolution in methods.items()}
                                     for arm, methods in scores.items()},
        "paired_contrasts": contrasts,
    })
    print(f"Replayed four-bin TV and saved angular-resolution sensitivity to {args.out}.")


if __name__ == "__main__":
    main()
