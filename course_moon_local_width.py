"""Measure widths within fixed angular sectors using frozen moon endpoints."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from flow import ROOT, config_hash, read_config, write_json
from overnight_conditional import sha256, support_coordinates, target_names
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs


RESULTS = ROOT / "results/overnight"
REFERENCE = "rk4_1024"
SECTORS = 4
ARMS = {"euler_width": "euler_2", "midpoint_width": "midpoint_2"}
CONTROL = "velocity_time_matched"


def bin_distances(clouds, sigma, number):
    """Bin normalized unsigned distances by the nearest semicircle projection."""
    distances = []
    for cloud in clouds:
        bins, radius, _, _ = support_coordinates(cloud, "moons", sigma, SECTORS)
        distances.append([radius[bins == index] for index in range(number)])
    return distances


def compare_clouds(generated, target):
    """Compare the conditional laws with their actual, possibly unequal counts."""
    rows, counts = [], []
    for generated_bins, target_bins in zip(generated, target, strict=True):
        if any(not len(distances) for distances in (*generated_bins, *target_bins)):
            raise ValueError("Every sector must be represented to compare all conditional widths.")
        rows.append([wasserstein_distance(sample, real)
                     for sample, real in zip(generated_bins, target_bins, strict=True)])
        counts.append([len(distances) for distances in generated_bins])
    return rows, counts


def audited_samples(work, arm, seed, receipt, shape, solvers):
    path = Path("endpoints") / arm / f"seed{seed}.npz"
    if Path(receipt["path"]) != path or (receipt["identity"]["arm"], receipt["identity"]["seed"]) != (arm, seed):
        raise ValueError(f"Wrong archived seed, arm or filename for {path}.")
    metadata = read_config(work / path.with_suffix(".json"))
    if (metadata["identity"] != receipt["identity"]
            or metadata["archive_sha256"] != receipt["archive_sha256"]
            or sha256(work / path) != receipt["archive_sha256"]):
        raise ValueError(f"Endpoints changed from the reference receipt at {path}.")
    with np.load(work / path, allow_pickle=False) as pack:
        samples = {solver: pack[solver] for solver in solvers}
    if any(values.shape != shape or not np.isfinite(values).all() for values in samples.values()):
        raise ValueError(f"Unexpected or nonfinite samples at {path}.")
    return samples


def score_arm(work, receipt, arm, solvers, seeds, target, target_counts, sigma, shape):
    rows = {solver: [] for solver in solvers}
    counts = {solver: [] for solver in solvers}
    for seed, entry in zip(seeds, receipt["endpoint_receipts"][arm], strict=True):
        for solver, clouds in audited_samples(work, arm, seed, entry, shape, solvers).items():
            generated = bin_distances(clouds, sigma, target_counts.shape[1])
            distances, bin_counts = compare_clouds(generated, target)
            rows[solver].append(distances)
            counts[solver].append(bin_counts)
    counts = {solver: np.asarray(values) for solver, values in counts.items()}
    for solver, values in counts.items():
        expected = receipt["scores"][arm][solver]["true_angular_bin_mass_tv"]["by_seed_and_cloud"]
        tv = np.abs(values - target_counts).sum(axis=-1) / (2 * shape[1])
        if not np.array_equal(tv, expected):
            raise ValueError(f"The sector assignments disagree with the published angular TV for {arm}/{solver}.")
    return {solver: np.asarray(values) for solver, values in rows.items()}, counts


def describe(values, target_mass, names, weights):
    weighted = (values * target_mass).sum(axis=-1)
    return {
        "target_weighted": {**summarize(weighted, weights), "by_seed_and_cloud": weighted.tolist()},
        "by_sector": {name: summarize(values[..., index], weights) for index, name in enumerate(names)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-work", type=Path, required=True)
    parser.add_argument("--velocity-work", type=Path, required=True)
    parser.add_argument("--audit-pack", type=Path, required=True)
    parser.add_argument("--reference-receipt", type=Path, default=RESULTS / "moon_flow_reference.json")
    parser.add_argument("--velocity-receipt", type=Path, default=RESULTS / "moon_flow_reference_velocity.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "moon_local_width.json")
    args = parser.parse_args()

    reference = read_config(args.reference_receipt)
    velocity = read_config(args.velocity_receipt)
    plan = reference["protocol"]
    common = ("regime", "config_sha256", "audit_sha256", "audit_shape", "fit_seed_shards",
              "reference", "solver_and_steps", "bootstrap_draws", "bootstrap_seed")
    audit_sha = sha256(args.audit_pack)
    if (any(plan[key] != velocity["protocol"][key] for key in common)
            or audit_sha != plan["audit_sha256"] or plan["regime"] != "moons_002"
            or plan["reference"] != REFERENCE):
        raise ValueError("Expected a common frozen thin-moon reference protocol and audit pack.")
    with np.load(args.audit_pack, allow_pickle=False) as pack:
        real = pack["target"]
    shape = tuple(plan["audit_shape"])
    if real.shape != shape or not np.isfinite(real).all():
        raise ValueError("Unexpected or nonfinite target samples.")
    config = dict(regime_configs(ROOT / "regimes_config.json"))[plan["regime"]]
    if config_hash(config) != plan["config_sha256"]:
        raise ValueError("The regime configuration differs from the fitted reference.")
    sigma = config["experiment"]["data_noise"]
    names = target_names("moons", SECTORS)
    target = bin_distances(real, sigma, len(names))
    target_counts = np.array([[len(distances) for distances in cloud] for cloud in target])
    mass = target_counts / shape[1]
    seeds = [seed for shard in plan["fit_seed_shards"] for seed in shard]
    weights = bootstrap_weights(len(seeds), len(real), plan["bootstrap_draws"],
                                np.random.default_rng(plan["bootstrap_seed"]))

    control, control_counts = score_arm(
        args.velocity_work, velocity, CONTROL, (*ARMS.values(), REFERENCE), seeds, target, target_counts, sigma, shape,
    )
    points = {CONTROL: control_counts}
    scores = {CONTROL: {solver: describe(values, mass, names, weights) for solver, values in control.items()}}
    contrasts = {}
    for arm, solver in ARMS.items():
        estimates, points[arm] = score_arm(
            args.reference_work, reference, arm, (solver, REFERENCE), seeds, target, target_counts, sigma, shape,
        )
        coarse, fine = estimates[solver], estimates[REFERENCE]
        scores[arm] = {method: describe(values, mass, names, weights) for method, values in estimates.items()}
        contrasts[arm] = {
            "two_calls_minus_own_rk4": describe(coarse - fine, mass, names, weights),
            "two_calls_minus_velocity_matched": describe(coarse - control[solver], mass, names, weights),
            "rk4_minus_velocity_matched": describe(fine - control[REFERENCE], mass, names, weights),
        }
    write_json(args.out, {
        "metric": "Target-mass-weighted W1/σ within sectors of the nearest true semicircle projection.",
        "conditioning": "Each endpoint is independently assigned to one of four equal angle sectors per arc. "
                        "Distances are unsigned and include projections onto the arc endpoints. "
                        "Each sector compares normalized conditional distance distributions and does not "
                        "penalize occupancy differences. This is a descriptive audit of the fixed clouds.",
        "audit_sha256": audit_sha, "reference_receipt_sha256": sha256(args.reference_receipt),
        "velocity_receipt_sha256": sha256(args.velocity_receipt), "audit_shape": shape,
        "sigma": sigma, "fit_seeds": seeds, "sector_order": names,
        "bootstrap_draws": plan["bootstrap_draws"], "bootstrap_seed": plan["bootstrap_seed"],
        "intervals": "Pointwise paired 95% crossed bootstrap over the shared seeds and target clouds.",
        "target_points_by_cloud_and_sector": target_counts.tolist(),
        "generated_points_by_seed_cloud_and_sector": {
            arm: {method: counts.tolist() for method, counts in methods.items()} for arm, methods in points.items()
        },
        "scores": scores, "paired_contrasts": contrasts,
    })


if __name__ == "__main__":
    main()
