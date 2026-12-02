"""Compare finite-cloud coupling costs across the four target regimes."""

import argparse
from pathlib import Path

import numpy as np

from flow import ROOT, assignment, config_hash, pairing_metrics, write_json
from regimes import regime_configs, target_sampler


def mean_sd(values):
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1))}


def pairing_summary(config):
    benchmark = config["benchmark"]
    experiment = config["experiment"]
    groups = experiment["group_sizes"]
    draws = benchmark["draws"]
    points = benchmark["sample_count"]
    kind = experiment["target_kind"]
    noise = experiment["data_noise"]
    radius = benchmark["near_radius"]
    sample_target = target_sampler(kind)
    rng = np.random.default_rng(benchmark["seed"])
    costs = {group: np.empty(draws) for group in groups}
    near = {group: np.empty(draws) for group in groups}
    for draw in range(draws):
        source = rng.standard_normal((points, 2))
        target = sample_target(rng, points, noise)
        for group in groups:
            assigned = target[assignment(source, target, group)]
            costs[group][draw], near[group][draw] = pairing_metrics(source, assigned, radius)

    small_gain = costs[1] - costs[16]
    full_gain = costs[1] - costs[64]
    rng = np.random.default_rng(experiment["bootstrap_seed"])
    indices = rng.integers(draws, size=(experiment["bootstrap_draws"], draws))
    numerator = small_gain[indices].mean(axis=1)
    denominator = full_gain[indices].mean(axis=1)
    return {
        "config_hash": config_hash(config),
        "target_kind": kind,
        "data_noise": noise,
        "draws": draws,
        "sample_count": points,
        "seed": benchmark["seed"],
        "near_radius": radius,
        "cost": {group: mean_sd(costs[group]) for group in groups},
        "near_meetings": {group: mean_sd(near[group]) for group in groups},
        "ot16_fraction_of_ot64_cost_gain": {
            "estimate": float(small_gain.mean() / full_gain.mean()),
            "ci": np.quantile(numerator / denominator, [0.025, 0.975]).tolist(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "regime_pairing.json")
    args = parser.parse_args()
    results = {}
    for name, config in regime_configs(args.config):
        results[name] = pairing_summary(config)
        fraction = results[name]["ot16_fraction_of_ot64_cost_gain"]["estimate"]
        print(f"{name}: OT-16 recovers {fraction:.1%} of the OT-64 cost reduction.", flush=True)
    write_json(args.output, results)
