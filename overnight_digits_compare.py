"""Compare digit-training objectives on identical data splits and model seeds."""

import argparse
from pathlib import Path

import numpy as np

from analyze import bootstrap_mean
from flow import ROOT, read_config, write_json

OBJECTIVES = ("velocity", "global", "local")
PAIRS = (("velocity", "global"), ("global", "local"), ("velocity", "local"))
METRICS = ("sw2", "nn_radius_w1", "class_tv", "sample_above_selection_p95")
PROTOCOL_FIELDS = (
    "seeds", "groups", "components", "width", "depth", "fit_updates", "batch",
    "jitter", "directions", "selection_repeats", "audit_repeats", "split_seed", "generation_seed",
    "pca_global_scale", "explained_variance_ratio", "split_sizes",
)


def run(directories, draws, seed):
    reports = {key: read_config(folder / "summary.json") for key, folder in directories.items()}
    protocols = {key: report["protocol"] for key, report in reports.items()}
    protocol = protocols["velocity"]
    for name, candidate in protocols.items():
        if any(candidate.get(key) != protocol.get(key) for key in PROTOCOL_FIELDS):
            raise ValueError(f"Audit data or fit baseline differs for {name}.")
        expected_objective = candidate.get("fit_objective", "velocity")
        if expected_objective != name:
            raise ValueError(f"Wrong objective archive for {name}.")
    with np.load(directories["velocity"] / "split_indices.npz") as split:
        for name in ("global", "local"):
            with np.load(directories[name] / "split_indices.npz") as other:
                if set(split.files) != set(other.files) or any(
                    not np.array_equal(split[key], other[key]) for key in split.files
                ):
                    raise ValueError(f"Images are not aligned across objectives for {name}.")
    seeds = protocol["seeds"]
    resamples = np.random.default_rng(seed).integers(0, len(seeds), size=(draws, len(seeds)))
    retained = {}
    for group in protocol["groups"]:
        runs = {
            name: [read_config(folder / "audit" / f"group{group}_seed{model_seed}.json") for model_seed in seeds]
            for name, folder in directories.items()
        }
        group_report = {}
        for setting in runs["velocity"][0]:
            if any(setting not in row for records in runs.values() for row in records):
                continue
            scores = {
                name: {metric: np.array([row[setting][metric] for row in records]) for metric in METRICS}
                for name, records in runs.items()
            }
            group_report[setting] = {
                "methods": {name: {metric: bootstrap_mean(values, resamples)
                                    for metric, values in metrics.items()}
                            for name, metrics in scores.items()},
                "differences": {
                    f"{right}_minus_{left}": {
                        metric: bootstrap_mean(scores[right][metric] - scores[left][metric], resamples)
                        for metric in METRICS
                    } for left, right in PAIRS
                },
            }
        retained[str(group)] = group_report
    fit_costs = {
        name: {
            group: bootstrap_mean([costs[str(s)]["train_seconds"] for s in seeds], resamples)
            for group, costs in report["fit_costs"].items()
        } for name, report in reports.items()
    }
    return {"protocol": {key: protocol[key] for key in PROTOCOL_FIELDS},
            "classifier_held_out_accuracy": reports["velocity"]["train_only_classifier_accuracy"]["audit"],
            "fit_seconds": fit_costs, "groups": retained, "bootstrap_draws": draws, "bootstrap_seed": seed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    directory = ROOT / "reproduction/overnight"
    for name in OBJECTIVES:
        parser.add_argument(f"--{name}", type=Path, default=directory / f"digits_split2_{name}")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=641558)
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/digits_comparison.json")
    args = parser.parse_args()
    write_json(args.output, run({name: getattr(args, name) for name in OBJECTIVES}, args.draws, args.seed))
