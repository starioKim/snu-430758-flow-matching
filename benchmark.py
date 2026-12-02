"""Reproduce the lecture's finite-cloud comparison on independently drawn data."""

import argparse
import csv
import platform
from pathlib import Path

import numpy as np
import scipy

from flow import ROOT, assignment, config_hash, moons, pairing_metrics, read_config, write_json


def run(config, output):
    settings = config["benchmark"]
    groups = config["experiment"]["group_sizes"]
    rng = np.random.default_rng(settings["seed"])
    output.mkdir(parents=True, exist_ok=True)
    sample_count = settings["sample_count"]
    csv_path = output / "pairing.csv"
    with csv_path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("draw", "target_scale", "group", "cost", "near_meetings"))
        for draw in range(settings["draws"]):
            source = rng.normal(size=(sample_count, 2))
            sample = moons(rng, sample_count, config["experiment"]["data_noise"])
            for scale in settings["scales"]:
                target = scale * sample
                for group in groups:
                    match = assignment(source, target, group)
                    paired = target[match]
                    metrics = pairing_metrics(source, paired, settings["near_radius"])
                    writer.writerow((draw, scale, group, *metrics))
                    if draw == 0 and scale == 1.0:
                        np.savez(output / f"pairing_{group}.npz", source=source, paired=paired)
    csv_path.with_suffix(".tmp").replace(csv_path)
    write_json(output / "benchmark_environment.json", {
        "config_hash": config_hash(config),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    })
    print(f"Wrote {csv_path} ({settings['draws']} paired draws per scale)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(read_config(args.config), args.output)
