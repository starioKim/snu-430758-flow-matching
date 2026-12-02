"""Audit a fixed sampler pair using shared seeds and clouds without selection."""

import argparse
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, read_setting, select_regimes, summarize, targets_for


def compare(root, left_name, right_name, regimes, draws, bootstrap_seed):
    protocol = read_config(root / "index.json")
    results = {}
    for regime in select_regimes(protocol, regimes):
        targets = targets_for(root, regime, "audit")
        left, right = [
            read_setting(root, regime, name, "audit", targets)["metrics"]
            for name in (left_name, right_name)
        ]
        weights = bootstrap_weights(
            len(regime["training_seeds"]), protocol["cloud_counts"]["audit"], draws,
            np.random.default_rng(bootstrap_seed),
        )
        results[regime["name"]] = {
            key: {"left": summarize(values, weights), "right": summarize(right[key], weights),
                  "right_minus_left": summarize(right[key] - values, weights)}
            for key, values in left.items() if key in right
        }
    return {"left": left_name, "right": right_name, "bootstrap_draws": draws,
            "bootstrap_seed": bootstrap_seed, "regimes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight")
    parser.add_argument("--left", default="fm_16_euler_4")
    parser.add_argument("--right", default="fm_16_midpoint_4")
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=273901)
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/fixed_comparison.json")
    args = parser.parse_args()
    write_json(args.output, compare(args.root, args.left, args.right, args.regimes,
                                    args.bootstrap_draws, args.bootstrap_seed))
