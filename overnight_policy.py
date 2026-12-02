"""Combine frozen comparisons and construct a shared policy from selection data only."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from flow import read_config, write_json
from overnight_evaluation import is_reference, select_choices


def as_records(candidates):
    return {
        key: {"method": row["method"], "costs": row["costs"],
              "metrics": {name: np.asarray([value]) for name, value in row["selection_means"].items()}}
        for key, row in candidates.items()
    }


def merge(sources):
    reference = deepcopy(sources[0])
    for source in sources[1:]:
        for key in ("index", "model_seed_subset", "call_budgets",
                    "sw2_spread_allowance", "support_allowance_sigma"):
            if source[key] != reference[key]:
                raise ValueError(f"Selection files differ in {key}.")
        if set(source["regimes"]) != set(reference["regimes"]):
            raise ValueError("Selection files cover different regimes.")
        for name, row in source["regimes"].items():
            previous = reference["regimes"][name]
            if row["selection_reference"] != previous["selection_reference"] or any(
                not np.isclose(value, previous["limits"][metric], rtol=1e-9, atol=1e-10)
                for metric, value in row["limits"].items()
            ):
                raise ValueError(f"Selection ceilings differ in {name}.")
            for candidate, metadata in row["candidates"].items():
                if candidate in previous["candidates"]:
                    kept = previous["candidates"][candidate]
                    if kept["method"] != metadata["method"] or kept["costs"]["nfe"] != metadata["costs"]["nfe"] or any(
                        not np.isclose(value, kept["selection_means"][metric], rtol=1e-9, atol=1e-10)
                        for metric, value in metadata["selection_means"].items()
                    ):
                        raise ValueError(f"Method {candidate} has inconsistent results in {name}.")
                else:
                    previous["candidates"][candidate] = metadata
    for row in reference["regimes"].values():
        row["choices"] = select_choices(as_records(row["candidates"]), row["limits"])
    return reference


def choose_shared(selection):
    frozen = deepcopy(selection)
    regimes = tuple(frozen["regimes"].values())
    common = set.intersection(*(set(row["candidates"]) for row in regimes))
    options = {}
    for name in sorted(common):
        first = regimes[0]["candidates"][name]
        nfe = first["costs"]["nfe"]
        method = first["method"]
        if is_reference(name, first):
            continue
        if any((row["candidates"][name]["method"], row["candidates"][name]["costs"]["nfe"]) !=
               (method, nfe) for row in regimes):
            raise ValueError(f"Method identity changes across regimes for {name}.")
        score = max(row["candidates"][name]["selection_means"][metric] / limit
                    for row in regimes for metric, limit in row["limits"].items())
        options.setdefault(method, []).append((name, nfe, score))

    decisions = {}
    for family, rows in options.items():
        passing = [option for option in rows if option[2] <= 1]
        decisions[family] = {
            "lowest_calls_passing_both": min(passing, key=lambda x: (x[1], x[2], x[0]), default=(None,))[0],
            "best_under_call_budget": {
                str(cap): min((option for option in rows if option[1] <= cap),
                              key=lambda x: (x[2], x[1], x[0]), default=(None,))[0]
                for cap in frozen["call_budgets"]
            },
        }
    for row in regimes:
        row["choices"] = decisions
    frozen["shared_policy_rule"] = "minimize worst validation error-to-ceiling ratio across regimes and metrics"
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selections", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared", action="store_true")
    args = parser.parse_args()
    combined = merge([read_config(path) for path in args.selections])
    write_json(args.output, choose_shared(combined) if args.shared else combined)
