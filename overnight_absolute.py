"""Freeze synthetic quality limits against independent target draws."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import (bootstrap_weights, cloud_metrics, confirm_index, passes,
                                  select_choices, summarize, targets_for)
from overnight_policy import as_records
from regimes import target_sampler


def truth_limits(root, selection, seed):
    index = read_config(root / "index.json")
    if selection["index"] != index:
        raise ValueError("The real-pair limits must be chosen on the original validation index.")
    frozen = deepcopy(selection)
    frozen["quality_anchor"] = {
        "rule": "Compare two independently drawn target clouds in the selection split.",
        "reference_draw_seed": seed,
    }
    for i, regime in enumerate(index["regimes"]):
        name = regime["name"]
        if name not in frozen["regimes"]:
            continue
        target = targets_for(root, regime, "selection")
        sample = target_sampler(regime["target_kind"])
        count = index["points_per_cloud"]
        independent = np.stack([sample(np.random.default_rng(np.random.SeedSequence([seed, i, cloud])),
                                       count, regime["sigma"]) for cloud in range(len(target["targets"]))])
        real = cloud_metrics(independent, target, regime)
        row = frozen["regimes"][name]
        row["original_limits"] = row["limits"]
        row["independent_selection_real_vs_real"] = {metric: values.tolist() for metric, values in real.items()}
        limits = {
            "sw2": float(real["sw2"].mean() + frozen["sw2_spread_allowance"] * target["spread"].mean()),
            "support_w1_sigma": float(real["support_w1_sigma"].mean() + frozen["support_allowance_sigma"]),
        }
        records = as_records(row["candidates"])
        row["limits"] = limits
        row["choices"] = select_choices(records, limits)
        for group in row["baseline_by_teacher_group"]:
            eligible = {key: item for key, item in records.items()
                        if item["method"] == "baseline" and str(item["costs"]["teacher_group"]) == group}
            row["baseline_by_teacher_group"][group] = select_choices(eligible, limits).get("baseline", {})
    return frozen


def density_prior_audit(root, selection):
    from structural_prior_audit import FAMILIES, fit_grid, quantile_affine

    index = read_config(root / "index.json")
    confirm_index(selection["index"], index)
    audits = {}
    for regime in index["regimes"]:
        name = regime["name"]
        if name not in selection["regimes"]:
            continue
        fits, choices, _ = fit_grid(regime)
        model_seeds = regime["training_seeds"]
        target = targets_for(root, regime, "audit")
        with np.load(root / "data" / name / "starts.npz") as arrays:
            starts = arrays["audit"]
        if len(starts) < 2:
            raise ValueError("The confirmation requires at least two held-out target clouds.")
        weights = bootstrap_weights(len(model_seeds), len(starts), 5000, np.random.default_rng(627931))
        by_family = {}
        limits = selection["regimes"][name]["limits"]
        for family in FAMILIES:
            metrics = [cloud_metrics(quantile_affine(fits[seed][family, choices[seed][family]], starts),
                                     target, regime) for seed in model_seeds]
            matrices = {metric: np.stack([row[metric] for row in metrics]) for metric in metrics[0]}
            event = passes(matrices, limits)
            by_family[family] = {
                "selected_k_by_seed": {seed: choices[seed][family] for seed in model_seeds},
                "audit_metrics": {metric: summarize(values, weights) for metric, values in matrices.items()},
                "joint_pass_rate": summarize(event, weights),
                "paired_pass_count": int(event.sum()),
                "paired_total": int(event.size),
            }
        audits[name] = {"limits": limits, "density_prior": by_family}
    return {"protocol": index, "quality_anchor": selection["quality_anchor"], "regimes": audits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight")
    parser.add_argument("--old-selection", type=Path, default=ROOT / "overnight/combined_selection.json")
    parser.add_argument("--selection", type=Path, default=ROOT / "overnight/truth_selection.json")
    parser.add_argument("--reference-seed", type=int, default=778301)
    parser.add_argument("--confirm-root", type=Path)
    parser.add_argument("--density-audit", type=Path, default=ROOT / "overnight/truth_density_prior_audit.json")
    args = parser.parse_args()
    selected = truth_limits(args.root, read_config(args.old_selection), args.reference_seed)
    write_json(args.selection, selected)
    if args.confirm_root:
        write_json(args.density_audit, density_prior_audit(args.confirm_root, selected))
