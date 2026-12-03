"""Check the four-call coupling comparison against a training-only support fit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from flow import ROOT, config_hash, read_config, write_json
import overnight_conditional as conditional
from overnight_evaluation import bootstrap_weights, select_regimes, summarize
from surrogate_support_audit import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    FRESH_REGIMES,
    OUTPUT,
    SOLVERS,
    distance_mode,
    file_sha,
    load_clouds,
    protocol,
    query,
    read_endpoints,
    row_w1,
)


GROUPS = (16, 64)
SECTORS_PER_ARC = 4
MINIMUM = 16
WIDTH = "conditional_radius_w1_sigma"
RESULT = ROOT / "results/overnight/course_surrogate_coupling.json"


def verify_checkpoint(root, name, group, seed, training_hash, receipts):
    stem = root / name / "runs" / f"group{group}_seed{seed}"
    meta = read_config(stem.with_suffix(".json"))
    if (meta["group"], meta["seed"], meta["config_hash"]) != (group, seed, training_hash):
        raise ValueError(f"Incorrect archived teacher metadata for {stem}.")
    checkpoint_hash = file_sha(stem.with_suffix(".pt"))
    if any(receipt["teacher_sha256"] != checkpoint_hash for receipt in receipts.values()):
        raise ValueError(f"Sampler receipt does not match checkpoint for {stem}.")


def conditional_values(endpoints, target_coordinates, regime, n_bins):
    rows = [conditional.measures(conditional.distributions(cloud, regime, SECTORS_PER_ARC),
                                 target, n_bins, MINIMUM)
            for cloud, target in zip(endpoints, target_coordinates, strict=True)]
    return {
        WIDTH: np.stack([sectors[WIDTH] for _, sectors in rows]),
        "target_mass": np.stack([sectors["target_mass"] for _, sectors in rows]),
        "location_mass_tv": np.asarray([global_scores["sector_mass_tv"] for global_scores, _ in rows]),
    }


def summarize_groups(by_group, weights):
    return {
        "ot16": summarize(by_group[16], weights),
        "ot64": summarize(by_group[64], weights),
        "ot16_minus_ot64": summarize(by_group[16] - by_group[64], weights),
    }


def conditional_summary(by_group, names, weights, seeds):
    def stack(group, metric):
        return np.stack([row[metric] for row in by_group[group]])

    a, b = (stack(group, WIDTH) for group in GROUPS)
    mass = stack(16, "target_mass")
    usable = np.isfinite(a) & np.isfinite(b)
    in_scope = mass > 0
    delta = a - b

    def short_stat(values, valid):
        summary = conditional.summarize(values, weights, seeds, valid)
        return {key: summary[key] for key in ("mean", "ci95", "cells")}

    per_bin = {name: short_stat(delta[:, :, i], usable[:, :, i]) for i, name in enumerate(names)}
    return {
        "target_mass_weighted_delta_ot16_minus_ot64": short_stat(
            (np.where(in_scope, delta, 0) * mass).sum(axis=2),
            (usable | ~in_scope).all(axis=2),
        ),
        "target_mass_without_paired_coverage": summarize(np.where(in_scope & ~usable, mass, 0).sum(axis=2), weights),
        "location_mass_tv_vs_target": summarize_groups(
            {group: stack(group, "location_mass_tv") for group in GROUPS}, weights,
        ),
        "by_bin_delta_ot16_minus_ot64": per_bin,
        "bins_with_positive_mean": sum(row["mean"] is not None and row["mean"] > 0 for row in per_bin.values()),
        "bins_with_positive_interval": sum(row["ci95"] is not None and row["ci95"][0] > 0 for row in per_bin.values()),
    }


def audit_regime(args, index, regime, locked, reference):
    name = regime["name"]
    seeds = regime["training_seeds"]
    fit = locked["regimes"][name]
    training_hash = regime["training_config_hash"]
    if len(seeds) != 20 or len(set(seeds)) != 20 or fit["training_config_hash"] != training_hash:
        raise ValueError(f"Training protocol does not match the locked fresh20 fit for {name}.")
    if config_hash(read_config(args.teachers / name / "config.json")) != training_hash:
        raise ValueError(f"Teacher training configuration changed for {name}.")

    targets, _, provenance = load_clouds(args.fresh_root, regime, index)
    if reference["provenance"] != provenance or reference["seeds"] != seeds:
        raise ValueError(f"Fresh20 starts, targets or fit seed order changed for {name}.")
    modes, trees = distance_mode(args.support, locked, name, "fresh20")
    target_distances = {k: np.sort(query(tree, targets), axis=1) for k, tree in trees.items()}
    locations = conditional.target_names(regime["target_kind"], SECTORS_PER_ARC)
    coordinates = [conditional.distributions(cloud, regime, SECTORS_PER_ARC) for cloud in targets]

    raw = {k: {solver: {group: [] for group in GROUPS} for solver in SOLVERS} for k in trees}
    binned = {solver: {group: [] for group in GROUPS} for solver in SOLVERS}
    stream = hashlib.sha256()
    for group in GROUPS:
        for seed in seeds:
            samples, receipts = read_endpoints(args.fresh_root, args.fresh_root / "methods", regime,
                                              seed, provenance, False, group=group)
            verify_checkpoint(args.teachers, name, group, seed, training_hash, receipts)
            if group == 16 and receipts != reference["solver_receipts_by_seed"][str(seed)]:
                raise ValueError(f"OT-16 endpoint receipts differ from the existing frozen score for {name}/{seed}.")
            stream.update(json.dumps([group, seed, receipts], sort_keys=True).encode())
            for solver, endpoints in samples.items():
                for k, tree in trees.items():
                    raw[k][solver][group].append(row_w1(query(tree, endpoints), target_distances[k]))
                binned[solver][group].append(conditional_values(endpoints, coordinates, regime, len(locations)))

    for label, k in modes.items():
        archived = reference["surrogate_modes"][label]
        if archived["k"] != k or any(
            not np.allclose(raw[k][solver][16], archived["local_w1_raw"][solver], rtol=0, atol=1e-12)
            for solver in SOLVERS
        ):
            raise ValueError(f"Recomputed OT-16 width scores disagree with the existing archive for {name}/{label}.")

    weights = bootstrap_weights(len(seeds), len(targets), BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    sigma = regime["sigma"]
    fit_comparisons = {}
    for label, k in modes.items():
        matrices = {solver: {group: np.stack(rows) for group, rows in by_group.items()}
                    for solver, by_group in raw[k].items()}
        fit_comparisons[label] = {
            "k": k,
            "paired_difference_grid_error_bound_raw": 2 * fit["by_k"][str(k)]["max_discretization_error"],
            "solvers": {
                solver: {"w1_raw": summarize_groups(by_group, weights),
                         "w1_over_sigma": summarize_groups({group: row / sigma for group, row in by_group.items()},
                                                          weights)}
                for solver, by_group in matrices.items()
            },
        }
    return {
        "sigma_reporting_unit": sigma,
        "training_seed_count": len(seeds),
        "audit_cloud_count": len(targets),
        "provenance": provenance,
        "bank_sha256": fit["banks_sha256"],
        "sample_and_teacher_receipts_sha256": stream.hexdigest(),
        "surrogate_support": fit_comparisons,
        "analytic_bin_diagnostics": {solver: conditional_summary(by_group, locations, weights, seeds)
                                     for solver, by_group in binned.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--support", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=RESULT)
    args = parser.parse_args()

    lock_path = args.support / "fit_lock.json"
    reference_path = args.support / "surrogate_fresh20.json"
    locked, reference = (read_config(path) for path in (lock_path, reference_path))
    if locked["protocol"] != protocol() or not locked["fit_locked_without_opening_endpoint_or_target_archives"]:
        raise ValueError("The support bank does not have the expected training-only lock.")
    lock_sha = file_sha(lock_path)
    if (reference["fit_lock_sha256"] != lock_sha or reference["cohort"] != "fresh20"
            or not reference["scored_without_oracle_support"]):
        raise ValueError("The archived OT-16 comparison belongs to a different locked fit.")

    index = read_config(args.fresh_root / "index.json")
    results = {}
    for regime in select_regimes(index, FRESH_REGIMES):
        name = regime["name"]
        print(f"Comparing OT-16 and OT-64 with the locked support for {name}.", flush=True)
        results[name] = audit_regime(args, index, regime, locked, reference["regimes"][name])
    write_json(args.out, {
        "comparison": "OT-16 minus OT-64 after the same four-call integrator; positive means OT-16 has larger error.",
        "fresh20_seed": index["seed"],
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "fit_lock_sha256": lock_sha,
        "ot16_reference_sha256": file_sha(reference_path),
        "width": "W1 between distances from generated samples and independent real samples to the locked support. "
                 "The known synthetic sigma only rescales the reported result.",
        "uncertainty": "Crossed paired seed and cloud resampling, conditional on the frozen support. Pointwise 95% intervals.",
        "conditional": {
            "exploratory": True,
            "geometry": "Analytic nearest support, using four angular bins per moon arc and the eight ring centers.",
            "minimum_samples_per_cloud_per_bin": MINIMUM,
            "aggregate": "Weight by target bin mass and require paired coverage of each occupied target bin.",
        },
        "regimes": results,
    })


if __name__ == "__main__":
    main()
