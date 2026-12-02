"""Crossed paired audit of matched velocity, global, and local MNIST fits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from flow import ROOT, read_config, write_json
from mnist_transfer import (acquire_official, audit_indices, audit_metric_close, dataset_identity, load_partition,
                            read_exclusion, rng_for, stratified_limit)
from overnight_evaluation import bootstrap_weights, summarize


OBJECTIVES = ("velocity", "global", "local")
MOMENT_OBJECTIVES = ("spherical", "anisotropic")
GRADIENT_OBJECTIVES = ("capped_anisotropic", "protected_anisotropic")
OPTIONAL_OBJECTIVES = MOMENT_OBJECTIVES + GRADIENT_OBJECTIVES
PAIRS = (("velocity", "global"), ("global", "local"), ("velocity", "local"))
METRICS = ("sw2", "nn_radius_w1", "class_tv", "class_tv_from_classifier_on_real",
           "sample_above_selection_p95")
COUPLING_COSTS = ("independent_squared_pair_cost", "assigned_squared_pair_cost")
COUPLING_RELATIVE_TOLERANCE = 2e-9
PROTOCOL_FIELDS = (
    "dataset_kind", "dataset_sha256", "source_url", "official_test_separate", "split_sizes",
    "train_limit", "selection_limit", "audit_limit", "anchor_points", "eval_points",
    "split_seed", "generation_seed", "selection_repeats", "audit_repeats",
    "seeds", "groups", "budgets", "components", "width", "depth", "fit_updates", "batch", "jitter",
    "directions", "pca_global_scale", "explained_variance_ratio",
    "rollout_warmup", "rollout_ramp", "rollout_budgets", "endpoint_batch", "rollout_projections",
    "bandwidth_neighbors", "bandwidth_calibration_points", "global_weight", "local_weight",
    "audit_exclusion_sha256",
)


def verify_coupling(reports, seeds, groups):
    maximum_gap = 0.0
    all_digests_present = True
    for group in groups:
        for seed in seeds:
            fits = [report["fit_costs"][str(group)][str(seed)] for report in reports.values()]
            digests = [fit.get("coupling_indices_sha256") for fit in fits]
            present = {digest for digest in digests if digest}
            if len(present) > 1:
                raise ValueError(f"Training minibatch indices or OT permutations differ for OT-{group}, seed {seed}.")
            all_digests_present &= all(digests)
            for key in COUPLING_COSTS:
                values = np.asarray([fit[key] for fit in fits], dtype=float)
                if not np.allclose(values, values[0], rtol=COUPLING_RELATIVE_TOLERANCE, atol=1e-10):
                    raise ValueError(f"Training coupling costs differ for OT-{group}, seed {seed}: {values.tolist()}.")
                maximum_gap = max(maximum_gap, float(np.max(np.abs(values - values[0]))))
    return {"max_absolute_cost_delta": maximum_gap, "relative_tolerance": COUPLING_RELATIVE_TOLERANCE,
            "all_minibatch_index_digests_available": all_digests_present}


def verify_protocol(reports, coupling_receipt=None):
    protocol = reports["velocity"]["protocol"]
    for name, report in reports.items():
        candidate = report["protocol"]
        fields = [key for key in PROTOCOL_FIELDS if candidate.get(key) != protocol.get(key)]
        if candidate["fit_objective"] != name or fields:
            raise ValueError(f"Objective or comparable protocol fields differ for {name}: {fields}.")
    digest, source, _ = dataset_identity(protocol.get("dataset_kind") or "mnist")
    if (protocol["dataset_sha256"], protocol["source_url"], protocol["official_test_separate"]) != (digest, source, True):
        raise ValueError("Reproduction does not identify the official dataset and split.")
    seeds, groups = protocol["seeds"], protocol["groups"]
    if len(seeds) != len(set(seeds)) or len(groups) != len(set(groups)):
        raise ValueError("Audit seeds and OT groups must each be unique.")
    checks = verify_coupling(reports, seeds, groups)
    if coupling_receipt is not None:
        coupling_receipt.update(checks)
    return protocol


def expected_split(path, protocol, excluded=()):
    # Compare completed runs only. The training runner locks its policy before
    # opening official test examples; the comparator verifies the saved audit.
    if protocol.get("dataset_kind") == "fashion":
        _, train_labels = load_partition(path, "fashion", "train")
        _, test_labels = load_partition(path, "fashion", "test")
    else:
        with np.load(path, allow_pickle=False) as source:
            train_labels, test_labels = source["y_train"], source["y_test"]
    seed = protocol["split_seed"]
    count = len(train_labels)
    train, selection = train_test_split(np.arange(count), test_size=6000,
                                        random_state=seed, stratify=train_labels)
    train = stratified_limit(train, train_labels, protocol["train_limit"], seed + 1)
    selection = stratified_limit(selection, train_labels, protocol["selection_limit"], seed + 2)
    anchors = stratified_limit(train, train_labels, protocol["anchor_points"], seed + 3)
    audit = audit_indices(test_labels, protocol["audit_limit"], seed + 4, excluded) + count
    indices = {"train": train, "selection": selection, "anchors": anchors, "audit": audit}
    if protocol["split_sizes"] != {key: len(values) for key, values in indices.items()}:
        raise ValueError("Official pool sizes or stratified subset limits do not match metadata.")
    starts_hashes = {}
    for split, stream in (("selection", 3), ("audit", 4)):
        pool = indices[split]
        rng = rng_for(seed, stream, protocol["generation_seed"])
        repeats = protocol[f"{split}_repeats"]
        size = min(protocol["eval_points"], len(pool) // repeats)
        pos = rng.permutation(len(pool))[:repeats * size].reshape(repeats, size)
        indices[f"{split}_cloud_indices"] = pool[pos]
        starts = rng.standard_normal((repeats * size, protocol["components"]), dtype=np.float32)
        starts_hashes[f"{split}_starts_sha256"] = hashlib.sha256(starts.tobytes()).hexdigest()
    return indices, dict(starts_hashes, dataset_sha256=protocol["dataset_sha256"])


def verify_artifacts(directories, expected_indices, expected_clouds):
    expected_grid = None
    for name, directory in directories.items():
        policy = read_config(directory / "locked_policy.json")
        if not policy["selection_only"]:
            raise ValueError(f"Selection was not locked before audit for {name}.")
        grid = policy["grid"]
        if expected_grid is None:
            expected_grid = grid
        elif expected_grid != grid:
            raise ValueError(f"Solver/NFE grid differs for {name}.")
        with np.load(directory / "split_indices.npz") as actual:
            if set(actual.files) != expected_indices.keys() or any(
                not np.array_equal(actual[key], expected) for key, expected in expected_indices.items()
            ):
                raise ValueError(f"The official pool split or held-out cloud identities differ for {name}.")
        actual_clouds = read_config(directory / "cloud_provenance.json")
        if actual_clouds != expected_clouds:
            raise ValueError(f"Gaussian start cloud identities differ for {name}.")
    return expected_grid


def read_matrices(directory, group, seeds, settings, audit_start, audit_cloud_shape):
    audit_cloud_count, cloud_size = audit_cloud_shape
    records = {setting: {metric: [] for metric in METRICS} for setting in settings}
    for seed in seeds:
        stem = f"group{group}_seed{seed}"
        receipt = read_config(directory / "audit_clouds" / f"{stem}.json")
        if (receipt["group"], receipt["seed"], receipt["starts_sha256"]) != (group, seed, audit_start):
            raise ValueError(f"Unmatched seed/group/starts in {directory}/{stem}.")
        if set(receipt["metrics"]) != set(settings):
            raise ValueError(f"Audit cloud data have a different fixed solver grid for {stem}.")
        saved_means = read_config(directory / "audit" / f"{stem}.json")
        for setting, output in records.items():
            for metric in METRICS:
                items = np.array(receipt["metrics"][setting][metric], dtype=float)
                if (items.shape != (audit_cloud_count,) or not np.isfinite(items).all()
                        or not audit_metric_close(metric, items.mean(), saved_means[setting][metric],
                                                  audit_cloud_count * cloud_size)):
                    raise ValueError(f"Invalid archived cloud metrics for {directory}/{stem}/{setting}/{metric}.")
                output[metric].append(items)
    return {setting: {metric: np.stack(values) for metric, values in items.items()}
            for setting, items in records.items()}


def run(path, directories, draws, bootstrap_seed):
    reports = {name: read_config(directory / "summary.json") for name, directory in directories.items()}
    coupling = {}
    protocol = verify_protocol(reports, coupling)
    acquire_official(path, protocol.get("dataset_kind") or "mnist")
    excluded = read_exclusion(directories["velocity"], protocol)
    for directory in directories.values():
        if not np.array_equal(read_exclusion(directory, protocol), excluded):
            raise ValueError(f"Test exclusion does not match the baseline for {directory}.")
    expected_indices, expected_clouds = expected_split(path, protocol, excluded)
    grid = verify_artifacts(directories, expected_indices, expected_clouds)
    seeds = protocol["seeds"]
    cloud_count = protocol["audit_repeats"]
    rng = np.random.default_rng(bootstrap_seed)
    weights = bootstrap_weights(len(seeds), cloud_count, draws, rng)
    pairs = list(PAIRS)
    for candidate in OPTIONAL_OBJECTIVES:
        if candidate in directories:
            pairs.extend((reference, candidate) for reference in ("global", "local"))
    if all(candidate in directories for candidate in MOMENT_OBJECTIVES):
        pairs.append(MOMENT_OBJECTIVES)
    for reference, candidate in (("anisotropic", "capped_anisotropic"),
                                 ("anisotropic", "protected_anisotropic"), GRADIENT_OBJECTIVES):
        if reference in directories and candidate in directories:
            pairs.append((reference, candidate))
    group_results = {}
    solver_contrasts = {}
    for group in protocol["groups"]:
        matrices = {name: read_matrices(directory, group, seeds, grid, expected_clouds["audit_starts_sha256"],
                                        expected_indices["audit_cloud_indices"].shape)
                    for name, directory in directories.items()}
        results = {}
        for setting, controls in grid.items():
            results[setting] = {
                "nfe": controls["nfe"],
                "macs_per_sample": controls["macs"],
                "methods": {name: {metric: summarize(matrix, weights)
                                    for metric, matrix in values[setting].items()}
                            for name, values in matrices.items()},
                "differences": {
                    f"{right}_minus_{left}": {metric: summarize(
                        matrices[right][setting][metric] - matrices[left][setting][metric], weights)
                        for metric in METRICS} for left, right in pairs
                },
            }
        group_results[group] = results
        solver_contrasts[group] = {
            name: {f"midpoint_{budget}_minus_euler_{budget}": {
                metric: summarize(values[f"midpoint_{budget}"][metric] - values[f"euler_{budget}"][metric], weights)
                for metric in METRICS} for budget in protocol["budgets"]}
            for name, values in matrices.items()
        }
    costs = {}
    for name, report in reports.items():
        costs[name] = {}
        for group, data in report["fit_costs"].items():
            values = np.array([data[str(seed)]["train_seconds"] for seed in seeds])
            fit_draws = weights[0] @ values
            costs[name][group] = {"mean": float(values.mean()), "ci95": np.quantile(fit_draws, [0.025, .975]).tolist()}
    return {
        "protocol": {key: protocol.get(key) for key in PROTOCOL_FIELDS},
        "training_coupling_checks": coupling,
        "cloud_provenance": expected_clouds,
        "audit_images_per_cloud": int(expected_indices["audit_cloud_indices"].shape[1]),
        "previously_evaluated_images_excluded": len(excluded),
        "bootstrap_draws": draws,
        "bootstrap_seed": bootstrap_seed,
        "unit": "Crossed paired bootstrap over model seeds and disjoint official-test clouds",
        "classifier_audit_accuracy": reports["velocity"]["train_only_classifier_accuracy"]["audit"],
        "fit_seconds": costs,
        "groups": group_results,
        "solver_contrasts": solver_contrasts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "reproduction" / "overnight"
    for objective in OBJECTIVES:
        parser.add_argument(f"--{objective}", type=Path, default=base / f"mnist_{objective}")
    for objective in OPTIONAL_OBJECTIVES:
        parser.add_argument(f"--{objective.replace('_', '-')}", type=Path,
                            help="Optional rollout moment objective trained with the same protocol.")
    parser.add_argument("--dataset", type=Path,
                        help="Override the official data cache for the family in the velocity protocol.")
    parser.add_argument("--output", type=Path, default=base / "mnist_comparison.json")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=225108)
    args = parser.parse_args()
    if args.draws < 1 or args.bootstrap_seed < 0:
        parser.error("Use positive bootstrap draws and a nonnegative seed.")
    directories = {name: getattr(args, name) for name in OBJECTIVES + OPTIONAL_OBJECTIVES if getattr(args, name)}
    if args.dataset is None:
        kind = read_config(directories["velocity"] / "protocol.json").get("dataset_kind", "mnist")
        args.dataset = base / "datasets" / ("fashion_mnist" if kind == "fashion" else "mnist.npz")
    write_json(args.output, run(args.dataset, directories, args.draws, args.bootstrap_seed))
