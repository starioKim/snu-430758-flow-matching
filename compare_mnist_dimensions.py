"""Compare paired midpoint-2 objective effects in 32D and 64D MNIST PCA."""

import argparse
from pathlib import Path

import numpy as np

from compare_mnist_objectives import (
    MOMENT_OBJECTIVES, OBJECTIVES, PROTOCOL_FIELDS, expected_split, read_matrices,
    verify_artifacts, verify_protocol,
)
from flow import ROOT, read_config, write_json
from mnist_transfer import acquire, read_exclusion
from overnight_evaluation import bootstrap_weights, resampled, summarize


BASE = ROOT / "reproduction/overnight"
DIMENSIONS = (32, 64)
GROUP = 16
SETTING = "midpoint_2"
METRICS = ("sw2", "nn_radius_w1")
PAIRS = (("velocity", "global"), ("global", "local"), ("global", "spherical"),
         ("global", "anisotropic"), ("spherical", "anisotropic"))
DIMENSION_FIELDS = {"components", "pca_global_scale", "explained_variance_ratio"}
ENVIRONMENT_FIELDS = ("device", "device_name", "torch_version", "sklearn_version")


def load_dimension(dataset, archive_root, stem, dimensions):
    folders = {name: archive_root / f"{stem}_{name}" for name in OBJECTIVES + MOMENT_OBJECTIVES}
    reports = {name: read_config(folder / "summary.json") for name, folder in folders.items()}
    protocol = verify_protocol(reports)
    if ((protocol.get("dataset_kind") or "mnist") != "mnist"
            or protocol["components"] != dimensions or GROUP not in protocol["groups"]):
        raise ValueError(f"{stem} must use official MNIST, {dimensions} PCA components and OT-{GROUP}.")
    if protocol["device"] != "cpu":
        raise ValueError(f"{stem} must use the matched CPU protocol.")
    excluded = read_exclusion(folders["velocity"], protocol)
    for name, folder in folders.items():
        archived = read_config(folder / "protocol.json")
        if archived != reports[name]["protocol"] or any(
            archived[key] != protocol[key] for key in ENVIRONMENT_FIELDS
        ):
            raise ValueError(f"Runner protocol or CPU environment differs for {folder}.")
        if not np.array_equal(read_exclusion(folder, archived), excluded):
            raise ValueError(f"Official test exclusions differ for {folder}.")
    indices, starts = expected_split(dataset, protocol, excluded)
    grid = verify_artifacts(folders, indices, starts)
    solver = grid.get(SETTING, {})
    if (solver.get("base"), solver.get("nfe")) != (["midpoint", 2], 2):
        raise ValueError(f"{stem} lacks the required two-call midpoint sampler.")
    shape = indices["audit_cloud_indices"].shape
    matrices = {name: read_matrices(folder, GROUP, protocol["seeds"], grid,
                                  starts["audit_starts_sha256"], shape)[SETTING]
                for name, folder in folders.items()}
    return {
        "protocol": protocol, "indices": indices, "excluded": excluded, "starts": starts, "grid": grid,
        "metrics": matrices, "reports": reports, "stem": stem,
    }


def verify_pair(low, high):
    fields = [key for key in PROTOCOL_FIELDS + ENVIRONMENT_FIELDS if key not in DIMENSION_FIELDS
              and low["protocol"].get(key) != high["protocol"].get(key)]
    if fields:
        raise ValueError(f"Non-dimension protocol fields differ: {fields}.")
    if not np.array_equal(low["excluded"], high["excluded"]):
        raise ValueError("The two dimensions excluded different official test images.")
    for key in low["indices"]:
        if not np.array_equal(low["indices"][key], high["indices"][key]):
            raise ValueError(f"The two dimensions have different image identities or ordering for {key}.")
    for split in ("selection", "audit"):
        key = f"{split}_starts_sha256"
        if low["starts"][key] == high["starts"][key]:
            raise ValueError(f"The {split} Gaussian starts should have dimension-specific shapes.")
    controls = [{name: {key: value for key, value in setting.items() if key != "macs"}
                 for name, setting in item["grid"].items()} for item in (low, high)]
    if controls[0] != controls[1]:
        raise ValueError("Solver grid or call budget differs across dimensions.")


def record(point, draws):
    return {"mean": float(point), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def relative_changes(reference, candidate, weights):
    # Both endpoints are means from the same seed/cloud draw. Recompute the
    # denominator in each draw instead of dividing by the overall mean.
    denominator = resampled(reference, weights)
    if np.any(reference <= 0) or np.any(denominator <= 0):
        raise ValueError("A relative effect requires strictly positive reference scores.")
    point = 100 * (candidate.mean() / reference.mean() - 1)
    draws = 100 * (resampled(candidate, weights) / denominator - 1)
    return point, draws


def objective_effects(runs, weights):
    result = {}
    low, high = DIMENSIONS
    for reference, candidate in PAIRS:
        result[f"{candidate}_vs_{reference}"] = {}
        for metric in METRICS:
            values = {width: (run["metrics"][reference][metric], run["metrics"][candidate][metric])
                      for width, run in runs.items()}
            effects = {width: relative_changes(before, after, weights)
                       for width, (before, after) in values.items()}
            result[f"{candidate}_vs_{reference}"][metric] = {
                "by_dimension": {width: {
                    "relative_change_percent": record(*effects[width]),
                    "absolute_change_within_dimension": summarize(after - before, weights),
                } for width, (before, after) in values.items()},
                "64d_minus_32d_percentage_points": record(effects[high][0] - effects[low][0],
                                                         effects[high][1] - effects[low][1]),
            }
    return result


def describe_dimension(run, weights, seeds):
    protocol = run["protocol"]
    methods = {}
    for name, report in run["reports"].items():
        costs = report["fit_costs"][str(GROUP)]
        fit = np.array([costs[str(seed)]["train_seconds"] for seed in seeds])
        if not np.isfinite(fit).all() or np.any(fit <= 0):
            raise ValueError(f"Invalid CPU fit timings in {run['stem']}_{name}.")
        methods[name] = {
            "raw_scores_within_dimension": {metric: summarize(value, weights)
                                           for metric, value in run["metrics"][name].items()},
            "fit_seconds": {**record(fit.mean(), weights[0] @ fit),
                            "by_seed": dict(zip(seeds, fit.tolist(), strict=True))},
            "slurm_job": report["protocol"].get("slurm_job"),
        }
    return {
        "archive_stem": run["stem"], "cloud_provenance": run["starts"], "setting": run["grid"][SETTING],
        "pca_global_scale": protocol["pca_global_scale"],
        "explained_variance_ratio": protocol["explained_variance_ratio"],
        "classifier_audit_accuracy": run["reports"]["velocity"]["train_only_classifier_accuracy"]["audit"],
        "methods": methods,
    }


def run(dataset, archive_root, stems, draws, bootstrap_seed):
    if draws < 2 or bootstrap_seed < 0:
        raise ValueError("Use at least two bootstrap draws and a nonnegative seed.")
    digest = acquire(dataset)
    runs = {width: load_dimension(dataset, archive_root, stems[width], width) for width in DIMENSIONS}
    low, high = [runs[width] for width in DIMENSIONS]
    verify_pair(low, high)
    if digest != low["protocol"]["dataset_sha256"]:
        raise ValueError("Official MNIST cache digest disagrees with the verified protocols.")
    seeds = low["protocol"]["seeds"]
    clouds = low["indices"]["audit_cloud_indices"]
    weights = bootstrap_weights(len(seeds), len(clouds), draws, np.random.default_rng(bootstrap_seed))
    return {
        "protocol": {key: low["protocol"].get(key) for key in PROTOCOL_FIELDS + ENVIRONMENT_FIELDS
                     if key not in DIMENSION_FIELDS},
        "group": GROUP, "setting": SETTING, "audit_clouds": len(clouds), "images_per_cloud": clouds.shape[1],
        "previously_evaluated_images_excluded": len(low["excluded"]),
        "exact_split_and_cloud_indices_match": True,
        "bootstrap_draws": draws, "bootstrap_seed": bootstrap_seed,
        "effect": "100 × (candidate mean / reference mean − 1); negative favors the candidate.",
        "interaction": "64D effect minus 32D effect, in percentage points.",
        "uncertainty": "Crossed paired seed and disjoint-cloud resampling with common indices across objectives "
                       "and dimensions. The reference and candidate means are recomputed each replicate.",
        "scope": "Raw scores describe each dimension's PCA feature space and reference anchors. Dimension "
                 "changes the representation, network input/output size, projections and Gaussian starts. "
                 "CPU fit seconds are observed under the archived jobs' scheduling conditions.",
        "dimensions": {width: describe_dimension(item, weights, seeds) for width, item in runs.items()},
        "contrasts": objective_effects(runs, weights),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path, default=BASE / "datasets/mnist.npz")
    parser.add_argument("--stem32", default="mnist_confirm_cpu")
    parser.add_argument("--stem64", default="mnist64_confirm_cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/mnist/dimension_comparison.json")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=522129)
    args = parser.parse_args()
    output = run(args.dataset, args.archive_root, {32: args.stem32, 64: args.stem64}, args.draws, args.bootstrap_seed)
    write_json(args.output, output)
