"""Compare the endpoint loss in PCA and pixel flows using the same held-out evaluator."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize


IMAGE_RESULTS = ROOT / "results/overnight"
DATASETS = ("mnist", "fashion")
PANELS = (("first_cnn", ""), ("second_cnn", "_second"))
METRICS = ("feature_sw2", "feature_nn_radius_w1", "pixel_sw2", "predicted_class_tv")
SEED = 842737
DRAWS = 10_000


def summarize_panel(results, dataset, panel, suffix, cross_family):
    decoded_path = results / "decoded_features" / f"{dataset}_decoded_features{suffix}.json"
    reference_hash = hashlib.sha256(decoded_path.read_bytes()).hexdigest()
    if reference_hash != cross_family["source_sha256"]["frozen_image_audit"]:
        raise ValueError(f"The decoded archive does not match the {panel} evaluator receipt.")
    evaluator = cross_family["cnn_checkpoint_sha256"]
    decoded = read_config(decoded_path)
    direct = {
        arm: read_config(results / "direct_pixel" / f"{dataset}_{arm}{suffix}.json")
        for arm in ("velocity", "global")
    }
    primary_hash = decoded["audit_cloud_indices_sha256"]
    dataset_seeds = decoded["seeds"]
    shape = len(dataset_seeds), decoded["audit_clouds"]
    if decoded["group"] != 16 or any(decoded["nfe"][arm] != 2 for arm in direct):
        raise ValueError(f"The decoded models do not share the planned OT group and two calls for {dataset}.")
    for arm, receipt in direct.items():
        lock_path = results / "direct_pixel" / f"{dataset}_{arm}_fit_lock.json"
        fit_lock = read_config(lock_path)
        lock_hash = hashlib.sha256(lock_path.read_bytes()).hexdigest()
        if (receipt["audit_cloud_indices_sha256"] != primary_hash
                or receipt["frozen_evaluator_sha256"] != evaluator
                or receipt["frozen_reference_summary_sha256"] != reference_hash
                or receipt["fixed_fit_lock_sha256"] != lock_hash
                or receipt["dataset_sha256"] != decoded["dataset_sha256"]
                or receipt["seeds"] != dataset_seeds
                or (fit_lock["group"], fit_lock["nfe"], fit_lock["fit_settings"]["fit_updates"]) != (16, 2, 6_500)):
            raise ValueError(f"The {panel} evaluator or test cloud differs for {dataset}/{arm}.")
    if direct["velocity"]["direct_784d_starts_sha256"] != direct["global"]["direct_784d_starts_sha256"]:
        raise ValueError(f"Native-pixel sampling starts differ between objectives for {dataset}/{panel}.")

    inputs = {
        "pca_then_decode": decoded["raw_by_seed_and_cloud"]["raw"],
        "direct_pixels": {arm: report["raw_by_seed_and_cloud"]["raw"] for arm, report in direct.items()},
    }
    weights = bootstrap_weights(*shape, DRAWS, np.random.default_rng(SEED))
    comparisons = {}
    for metric in METRICS:
        deltas = {}
        for representation, arms in inputs.items():
            values = [np.asarray(arms[arm][metric], dtype=np.float64) for arm in ("velocity", "global")]
            if any(matrix.shape != shape or not np.isfinite(matrix).all() for matrix in values):
                raise ValueError(f"Unexpected score array for {dataset}/{panel}/{representation}/{metric}.")
            deltas[representation] = values[1] - values[0]
        comparisons[metric] = {
            name: summarize(delta, weights) for name, delta in deltas.items()
        } | {"direct_minus_pca_change": summarize(deltas["direct_pixels"] - deltas["pca_then_decode"], weights)}
    return {
        "fit_seeds": dataset_seeds,
        "evaluator_sha256": evaluator,
        "test_cloud_indices_sha256": primary_hash,
        "test_clouds": shape[1],
        "endpoint_minus_velocity": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=IMAGE_RESULTS)
    parser.add_argument("--out", type=Path, default=IMAGE_RESULTS / "course_image_scope.json")
    args = parser.parse_args()
    reports = {}
    source_hashes = {}
    for dataset in DATASETS:
        source = args.results / "decoded_features" / f"{dataset}_cross_family.json"
        evaluators = read_config(source)
        source_hashes[dataset] = hashlib.sha256(source.read_bytes()).hexdigest()
        reports[dataset] = {
            panel: summarize_panel(args.results, dataset, panel, suffix, evaluators[panel])
            for panel, suffix in PANELS
        }
    write_json(args.out, {
        "comparison": "endpoint minus velocity objective at two calls, evaluated on decoded or directly generated images",
        "reference": "same official raw images, feature extractor and test-cloud memberships within each panel",
        "scope": "The training representations also differ in model input/output, fitted field and OT geometry.",
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "source_cross_family_sha256": source_hashes,
        "datasets": reports,
    })


if __name__ == "__main__":
    main()
