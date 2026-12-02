"""Measure what endpoint training changes in a fixed 784D flow family."""

import argparse
from pathlib import Path

import numpy as np

from cluster_image_transfer import BASE, archive_sha
from compare_decoded_generators import COHORT, METRICS, direct_scores
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize


def compare(args):
    base, kind = args.archive_root, args.dataset_kind
    reports, loads = {}, {}
    for objective in ("velocity", "global"):
        folder = base / f"{kind}_direct_pixel_{objective}"
        first_path = folder / "summary.json"
        for suffix in ("", "_second"):
            frozen_path = base / f"{kind}_decoded_features{suffix}" / "summary.json"
            cnn = read_config(frozen_path.with_name("locked_protocol.json"))
            path = folder.with_name(folder.name + suffix) / "summary.json"
            summary, lock = direct_scores(path, frozen_path, read_config(frozen_path), cnn,
                                          first_direct=first_path if suffix else None, objective=objective)
            loads[objective, suffix] = summary, lock
        source = loads[objective, ""][0]
        solver_file = base / f"{kind}_direct_pixel_{objective}_solver_audit.json"
        solver = read_config(solver_file)
        if (solver["fit_lock_sha256"] != source["fixed_fit_lock_sha256"]
                or solver["frozen_direct_summary_sha256"] != archive_sha(first_path)
                or solver["audit_images_sha256"] != source["audit_cloud_indices_sha256"]
                or solver["audit_starts"]["direct"] != source["direct_784d_starts_sha256"]):
            raise ValueError(f"The solver replay uses another pixel fit or evaluation bank for {objective}.")
        reports[objective] = solver
    velocity, velocity_lock = loads["velocity", ""]
    endpoint, endpoint_lock = loads["global", ""]
    shared_settings = ("components", "width", "depth", "batch", "fit_updates", "jitter", "split_seed", "generation_seed")
    keys = (*COHORT, "direct_784d_starts_sha256", "dataset_sha256")
    normalize = ("fit_train_ids_sha256", "pixel_mean_sha256", "global_pixel_scale")
    seeds = velocity["seeds"]
    if (any(velocity[key] != endpoint[key] for key in keys)
            or any(velocity_lock["normalization"][key] != endpoint_lock["normalization"][key] for key in normalize)
            or any(velocity_lock["fit_settings"][key] != endpoint_lock["fit_settings"][key] for key in shared_settings)
            or any(velocity_lock[key] != endpoint_lock[key] for key in ("group", "device", "cpu_threads", "torch"))):
        raise ValueError("Native velocity and endpoint fits use different training protocols or evaluation draws.")
    couplings = {}
    for seed in map(str, seeds):
        old, new = (lock["by_seed"][seed]["fit"] for lock in (velocity_lock, endpoint_lock))
        if old["coupling_indices_sha256"] != new["coupling_indices_sha256"]:
            raise ValueError(f"The native OT assignments changed for seed {seed}.")
        couplings[seed] = old["coupling_indices_sha256"]
    weights = bootstrap_weights(len(seeds), velocity["audit_clouds"], args.draws, np.random.default_rng(args.bootstrap_seed))
    panels = {}
    for tag, original in reports["velocity"]["cnn_panels"].items():
        candidate = reports["global"]["cnn_panels"][tag]
        if original["checkpoint_sha256"] != candidate["checkpoint_sha256"]:
            raise ValueError("The solver replays use different CNNs.")
        rows = {}
        for setting in ("midpoint_2", "midpoint_8", "rk4_128"):
            arm = f"direct_{setting}"
            values = {}
            for objective, result in reports.items():
                score_rows = result["cnn_panels"][tag]["per_fit_and_cloud"]
                values[objective] = {metric: np.asarray([row[arm][metric] for row in score_rows]) for metric in METRICS}
            rows[setting] = {
                "scores": {obj: {key: summarize(item, weights) for key, item in metric.items()}
                           for obj, metric in values.items()},
                "endpoint_minus_velocity": {key: summarize(values["global"][key] - values["velocity"][key], weights)
                                            for key in METRICS},
            }
        panels[tag] = rows
    return {"dataset": kind, "seeds": seeds, "audit_cloud_ids_sha256": velocity["audit_cloud_indices_sha256"],
            "shared_784d_starts_sha256": velocity["direct_784d_starts_sha256"], "per_seed_coupling_sha256": couplings,
            "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed, "panels": panels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=510971)
    args = parser.parse_args()
    destination = args.output or ROOT / "results/overnight/direct_pixel" / f"{args.dataset_kind}_objective_control.json"
    write_json(destination, compare(args))
