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
    methods = ("velocity", "global", "global_capped") if args.include_capped else ("velocity", "global")
    for method in methods:
        objective = "velocity" if method == "velocity" else "global"
        folder = base / f"{kind}_direct_pixel_{method}"
        first_path = folder / "summary.json"
        for suffix in ("", "_second"):
            frozen_path = base / f"{kind}_decoded_features{suffix}" / "summary.json"
            cnn = read_config(frozen_path.with_name("locked_protocol.json"))
            path = folder.with_name(folder.name + suffix) / "summary.json"
            summary, lock = direct_scores(path, frozen_path, read_config(frozen_path), cnn,
                                          first_direct=first_path if suffix else None, objective=objective)
            loads[method, suffix] = summary, lock
        source = loads[method, ""][0]
        solver_file = base / f"{kind}_direct_pixel_{method}_solver_audit.json"
        solver = read_config(solver_file)
        if (solver["fit_lock_sha256"] != source["fixed_fit_lock_sha256"]
                or solver["frozen_direct_summary_sha256"] != archive_sha(first_path)
                or solver["audit_images_sha256"] != source["audit_cloud_indices_sha256"]
                or solver["audit_starts"]["direct"] != source["direct_784d_starts_sha256"]):
            raise ValueError(f"The solver replay uses another pixel fit or evaluation bank for {method}.")
        reports[method] = solver
    velocity, velocity_lock = loads["velocity", ""]
    shared_settings = ("components", "width", "depth", "batch", "fit_updates", "jitter", "split_seed", "generation_seed")
    rollout_settings = ("rollout_warmup", "rollout_ramp", "rollout_budgets", "endpoint_batch",
                        "rollout_projections", "global_weight")
    keys = (*COHORT, "direct_784d_starts_sha256", "dataset_sha256")
    normalize = ("fit_train_ids_sha256", "pixel_mean_sha256", "global_pixel_scale")
    seeds = velocity["seeds"]
    couplings = {key: row["fit"]["coupling_indices_sha256"] for key, row in velocity_lock["by_seed"].items()}
    gradient = {}
    for method in methods[1:]:
        endpoint, lock = loads[method, ""]
        if (any(velocity[key] != endpoint[key] for key in keys)
                or any(velocity_lock["normalization"][key] != lock["normalization"][key] for key in normalize)
                or any(velocity_lock["fit_settings"][key] != lock["fit_settings"][key] for key in shared_settings)
                or any(velocity_lock[key] != lock[key] for key in ("group", "device", "cpu_threads", "torch"))):
            raise ValueError("Native velocity and endpoint fits use different training protocols or evaluation draws.")
        for seed, receipt in lock["by_seed"].items():
            if couplings[seed] != receipt["fit"]["coupling_indices_sha256"]:
                raise ValueError(f"The native OT assignments changed for seed {seed}.")
        if method == "global_capped":
            uncapped_settings = loads["global", ""][1]["fit_settings"]
            opts = lock["fit_settings"]
            if not opts.get("cap_global_rollout") or any(opts[key] != uncapped_settings[key] for key in rollout_settings):
                raise ValueError("Capped endpoint fits must preserve the raw endpoint objective settings.")
            gradient = {seed: row["fit"]["rollout_gradient_control"] for seed, row in lock["by_seed"].items()}
            if any(row["auxiliary_norm_cap_relative_to_base"] != .35 or row["project_conflicts"]
                   or row["base_loss"] != "velocity_mse" or row["auxiliary_loss"] != "weighted_global_rollout"
                   for row in gradient.values()):
                raise ValueError("The gradient receipt does not match the fixed cap.")
    weights = bootstrap_weights(len(seeds), velocity["audit_clouds"], args.draws, np.random.default_rng(args.bootstrap_seed))
    panels = {}
    for tag, original in reports["velocity"]["cnn_panels"].items():
        if any(original["checkpoint_sha256"] != r["cnn_panels"][tag]["checkpoint_sha256"] for r in reports.values()):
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
            if args.include_capped:
                for baseline in ("global", "velocity"):
                    rows[setting][f"capped_minus_{baseline}"] = {
                        metric: summarize(values["global_capped"][metric] - values[baseline][metric], weights)
                        for metric in METRICS
                    }
        panels[tag] = rows
    return {"dataset": kind, "seeds": seeds, "audit_cloud_ids_sha256": velocity["audit_cloud_indices_sha256"],
            "shared_784d_starts_sha256": velocity["direct_784d_starts_sha256"], "per_seed_coupling_sha256": couplings,
            "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed, "panels": panels,
            **({"gradient_control_by_seed": gradient} if args.include_capped else {})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=510971)
    parser.add_argument("--include-capped", action="store_true", help="Add the fixed 0.35 gradient-cap arm.")
    args = parser.parse_args()
    destination = args.output or ROOT / "results/overnight/direct_pixel" / f"{args.dataset_kind}_objective_control.json"
    write_json(destination, compare(args))
