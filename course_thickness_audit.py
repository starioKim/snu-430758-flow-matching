"""Test the fixed four-call Euler–midpoint contrast across target thicknesses."""

import argparse
from pathlib import Path

import numpy as np

from course_surrogate_coupling import verify_checkpoint
from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import bootstrap_weights, cloud_metrics, resampled, summarize, targets_for
from surrogate_support_audit import file_sha, read_endpoints


DEFAULT_ROOT = ROOT / "reproduction/overnight/course_thickness"
RESULTS = ROOT / "results/overnight"
DEFAULT_DESIGN = RESULTS / "course_thickness_design.json"
DEFAULT_OUT = RESULTS / "course_thickness_audit.json"


def validate_design(index, design):
    if (index["seed"] != design["master_draw_seed"]
            or index["points_per_cloud"] != design["points_per_cloud"]
            or index["cloud_counts"] != {"selection": design["selection_clouds"], "audit": design["audit_clouds"]}):
        raise ValueError("Evaluation input archive differs from the frozen thickness design.")
    if (design["teacher_group"], design["equal_nfe"], design["solvers"]) != (16, 4, ["euler_4", "midpoint_4"]):
        raise ValueError("The thickness audit expects the two fixed four-call OT-16 samplers.")
    regimes = {regime["name"]: regime for regime in index["regimes"]}
    for kind, names in design["regimes"].items():
        thin, broad = (regimes[name] for name in names)
        if [thin["sigma"], broad["sigma"]] != design["noise_sigma_thin_broad"]:
            raise ValueError(f"Incorrect noise widths in {kind}.")
        for regime in (thin, broad):
            if regime["target_kind"] != kind or regime["training_seeds"] != design["model_seeds"]:
                raise ValueError(f"Evaluation protocol differs from the frozen design for {regime['name']}.")
    return regimes


def fit_config(root, regime):
    config = read_config(root / "teachers" / regime["name"] / "config.json")
    if config_hash(config) != regime["training_config_hash"]:
        raise ValueError(f"The teacher configuration changed for {regime['name']}.")
    return config


def pair_bootstrap(shape, draws, seed):
    streams = np.random.SeedSequence(seed).spawn(2)
    thin_weights, broad_weights = (bootstrap_weights(*shape, draws, np.random.default_rng(s)) for s in streams)
    return thin_weights, (thin_weights[0], broad_weights[1])


def read_matrices(root, regime, design):
    name = regime["name"]
    target = targets_for(root, regime, "audit")
    shape = (design["audit_clouds"], design["points_per_cloud"], 2)
    if target["targets"].shape != shape:
        raise ValueError(f"Unexpected target archive shape for {name}.")
    provenance = {"start_archive_sha256": target["starts_sha256"], "shape": list(shape)}
    by_solver = {solver: {metric: [] for metric in ("support_w1_raw", "support_w1_sigma", "sw2")}
                 for solver in design["solvers"]}
    for seed in regime["training_seeds"]:
        samples, receipts = read_endpoints(root, root / "methods", regime, seed, provenance, False, group=16)
        verify_checkpoint(root / "teachers", name, 16, seed, regime["training_config_hash"], receipts)
        for solver, cloud in samples.items():
            scores = cloud_metrics(cloud, target, regime)
            scores["support_w1_raw"] = scores["support_w1_sigma"] * regime["sigma"]
            for metric, rows in by_solver[solver].items():
                rows.append(scores[metric])
    return {
        solver: {metric: np.stack(rows) for metric, rows in metrics.items()}
        for solver, metrics in by_solver.items()
    }, {
        "start_archive_sha256": provenance["start_archive_sha256"],
        "target_archive_sha256": file_sha(root / "evaluation_targets" / name / "targets.npz"),
        "training_config_hash": regime["training_config_hash"],
        "sigma": regime["sigma"],
    }


def gap_summary(euler, midpoint, weights):
    delta = midpoint - euler
    return {
        "euler_4": summarize(euler, weights),
        "midpoint_4": summarize(midpoint, weights),
        "midpoint_minus_euler": summarize(delta, weights),
        "training_seed_means": delta.mean(axis=1).tolist(),
    }, delta


def interaction(thin, broad, thin_weights, broad_weights):
    samples = resampled(broad, broad_weights) - resampled(thin, thin_weights)
    return {"mean": float(broad.mean() - thin.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def audit(root, design, index):
    regimes = validate_design(index, design)
    metrics = [design["primary_metric"], *design["secondary_metrics"]]
    shape = (len(design["model_seeds"]), design["audit_clouds"])
    left_solver, right_solver = design["solvers"]
    output = {}
    for ordinal, (kind, names) in enumerate(design["regimes"].items()):
        configs = [fit_config(root, regimes[name]) for name in names]
        for config in configs:
            del config["experiment"]["data_noise"]
        if configs[0] != configs[1]:
            raise ValueError(f"Thickness is not the only training configuration difference for {kind}.")
        print(f"Auditing paired training seeds with separate cloud resampling for {kind}.", flush=True)
        weights = pair_bootstrap(shape, design["bootstrap_draws"], [design["bootstrap_seed"], ordinal])
        reports, deltas = {}, {}
        for name, width, weight in zip(names, ("thin", "broad"), weights, strict=True):
            matrices, provenance = read_matrices(root, regimes[name], design)
            summaries, deltas[width] = {}, {}
            for metric in metrics:
                summaries[metric], deltas[width][metric] = gap_summary(matrices[left_solver][metric],
                                                                     matrices[right_solver][metric], weight)
            reports[width] = {"regime": name, "provenance": provenance, "metrics": summaries}
        if any(reports["thin"]["provenance"][k] == reports["broad"]["provenance"][k]
               for k in ("start_archive_sha256", "target_archive_sha256")):
            raise ValueError(f"Width conditions unexpectedly reuse cloud arrays for {kind}.")
        output[kind] = {
            **reports,
            "broad_minus_thin_of_midpoint_minus_euler": {
                metric: interaction(deltas["thin"][metric], deltas["broad"][metric], *weights)
                for metric in metrics
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    design = read_config(args.design)
    index = read_config(args.root / "index.json")
    write_json(args.out, {
        "design_sha256": file_sha(args.design),
        "design": design,
        "regimes": audit(args.root, design, index),
    })


if __name__ == "__main__":
    main()
