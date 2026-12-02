"""Pair decoded image generator scores on the common official audit clouds."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np

from cluster_image_transfer import BASE, archive_sha
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize


METRICS = ("feature_sw2", "feature_nn_radius_w1", "predicted_class_tv", "pixel_sw2")
FEATURES = {
    "velocity": "velocity_m2", "global": "global_m2", "capped_anisotropic": "capped_m2",
    "affine": "affine_pca", "cluster": "cluster_m2",
}
COMPLETION = ("global_residual", "local_mean", "local_gaussian")
RESIDUAL = ("residual_euler_1", "residual_midpoint_2")
CONTRASTS = (
    ("global_m2", "velocity_m2"), ("capped_m2", "global_m2"), ("affine_pca", "global_m2"),
    ("cluster_m2", "affine_pca"), ("global_residual", "affine_pca"), ("local_mean", "affine_pca"),
    ("local_gaussian", "affine_pca"), ("local_gaussian", "local_mean"),
    ("residual_euler_1", "local_mean"), ("residual_midpoint_2", "local_mean"),
    ("residual_midpoint_2", "local_gaussian"), ("residual_midpoint_2", "residual_euler_1"),
    ("direct_velocity_m2", "velocity_m2"), ("direct_velocity_m2", "local_mean"),
    ("direct_velocity_m2", "residual_midpoint_2"),
)
COHORT = ("dataset", "seeds", "audit_clouds", "images_per_cloud", "audit_cloud_indices_sha256",
          "excluded_official_images")


def cohort(frozen, candidate):
    points = candidate.get("images_per_cloud", candidate.get("audit_images_per_cloud"))
    if (candidate["smoke"] or points != frozen["images_per_cloud"]
            or any(frozen[key] != candidate[key] for key in COHORT if key != "images_per_cloud")):
        raise ValueError("Evaluation has different seed rows, official image clouds or exclusions.")


def matrix_rows(rows, frozen):
    shape = len(frozen["seeds"]), frozen["audit_clouds"]
    matrices = {key: np.asarray(rows[key], dtype=float) for key in METRICS}
    if any(matrix.shape != shape or not np.isfinite(matrix).all() or np.any(matrix < 0)
           for matrix in matrices.values()):
        raise ValueError("Each method needs one finite, nonnegative score per archived seed and cloud.")
    return matrices


def assert_replay(left, right, points):
    for key in METRICS:
        tolerance = 1 / points + 1e-12 if key == "predicted_class_tv" else 2e-5
        if not np.allclose(left[key], right[key], atol=tolerance, rtol=0):
            raise ValueError(f"The reused comparator disagrees for {key}.")


def evaluated_completion(path, fit_lock_path, frozen, cnn):
    value = read_config(path)
    cohort(frozen, value)
    if (value["completion_fit_lock_sha256"] != archive_sha(fit_lock_path)
            or value["frozen_cnn_checkpoint_sha256"] != cnn["image_evaluator_sha256"]
            or value["canonical_audit_starts_sha256"] != frozen["audit_starts_sha256"]
            or not value["same_latent_and_component_paths_verified"] or not value["shared_residual_noise_verified"]):
        raise ValueError(f"Frozen CNN, completion weights or paired starts differ in {path}.")
    for ref in ("raw", "pca_roundtrip"):
        assert_replay(value["raw_by_seed_and_cloud"][ref]["pca"],
                      frozen["raw_by_seed_and_cloud"][ref]["affine"], frozen["images_per_cloud"])
    return value


def direct_scores(path, frozen_path, frozen, cnn, first_direct=None, objective="velocity"):
    data = read_config(path)
    lock_path = path.with_name("fit_lock.json")
    lock = read_config(lock_path)
    cohort(frozen, data)
    if (data["fixed_fit_lock_sha256"] != archive_sha(lock_path)
            or not lock["fit_locked_before_reading_test_images"] or lock["seeds"] != frozen["seeds"]
            or lock["fit_settings"]["components"] != 784 or lock["fit_settings"]["fit_objective"] != objective
            or lock["solver"] != "midpoint" or lock["nfe"] != 2
            or lock["normalization"]["fit_train_ids_sha256"] != cnn["fit"]["training_indices_sha256"]
            or data["dataset_sha256"] != frozen["dataset_sha256"]
            or lock["audit_exclusion_sha256"] != cnn["audit_exclusion_sha256"]
            or data["frozen_reference_summary_sha256"] != archive_sha(frozen_path)
            or data["frozen_evaluator_sha256"] != cnn["image_evaluator_sha256"]
            or data["official_32d_latent_starts_sha256"] != frozen["audit_starts_sha256"]):
        raise ValueError("Direct-pixel audit did not use the prespecified flow fit, CNN or ordered clouds.")
    weights_dir = path.parent / "weights"
    if replay := data.get("checkpoint_replay"):
        if first_direct is None:
            raise ValueError("Supply the original direct-pixel run with --direct to verify the CNN replay.")
        original = read_config(first_direct)
        if (replay["source_summary_sha256"] != archive_sha(first_direct)
                or replay["source_fit_lock_sha256"] != archive_sha(first_direct.with_name("fit_lock.json"))
                or replay["source_fit_lock_sha256"] != data["fixed_fit_lock_sha256"]
                or replay["source_evaluator_sha256"] != original["frozen_evaluator_sha256"]
                or original["direct_784d_starts_sha256"] != data["direct_784d_starts_sha256"]
                or original["fit_and_inference_by_seed"] != data["fit_and_inference_by_seed"]
                or set(replay["sample_verification_by_seed"]) != set(lock["by_seed"])):
            raise ValueError("The alternate CNN was scored from different direct-pixel weights, samples, or timing.")
        weights_dir = first_direct.parent / "weights"
    for key, receipt in lock["by_seed"].items():
        if archive_sha(weights_dir / f"group{lock['group']}_seed{key}.pt") != receipt["checkpoint_sha256"]:
            raise ValueError(f"Direct checkpoint changed for seed {key}.")
    assert_replay(data["pca_roundtrip_vs_same_raw_images_by_cloud"],
                  frozen["pca_roundtrip_vs_same_raw_images_by_cloud"], frozen["images_per_cloud"])
    return data, lock


def costs(args, fit, frozen, cnn, residual, direct, direct_path):
    domain = args.dataset_kind
    cluster = read_config(args.archive_root / f"{domain}_confirm_cluster/summary.json")
    cfg = read_config(args.archive_root / f"{domain}_confirm_cpu_global/protocol.json")
    dim, width, depth = (cfg[name] for name in ("components", "width", "depth"))
    seed = str(frozen["seeds"][0])
    compute = fit["by_seed"][seed]["compute"]
    pca = compute["retained_pca_decoder_macs_per_image"]
    local = cluster["timing_batch_and_compute"]["inference_compute"]
    ledger = {}
    for method in ("velocity_m2", "global_m2", "capped_m2"):
        ledger[method] = {"neural_calls": 2, "linear_macs_per_image": 2 * (width * (2 * dim + 1)
                                                                       + (depth - 1) * width**2) + pca}
    ledger["cluster_m2"] = {"neural_calls": 2, "linear_macs_per_image": local["cluster_midpoint_2"]["macs"] + pca}
    affine = local["affine_selected"]["macs"] + pca
    ledger["affine_pca"] = {"neural_calls": 0, "linear_macs_per_image": affine}
    for method in COMPLETION:
        ledger[method] = {"neural_calls": 0, "linear_macs_per_image": affine + compute["added_macs_per_image"][method]}
    timing = {}
    if residual:
        lock, export = residual
        by_seed = export["files"]["audit"]["by_seed"]
        for method in RESIDUAL:
            calls = lock["residual_flow"]["network_calls"][method]
            network = lock["by_seed"][seed]["residual_flow"]["network_macs_per_call"]
            ledger[method] = {"neural_calls": calls, "linear_macs_per_image":
                              ledger["local_gaussian"]["linear_macs_per_image"] + calls * network}
        recent = {key: row["timing"] for key, row in by_seed.items()}
        if all(recent.values()):
            protocol = {(row["batch"], row["repetitions"]) for row in recent.values()}
            if len(protocol) != 1 or set(recent) != set(map(str, frozen["seeds"])):
                raise ValueError("Residual decoder timings do not use one matched workload across seeds.")
            batch, repetitions = next(iter(protocol))
            timing["residual_decoder_only"] = {
                "scope": export["timing_scope"], "threads": lock["residual_flow"]["cpu_threads"],
                "source": str(args.residual_export / "summary.json"), "batch": batch, "repetitions": repetitions,
                "median_seed_ms": {method: median(row["median_decode_ms"][method] for row in recent.values())
                                   for method in ("pca", *COMPLETION, *RESIDUAL)},
                "by_seed": recent,
            }
    if direct:
        route, lock = direct
        receipt = lock["by_seed"][seed]["network"]
        ledger["direct_velocity_m2"] = {"neural_calls": lock["nfe"], "linear_macs_per_image":
                                        receipt["linear_macs_per_image"]}
        points = {}
        for key, row in lock["by_seed"].items():
            control = row.get("matched_pca_control")
            points[key] = {"direct": row["inference"]}
            if control:
                pca_timing = control["same_device_inference"]
                if (control["checkpoint_sha256"] != cnn["flow_weight_sha256"]["velocity"][key]
                        or control["objective"] != "velocity"
                        or any(pca_timing[field] != row["inference"][field] for field in ("batch_size", "repetitions"))):
                    raise ValueError(f"Interleaved pixel/latent timing did not use matched receipts for seed {key}.")
                points[key]["latent_velocity"] = pca_timing
        timing["direct_and_latent_velocity_through_clipped_pixels"] = {
            "scope": route["inference_accounting"], "device": lock["device"], "threads": lock["cpu_threads"],
            "source": str(direct_path), "by_seed": points,
        }
        timing_record = timing["direct_and_latent_velocity_through_clipped_pixels"]
        if all("latent_velocity" in row for row in points.values()):
            paired_times = [(row["direct"]["warmed_seconds_per_batch"],
                             row["latent_velocity"]["warmed_seconds_per_batch"]) for row in points.values()]
            if all(first is not None and second is not None for first, second in paired_times):
                timing_record["median_seed_ms"] = {
                    "direct": 1000 * median(first for first, _ in paired_times),
                    "latent_velocity": 1000 * median(second for _, second in paired_times),
                }
                timing_record["median_seed_direct_over_latent_ratio"] = median(
                    first / second for first, second in paired_times)
    return ledger, timing


def panel(args, suffix, residual_scores, direct_path):
    domain = args.dataset_kind
    folder = args.archive_root / f"{domain}_decoded_features{suffix}"
    frozen_path = folder / "summary.json"
    fit_lock = args.archive_root / f"{domain}_pixel_completion/fit_lock.json"
    frozen, cnn = read_config(frozen_path), read_config(folder / "locked_protocol.json")
    if (frozen["smoke"] or not frozen["cnn_frozen_for_all_arms"] or frozen["seeds"] != cnn["seeds"]
            or not cnn["fit_and_metrics_locked_before_loading_official_test_images"]
            or frozen["frozen_lock_sha256"] != archive_sha(folder / "locked_protocol.json")
            or cnn["image_evaluator_sha256"] != archive_sha(folder / "image_evaluator.pt")):
        raise ValueError("The reference CNN archive is incomplete or changed.")
    completion_path = args.results_root / "pixel_completion" / f"{domain}{suffix}.json"
    completion = evaluated_completion(completion_path, fit_lock, frozen, cnn)
    rows = {alias: frozen["raw_by_seed_and_cloud"]["raw"][name] for name, alias in FEATURES.items()}
    rows.update({method: completion["raw_by_seed_and_cloud"]["raw"][method] for method in COMPLETION})
    residual = None
    if residual_scores:
        residual_lock = args.residual_export / "fit_lock.json"
        lock, export = read_config(residual_lock), read_config(args.residual_export / "summary.json")
        score = evaluated_completion(residual_scores, residual_lock, frozen, cnn)
        if (lock["source_gaussian_fit_lock_sha256"] != archive_sha(fit_lock)
                or export["fit_lock_sha256"] != archive_sha(residual_lock)):
            raise ValueError("The residual velocity used another Gaussian initializer.")
        for method in ("pca", *COMPLETION):
            assert_replay(score["raw_by_seed_and_cloud"]["raw"][method],
                          completion["raw_by_seed_and_cloud"]["raw"][method], frozen["images_per_cloud"])
        rows.update({method: score["raw_by_seed_and_cloud"]["raw"][method] for method in RESIDUAL})
        residual = lock, export
    direct = None
    if direct_path:
        direct = direct_scores(direct_path, frozen_path, frozen, cnn, first_direct=args.direct if suffix else None)
        rows["direct_velocity_m2"] = direct[0]["raw_by_seed_and_cloud"]["raw"]
    weight = bootstrap_weights(len(frozen["seeds"]), frozen["audit_clouds"], args.draws,
                               np.random.default_rng(args.bootstrap_seed))
    matrices = {name: matrix_rows(row, frozen) for name, row in rows.items()}
    ledger, timing = costs(args, read_config(fit_lock), frozen, cnn, residual, direct, direct_path)
    return {
        "cohort": {key: frozen[key] for key in COHORT}, "cnn_seed": cnn["fit"]["seed"],
        "cnn_checkpoint_sha256": cnn["image_evaluator_sha256"],
        "audit_accuracy": frozen["audit_accuracy_by_cloud"]["raw"],
        "source_sha256": {name: archive_sha(path) for name, path in {
            "frozen_image_audit": frozen_path, "gaussian_completion_audit": completion_path,
            "residual_audit": residual_scores, "direct_audit": direct_path,
        }.items() if path is not None},
        "raw_image_scores": {name: {key: summarize(values, weight) for key, values in row.items()}
                             for name, row in matrices.items()},
        "paired_raw_image_differences": {
            f"{left}_minus_{right}": {key: summarize(matrices[left][key] - matrices[right][key], weight)
                                      for key in METRICS}
            for left, right in CONTRASTS if left in matrices and right in matrices
        },
        "compute": ledger, "latency_by_scope": timing,
    }


def run(args):
    if (args.residual_scores or args.residual_scores_second) and args.residual_export is None:
        raise ValueError("Set --residual-export to verify residual fit and timing provenance.")
    first = panel(args, "", args.residual_scores, args.direct)
    second = panel(args, "_second", args.residual_scores_second, args.direct_second)
    if first["cohort"] != second["cohort"] or first["cnn_checkpoint_sha256"] == second["cnn_checkpoint_sha256"]:
        raise ValueError("The alternate-CNN check requires different weights on precisely the same audit clouds.")
    primary = METRICS[:2]
    concordance = {}
    for contrast, left in first["paired_raw_image_differences"].items():
        right = second["paired_raw_image_differences"].get(contrast)
        if right is None:
            continue
        concordance[contrast] = {
            metric: "both lower" if max(left[metric]["ci95"][1], right[metric]["ci95"][1]) < 0
            else "both higher" if min(left[metric]["ci95"][0], right[metric]["ci95"][0]) > 0
            else "no common directional interval" for metric in primary
        }
    return {
        "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed, "primary_metrics": primary,
        "secondary_controls": METRICS[2:], "target": "Same raw official images in both evaluator panels.",
        "uncertainty": "Pointwise crossed seed/cloud intervals. CNNs reuse generated samples and are shown separately. "
                       "A direct pixel model uses independent dimension-specific starts.",
        "compute_scope": "Linear MACs include affine/solver and pixel decode where applicable. Routing, RNG, "
                         "activations, elementwise transforms and clipping are outside this count.",
        "latency_scope": "Each receipt keeps its measured workload. Compare speed only within a common timing scope.",
        "primary_interval_concordance": concordance, "first_cnn": first, "second_cnn": second,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/overnight")
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--direct-second", type=Path)
    parser.add_argument("--residual-export", type=Path)
    parser.add_argument("--residual-scores", type=Path)
    parser.add_argument("--residual-scores-second", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=546721)
    args = parser.parse_args()
    if args.draws < 2 or args.bootstrap_seed < 0:
        parser.error("Use at least two bootstrap draws and a nonnegative seed.")
    write_json(args.output, run(args))
