"""Measure learned-flow trajectory geometry on the frozen fresh20 starts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from coupling_solver_audit import GROUPS
from flow import ROOT, read_config, write_json
from overnight_baselines import open_teacher
from overnight_evaluation import bootstrap_weights, select_regimes, summarize
from train import solve


THIN = ("moons_002", "ring8_002")
PAIRS = ((16, 64), (1, 16), (1, 64))
FILE_ROOT = ROOT / "results/overnight"
MAIN_STEPS = 128
REFINEMENTS = (64, 256)
METRICS = ("timed_chord_rmse", "normal_chord_rmse", "parallel_chord_rmse", "relative_path_length_excess")


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def array_digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def geometry(path):
    path = path.astype(np.float64)
    if not np.isfinite(path).all():
        raise ValueError("A trajectory contains a nonfinite point.")
    chord = path[-1] - path[0]
    chord_length = np.linalg.norm(chord, axis=-1)
    length = np.linalg.norm(np.diff(path, axis=0), axis=-1).sum(axis=0)
    unit = np.divide(chord, chord_length[:, None], out=np.zeros_like(chord), where=chord_length[:, None] > 1e-8)
    unit[chord_length <= 1e-8, 0] = 1.0
    time = np.linspace(0, 1, len(path))[:, None, None]
    difference = path - (path[0] + time * chord)
    parallel = (difference * unit).sum(axis=-1)
    normal = difference[..., 0] * unit[:, 1] - difference[..., 1] * unit[:, 0]
    panels = len(path) - 1
    # Chord deviation is zero at both endpoints, so interior sums give the trapezoid rule.
    parallel_squared = (parallel[1:-1] ** 2).sum(axis=0) / panels
    normal_squared = (normal[1:-1] ** 2).sum(axis=0) / panels
    excess = np.divide(length - chord_length, length, out=np.zeros_like(length), where=length > 1e-8)
    return {
        "timed_chord_rmse": parallel_squared + normal_squared,
        "normal_chord_rmse": normal_squared,
        "parallel_chord_rmse": parallel_squared,
        "relative_path_length_excess": excess.clip(0, 1),
    }, chord_length <= 1e-8


def in_clouds(lengths, clouds, points, prefix):
    report = {}
    for metric, point_values in lengths.items():
        scores = point_values.reshape(clouds, points)[:, :prefix].mean(axis=1)
        report[metric] = scores if metric == "relative_path_length_excess" else np.sqrt(scores)
    return report


def integrate_path(model, starts, steps):
    initial = torch.from_numpy(np.ascontiguousarray(starts.reshape(-1, 2), dtype=np.float32))
    _, paths, _ = solve(model, initial, "rk4", steps, trajectory_points=len(initial))
    return paths


def verify_endpoint(args, regime, group, seed, path, starts_sha, teacher_sha, points):
    name = regime["name"]
    archive = args.fresh_root / "methods" / f"fm_{group}_rk4_512" / name / f"seed{seed}.npz"
    receipt = read_config(archive.with_suffix(".json"))
    observed = receipt["starts_sha256"], receipt["teacher_sha256"], receipt["teacher_group"], receipt["nfe"]
    if observed != (starts_sha, teacher_sha, group, 512) or receipt["method"] != "baseline":
        raise ValueError(f"Reference endpoint receipt differs for {name}, OT-{group}, seed {seed}.")
    with np.load(archive, allow_pickle=False) as pack:
        target = pack["audit"][:, :points].reshape(-1, 2)
    result = path[-1]
    if not np.allclose(result, target, atol=3e-5, rtol=1e-5):
        raise ValueError(f"Replayed endpoints differ from the confirmed RK4 reference in {archive}.")
    return float(np.max(np.abs(result - target)))


def group_records(args, regime, group, starts, starts_sha):
    clouds, points = starts.shape[:2]
    prefix = args.points_per_cloud[0]
    scores = {size: {metric: [] for metric in METRICS} for size in args.points_per_cloud}
    refinement = {steps: {metric: [] for metric in (*METRICS, "trajectory_rmse_to_main_same_times", "endpoint_rmse_to_main")}
                  for steps in REFINEMENTS}
    hashes, endpoint_errors = {}, {}
    tiny = 0
    for seed in regime["training_seeds"]:
        model, receipt = open_teacher(args.teachers / regime["name"], group, seed, torch.device("cpu"))
        sha = receipt["teacher_sha256"]
        hashes[str(seed)] = sha
        main = integrate_path(model, starts, MAIN_STEPS)
        endpoint_errors[str(seed)] = verify_endpoint(args, regime, group, seed, main, starts_sha, sha, points)
        metrics, flat_chords = geometry(main)
        tiny += int(flat_chords.sum())
        for size, columns in scores.items():
            for name, values in in_clouds(metrics, clouds, points, size).items():
                columns[name].append(values)
        main_prefix = main.reshape(len(main), clouds, points, 2)[:, :, :prefix].reshape(len(main), -1, 2)
        for steps, columns in refinement.items():
            alternative = integrate_path(model, starts[:, :prefix], steps)
            measured = in_clouds(geometry(alternative)[0], clouds, prefix, prefix)
            for name, values in measured.items():
                columns[name].append(values - scores[prefix][name][-1])
            matched_grid = min(steps, MAIN_STEPS)
            remainder = alternative[::steps // matched_grid] - main_prefix[::MAIN_STEPS // matched_grid]
            distance_squared = np.sum(remainder.astype(np.float64)**2, axis=-1).reshape(len(remainder), clouds, prefix)
            columns["trajectory_rmse_to_main_same_times"].append(np.sqrt(distance_squared.mean(axis=(0, 2))))
            columns["endpoint_rmse_to_main"].append(np.sqrt(distance_squared[-1].mean(axis=1)))
    stats = {size: {key: np.stack(rows) for key, rows in value.items()} for size, value in scores.items()}
    errors = {steps: {key: np.stack(rows) for key, rows in values.items()} for steps, values in refinement.items()}
    return stats, errors, {"teacher_sha256": hashes, "archived_rk4_endpoint_max_abs_difference": endpoint_errors,
                           "near_zero_length_chords": tiny}


def report_size(groups, size, weights, include_raw):
    results = {}
    for name in METRICS:
        data = {group: groups[group][size][name] for group in GROUPS}
        contrasts = {}
        for left, right in PAIRS:
            delta = data[left] - data[right]
            contrasts[f"ot{left}_minus_ot{right}"] = {
                **summarize(delta, weights),
                "seed_means_positive": int(np.sum(delta.mean(axis=1) > 0)),
                "cells_positive": int(np.sum(delta > 0)),
            }
        results[name] = {"groups": {group: summarize(data[group], weights) for group in GROUPS},
                         "paired_contrasts": contrasts}
        if include_raw:
            results[name]["per_seed_and_cloud"] = {group: data[group].tolist() for group in GROUPS}
    return results


def audit_regime(args, protocol, regime):
    name = regime["name"]
    starts_path = args.fresh_root / "data" / name / "starts.npz"
    starts_sha = file_digest(starts_path)
    largest = args.points_per_cloud[-1]
    with np.load(starts_path, allow_pickle=False) as sources:
        array = sources["audit"]
        if array.shape != (protocol["cloud_counts"]["audit"], protocol["points_per_cloud"], 2):
            raise ValueError(f"Mismatched archived audit starts for {name}.")
        if largest > array.shape[1]:
            raise ValueError(f"Requested more points than the frozen {name} audit cloud contains.")
        starts = np.ascontiguousarray(array[:, :largest])
    weights = bootstrap_weights(len(regime["training_seeds"]), len(starts), args.draws,
                               np.random.default_rng(args.bootstrap_seed))
    groups, errors, receipts = {}, {}, {}
    for group in GROUPS:
        groups[group], errors[group], receipts[group] = group_records(args, regime, group, starts, starts_sha)
        print(f"{name} OT-{group}: {len(regime['training_seeds'])} teachers and RK4 endpoints verified.", flush=True)
    sensitivity = {size: report_size(groups, size, weights, size == largest) for size in args.points_per_cloud}
    refine_stats = {
        steps: {group: {name: {**summarize(values, weights), "max_abs_seed_cloud_value": float(np.abs(values).max())}
                        for name, values in errors[group][steps].items()} for group in GROUPS}
        for steps in REFINEMENTS
    }
    main = sensitivity[largest]
    print(f"{name} main means: " + ", ".join(
        f"{metric}={tuple(round(main[metric]['groups'][group]['mean'], 6) for group in GROUPS)}"
        for metric in METRICS
    ), flush=True)
    return {
        "seeds": regime["training_seeds"], "target_noise_std": regime["sigma"], "clouds": len(starts),
        "raw_points_per_archived_cloud": protocol["points_per_cloud"], "starts_archive_sha256": starts_sha,
        "prefix_starts_sha256": {size: array_digest(np.ascontiguousarray(starts[:, :size]))
                                 for size in args.points_per_cloud},
        "main_points_per_cloud": largest, "trajectory_geometry_by_prefix": sensitivity,
        "integrator_refinement_by_rk4_steps": refine_stats, "replay_receipts": receipts,
    }


def run(args):
    protocol = read_config(args.fresh_root / "index.json")
    frozen = read_config(args.coupling_archive)["confirmation"]["protocol"]
    if frozen != protocol:
        raise ValueError("Trajectory starts and coupling table use different frozen confirmation protocols.")
    comparisons = {regime["name"]: audit_regime(args, protocol, regime)
                   for regime in select_regimes(protocol, args.regimes)}
    return {
        "cohort_receipt_sha256": file_digest(args.coupling_archive),
        "bootstrap_seed": args.bootstrap_seed, "bootstrap_draws": args.draws,
        "main_rk4_steps": MAIN_STEPS, "refinement_prefix_points": args.points_per_cloud[0],
        "precision": {"integration": "float32", "geometry": "float64", "torch": torch.__version__,
                      "cpu_threads": args.threads, "replay_atol": 3e-5, "replay_rtol": 1e-5},
        "sampling": "Same ordered prefix in each of the 16 archived Gaussian audit clouds across all teachers. "
                    "No oracle support or target images are read. Intervals pair and resample seeds and clouds.",
        "metrics": {
            "timed_chord_rmse": "Euclidean RMS distance to the chord point at the same normalized time.",
            "normal_chord_rmse": "RMS perpendicular distance to the infinite endpoint line.",
            "parallel_chord_rmse": "RMS displacement on that line from uniform progress between endpoints.",
            "relative_path_length_excess": "Mean 1 minus endpoint displacement divided by path length, "
                                           "using the path polyline at the stated RK4 step count.",
        },
        "refinement": "Geometry values are alternate-minus-main on the same smallest prefix. "
                      "Trajectory discrepancies compare the two integrated paths at their common time grid. "
                      "Each geometry metric is calculated on the native grid of the corresponding solve.",
        "scope": "Normal deviation and path length measure geometric straightness. Parallel deviation captures "
                 "nonuniform progress along the endpoint line. Different couplings produce different learned "
                 "fields, so these diagnostics do not by themselves establish what causes finite-step error.",
        "regimes": comparisons,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--coupling-archive", type=Path, default=FILE_ROOT / "fresh20/coupling.json")
    parser.add_argument("--output", type=Path, default=FILE_ROOT / "course_trajectory_audit.json")
    parser.add_argument("--regimes", choices=THIN, nargs="+", default=list(THIN))
    parser.add_argument("--points-per-cloud", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=471332)
    args = parser.parse_args()
    if (args.draws < 2 or args.bootstrap_seed < 0 or args.threads < 1 or min(args.points_per_cloud) < 2
            or sorted(set(args.points_per_cloud)) != args.points_per_cloud):
        parser.error("Use at least two draws and increasing positive distinct cloud prefixes.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        write_json(args.output, run(args))
