"""Compare archived matched-time width intervals with a fixed real-cloud tolerance."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import binom

from flow import ROOT, moons, read_config, write_json
from regimes import target_distance


BASE = ROOT / "results" / "overnight"
CPU_ARCHIVE = BASE / "course_cost_moons_002.json"
A6000_ARCHIVE = BASE / "a6000" / "moons_002.json"
OUTPUT = BASE / "width_equivalence" / "summary.json"
REGIME = "moons_002"
SIGMA = 0.02
POINTS = 2048
REAL_PAIR_COUNT = 2048
CALIBRATION_SEED = 786421
MARGIN_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0, 8.0)
ARMS = ("ot16_time_matched", "ot64")
SOLVER = "euler_4"
METRIC = "support_w1_sigma"


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def real_cloud_scale():
    distances = np.empty(REAL_PAIR_COUNT)
    for pair in range(REAL_PAIR_COUNT):
        widths = []
        for side in (0, 1):
            rng = np.random.default_rng([CALIBRATION_SEED, pair, side])
            sample = moons(rng, POINTS, SIGMA)
            widths.append(np.sort(target_distance(sample, "moons") / SIGMA))
        distances[pair] = np.mean(np.abs(widths[0] - widths[1]))

    ordered = np.sort(distances)
    # With a continuous calibration law, the number of observations below its
    # population median is Binomial(n, .5). Order statistics invert that count.
    k = int(binom.ppf(0.025, REAL_PAIR_COUNT, 0.5))
    confidence = binom.cdf(REAL_PAIR_COUNT - k, REAL_PAIR_COUNT, 0.5) - binom.cdf(k - 1, REAL_PAIR_COUNT, 0.5)
    return {
        "seed_sequence": [CALIBRATION_SEED, "pair index", "cloud side"],
        "independent_target_pairs": REAL_PAIR_COUNT,
        "samples_per_cloud": POINTS,
        "mean": float(distances.mean()),
        "median_primary_margin": float(np.median(distances)),
        "median_order_statistic_interval": [float(ordered[k - 1]), float(ordered[-k])],
        "median_interval_coverage_under_continuity": float(confidence),
        "real_pair_w1_quantiles_05_25_75_95": np.quantile(distances, [0.05, 0.25, 0.75, 0.95]).tolist(),
        "per_pair_width_w1_sigma": distances.tolist(),
    }


def checked_archives(cpu_path, a6000_path):
    cpu, gpu = read_config(cpu_path), read_config(a6000_path)
    protocol = cpu["audit_protocol"]
    starts = cpu["audit"]["test_starts_sha256"]
    if (cpu["regime"] != REGIME or gpu["regime"] != REGIME or protocol != gpu["audit_protocol"]
            or starts != gpu["audit"]["test_starts_sha256"] or protocol["points_per_cloud"] != POINTS
            or len(starts) != 64 or not gpu["within_five_percent"]):
        raise ValueError("Expected the same archived thin-moon audit protocol and a matched A6000 training time.")
    condition, = [row for row in protocol["regimes"] if row["name"] == REGIME]
    if condition["target_kind"] != "moons" or condition["sigma"] != SIGMA:
        raise ValueError("The real-cloud calibration distribution differs from the archived target.")
    seeds = condition["training_seeds"]
    if CALIBRATION_SEED in {protocol["seed"], cpu["bootstrap_seed"], gpu["bootstrap_seed"], *seeds}:
        raise ValueError("Use an independent calibration seed sequence.")
    for document in (cpu, gpu):
        for arm, group in zip(ARMS, (16, 64), strict=True):
            fits = [record["identity"] for record in document["fit_receipts"][arm]]
            if [fit["seed"] for fit in fits] != seeds or any(fit["group"] != group for fit in fits):
                raise ValueError("The archived training arm does not match its fit seeds and OT group.")
    original_contrast = cpu["audit"]["ot16_minus_ot64"][ARMS[0]]
    if (gpu["cpu_comparison"]["receipt_sha256"] != file_sha(cpu_path)
            or gpu["cpu_comparison"]["contrast"] != original_contrast):
        raise ValueError("The A6000 receipt cites a different CPU result.")
    return cpu, gpu, {"fit_seeds": seeds, "test_starts_sha256": starts, "audit_seed": protocol["seed"],
                      "audit_clouds": protocol["cloud_counts"]["audit"], "samples_per_cloud": POINTS}


def interval_check(interval, margin):
    lower, upper = interval
    return {"margin": margin,
            "interval_strictly_inside_margin": bool(-margin < lower and upper < margin),
            "negative_gap_at_or_beyond_margin_compatible": bool(lower <= -margin),
            "positive_gap_at_or_beyond_margin_compatible": bool(upper >= margin)}


def compare_archive(document, path, timing, timing_basis, scale):
    matched, reference = ARMS
    fits = document["fit_receipts"]
    comparison = document["audit"]["ot16_minus_ot64"][matched][SOLVER]
    width = comparison[METRIC]
    lower, upper = width["ci95"]
    if not np.isfinite([width["mean"], lower, upper]).all() or lower > upper:
        raise ValueError(f"Invalid archived width contrast in {path}.")
    point_margin = scale["median_primary_margin"]
    lo_margin, hi_margin = scale["median_order_statistic_interval"]
    infimum = max(abs(lower), abs(upper))
    ratio = float(timing[matched] / timing[reference])
    if abs(ratio - 1) > 0.05:
        raise ValueError(f"Training time difference exceeds five percent in {path}.")
    return {
        "archive": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), "archive_sha256": file_sha(path),
        "timing_basis": timing_basis,
        "mean_seconds": {arm: timing[arm] for arm in ARMS},
        "mean_ot16_to_ot64_time_ratio": ratio,
        "updates": {arm: fits[arm][0]["identity"]["updates"] for arm in ARMS},
        "archive_bootstrap_draws": document["bootstrap_draws"], "archive_bootstrap_seed": document["bootstrap_seed"],
        "width_w1_sigma_by_arm": {arm: document["audit"]["means"][arm][SOLVER][METRIC] for arm in ARMS},
        "ot16_minus_ot64_width_w1_sigma": width,
        "ot16_minus_ot64_sw2_context": comparison["sw2"],
        "reference_margin_check": interval_check(width["ci95"], point_margin),
        "reference_margin_calibration_interval_check": {"lower_endpoint": interval_check(width["ci95"], lo_margin),
                                                        "upper_endpoint": interval_check(width["ci95"], hi_margin)},
        "margin_sensitivity": [{"reference_multiple": factor, **interval_check(width["ci95"], factor * point_margin)}
                               for factor in MARGIN_MULTIPLIERS],
        "infimum_symmetric_margin_containing_ci95": infimum,
        "infimum_symmetric_margin_in_reference_units": infimum / point_margin,
        "infimum_margin_multiple_at_calibration_interval_endpoints": [infimum / hi_margin, infimum / lo_margin],
    }


def run(cpu_path, a6000_path):
    # This fixed tolerance is computed independently of any archived model score.
    scale = real_cloud_scale()
    cpu, gpu, audit = checked_archives(cpu_path, a6000_path)
    return {
        "study": "Retrospective practical-tolerance audit of the matched-time thin-moon width contrast at Euler 4.",
        "primary_margin": "One median real-vs-real width W1/sigma for two 2048-point clouds. It calibrates "
                          "the comparison in units of typical finite-cloud variation on this target.",
        "rule": "Ask whether the archived paired 95% interval lies strictly inside the symmetric reference margin. "
                "The infimum is the farther absolute endpoint. Strict containment requires a larger margin.",
        "scope": "The model results were already known when this independently seeded scale was specified. "
                 "The interval check is descriptive. Hardware runs share audit clouds and seed labels and are reported separately.",
        "width_units": "W1 between distributions of Euclidean distances to exact moon support, divided by sigma=.02.",
        "calibration": scale, "audit": audit,
        "CPU": compare_archive(cpu, cpu_path, cpu["audit"]["cpu_seconds_means"], "Process CPU time", scale),
        "A6000": compare_archive(gpu, a6000_path, gpu["mean_training_loop_wall_seconds"],
                                  "Synchronized RTX A6000 training-loop wall time", scale),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, default=CPU_ARCHIVE)
    parser.add_argument("--a6000", type=Path, default=A6000_ARCHIVE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve() in {args.cpu.resolve(), args.a6000.resolve()}:
        parser.error("Choose an output path separate from the archived results.")
    write_json(args.output, run(args.cpu, args.a6000))
