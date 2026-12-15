"""Recompute the report's sampling references and key paired intervals."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, resampled, summarize
from regimes import target_distance, target_sampler

RESULTS = ROOT / "results/overnight"
REAL_SEED, PAIRS = 32571019, 256
METRICS = ("sw2", "support_w1_sigma")


def real_reference(info, points, seed):
    sampler = target_sampler(info["target_kind"])
    sigma = info["sigma"]
    angles = np.arange(info["projections"]) * (np.pi / info["projections"])
    directions = np.stack((np.cos(angles), np.sin(angles)))
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(PAIRS):
        a, b = [sampler(rng, points, sigma) for _ in range(2)]
        projected = np.sort(a @ directions, axis=0) - np.sort(b @ directions, axis=0)
        radii = [np.sort(target_distance(x, info["target_kind"]) / sigma) for x in (a, b)]
        rows.append((np.sqrt(np.mean(projected**2)), np.mean(np.abs(radii[0] - radii[1]))))
    return {name: {"mean": float(values.mean()), "median": float(np.median(values)),
                   "central_95pct_of_cloud_pairs": np.quantile(values, [.025, .975]).tolist(),
                   "cloud_pair_scores": values.tolist()}
            for name, values in zip(METRICS, np.asarray(rows).T, strict=True)}


def midpoint_step_comparison(scores, weights):
    """Compare one and two midpoint steps on the same trained fields and starts."""
    two = scores["midpoint_2"]
    four = scores["midpoint_4"]
    rms = "endpoint_rmse_to_rk4_1024"
    width = "true_width_w1_sigma"
    changes = {}
    for metric in (rms, width):
        changes[metric] = (np.asarray(four[metric]["by_seed_and_cloud"])
                           - np.asarray(two[metric]["by_seed_and_cloud"]))
    reversal = (changes[rms].mean(axis=1) < 0) & (changes[width].mean(axis=1) > 0)
    return {
        "arm": "midpoint_width",
        "rms_ratio_two_over_four": two[rms]["mean"] / four[rms]["mean"],
        "width_error_ratio_four_over_two": four[width]["mean"] / two[width]["mean"],
        "seeds_with_lower_rms_and_higher_width_error": int(reversal.sum()),
        "total_seeds": int(reversal.size),
        "four_minus_two": {metric: summarize(values, weights) for metric, values in changes.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "course_report_checks.json")
    args = parser.parse_args()
    source = read_config(RESULTS / "fresh20/coupling.json")
    cohort = source["confirmation"]
    protocol = cohort["protocol"]
    refs, primary = {}, {}
    seed = np.random.SeedSequence(REAL_SEED)
    info = {row["name"]: row for row in protocol["regimes"]}
    names = ("moons_002", "ring8_002")
    for regime, real_seed in zip(names, seed.spawn(len(names)), strict=True):
        refs[regime] = real_reference(info[regime], protocol["points_per_cloud"], real_seed)
        primary[regime] = {}
        for metric in METRICS:
            rows = cohort["regimes"][regime]["scores"][metric]["euler_4"]["per_seed_and_cloud"]
            differences = np.asarray(rows["16"]) - rows["64"]
            weights = bootstrap_weights(*differences.shape, source["bootstrap_draws"],
                                        np.random.default_rng(source["bootstrap_seed"]))
            # Two targets and two metrics form one four-comparison family.
            primary[regime][metric] = {
                "mean": float(differences.mean()),
                "familywise_ci95": np.quantile(resampled(differences, weights), [.00625, .99375]).tolist(),
            }
    ring_rows = cohort["regimes"]["ring8_002"]["scores"]["support_w1_sigma"]["euler_4"]["per_seed_and_cloud"]
    width16, width64 = (np.asarray(ring_rows[group]) for group in ("16", "64"))
    ring_seed_means = width16.mean(axis=1)
    ring_seed_means64 = width64.mean(axis=1)
    paired = width16 - width64
    rng = np.random.default_rng(source["bootstrap_seed"])
    sampled_seeds = rng.integers(paired.shape[0], size=(source["bootstrap_draws"], paired.shape[0]))
    sampled_clouds = rng.integers(paired.shape[1], size=(source["bootstrap_draws"], paired.shape[1]))
    sampled_medians = np.median(paired[sampled_seeds[:, :, None], sampled_clouds[:, None, :]].mean(axis=2), axis=1)
    four_seed_means = np.array([np.mean(ring_seed_means[list(indices)])
                                for indices in combinations(range(len(ring_seed_means)), 4)])

    fixed = read_config(RESULTS / "fresh20/fixed_solver.json")
    reference = read_config(RESULTS / "moon_flow_reference.json")
    scores = reference["scores"]["midpoint_width"]
    rms = "endpoint_rmse_to_rk4_1024"
    rms_change = (np.asarray(scores["midpoint_2"][rms]["by_seed_and_cloud"])
                  - scores["euler_2"][rms]["by_seed_and_cloud"])
    plan = reference["protocol"]
    weights = bootstrap_weights(*rms_change.shape, plan["bootstrap_draws"],
                                np.random.default_rng(plan["bootstrap_seed"]))
    write_json(args.out, {
        "reference_protocol": {"root_seed": REAL_SEED, "independent_cloud_pairs_per_target": PAIRS,
                               "same_metric_config_as_fresh20": protocol},
        "real_vs_real": refs, "four_call_ot16_minus_ot64": primary,
        "four_seed_ring_width": {"source": "OT-16 four-call Euler, all 16 frozen target clouds",
                                 "seed_means": ring_seed_means.tolist(), "subsets": len(four_seed_means),
                                 "central_95pct_of_subsets": np.quantile(four_seed_means, [.025, .975]).tolist(),
                                 "median_of_subsets": float(np.median(four_seed_means))},
        "ring_seed_robustness": {"ot16_seed_means": ring_seed_means.tolist(),
                                 "ot64_seed_means": ring_seed_means64.tolist(),
                                 "seed_ids": info["ring8_002"]["training_seeds"],
                                 "median_ot16": float(np.median(ring_seed_means)),
                                 "median_ot64": float(np.median(ring_seed_means64)),
                                 "median_paired_gap": float(np.median(paired.mean(axis=1))),
                                 "pointwise_ci95_median_gap": np.quantile(sampled_medians, [.025, .975]).tolist(),
                                 "positive_paired_seed_gaps": int(np.count_nonzero(paired.mean(axis=1) > 0))},
        "four_call_midpoint_minus_euler_sw2": fixed["regimes"]["moons_002"]["sw2"]["right_minus_left"],
        "midpoint_step_comparison": midpoint_step_comparison(scores, weights),
        "midpoint_trained_two_call_midpoint_minus_euler_rms": summarize(rms_change, weights),
    })


if __name__ == "__main__":
    main()
