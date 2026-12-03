"""Select a four-call sampling clock on discovery fields and test it on new fields."""

import argparse
from pathlib import Path

import numpy as np
import torch

from course_clock_audit import (
    METRICS, REFERENCE_STEPS, REGIMES, RetimedField, euler_samples, load_samples, sample_scores,
)
from flow import ROOT, read_config, write_json
from overnight_baselines import integrate, open_teacher
from overnight_evaluation import bootstrap_weights, confirm_index, select_regimes, summarize, targets_for


GROUP = 16
CANDIDATES = (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)
POLICIES = {
    "endpoint": "minimize mean endpoint RMSE to each field's 512-call RK4 reference",
    "distribution": "minimize the larger of mean SW2 and mean width error relative to unwarped Euler",
}
SEED = 534721
DRAWS = 10_000
DEVICE = torch.device("cpu")
BATCH_SIZE = 4_096


def evaluate(root, teachers, regime, split, candidates):
    name = regime["name"]
    target = targets_for(root, regime, split)
    with np.load(root / "data" / name / "starts.npz") as pack:
        initial = torch.as_tensor(pack[split], dtype=torch.float32)
    results = {amplitude: [] for amplitude in candidates}
    reference_edges = np.linspace(0., 1., REFERENCE_STEPS + 1).tolist()
    for seed in regime["training_seeds"]:
        field, receipt = open_teacher(teachers / name, GROUP, seed, DEVICE)
        if split == "selection":
            reference = torch.cat([
                integrate(field, points, ("rk4",) * REFERENCE_STEPS, reference_edges)
                for points in initial.reshape(-1, 2).split(BATCH_SIZE)
            ]).numpy().astype(np.float64).reshape(initial.shape)
        else:
            reference = load_samples(root, name, GROUP, seed, "rk4_512", 4 * REFERENCE_STEPS,
                                     target["starts_sha256"], receipt["teacher_sha256"])
        for amplitude, rows in results.items():
            samples = euler_samples(RetimedField(field, amplitude), initial, BATCH_SIZE)
            rows.append(sample_scores(samples, reference, target, regime))
    return {
        amplitude: {metric: np.stack([row[metric] for row in rows]) for metric in METRICS}
        for amplitude, rows in results.items()
    }


def select_clocks(root, teachers, protocol):
    selected = {}
    for regime in select_regimes(protocol, REGIMES):
        means = {
            amplitude: {metric: float(matrix.mean()) for metric, matrix in metrics.items()}
            for amplitude, metrics in evaluate(root, teachers, regime, "selection", CANDIDATES).items()
        }
        utility = {
            "endpoint": {a: row["endpoint_rmse"] for a, row in means.items()},
            "distribution": {
                a: max(row[metric] / means[0.0][metric] for metric in ("sw2", "support_w1_sigma"))
                for a, row in means.items()
            },
        }
        selected[regime["name"]] = {
            "clock_by_policy": {
                policy: min(costs, key=lambda a: (costs[a], abs(a), a)) for policy, costs in utility.items()
            },
            "selection_means": {str(a): row for a, row in means.items()},
            "selection_scores": {policy: {str(a): cost for a, cost in costs.items()}
                                 for policy, costs in utility.items()},
        }
        print(f"Locked selection for {regime['name']}: {selected[regime['name']]['clock_by_policy']}.", flush=True)
    return {
        "protocol": protocol,
        "selection_rules": POLICIES,
        "candidates": CANDIDATES,
        "regimes": selected,
    }


def audit(root, teachers, protocol, selection):
    confirm_index(selection["protocol"], protocol)
    reports = {}
    for regime in select_regimes(protocol, REGIMES):
        name = regime["name"]
        clock_by_policy = selection["regimes"][name]["clock_by_policy"]
        candidates = sorted({0., *clock_by_policy.values()})
        scores = evaluate(root, teachers, regime, "audit", candidates)
        weights = bootstrap_weights(len(regime["training_seeds"]), protocol["cloud_counts"]["audit"],
                                    DRAWS, np.random.default_rng(SEED))
        reports[name] = {
            "uniform_clock": {metric: summarize(matrix, weights) for metric, matrix in scores[0.].items()},
            "selected": {
                policy: {
                    "amplitude": amplitude,
                    "scores": {m: summarize(scores[amplitude][m], weights) for m in METRICS},
                    "retimed_minus_uniform": {m: summarize(scores[amplitude][m] - scores[0.][m], weights)
                                             for m in METRICS},
                }
                for policy, amplitude in clock_by_policy.items()
            },
        }
        print(f"Finished held-out evaluation for {name}.", flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", type=Path, default=ROOT / "overnight")
    parser.add_argument("--discovery-teachers", type=Path, default=ROOT / "reproduction/overnight/teachers_cpu")
    parser.add_argument("--fresh", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--fresh-teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--selection-lock", type=Path, default=ROOT / "reproduction/overnight/clock_policy_lock.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_clock_policy.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    discovery = read_config(args.discovery / "index.json")
    selection = select_clocks(args.discovery, args.discovery_teachers, discovery)
    write_json(args.selection_lock, selection)
    fresh = read_config(args.fresh / "index.json")
    write_json(args.out, {
        "ot_group": GROUP,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "selection": selection,
        "confirmation_protocol": fresh,
        "confirmation": audit(args.fresh, args.fresh_teachers, fresh, read_config(args.selection_lock)),
    })


if __name__ == "__main__":
    main()
