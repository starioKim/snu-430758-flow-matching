"""Compare two four-call Euler discretizations at the same physical times."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from course_clock_audit import (
    AMPLITUDES, BOOTSTRAP_SEED, CONFIRMATION_POINTS, EULER_STEPS, GROUPS, METRICS,
    REFERENCE_STEPS, REGIMES, RetimedField, euler_samples, load_samples, sample_scores,
)
from flow import ROOT, read_config, write_json
from overnight_baselines import integrate, open_teacher
from overnight_evaluation import bootstrap_weights, select_regimes, summarize, targets_for


EULER = ("euler",) * EULER_STEPS
DEVICE = torch.device("cpu")
CLOCKS = {"moons_002": AMPLITUDES, "ring8_002": tuple(sorted({*AMPLITUDES, 0.25}))}
ARMS = ("derivative_steps", "exact_steps")


def schedule(amplitude):
    ticks = np.linspace(0.0, 1.0, EULER_STEPS + 1).tolist()
    edges = [tick + amplitude * math.sin(math.tau * tick) / math.tau for tick in ticks]
    steps = np.diff(edges).tolist()
    if not all(step > 0.0 for step in steps):
        raise ValueError(f"Physical times must increase: {edges}")
    return {
        "physical_evaluation_times": edges[:-1],
        "endpoint_time": edges[-1],
        "exact_steps": steps,
        "derivative_steps": [(1.0 + amplitude * math.cos(math.tau * tick)) / EULER_STEPS
                             for tick in ticks[:-1]],
    }


def grid_samples(field, initial, plan, batch_size):
    edges = [*plan["physical_evaluation_times"], plan["endpoint_time"]]
    return torch.cat([
        integrate(field, points, EULER, edges)
        for points in initial.reshape(-1, 2).split(batch_size)
    ]).numpy().astype(np.float64).reshape(initial.shape)


def contrasts(scores, weights):
    uniform = scores[0.0]["exact_steps"]
    report = {"uniform": {metric: summarize(values, weights) for metric, values in uniform.items()}}
    report["nonuniform"] = {}
    for amplitude, arms in scores.items():
        if amplitude == 0.0:
            continue
        report["nonuniform"][str(amplitude)] = {
            "scores": {arm: {metric: summarize(values, weights) for metric, values in arms[arm].items()}
                       for arm in ARMS},
            "minus_uniform": {
                arm: {metric: summarize(arms[arm][metric] - uniform[metric], weights) for metric in METRICS}
                for arm in ARMS
            },
            "exact_minus_derivative": {
                metric: summarize(arms["exact_steps"][metric] - arms["derivative_steps"][metric], weights)
                for metric in METRICS
            },
        }
    return report


def audit(root, teachers, regime, draws, batch_size):
    name = regime["name"]
    plans = {amplitude: schedule(amplitude) for amplitude in CLOCKS[name]}
    target = targets_for(root, regime, "audit")
    with np.load(root / "data" / name / "starts.npz") as pack:
        initial = torch.as_tensor(pack["audit"], dtype=torch.float32)
    if initial.shape[1] != CONFIRMATION_POINTS:
        raise ValueError(f"{name} is not the 2,048-point confirmation cohort.")
    seeds = regime["training_seeds"]
    weights = bootstrap_weights(len(seeds), len(initial), draws, np.random.default_rng(BOOTSTRAP_SEED))
    groups = {}
    for group in GROUPS:
        rows = {amplitude: {arm: [] for arm in ARMS} for amplitude in plans}
        replay_error = 0.0
        for seed in seeds:
            field, receipt = open_teacher(teachers / name, group, seed, DEVICE)
            hashes = target["starts_sha256"], receipt["teacher_sha256"]
            reference = load_samples(root, name, group, seed, "rk4_512", REFERENCE_STEPS * 4, *hashes)
            archived = load_samples(root, name, group, seed, "euler_4", EULER_STEPS, *hashes)
            for amplitude, plan in plans.items():
                exact = grid_samples(field, initial, plan, batch_size)
                derivative = euler_samples(RetimedField(field, amplitude), initial, batch_size)
                if amplitude == 0.0:
                    if not np.array_equal(exact, derivative) or not np.allclose(
                            exact, archived, rtol=1e-5, atol=1e-5):
                        raise ValueError(f"Uniform schedules did not reproduce {name}, OT-{group}, seed {seed}.")
                    replay_error = max(replay_error, float(np.max(np.abs(exact - archived))))
                for arm, samples in (("exact_steps", exact), ("derivative_steps", derivative)):
                    rows[amplitude][arm].append(sample_scores(samples, reference, target, regime))
        scores = {
            amplitude: {arm: {metric: np.stack([row[metric] for row in values]) for metric in METRICS}
                        for arm, values in arms.items()}
            for amplitude, arms in rows.items()
        }
        groups[str(group)] = {**contrasts(scores, weights), "uniform_archive_max_abs_error": replay_error}
        print(f"Finished {name}, OT-{group}.", flush=True)
    return {"fit_seeds": seeds, "audit_clouds": len(initial), "points_per_cloud": initial.shape[1],
            "starts_sha256": target["starts_sha256"], "schedules": plans, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_clock_grid_check.json")
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=REGIMES)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4_096)
    args = parser.parse_args()
    if min(args.draws, args.batch_size) <= 0:
        parser.error("--draws and --batch-size must be positive.")
    torch.set_num_threads(1)
    protocol = read_config(args.root / "index.json")
    with threadpool_limits(limits=1):
        results = {regime["name"]: audit(args.root, args.teachers, regime, args.draws, args.batch_size)
                   for regime in select_regimes(protocol, args.regimes)}
    write_json(args.out, {
        "clock": "h(t) = t + a sin(2 pi t)/(2 pi)",
        "derivative_steps": "delta_t h'(t_i), applied to v(h(t_i), x_i)",
        "exact_steps": "h(t_{i+1}) - h(t_i), applied to v(h(t_i), x_i)",
        "euler_calls": EULER_STEPS,
        "rk4_reference_calls": REFERENCE_STEPS * 4,
        "bootstrap_draws": args.draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "regimes": results,
    })


if __name__ == "__main__":
    main()
