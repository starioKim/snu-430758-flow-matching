"""Vary a field's sampling clock while preserving its continuous trajectories."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, read_config, write_json
from overnight_baselines import integrate, open_teacher
from overnight_evaluation import bootstrap_weights, cloud_metrics, select_regimes, summarize, targets_for


GROUPS = (16, 64)
AMPLITUDES = (-0.5, 0.0, 0.5)
REGIMES = ("moons_002", "ring8_002")
METRICS = ("endpoint_rmse", "sw2", "support_w1_sigma")
BOOTSTRAP_SEED = 496159
REFERENCE_STEPS = 128
CHECK_PER_CLOUD = 16
CONFIRMATION_POINTS = 2_048
EULER_STEPS = 4


class RetimedField:
    def __init__(self, field, amplitude):
        self.field = field
        self.amplitude = amplitude

    def at(self, time, points):
        angle = math.tau * time
        original_time = time + self.amplitude * math.sin(angle) / math.tau
        speed = 1 + self.amplitude * math.cos(angle)
        return speed * self.field.at(original_time, points)


def load_samples(root, name, group, seed, solver, nfe, start_hash, teacher_hash):
    path = root / "methods" / f"fm_{group}_{solver}" / name / f"seed{seed}.npz"
    receipt = read_config(path.with_suffix(".json"))
    keys = ("method", "teacher_group", "nfe", "starts_sha256", "teacher_sha256")
    if tuple(receipt[key] for key in keys) != ("baseline", group, nfe, start_hash, teacher_hash):
        raise ValueError(f"Archived samples do not match the frozen teacher and starts: {path}")
    with np.load(path) as pack:
        return pack["audit"].astype(np.float64)


def euler_samples(field, initial, batch_size):
    edges = np.linspace(0., 1., EULER_STEPS + 1).tolist()
    return torch.cat([
        integrate(field, points, ("euler",) * EULER_STEPS, edges)
        for points in initial.reshape(-1, 2).split(batch_size)
    ]).numpy().astype(np.float64).reshape(initial.shape)


def sample_scores(samples, reference, target, regime):
    scores = cloud_metrics(samples, target, regime)
    scores["endpoint_rmse"] = np.sqrt(np.mean(np.square(samples - reference).sum(axis=-1), axis=1))
    return {metric: scores[metric] for metric in METRICS}


def comparison(field, initial, reference, archived_euler, target, regime, batch_size):
    results = {}
    replay_errors = {}
    rk4_edges = np.linspace(0., 1., REFERENCE_STEPS + 1).tolist()
    probes = initial[:, :CHECK_PER_CLOUD].reshape(-1, 2)
    for amplitude in AMPLITUDES:
        retimed = RetimedField(field, amplitude)
        key = str(amplitude)
        coarse = euler_samples(retimed, initial, batch_size)
        if amplitude == 0 and not np.allclose(coarse, archived_euler, rtol=1e-5, atol=1e-5):
            raise ValueError("Unwarped Euler did not reproduce the archived samples.")
        fine_probe = integrate(retimed, probes, ("rk4",) * REFERENCE_STEPS, rk4_edges)
        error = fine_probe.numpy() - reference[:, :CHECK_PER_CLOUD].reshape(-1, 2)
        replay_errors[key] = float(np.sqrt(np.mean(np.square(error).sum(axis=-1))))
        if replay_errors[key] > 1e-4:
            raise ValueError(f"128-step RK4 failed the retimed reference check at amplitude {amplitude}.")
        results[key] = sample_scores(coarse, reference, target, regime)
    return results, replay_errors


def audit(root, teachers, regime, draws, batch_size):
    name = regime["name"]
    target = targets_for(root, regime, "audit")
    with np.load(root / "data" / name / "starts.npz") as pack:
        initial = torch.as_tensor(pack["audit"], dtype=torch.float32)
    if initial.shape[1] != CONFIRMATION_POINTS:
        raise ValueError(f"{name} is not the 2,048-point confirmation cohort.")

    rows = {}
    replay_errors = {}
    for group in GROUPS:
        rows[group], replay_errors[group] = [], []
        for seed in regime["training_seeds"]:
            field, receipt = open_teacher(teachers / name, group, seed, torch.device("cpu"))
            provenance = (target["starts_sha256"], receipt["teacher_sha256"])
            reference = load_samples(root, name, group, seed, "rk4_512", 512, *provenance)
            archived_euler = load_samples(root, name, group, seed, "euler_4", 4, *provenance)
            results, errors = comparison(field, initial, reference, archived_euler, target, regime, batch_size)
            rows[group].append(results)
            replay_errors[group].append(errors)
        print(f"Finished {name}, OT-{group}.", flush=True)

    weights = bootstrap_weights(len(regime["training_seeds"]), len(initial), draws,
                                np.random.default_rng(BOOTSTRAP_SEED))
    metrics = {}
    for metric in METRICS:
        paired = {
            group: {str(amplitude): np.stack([row[str(amplitude)][metric] for row in rows[group]])
                    for amplitude in AMPLITUDES}
            for group in GROUPS
        }
        metrics[metric] = {
            "groups": {str(group): {key: summarize(values, weights) for key, values in by_clock.items()}
                       for group, by_clock in paired.items()},
            "retimed_minus_original": {
                str(group): {key: summarize(values - by_clock["0.0"], weights)
                             for key, values in by_clock.items() if key != "0.0"}
                for group, by_clock in paired.items()
            },
            "ot16_minus_ot64_at_same_clock": {
                key: summarize(paired[16][key] - paired[64][key], weights) for key in paired[16]
            },
        }
    return {
        "fit_seeds": regime["training_seeds"],
        "audit_clouds": len(initial),
        "points_per_cloud": initial.shape[1],
        "largest_rk4_endpoint_rmse_vs_original": {
            str(amplitude): max(row[str(amplitude)] for group in GROUPS for row in replay_errors[group])
            for amplitude in AMPLITUDES
        },
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_clock_audit.json")
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=REGIMES)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=4_096)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.draws, args.batch_size, args.threads) <= 0:
        parser.error("--draws, --batch-size and --threads must be positive.")
    torch.set_num_threads(args.threads)
    protocol = read_config(args.root / "index.json")
    write_json(args.out, {
        "clock": "h(t) = t + a sin(2 pi t)/(2 pi)",
        "amplitudes": AMPLITUDES,
        "euler_calls": EULER_STEPS,
        "rk4_check_calls": 4 * REFERENCE_STEPS,
        "rk4_check_points_per_cloud": CHECK_PER_CLOUD,
        "bootstrap_draws": args.draws,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "regimes": {regime["name"]: audit(args.root, args.teachers, regime, args.draws, args.batch_size)
                    for regime in select_regimes(protocol, args.regimes)},
    })


if __name__ == "__main__":
    main()
