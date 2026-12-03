"""Resolve four-call Euler endpoint error into step defects and their feedback."""

import argparse
from pathlib import Path

import numpy as np
import torch

from course_clock_audit import EULER_STEPS, GROUPS, REGIMES, REFERENCE_STEPS, load_samples
from course_trajectory_audit import integrate_path
from flow import ROOT, read_config, write_json
from overnight_baselines import open_teacher
from overnight_evaluation import bootstrap_weights, select_regimes, summarize
from surrogate_support_audit import file_sha


POINTS = 256
SEED = 632729
DRAWS = 10_000


@torch.inference_mode()
def decompose(field, path):
    """Return per-start squared terms with parallel/perpendicular chord coordinates."""
    points = torch.from_numpy(path[0].copy())
    defects, reactions = [], []
    step_size = 1 / EULER_STEPS
    for i in range(EULER_STEPS):
        step = step_size * field.at(i * step_size, points)
        precise = step_size * field.at(i * step_size, torch.from_numpy(path[i].copy()))
        defects.append(precise.numpy().astype(np.float64) - np.diff(path[i:i + 2], axis=0)[0])
        reactions.append((step - precise).numpy().astype(np.float64))
        points = points + step

    chord = path[-1].astype(np.float64) - path[0]
    chord_norm = np.linalg.norm(chord, axis=-1, keepdims=True)
    if np.any(chord_norm < 1e-8):
        raise ValueError("A trajectory has no stable chord direction.")
    chord_unit = chord / chord_norm
    defect = np.sum(defects, axis=0)
    reaction = np.sum(reactions, axis=0)
    endpoint = points.numpy().astype(np.float64) - path[-1]
    parallel = (defect * chord_unit).sum(axis=-1)
    transverse = defect[:, 0] * chord_unit[:, 1] - defect[:, 1] * chord_unit[:, 0]
    closure = np.abs(defect + reaction - endpoint).max()
    return points.numpy(), {
        "squared_error": np.square(endpoint).sum(axis=-1),
        "squared_parallel_defects": np.square(parallel),
        "squared_transverse_defects": np.square(transverse),
        "squared_feedback": np.square(reaction).sum(axis=-1),
        "defect_feedback_interaction": 2 * (defect * reaction).sum(axis=-1),
    }, float(closure)


def audit(args, regime):
    name = regime["name"]
    starts_path = args.root / "data" / name / "starts.npz"
    starts_sha256 = file_sha(starts_path)
    with np.load(starts_path) as pack:
        starts = pack["audit"][:, :POINTS]
    axes = len(regime["training_seeds"]), len(starts)
    weights = bootstrap_weights(*axes, DRAWS, np.random.default_rng(SEED))
    groups = {}
    max_closure, max_replay = 0., 0.
    for group in GROUPS:
        rows = []
        for seed in regime["training_seeds"]:
            teacher, receipt = open_teacher(args.teachers / name, group, seed, torch.device("cpu"))
            trajectory = integrate_path(teacher, starts, REFERENCE_STEPS)
            fine = trajectory[::REFERENCE_STEPS // EULER_STEPS]
            euler, terms, residual = decompose(teacher, fine)
            for solver, nfe, values in (("rk4_512", 512, fine[-1]), ("euler_4", 4, euler)):
                archived = load_samples(args.root, name, group, seed, solver, nfe, starts_sha256,
                                        receipt["teacher_sha256"])[:, :POINTS]
                error = np.abs(archived - values.reshape(starts.shape)).max()
                max_replay = max(max_replay, float(error))
            max_closure = max(max_closure, residual)
            rows.append({key: value.reshape(starts.shape[:-1]).mean(axis=1) for key, value in terms.items()})
        groups[group] = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
        print(f"Resolved endpoint error for {name}, OT-{group}.", flush=True)
    if max_replay > 2e-5 or max_closure > 2e-5:
        raise ValueError(f"Archived paths or the step identity failed for {name}.")
    return {
        "test_starts_sha256": starts_sha256,
        "max_archive_endpoint_coordinate_delta": max_replay,
        "max_decomposition_coordinate_residual": max_closure,
        "per_group": {str(g): {m: summarize(values, weights) for m, values in row.items()}
                      for g, row in groups.items()},
        "ot16_minus_ot64": {m: summarize(values - groups[64][m], weights)
                            for m, values in groups[16].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/fresh20_teachers")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_defect_audit.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = read_config(args.root / "index.json")
    write_json(args.out, {
        "protocol": protocol,
        "bootstrap_seed": SEED,
        "bootstrap_draws": DRAWS,
        "audit_points_per_cloud": POINTS,
        "identity": "Euler endpoint minus RK4 endpoint equals the sum of Euler step defects along "
                    "the RK4 path plus the difference from evaluating Euler at its own off-path states.",
        "squared_identity": "Mean square endpoint error equals the sum of squared parallel and transverse "
                            "cumulative defects, squared feedback, and twice the defect-feedback inner product.",
        "regimes": {regime["name"]: audit(args, regime) for regime in select_regimes(protocol, REGIMES)},
    })


if __name__ == "__main__":
    main()
