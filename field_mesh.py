"""Allocate fixed solver calls using trajectory curvature of the learned field."""

import argparse
import hashlib
import itertools
import os
import time
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, write_json
from overnight_baselines import integrate, measure, open_teacher, save_arrays
from train import configure_device, solve, synchronize


def kinematics(model, points, instant):
    """Differentiate every point independently through a pointwise MLP."""
    state = torch.cat((points, points.new_full((len(points), 1), instant)), dim=1).requires_grad_(True)
    velocity = model(state)
    jacobian = torch.stack(tuple(
        torch.autograd.grad(velocity[:, axis].sum(), state, retain_graph=axis == 0)[0]
        for axis in range(2)
    ), dim=1)
    spatial = jacobian[:, :, :2]
    acceleration = (spatial @ velocity.detach()[:, :, None]).squeeze(-1) + jacobian[:, :, 2]
    direction = velocity.detach() / velocity.detach().norm(dim=1, keepdim=True).clamp_min(1e-6)
    normal = acceleration - (acceleration * direction).sum(1, keepdim=True) * direction
    compression = -torch.linalg.eigvalsh((spatial + spatial.transpose(1, 2)) / 2)[:, 0]
    return {
        "total_acceleration": float(acceleration.norm(dim=1).median()),
        "normal_acceleration": float(normal.norm(dim=1).median()),
        "compression_p90": float(compression.quantile(0.90).clamp_min(0)),
    }


def probe(model, seed, count, device):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 617229]))
    initial = torch.as_tensor(rng.standard_normal((count, 2), dtype=np.float32), device=device)
    _, path, _ = solve(model, initial, "rk4", steps=128, trajectory_points=count)
    instants = np.linspace(0, 1, 33)
    states = torch.as_tensor(path[::4], device=device)
    values = [kinematics(model, point, float(t)) for point, t in zip(states, instants, strict=True)]
    return instants, {metric: [row[metric] for row in values] for metric in values[0]}


def allocate(times, acceleration, steps):
    # Minimizing a summed Euler local error model gives a mesh density
    # proportional to the square root of the acceleration magnitude.
    density = np.sqrt(np.maximum(acceleration, 0))
    density = density + max(1e-8, 0.25 * density.mean())
    cumulative = np.r_[0.0, np.cumsum(np.diff(times) * (density[1:] + density[:-1]) / 2)]
    return np.interp(np.linspace(0, 1, steps + 1), cumulative / cumulative[-1], times).tolist()


def run(args, device):
    for regime in args.regimes:
        starts = args.data / regime / "starts.npz"
        start_hash = hashlib.sha256(starts.read_bytes()).hexdigest()
        with np.load(starts) as pack:
            samples = {key: torch.as_tensor(pack[key], dtype=torch.float32, device=device)
                       for key in ("selection", "audit")}
        for group, seed in itertools.product(args.groups, args.seeds):
            model, teacher = open_teacher(args.teachers / regime, group, seed, device)
            started = time.perf_counter()
            times, diagnostics = probe(model, seed, args.probe_points, device)
            synchronize(device)
            probe_seconds = time.perf_counter() - started
            dense = sum(layer.weight.numel() for layer in model if isinstance(layer, torch.nn.Linear))
            for policy, feature in (("total", "total_acceleration"), ("normal", "normal_acceleration")):
                for budget in args.budgets:
                    edges = allocate(times, diagnostics[feature], budget)
                    names = ("euler",) * budget
                    outputs = {
                        split: integrate(model, points.reshape(-1, 2), names, edges).cpu().numpy().reshape(tuple(points.shape))
                        for split, points in samples.items()
                    }
                    key = f"mesh_ot{group}_{policy}_{budget}"
                    path = args.output / key / regime / f"seed{seed}.npz"
                    save_arrays(path, outputs)
                    row = {
                        "method": "mesh", "teacher_group": group, "nfe": budget,
                        "sample_calls": {"teacher": budget}, "macs_per_sample": budget * dense,
                        "fit_seconds": teacher["training_seconds"] + probe_seconds, "probe_seconds": probe_seconds,
                        "starts_sha256": start_hash, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                        "mesh": edges, "probe_times": times.tolist(), "kinematics": diagnostics,
                        "probe_points": args.probe_points,
                    }
                    if args.timing_repeats:
                        batch = samples["selection"][0]
                        row.update(sample_ms_per_batch=measure(model, batch, names, edges, device, args.timing_repeats),
                                   timing_batch_size=len(batch))
                    write_json(path.with_suffix(".json"), row)
            print(f"Field probe {regime}: OT-{group}, seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/teachers")
    parser.add_argument("--data", type=Path, default=ROOT / "overnight/data")
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/methods")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--regimes", nargs="+", default=["moons_002", "moons_012", "ring8_002", "ring8_012"])
    parser.add_argument("--groups", nargs="+", type=int, default=[16, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 61, 89])
    parser.add_argument("--budgets", nargs="+", type=int, choices=(2, 3, 4, 8), default=[2, 3, 4, 8])
    parser.add_argument("--probe-points", type=int, default=256)
    parser.add_argument("--timing-repeats", type=int, default=5)
    args = parser.parse_args()
    if args.probe_points < 2:
        parser.error("Use at least two points for the probe.")
    run(args, configure_device(args.device))
