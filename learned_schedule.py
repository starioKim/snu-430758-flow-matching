"""Calibrate low-call numerical schedules with empirical local geometry."""

import argparse
import hashlib
import itertools
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from flow import ROOT, read_config, write_json
from overnight_baselines import open_teacher, save_arrays
from regimes import target_sampler
from train import configure_device, synchronize


class LocalReference:
    """A two-sided local metric based on fresh target anchors and their neighborhoods."""

    def __init__(self, anchors, neighbors=12):
        self.anchors = anchors
        self.tree = cKDTree(anchors)
        distances, indices = self.tree.query(anchors, k=neighbors + 1)
        neighborhood = anchors[indices[:, 1:]]
        centered = neighborhood - neighborhood.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centered, centered) / neighbors
        values, vectors = np.linalg.eigh(covariance)
        normal_scale = np.sqrt(np.maximum(values[:, 0], 0.0))
        lower = max(1e-6, float(np.median(normal_scale)) / 4)
        self.normal_scale = np.maximum(normal_scale, lower)
        self.normals = vectors[:, :, 0]
        radius = distances[:, -1]
        self.radius = np.maximum(radius, max(1e-6, float(np.median(radius)) / 4))

    def features(self, points):
        distance, index = self.tree.query(points)
        normal_component = np.einsum("ij,ij->i", points - self.anchors[index], self.normals[index])
        return np.sort(np.column_stack((distance / self.radius[index],
                                        np.abs(normal_component) / self.normal_scale[index])), axis=0)


@torch.inference_mode()
def solve_plan(model, initial, plan):
    points = initial
    edges, stages = plan
    for left, right, fraction in zip(edges[:-1], edges[1:], stages, strict=True):
        h = right - left
        v0 = model.at(left, points)
        if fraction:
            v1 = model.at(left + h * fraction, points + h * fraction * v0)
            later = 0.5 / fraction
            v0 = (1 - later) * v0 + later * v1
        points = points + h * v0
    return points


def candidate_plans(budget):
    splits = (0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85)
    stages = (0.5, 0.6, 2 / 3, 0.75, 0.85, 1.0)
    if budget == 2:
        yield from (((0.0, t, 1.0), (0, 0)) for t in splits)
        yield from (((0.0, 1.0), (c,)) for c in stages)
    elif budget == 3:
        yield from (((0.0, t, u, 1.0), (0, 0, 0)) for t, u in itertools.combinations(splits, 2))
        for t, c in itertools.product(splits, (0.5, 2 / 3, 1.0)):
            yield (0.0, t, 1.0), (0, c)
            yield (0.0, t, 1.0), (c, 0)
    elif budget == 4:
        yield from (((0.0, t, 1.0), (c, c)) for t, c in itertools.product(splits, stages))
        yield from ((
            tuple(np.linspace(0, 1, 5)**power), (0, 0, 0, 0)
        ) for power in (0.65, 0.8, 1.0, 1.25, 1.6, 2.4))
    else:
        raise ValueError(f"No candidate schedules for {budget} calls.")


def make_calibration(settings, seed, args, device):
    rng = np.random.default_rng(np.random.SeedSequence([seed, args.calibration_seed]))
    sampler = target_sampler(settings["target_kind"])
    noise = settings["data_noise"]
    anchors = sampler(rng, args.anchors, noise)
    reference = LocalReference(anchors)
    centered = anchors - anchors.mean(axis=0)
    spread = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    initial = rng.standard_normal((args.clouds, args.points, 2), dtype=np.float32)
    truth = [sampler(rng, args.points, noise) for _ in range(args.clouds)]
    angles = np.arange(64) * (np.pi / 64)
    directions = np.stack((np.cos(angles), np.sin(angles)))
    projections = [np.sort(cloud @ directions, axis=0) for cloud in truth]
    local = [reference.features(cloud) for cloud in truth]
    return torch.as_tensor(initial, device=device), spread, directions, reference, projections, local


def calibrate(model, packed, budget, allowance):
    initial, spread, directions, reference, projections, local = packed
    rows = []
    for plan in candidate_plans(budget):
        output = solve_plan(model, initial.reshape(-1, 2), plan).cpu().numpy().reshape(tuple(initial.shape))
        global_errors = [np.sqrt(np.mean((np.sort(x @ directions, axis=0) - y)**2))
                         for x, y in zip(output, projections, strict=True)]
        local_errors = [np.mean(np.abs(reference.features(x) - y))
                        for x, y in zip(output, local, strict=True)]
        rows.append({"plan": plan, "sw2": float(np.mean(global_errors)), "local_w1": float(np.mean(local_errors))})
    global_best = min(rows, key=lambda row: row["sw2"])
    cap = global_best["sw2"] + allowance * spread
    local_best = min((row for row in rows if row["sw2"] <= cap), key=lambda row: (row["local_w1"], row["sw2"]))
    return {"global": global_best, "local": local_best}, float(cap), len(rows)


def cycle(args, device):
    for regime in args.regimes:
        directory = args.teachers / regime
        settings = read_config(directory / "config.json")["experiment"]
        starts = args.data / regime / "starts.npz"
        start_hash = hashlib.sha256(starts.read_bytes()).hexdigest()
        with np.load(starts) as loaded:
            splits = {key: torch.as_tensor(loaded[key], dtype=torch.float32, device=device)
                      for key in ("selection", "audit")}
        for group, seed in itertools.product(args.groups, args.seeds):
            model, teacher = open_teacher(directory, group, seed, device)
            started = time.perf_counter()
            packed = make_calibration(settings, seed, args, device)
            setup_seconds = time.perf_counter() - started
            dense = sum(layer.weight.numel() for layer in model if isinstance(layer, torch.nn.Linear))
            for budget in args.budgets:
                started = time.perf_counter()
                chosen, cap, count = calibrate(model, packed, budget, args.allowance)
                calibration_seconds = setup_seconds + time.perf_counter() - started
                for mode, fitted in chosen.items():
                    plan = fitted["plan"]
                    assert sum(2 if c else 1 for c in plan[1]) == budget
                    key = f"schedule_ot{group}_{mode}_{budget}"
                    archive = args.output / key / regime / f"seed{seed}.npz"
                    outputs = {split: solve_plan(model, points.reshape(-1, 2), plan).cpu().numpy().reshape(tuple(points.shape))
                               for split, points in splits.items()}
                    save_arrays(archive, outputs)
                    metadata = {
                        "method": "schedule", "teacher_group": group, "nfe": budget,
                        "sample_calls": {"teacher": budget}, "macs_per_sample": budget * dense,
                        "fit_seconds": teacher["training_seconds"] + calibration_seconds,
                        "calibration_seconds": calibration_seconds, "starts_sha256": start_hash,
                        "calibration": {**fitted, "cap": cap, "candidate_count": count, "clouds": args.clouds,
                                        "points": args.points, "anchors": args.anchors,
                                        "seed": args.calibration_seed, "allowance": args.allowance},
                        "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    }
                    if args.timing_repeats:
                        points = splits["selection"][0]
                        for _ in range(4):
                            solve_plan(model, points, plan)
                        synchronize(device)
                        sample = []
                        for _ in range(args.timing_repeats):
                            began = time.perf_counter()
                            solve_plan(model, points, plan)
                            synchronize(device)
                            sample.append(time.perf_counter() - began)
                        metadata.update(
                            sample_ms_per_batch=float(1000 * np.median(sample)), timing_batch_size=len(points)
                        )
                    write_json(archive.with_suffix(".json"), metadata)
            print(f"Schedule {regime}: OT-{group}, seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/teachers")
    parser.add_argument("--data", type=Path, default=ROOT / "overnight/data")
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/methods")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--regimes", nargs="+", default=["moons_002", "moons_012", "ring8_002", "ring8_012"])
    parser.add_argument("--groups", nargs="+", type=int, default=[16, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 61, 89])
    parser.add_argument("--budgets", nargs="+", choices=(2, 3, 4), type=int, default=[2, 3, 4])
    parser.add_argument("--anchors", type=int, default=2048)
    parser.add_argument("--clouds", type=int, default=4)
    parser.add_argument("--points", type=int, default=1024)
    parser.add_argument("--calibration-seed", type=int, default=712001)
    parser.add_argument("--allowance", type=float, default=0.025)
    parser.add_argument("--timing-repeats", type=int, default=5)
    args = parser.parse_args()
    if args.anchors <= 12 or min(args.clouds, args.points) <= 0 or args.allowance < 0:
        parser.error("Use more than 12 anchors, positive cloud and point counts, and a nonnegative allowance.")
    cycle(args, configure_device(args.device))
