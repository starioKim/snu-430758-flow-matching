"""Equal-budget numerical solvers with a shared start-cloud protocol."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, config_hash, read_config, write_json
from train import Velocity, configure_device, synchronize


# Each row gives the stage location and the coefficients on earlier stages.
TABLEAUX = {
    "euler": (((0, ()),), (1,)),
    "midpoint": (((0, ()), (0.5, (0.5,))), (0, 1)),
    "heun": (((0, ()), (1, (1,))), (0.5, 0.5)),
    "ralston": (((0, ()), (2 / 3, (2 / 3,))), (1 / 4, 3 / 4)),
    "kutta3": (((0, ()), (0.5, (0.5,)), (1, (-1, 2))), (1 / 6, 2 / 3, 1 / 6)),
    "ssprk3": (((0, ()), (1, (1,)), (0.5, (0.25, 0.25))), (1 / 6, 1 / 6, 2 / 3)),
    "rk4": (((0, ()), (0.5, (0.5,)), (0.5, (0, 0.5)), (1, (0, 0, 1))),
            (1 / 6, 1 / 3, 1 / 3, 1 / 6)),
}


def weighted_sum(weights, stages):
    terms = [stage if weight == 1 else weight * stage
             for weight, stage in zip(weights, stages, strict=True) if weight]
    return sum(terms[1:], terms[0])


@torch.inference_mode()
def integrate(model, initial, solver_names, edges):
    points = initial
    for solver, left, right in zip(solver_names, edges[:-1], edges[1:], strict=True):
        step = right - left
        stages = []
        equations, weights = TABLEAUX[solver]
        for fraction, earlier in equations:
            stage_points = points + step * weighted_sum(earlier, stages) if earlier else points
            stages.append(model.at(left + step * fraction, stage_points))
        points = points + step * weighted_sum(weights, stages)
    return points


def schedules(reference_steps):
    for solver, budgets in (
        ("euler", range(1, 9)), ("midpoint", (2, 4, 6, 8)), ("heun", (2, 4, 8)),
        ("ralston", (2, 4)), ("kutta3", (3, 6)), ("ssprk3", (3, 6)),
        ("rk4", (4, 8, 4 * reference_steps)),
    ):
        for nfe in dict.fromkeys(budgets):
            steps = nfe // len(TABLEAUX[solver][0])
            yield f"{solver}_{nfe}", nfe, (solver,) * steps, np.linspace(0, 1, steps + 1).tolist()


def open_teacher(directory, group, seed, device):
    config = read_config(directory / "config.json")
    settings = config["experiment"]
    stem = directory / "runs" / f"group{group}_seed{seed}"
    receipt = read_config(stem.with_suffix(".json"))
    if (receipt["config_hash"], receipt["group"], receipt["seed"]) != (config_hash(config), group, seed):
        raise ValueError(f"Teacher metadata does not match {stem}.")
    checkpoint = stem.with_suffix(".pt")
    receipt["teacher_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    model = Velocity(settings["width"], settings["depth"]).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model, receipt


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def measure(model, points, names, edges, device, repetitions):
    for _ in range(4):
        integrate(model, points, names, edges)
    synchronize(device)
    measurements = []
    for _ in range(repetitions):
        started = time.perf_counter()
        integrate(model, points, names, edges)
        synchronize(device)
        measurements.append(time.perf_counter() - started)
    return float(1000 * np.median(measurements))


def run(args, device):
    settings = [entry for entry in schedules(args.reference_steps)
                if (not args.settings or entry[0] in args.settings)
                and (not args.max_nfe or entry[1] <= args.max_nfe or entry[1] == 4 * args.reference_steps)]
    if args.settings and set(args.settings) != {entry[0] for entry in settings}:
        raise ValueError("Requested settings must appear in the selected budgets and solver schedules.")
    for regime in args.regimes:
        starts = args.data / regime / "starts.npz"
        start_hash = hashlib.sha256(starts.read_bytes()).hexdigest()
        with np.load(starts) as loaded:
            splits = {name: torch.as_tensor(loaded[name], dtype=torch.float32, device=device)
                      for name in ("selection", "audit")}
        sizes = {key: tuple(value.shape) for key, value in splits.items()}
        initial = torch.cat([value.reshape(-1, 2) for value in splits.values()])
        for seed in args.seeds:
            for group in args.groups:
                model, teacher = open_teacher(args.teachers / regime, group, seed, device)
                for setting, nfe, names, edges in settings:
                    identifier = f"fm_{group}_{setting}"
                    archive = args.output / identifier / regime / f"seed{seed}.npz"
                    meta = archive.with_suffix(".json")
                    previous = read_config(meta) if archive.is_file() and meta.is_file() else {}
                    if (previous.get("starts_sha256") == start_hash
                            and previous.get("teacher_sha256") == teacher["teacher_sha256"]):
                        continue
                    samples = torch.cat([
                        integrate(model, points, names, edges)
                        for points in initial.split(args.eval_batch)
                    ]).cpu().numpy()
                    selection_count = int(np.prod(sizes["selection"][:-1]))
                    save_arrays(archive, {
                        "selection": samples[:selection_count].reshape(sizes["selection"]),
                        "audit": samples[selection_count:].reshape(sizes["audit"]),
                    })
                    metadata = {
                        "nfe": nfe,
                        "method": "baseline",
                        "teacher_group": group,
                        "fit_seconds": teacher["training_seconds"],
                        "starts_sha256": start_hash,
                        "teacher_sha256": teacher["teacher_sha256"],
                        "sample_calls": {"teacher": nfe},
                        "macs_per_sample": nfe * sum(layer.weight.numel() for layer in model
                                                    if isinstance(layer, torch.nn.Linear)),
                        "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    }
                    if args.timing_repetitions and nfe <= 8:
                        metadata["sample_ms_per_batch"] = measure(
                            model, splits["selection"][0], names, edges, device, args.timing_repetitions
                        )
                        metadata["timing_batch_size"] = sizes["selection"][1]
                    write_json(meta, metadata)
                print(f"Baseline {regime}: OT-{group}, seed {seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/teachers")
    parser.add_argument("--data", type=Path, default=ROOT / "overnight/data")
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/methods")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--regimes", nargs="+", default=["moons_002", "moons_012", "ring8_002", "ring8_012"])
    parser.add_argument("--groups", nargs="+", type=int, default=[16, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 61, 89])
    parser.add_argument("--reference-steps", type=int, default=128)
    parser.add_argument("--max-nfe", type=int, default=8, help="Maximum finite budget, plus the RK4 reference.")
    parser.add_argument("--settings", nargs="+", help="Sample only named settings such as euler_4 or rk4_512.")
    parser.add_argument("--eval-batch", type=int, default=16_384)
    parser.add_argument("--timing-repetitions", type=int, default=5)
    args = parser.parse_args()
    run(args, configure_device(args.device))
