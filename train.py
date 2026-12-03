"""Train and evaluate paired conditional flow-matching models."""

import argparse
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, assignment, config_hash, read_config, write_json
from regimes import target_sampler


class Velocity(nn.Sequential):
    def __init__(self, width, depth):
        layers = []
        inputs = 3
        for _ in range(depth):
            layers.extend((nn.Linear(inputs, width), nn.SiLU()))
            inputs = width
        super().__init__(*layers, nn.Linear(inputs, 2))

    def at(self, time_value, points):
        times = points.new_full((len(points), 1), time_value)
        return self(torch.cat((points, times), dim=1))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit(settings, seed, group, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Velocity(settings["width"], settings["depth"]).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(settings["ema_decay"]))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["learning_rate"], fused=device.type == "cuda"
    )
    updates = settings["updates"]
    batch = settings["optimizer_batch"]
    sample_target = target_sampler(settings.get("target_kind", "moons"))
    losses = []
    assignment_seconds = 0.0
    synchronize(device)
    started = time.perf_counter()
    for update in range(updates):
        source = rng.standard_normal((batch, 2), dtype=np.float32)
        target = sample_target(rng, batch, settings["data_noise"]).astype(np.float32)
        times = rng.random((batch, 1), dtype=np.float32)
        if group > 1:
            before = time.perf_counter()
            target = target[assignment(source, target, group)]
            assignment_seconds += time.perf_counter() - before
        delta = target - source
        inputs = np.column_stack((source + times * delta, times))
        x = torch.from_numpy(inputs).to(device)
        labels = torch.from_numpy(delta).to(device)
        progress = update / max(updates - 1, 1)
        weight = (1.0 + math.cos(math.pi * progress)) / 2
        floor = settings["final_learning_rate"]
        optimizer.param_groups[0]["lr"] = floor + weight * (settings["learning_rate"] - floor)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - labels).square().mean()
        loss.backward()
        optimizer.step()
        ema.update_parameters(model)
        if (update + 1) % 250 == 0 or update + 1 == updates:
            losses.append(float(loss.detach()))
    synchronize(device)
    return ema.module.eval(), {
        "training_seconds": time.perf_counter() - started,
        "assignment_seconds": assignment_seconds,
        "loss_at_intervals": losses,
    }


@torch.inference_mode()
def solve(model, initial, method, steps, trajectory_points=0, device_output=False):
    points = initial
    step_size = 1.0 / steps
    path, velocity = [], []
    for step in range(steps):
        t = step / steps
        v0 = model.at(t, points)
        if trajectory_points:
            path.append(points[:trajectory_points].clone())
            velocity.append(v0[:trajectory_points].clone())
        if method == "euler":
            update = v0
        elif method == "midpoint":
            update = model.at(t + step_size / 2, points + step_size * v0 / 2)
        elif method == "rk4":
            v1 = model.at(t + step_size / 2, points + step_size * v0 / 2)
            v2 = model.at(t + step_size / 2, points + step_size * v1 / 2)
            v3 = model.at(t + step_size, points + step_size * v2)
            update = (v0 + 2 * v1 + 2 * v2 + v3) / 6
        else:
            raise ValueError(f"Unexpected solver {method!r}")
        points = points + step_size * update
    if trajectory_points:
        path.append(points[:trajectory_points])
        velocity.append(model.at(1.0, points[:trajectory_points]))
        return points.cpu().numpy(), torch.stack(path).cpu().numpy(), torch.stack(velocity).cpu().numpy()
    return points if device_output else points.cpu().numpy()


def evaluation_inputs(settings, device, seed=None):
    rng = np.random.default_rng(settings["evaluation_seed"] if seed is None else seed)
    count = settings["evaluation_points"]
    noise = settings["data_noise"]
    sample_target = target_sampler(settings.get("target_kind", "moons"))
    initial = rng.standard_normal((count, 2), dtype=np.float32)
    angles = np.pi * np.arange(settings["projection_count"]) / settings["projection_count"]
    return torch.from_numpy(initial).to(device), {
        "initial": initial,
        "target": sample_target(rng, count, noise),
        "independent_target": sample_target(rng, count, noise),
        "directions": np.stack((np.cos(angles), np.sin(angles))),
    }


def evaluate_model(model, initial, settings):
    saved = {}
    for method, cost in (("euler", 1), ("midpoint", 2)):
        for nfe in settings[f"{method}_nfe"]:
            saved[f"{method}_{nfe}"] = solve(model, initial, method, nfe // cost)
    steps = settings["reference_steps"]
    saved["rk4_coarse"] = solve(model, initial, "rk4", steps)
    saved["reference"], saved["paths"], saved["velocities"] = solve(
        model, initial, "rk4", 2 * steps, settings["trajectory_points"]
    )
    if "audit_seed" in settings:
        for key, values in list(saved.items()):
            if key not in ("paths", "velocities"):
                saved[key], saved[f"audit_{key}"] = np.split(values, 2)
    return saved


def run(config, output, device, save_weights=False):
    settings = config["experiment"]
    if "audit_seed" in settings and settings["audit_seed"] == settings["evaluation_seed"]:
        raise ValueError("Selection and audit seeds must differ.")
    results = output / "runs"
    results.mkdir(parents=True, exist_ok=True)
    fingerprint = config_hash(config)
    environment_path = output / "training_environment.json"
    environment = {
        "config_hash": fingerprint,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cuda": torch.version.cuda if device.type == "cuda" else None,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    if environment_path.exists():
        previous = read_config(environment_path)
        keys = environment.keys() - {"slurm_job"}
        if any(previous.get(key) != environment[key] for key in keys):
            raise ValueError("Result directory belongs to a different configuration or environment. Use --output.")
    else:
        write_json(environment_path, environment)
    initial, evaluation = evaluation_inputs(settings, device)
    np.savez_compressed(output / "evaluation.npz", **evaluation)
    if "audit_seed" in settings:
        audit_initial, audit = evaluation_inputs(settings, device, settings["audit_seed"])
        np.savez_compressed(output / "audit_evaluation.npz", **audit)
        initial = torch.cat((initial, audit_initial), dim=0)
    for seed in settings["seeds"]:
        for group in settings["group_sizes"]:
            stem = f"group{group}_seed{seed}"
            archive = results / f"{stem}.npz"
            metadata = results / f"{stem}.json"
            weights = results / f"{stem}.pt"
            if (archive.exists() and metadata.exists()
                    and read_config(metadata)["config_hash"] == fingerprint
                    and (not save_weights or weights.exists())):
                print(f"Reusing {stem}", flush=True)
                continue
            print(f"Training {stem} on {device}", flush=True)
            model, stats = fit(settings, seed, group, device)
            start = time.perf_counter()
            saved = evaluate_model(model, initial, settings)
            temporary = archive.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **saved)
            temporary.replace(archive)
            if save_weights:
                temporary_weights = weights.with_suffix(".tmp.pt")
                torch.save({name: value.cpu() for name, value in model.state_dict().items()}, temporary_weights)
                temporary_weights.replace(weights)
            stats.update(
                config_hash=fingerprint,
                group=group,
                seed=seed,
                evaluation_seconds=time.perf_counter() - start,
            )
            write_json(metadata, stats)
            print(
                f"Finished {stem} in {stats['training_seconds']:.1f}s + "
                f"{stats['evaluation_seconds']:.1f}s evaluation",
                flush=True,
            )


def configure_device(name):
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use a GPU allocation or select --device cpu.")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    return torch.device(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--save-weights", action="store_true", help="Save EMA weights for timed inference.")
    args = parser.parse_args()
    try:
        device = configure_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    run(read_config(args.config), args.output, device, args.save_weights)
