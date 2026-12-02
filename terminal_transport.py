"""Train one-evaluation terminal corrections using only fresh empirical samples."""

import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, assignment, config_hash, read_config, write_json
from regimes import regime_configs, target_sampler
from train import Velocity, configure_device, solve, synchronize


BASE_STEPS = {"euler_2": ("euler", 2), "midpoint_2": ("midpoint", 1)}
OBJECTIVES = ("distill", "empirical_ot", "denoise")
DEFAULT_STRENGTHS = (0.25, 0.5, 0.75, 1.0, 1.25)
_EXPERIMENT_SEED = 721593
_DENOISE_LEVELS = (0.025, 0.05, 0.10, 0.20)


class ResidualCorrector(nn.Module):
    """Predict one normalized endpoint displacement from its coordinates."""

    def __init__(self, width, depth):
        super().__init__()
        self.register_buffer("center", torch.zeros(2))
        self.register_buffer("scale", torch.ones(()))
        layers = []
        input_width = 2
        for _ in range(depth):
            layers.extend((nn.Linear(input_width, width), nn.SiLU()))
            input_width = width
        last = nn.Linear(input_width, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.network = nn.Sequential(*layers, last)

    def forward(self, points):
        return self.scale * self.network((points - self.center) / self.scale)


@torch.inference_mode()
def sample_terminal(teacher, corrector, initial, base, strength=1.0):
    method, steps = BASE_STEPS[base]
    endpoint = solve(teacher, initial, method, steps, device_output=True)
    if corrector is None or strength == 0:
        return endpoint
    return endpoint + strength * corrector(endpoint)


def load_teacher(directory, config, group, seed, device):
    settings = config["experiment"]
    stem = directory / "runs" / f"group{group}_seed{seed}"
    stats = read_config(stem.with_suffix(".json"))
    if (stats["group"], stats["seed"], stats["config_hash"]) != (group, seed, config_hash(config)):
        raise ValueError(f"Teacher metadata do not match the requested run: {stem}")
    model = Velocity(settings["width"], settings["depth"]).to(device)
    model.load_state_dict(torch.load(stem.with_suffix(".pt"), map_location=device, weights_only=True))
    return model.eval(), stats


def load_corrector(path, settings, device):
    model = ResidualCorrector(settings["width"], settings["depth"]).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def fresh_rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([_EXPERIMENT_SEED, seed, stream]))


def centered_rms(points):
    return float(np.sqrt(np.mean((points - points.mean(axis=0)) ** 2)))


def empirical_examples(noise_target, rng, count):
    target = noise_target(rng, count).astype(np.float32)
    scale = centered_rms(target)
    levels = scale * np.asarray(_DENOISE_LEVELS, np.float32)
    band = rng.integers(0, len(levels), size=count)
    corruption = rng.standard_normal((count, 2), dtype=np.float32) * levels[band, None]
    return target + corruption, target


def train_corrector(source, target, settings, args, seed, device):
    torch.manual_seed(seed)
    rng = fresh_rng(seed, 3)
    model = ResidualCorrector(settings["width"], settings["depth"]).to(device)
    model.center.copy_(torch.as_tensor(source.mean(axis=0), device=device))
    model.scale.fill_(max(centered_rms(source), 1e-6))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, fused=device.type == "cuda")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.98))
    source_tensor = torch.as_tensor(source, dtype=torch.float32, device=device)
    expected = torch.as_tensor(target - source, dtype=torch.float32, device=device)
    losses = []
    synchronize(device)
    started = perf_counter()
    for update in range(args.updates):
        fraction = update / max(args.updates - 1, 1)
        optimizer.param_groups[0]["lr"] = 0.0002 + 0.0018 * (1 + math.cos(math.pi * fraction)) / 2
        indices = torch.as_tensor(rng.integers(len(source), size=args.optim_batch), device=device)
        x, residual = source_tensor[indices], expected[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(x) - residual) / model.scale).square().mean()
        loss.backward()
        optimizer.step()
        ema.update_parameters(model)
        if (update + 1) % 100 == 0 or update + 1 == args.updates:
            losses.append(float(loss.detach()))
    synchronize(device)
    return ema.module.eval(), {
        "updates": args.updates,
        "fit_seconds": perf_counter() - started,
        "last_normalized_batch_mse": losses[-1],
    }


def layer_macs(input_width, settings):
    width, depth = settings["width"], settings["depth"]
    return (input_width + 2) * width + (depth - 1) * width**2


def time_sampling(teacher, corrector, points, base, device):
    """Batch latency includes synchronization and solver/corrector operations."""
    for _ in range(6):
        sample_terminal(teacher, corrector, points, base)
    synchronize(device)
    blocks = []
    for _ in range(3):
        started = perf_counter()
        for _ in range(12):
            sample_terminal(teacher, corrector, points, base)
            synchronize(device)
        blocks.append(1000 * (perf_counter() - started) / 12)
    return float(np.median(blocks))


def save_checkpoint(directory, regime, group, base, objective, seed, model):
    name = f"seed{seed}_denoise.pt" if objective == "denoise" else f"group{group}_seed{seed}_{base}_{objective}.pt"
    weights = directory / regime / name
    weights.parent.mkdir(parents=True, exist_ok=True)
    temp = weights.with_suffix(".tmp.pt")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
    temp.replace(weights)
    return weights.relative_to(directory).as_posix()


def read_starts(data, regime, device):
    path = data / regime / "starts.npz"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as canonical:
        arrays = {split: canonical[split] for split in ("selection", "audit")}
    for split, arr in arrays.items():
        if arr.ndim != 3 or arr.shape[-1] != 2 or not len(arr) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid canonical starts {regime}/{split}: {arr.shape}")
    shapes = {split: arr.shape for split, arr in arrays.items()}
    tensors = {split: torch.from_numpy(arr.astype(np.float32, copy=False)).to(device).flatten(0, 1)
               for split, arr in arrays.items()}
    return tensors, shapes, digest


def write_candidate(root, regime, setting, seed, outputs, shapes, metadata):
    base = root / setting / regime / f"seed{seed}"
    base.parent.mkdir(parents=True, exist_ok=True)
    new = base.with_suffix(".tmp.npz")
    np.savez_compressed(new, **{key: value.cpu().numpy().reshape(shapes[key]) for key, value in outputs.items()})
    new.replace(base.with_suffix(".npz"))
    write_json(base.with_suffix(".json"), metadata)


def score_ends(teacher, points, base, device):
    method, steps = BASE_STEPS[base]
    start = perf_counter()
    ends = solve(teacher, points, method, steps)
    synchronize(device)
    return ends, perf_counter() - start


def train_run(config, args, regime, group, seed, device, starts, shapes, starts_digest, denoiser=None):
    teacher, teacher_stats = load_teacher(args.teachers / regime, config, group, seed, device)
    settings = config["experiment"]
    sample_target = target_sampler(settings["target_kind"])

    def noise_target(rng, count):
        return sample_target(rng, count, settings["data_noise"])

    training_points = empirical_target = None
    latent_seconds = target_seconds = 0.0
    if any(objective in args.objectives for objective in ("distill", "empirical_ot")):
        synchronize(device)
        started = perf_counter()
        training_points = torch.from_numpy(
            fresh_rng(seed, 1).standard_normal((args.train_points, 2), dtype=np.float32)).to(device)
        synchronize(device)
        latent_seconds = perf_counter() - started
    if "empirical_ot" in args.objectives:
        started = perf_counter()
        empirical_target = noise_target(fresh_rng(seed, 2), args.train_points).astype(np.float32)
        target_seconds = perf_counter() - started
    reference, reference_seconds = np.empty((0, 2), dtype=np.float32), 0.0
    if "distill" in args.objectives:
        started = perf_counter()
        reference = solve(teacher, training_points, "rk4", settings["reference_steps"])
        reference_seconds = perf_counter() - started
    if "denoise" in args.objectives and denoiser is None:
        begin = perf_counter()
        noisy, clean = empirical_examples(noise_target, fresh_rng(seed, 4), args.train_points)
        data_seconds = perf_counter() - begin
        model, stats = train_corrector(noisy, clean, settings, args, seed, device)
        stats.update(data_fit_seconds=data_seconds, base_label_seconds=0, reference_label_seconds=0)
        if args.checkpoints is not None:
            stats["checkpoint"] = save_checkpoint(args.checkpoints, regime, group, "shared", "denoise", seed, model)
        denoiser = model, stats

    latency_input = starts["selection"][:shapes["selection"][1]]
    nfe_base = 2
    teacher_fit = teacher_stats["training_seconds"]
    for base in args.bases:
        initial = {split: sample_terminal(teacher, None, inputs, base) for split, inputs in starts.items()}
        common = {
            "method": "terminal",
            "teacher_group": group,
            "teacher_config_hash": config_hash(config),
            "starts_sha256": starts_digest,
            "base": base,
            "teacher_fit_seconds": teacher_fit,
            "extra_fit_seconds": 0,
            "fit_seconds": teacher_fit,
            "nfe": nfe_base,
            "sample_calls": {"base": nfe_base, "corrector": 0},
            "macs_per_sample": nfe_base * layer_macs(3, settings),
            "timing_batch_size": len(latency_input),
            "timing_scope": "Serial synchronized inference on resident inputs, including all sampler calls.",
        }
        if not args.skip_timing:
            common["sample_ms_per_batch"] = time_sampling(teacher, None, latency_input, base, device)
        write_candidate(args.output, regime, f"terminal_{group}_{base}_identity", seed, initial,
                        shapes, dict(common, objective="identity", strength=0))
        if training_points is not None:
            coarse, label_seconds = score_ends(teacher, training_points, base, device)
        for objective in args.objectives:
            if objective == "denoise":
                model, costs = denoiser
            else:
                data_started = perf_counter()
                if objective == "distill":
                    desired = reference
                else:
                    desired = empirical_target[assignment(coarse, empirical_target, args.ot_batch)]
                data_seconds = (perf_counter() - data_started) + latent_seconds
                if objective == "empirical_ot":
                    data_seconds += target_seconds
                model, costs = train_corrector(coarse, desired, settings, args, seed, device)
                costs.update(data_fit_seconds=data_seconds, base_label_seconds=label_seconds,
                             reference_label_seconds=reference_seconds if objective == "distill" else 0)
                if args.checkpoints is not None:
                    costs["checkpoint"] = save_checkpoint(args.checkpoints, regime, group, base, objective, seed, model)
            extra = sum(costs[key] for key in (
                "fit_seconds", "data_fit_seconds", "base_label_seconds", "reference_label_seconds"))
            metadata = dict(common, objective=objective, fit_seconds=teacher_fit + extra,
                            extra_fit_seconds=extra, terminal_cost=costs, nfe=nfe_base + 1,
                            sample_calls={"base": nfe_base, "corrector": 1},
                            macs_per_sample=common["macs_per_sample"] + layer_macs(2, settings),
                            extra_macs_per_sample=layer_macs(2, settings),
                            terminal_hyperparameters={
                                "training_points": args.train_points,
                                "optimizer_batch": args.optim_batch,
                                "updates": args.updates,
                                "empirical_ot_batch": args.ot_batch if objective == "empirical_ot" else None,
                                "relative_denoise_levels": _DENOISE_LEVELS if objective == "denoise" else None,
                            })
            if not args.skip_timing:
                metadata["sample_ms_per_batch"] = time_sampling(teacher, model, latency_input, base, device)
            with torch.inference_mode():
                displacements = {split: model(points) for split, points in initial.items()}
                for strength in args.strengths:
                    code = f"s{round(100 * strength):03d}"
                    setting = f"terminal_{group}_{base}_{objective}_{code}"
                    outputs = {split: points + strength * displacements[split]
                               for split, points in initial.items()}
                    write_candidate(args.output, regime, setting, seed, outputs, shapes,
                                    dict(metadata, strength=strength))
            print(f"{regime} group={group} seed={seed} {base} {objective}: fit overhead {extra:.2f}s",
                  flush=True)
    return denoiser


def main(args):
    device = configure_device(args.device)
    torch.set_grad_enabled(True)
    available = dict(regime_configs(args.config))
    unknown = set(args.regimes or []) - available.keys()
    if unknown:
        raise ValueError(f"Unknown regimes: {', '.join(sorted(unknown))}")
    for regime, config in available.items():
        if args.regimes is not None and regime not in args.regimes:
            continue
        settings = config["experiment"]
        starts, shapes, starts_digest = read_starts(args.data, regime, device)
        seeds = settings["seeds"] if args.seeds is None else args.seeds
        for seed in seeds:
            denoiser = None
            for group in args.groups:
                denoiser = train_run(config, args, regime, group, seed, device, starts, shapes, starts_digest, denoiser)


def parse_args(argv=None):
    overnight = ROOT / "overnight"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction" / "overnight" / "teachers")
    parser.add_argument("--data", type=Path, default=overnight / "data")
    parser.add_argument("--output", type=Path, default=overnight / "methods")
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--groups", type=int, choices=(16, 64), nargs="+", default=[16])
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--bases", choices=tuple(BASE_STEPS), nargs="+", default=list(BASE_STEPS))
    parser.add_argument("--objectives", choices=OBJECTIVES, nargs="+", default=list(OBJECTIVES))
    parser.add_argument("--strengths", type=float, nargs="+", default=list(DEFAULT_STRENGTHS))
    parser.add_argument("--train-points", type=int, default=16384)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--ot-batch", type=int, default=256)
    parser.add_argument("--optim-batch", type=int, default=256)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args(argv)
    if min(args.train_points, args.updates, args.ot_batch, args.optim_batch) <= 0:
        parser.error("Training and batch sizes must be positive.")
    if "empirical_ot" in args.objectives and args.train_points % args.ot_batch:
        parser.error("--train-points must be divisible by --ot-batch for empirical OT.")
    if any(not np.isfinite(value) or value <= 0 or round(100 * value) / 100 != value for value in args.strengths):
        parser.error("Strengths must be positive multiples of 0.01.")
    return args


if __name__ == "__main__":
    main(parse_args())
