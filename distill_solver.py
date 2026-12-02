"""Learn one-call, budget-conditioned transitions from a frozen flow teacher."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, config_hash, read_config, write_json
from regimes import target_sampler
from train import Velocity, configure_device, synchronize


DEFAULT_VARIANTS = ("local", "rollout", "marginal")
VARIANTS = (*DEFAULT_VARIANTS, "geometry")
SPLITS = ("selection", "audit")
# The opt-in variant does not change the three existing objectives. Accept
# fingerprints from their pre-extension source so queued jobs are resumable.
LEGACY_SOURCE = "c4c1d4cca1a61f9260f009409195d2ebb2a711e979fcc62b3c981be4546c4af8"
GEOMETRY_SEED = 659_131


class StepVelocity(Velocity):
    """Velocity MLP with one additional input for the log2 step length."""

    def __init__(self, width, depth):
        super().__init__(width, depth)
        self[0] = nn.Linear(4, width)

    @classmethod
    def from_teacher(cls, teacher, width, depth):
        model = cls(width, depth).to(teacher[0].weight.device)
        state = teacher.state_dict()
        weight = state["0.weight"]
        state["0.weight"] = torch.cat((weight, weight.new_zeros((width, 1))), dim=1)
        model.load_state_dict(state)
        return model

    def velocity(self, points, times, step_condition):
        conditioning = points.new_full((len(points), 1), step_condition)
        return self(torch.cat((points, times, conditioning), dim=1))


def rollout(model, initial, steps):
    points = initial
    step_size = 1.0 / steps
    step_condition = -math.log2(steps)
    for step in range(steps):
        times = points.new_full((len(points), 1), step * step_size)
        points = points + step_size * model.velocity(points, times, step_condition)
    return points


@torch.no_grad()
def teacher_lattice(teacher, points, solver_steps, grid_size):
    """Store only the RK4 states reachable by the allowed coarse grids."""
    spacing = solver_steps // grid_size
    states = [points]
    delta = 1.0 / solver_steps
    for index in range(solver_steps):
        t = index / solver_steps
        k1 = teacher.at(t, points)
        k2 = teacher.at(t + delta / 2, points + delta * k1 / 2)
        k3 = teacher.at(t + delta / 2, points + delta * k2 / 2)
        k4 = teacher.at(t + delta, points + delta * k3)
        points = points + delta * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if (index + 1) % spacing == 0:
            states.append(points)
    return torch.stack(states)


def sliced_training_loss(points, targets, directions):
    directions = directions / torch.linalg.vector_norm(directions, dim=0).clamp_min(1e-8)
    projected = (points @ directions).sort(dim=0).values
    target_projection = (targets @ directions).sort(dim=0).values
    return (projected - target_projection).square().mean()


def fit_student(teacher, cache, settings, flags, seed, variant, device):
    """Keep local minibatches and budget draws paired across variants."""
    model = StepVelocity.from_teacher(teacher, settings["width"], settings["depth"])
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(flags["ema_decay"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=flags["learning_rate"], fused=device.type == "cuda")
    choice_rng = np.random.default_rng(seed + 193_037)
    index_rng = torch.Generator(device=device).manual_seed(seed + 798_043)
    target_rng = np.random.default_rng(seed + 140_053)
    projection_rng = torch.Generator(device=device).manual_seed(seed + 414_029)
    sample_target = target_sampler(settings["target_kind"])
    batch, updates = flags["batch_size"], flags["updates"]
    budgets = flags["budgets"]
    grid_size = cache.shape[0] - 1
    history = []
    synchronize(device)
    started = time.perf_counter()
    bandwidths = None
    if variant == "geometry":
        from joint_rollout import calibrate, local_discrepancy

        _, bandwidths = calibrate(sample_target, settings["data_noise"], GEOMETRY_SEED, 2048, 12)
        inverse_bandwidths = tuple(0.5 / bandwidth**2 for bandwidth in bandwidths)
    for update in range(updates):
        steps = int(choice_rng.choice(budgets))
        step_size = 1.0 / steps
        spacing = grid_size // steps
        index = torch.randint(cache.shape[1], (batch,), device=device, generator=index_rng)
        cell = torch.randint(steps, (batch,), device=device, generator=index_rng)
        source = cache[cell * spacing, index]
        destination = cache[(cell + 1) * spacing, index]
        times = cell.to(cache.dtype).unsqueeze(1) * step_size
        velocity = model.velocity(source, times, -math.log2(steps))
        local = (velocity - (destination - source) / step_size).square().mean()
        terminal = local.new_zeros(())
        marginal = local.new_zeros(())
        # A one-step local target already gives the terminal teacher penalty.
        # The same endpoint serves the fresh-marginal loss in that case.
        if variant != "local":
            generated = source + velocity if steps == 1 else rollout(model, cache[0, index], steps)
            if steps > 1:
                terminal = (generated - cache[-1, index]).square().mean()
            if variant in ("marginal", "geometry"):
                data = sample_target(target_rng, batch, settings["data_noise"]).astype(np.float32)
                targets = torch.from_numpy(data).to(device)
                directions = torch.randn((2, flags["projections"]), device=device, generator=projection_rng)
                marginal = sliced_training_loss(generated, targets, directions)
        progress = update / max(1, updates - 1)
        decay = 0.15 + 0.85 * (0.5 + 0.5 * math.cos(math.pi * progress))
        optimizer.param_groups[0]["lr"] = flags["learning_rate"] * decay
        loss = local + flags["rollout_weight"] * terminal + flags["marginal_weight"] * marginal
        if variant == "geometry":
            geometry = local_discrepancy(generated, targets, inverse_bandwidths)
            loss = loss + flags["geometry_weight"] * geometry
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        ema.update_parameters(model)
        if (update + 1) % 250 == 0 or update + 1 == updates:
            terms = {"total": loss, "local": local, "terminal": terminal, "marginal": marginal}
            if variant == "geometry":
                terms["geometry"] = geometry
            recorded = torch.stack(tuple(terms.values())).detach().cpu().tolist()
            if not all(math.isfinite(value) for value in recorded):
                raise RuntimeError(f"Non-finite distillation loss in {variant} at update {update + 1}.")
            history.append({"update": update + 1, "budget": steps, **dict(zip(terms, recorded, strict=True))})
    synchronize(device)
    return ema.module.eval(), time.perf_counter() - started, history, bandwidths


@torch.inference_mode()
def inference_latency(model, starts, nfe, repeats):
    if not repeats:
        return None
    flat = starts.reshape(-1, 2)
    batch_size = starts.shape[-2]
    initial = flat[:batch_size]
    device = initial.device
    synchronize(device)
    for _ in range(3):
        rollout(model, initial, nfe)
    synchronize(device)
    blocks = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeats):
            rollout(model, initial, nfe)
            synchronize(device)
        blocks.append(1000 * (time.perf_counter() - start) / repeats)
    return statistics.median(blocks)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def starts_for(path, device):
    with np.load(path) as pack:
        starts = {}
        for split in SPLITS:
            array = pack[split]
            if array.ndim not in (2, 3) or array.shape[-1] != 2 or not len(array) or not np.isfinite(array).all():
                raise ValueError(f"Bad {split} start array in {path}.")
            starts[split] = torch.tensor(array, dtype=torch.float32, device=device)
    return starts


def save_array_archive(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def run_teacher(teacher_path, regime, group, seed, config, args, device, starts, starts_sha, flags):
    settings = config["experiment"]
    teacher_metadata = read_config(teacher_path.with_suffix(".json"))
    if (teacher_metadata["config_hash"], teacher_metadata["group"], teacher_metadata["seed"]) != (
            config_hash(config), group, seed):
        raise ValueError(f"Teacher metadata does not match request: {teacher_path}.")
    fingerprint_base = {
        "source": file_sha(Path(__file__)),
        "teacher": file_sha(teacher_path),
        "starts": starts_sha,
        "config": config_hash(config),
        "flags": flags,
        "dtype": "float32",
        "device": str(device),
        "torch": torch.__version__,
    }
    pending = []
    for variant in args.variants:
        outputs = {
            nfe: args.output / f"ot{group}_distill_{variant}_{nfe}" / regime / f"seed{seed}.npz"
            for nfe in flags["budgets"]
        }
        weights = args.weights_output / regime / f"group{group}_seed{seed}_{variant}.pt"
        variant_flags = flags
        if variant == "geometry":
            variant_flags = {**flags, "geometry_weight": args.geometry_weight, "bandwidth_seed": GEOMETRY_SEED}
            fingerprint_context = {**fingerprint_base, "flags": variant_flags,
                                   "geometry_helper": file_sha(ROOT / "joint_rollout.py")}
            fingerprints = {digest({**fingerprint_context, "variant": variant})}
        else:
            fingerprint_context = fingerprint_base
            fingerprints = {digest({**fingerprint_base, "source": LEGACY_SOURCE, "variant": variant})}
        fingerprint = digest({**fingerprint_context, "variant": variant})
        fingerprints.add(fingerprint)
        if (weights.exists() and all(path.exists() and path.with_suffix(".json").exists()
                                    and read_config(path.with_suffix(".json")).get("fingerprint") in fingerprints
                                    for path in outputs.values())):
            print(f"Reusing {regime} OT-{group} seed{seed} {variant}", flush=True)
        else:
            pending.append((variant, variant_flags, outputs, weights, fingerprint))
    if not pending:
        return

    teacher = Velocity(settings["width"], settings["depth"]).to(device).eval()
    teacher.load_state_dict(torch.load(teacher_path, map_location="cpu", weights_only=True))
    generator = torch.Generator(device=device).manual_seed(seed + 309_091)
    initial = torch.randn((flags["pool_points"], 2), device=device, generator=generator)
    sync_start = time.perf_counter()
    cache = teacher_lattice(teacher, initial, flags["teacher_steps"], math.lcm(*flags["budgets"]))
    synchronize(device)
    cache_seconds = time.perf_counter() - sync_start
    print(f"{regime} OT-{group} seed{seed}: teacher cache in {cache_seconds:.2f}s", flush=True)
    for variant, variant_flags, outputs, weights, fingerprint in pending:
        model, student_seconds, history, bandwidths = fit_student(
            teacher, cache, settings, variant_flags, seed, variant, device)
        weights.parent.mkdir(parents=True, exist_ok=True)
        temp_weights = weights.with_suffix(".partial.pt")
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp_weights)
        temp_weights.replace(weights)
        macs_per_call = sum(layer.weight.numel() for layer in model if isinstance(layer, nn.Linear))
        for nfe, path in outputs.items():
            with torch.inference_mode():
                arrays = {
                    key: rollout(model, start.reshape(-1, 2), nfe).cpu().numpy().reshape(tuple(start.shape))
                    for key, start in starts.items()
                }
            if not all(np.isfinite(array).all() for array in arrays.values()):
                raise RuntimeError(f"Non-finite student samples: {regime} OT-{group} seed{seed} {variant}.")
            save_array_archive(path, arrays)
            latency = inference_latency(model, starts["selection"], nfe, flags["timing_repeats"])
            write_json(path.with_suffix(".json"), {
                "fingerprint": fingerprint,
                "starts_sha256": starts_sha,
                "method": "distill",
                "variant": variant,
                "teacher_group": group,
                "seed": seed,
                "nfe": nfe,
                "sample_calls": {"student": nfe},
                "macs_per_sample": macs_per_call * nfe,
                "sample_ms_per_batch": latency,
                "sample_batch_size": starts["selection"].shape[-2],
                "teacher_fit_seconds": teacher_metadata["training_seconds"],
                "teacher_cache_seconds": cache_seconds,
                "teacher_call_batches_for_cache": 4 * flags["teacher_steps"],
                "teacher_cache_points": flags["pool_points"],
                "distillation_seconds": student_seconds,
                "fit_seconds": teacher_metadata["training_seconds"] + cache_seconds + student_seconds,
                "training": variant_flags,
                **({"geometry_bandwidths": bandwidths} if bandwidths is not None else {}),
                "history": history,
                "weights": str(weights),
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "slurm_job": os.environ.get("SLURM_JOB_ID"),
            })
        print(f"{regime} OT-{group} seed{seed} {variant}: student fit {student_seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "reproduction" / "overnight"
    parser.add_argument("--teachers", type=Path, default=default / "teachers")
    parser.add_argument("--data", "--evaluations", type=Path, default=default / "data")
    parser.add_argument("--output", type=Path, default=default / "methods")
    parser.add_argument("--weights-output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--regimes", nargs="+", default=("moons_002", "moons_012", "ring8_002", "ring8_012"))
    parser.add_argument("--groups", type=int, nargs="+", default=(16, 64))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43, 61, 89))
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--budgets", type=int, nargs="+", default=(1, 2, 4, 8))
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--pool-points", type=int, default=16384)
    parser.add_argument("--teacher-steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--rollout-weight", type=float, default=1.0)
    parser.add_argument("--marginal-weight", type=float, default=2.0)
    parser.add_argument("--geometry-weight", type=float, default=0.35,
                        help="Multiscale kernel loss weight for the opt-in geometry variant.")
    parser.add_argument("--projections", type=int, default=32)
    parser.add_argument("--timing-repeats", type=int, default=12)
    args = parser.parse_args()
    if args.weights_output is None:
        args.weights_output = args.output.parent / "distill_weights"
    flags_names = (
        "budgets", "updates", "pool_points", "teacher_steps", "batch_size", "learning_rate",
        "ema_decay", "rollout_weight", "marginal_weight", "projections", "timing_repeats",
    )
    flags = {key: getattr(args, key) for key in flags_names}
    flags["budgets"] = sorted(set(flags["budgets"]))
    if (min(flags["budgets"]) < 1 or min(args.updates, args.pool_points, args.teacher_steps,
                                          args.batch_size, args.projections) < 1
            or args.teacher_steps % math.lcm(*flags["budgets"]) or args.timing_repeats < 0):
        parser.error("Counts must be positive, timing repeats nonnegative, and every budget must divide teacher steps.")
    if not (0 <= args.ema_decay < 1 and args.learning_rate > 0
            and min(args.rollout_weight, args.marginal_weight, args.geometry_weight) >= 0):
        parser.error("Use a valid EMA decay, a positive learning rate, and nonnegative loss weights.")
    try:
        device = configure_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    for regime in args.regimes:
        config = read_config(args.teachers / regime / "config.json")
        path = args.data / regime / "starts.npz"
        starts = starts_for(path, device)
        starts_sha = file_sha(path)
        for seed in args.seeds:
            for group in args.groups:
                teacher_path = args.teachers / regime / "runs" / f"group{group}_seed{seed}.pt"
                run_teacher(teacher_path, regime, group, seed, config, args, device, starts, starts_sha, flags)


if __name__ == "__main__":
    main()
