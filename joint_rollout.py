"""Fit a flow with explicit short-rollout, sample-based distribution losses."""

import argparse
import hashlib
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, assignment, config_hash, read_config, write_json
from overnight_baselines import measure, save_arrays
from regimes import regime_configs, target_sampler
from train import Velocity, configure_device, solve, synchronize


def rollout(model, start, budget):
    points = start
    for step in range(budget):
        points = points + model.at(step / budget, points) / budget
    return points


def projected_error(generated, target, directions):
    generated_projection = (generated @ directions).sort(dim=0).values
    target_projection = (target @ directions).sort(dim=0).values
    return (generated_projection - target_projection).square().mean()


def squared_distances(x, y):
    return (x.square().sum(1)[:, None] + y.square().sum(1)[None, :] - 2 * (x @ y.T)).clamp_min(0)


def gaussian_kernel(displacements, inverse_bandwidths):
    return sum(torch.exp(-displacements * scale).mean() for scale in inverse_bandwidths) / len(inverse_bandwidths)


def local_discrepancy(generated, target, inverse_bandwidths):
    # Both self terms prevent a one-sided attraction to the centerline of a narrow target.
    return (
        gaussian_kernel(squared_distances(generated, generated), inverse_bandwidths)
        + gaussian_kernel(squared_distances(target, target), inverse_bandwidths)
        - 2 * gaussian_kernel(squared_distances(generated, target), inverse_bandwidths)
    )


def calibrate(sample_target, noise, seed, count, neighbors):
    sample = sample_target(np.random.default_rng(seed), count, noise)
    distances, _ = cKDTree(sample).query(sample, k=neighbors + 1)
    local = float(np.median(distances[:, -1]))
    spread = float(np.sqrt(np.mean(np.sum((sample - sample.mean(0))**2, axis=1))))
    return spread, (local, 2 * local, 4 * local)


def fit(settings, args, group, seed, objective, device, *, endpoint_penalty=None, endpoint_rollout=None):
    make_endpoint = rollout if endpoint_rollout is None else endpoint_rollout
    torch.manual_seed(seed)
    model = Velocity(settings["width"], settings["depth"]).to(device)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(settings["ema_decay"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], fused=device.type == "cuda")
    rng = np.random.default_rng(seed)
    projection_rng = np.random.default_rng(np.random.SeedSequence([seed, 469551]))
    batch = settings["optimizer_batch"]
    noise = settings["data_noise"]
    sample_target = target_sampler(settings.get("target_kind", "moons"))
    started = time.perf_counter()
    spread, bandwidths = calibrate(sample_target, noise, args.bandwidth_seed, 2048, 12)
    inverse_bandwidths = tuple(0.5 / bandwidth**2 for bandwidth in bandwidths)
    statistics = []
    for index in range(args.updates):
        source = rng.standard_normal((batch, 2), dtype=np.float32)
        target = sample_target(rng, batch, noise).astype(np.float32)
        times = rng.random((batch, 1), dtype=np.float32)
        pairs = target[assignment(source, target, group)]
        delta = pairs - source
        inputs = torch.as_tensor(np.column_stack((source + times * delta, times)), device=device)
        velocities = torch.as_tensor(delta, device=device)
        flow_loss = (model(inputs) - velocities).square().mean()
        loss = flow_loss
        projection = local = loss.new_zeros(())
        weight = min(1.0, max(0.0, (index - args.warmup + 1) / args.ramp))
        if weight and objective != "velocity":
            sample_count = args.endpoint_batch
            budget = args.budgets[(index - args.warmup) % len(args.budgets)]
            latents = torch.as_tensor(source[:sample_count], device=device)
            # Marginal targets use the independent target ordering before assignment.
            truth = torch.as_tensor(target[:sample_count], device=device)
            angles = projection_rng.uniform(0, math.pi, args.projections)
            directions = torch.as_tensor(
                np.stack((np.cos(angles), np.sin(angles)), dtype=np.float32), device=device
            )
            generated = make_endpoint(model, latents, budget)
            projection = projected_error(generated, truth, directions) / spread**2
            if objective == "local":
                local = local_discrepancy(generated, truth, inverse_bandwidths)
            loss = flow_loss + weight * (args.global_weight * projection + args.local_weight * local)
            if endpoint_penalty is not None:
                loss = loss + weight * endpoint_penalty(generated, truth)
        progress = index / max(args.updates - 1, 1)
        base, floor = settings["learning_rate"], settings["final_learning_rate"]
        optimizer.param_groups[0]["lr"] = floor + (base - floor) * (1 + math.cos(math.pi * progress)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        average.update_parameters(model)
        if (index + 1) % 250 == 0 or index + 1 == args.updates:
            statistics.append([index + 1, float(flow_loss.detach()), float(projection.detach()), float(local.detach())])
    synchronize(device)
    metadata = {"fit_seconds": time.perf_counter() - started, "bandwidths": bandwidths, "target_spread": spread,
                "loss_columns": ("step", "flow", "projection", "local"), "loss": statistics}
    return average.module.eval(), metadata


def run(args, device):
    available = dict(regime_configs(args.manifest))
    for regime in args.regimes:
        config = available[regime]
        settings = config["experiment"]
        if args.endpoint_batch > settings["optimizer_batch"]:
            raise ValueError("The endpoint batch must fit in the optimizer batch.")
        starts = args.data / regime / "starts.npz"
        start_hash = hashlib.sha256(starts.read_bytes()).hexdigest()
        with np.load(starts) as loaded:
            splits = {name: torch.as_tensor(loaded[name], dtype=torch.float32, device=device)
                      for name in ("selection", "audit")}
        for group in args.groups:
            for seed in args.seeds:
                for objective in args.objectives:
                    fields = ("updates", "warmup", "ramp", "budgets", "endpoint_batch", "projections",
                              "global_weight", "local_weight", "bandwidth_seed")
                    run_config = {name: getattr(args, name) for name in fields}
                    run_config["base_fingerprint"] = config_hash(config)
                    run_config["objective"] = objective
                    run_config["training_device"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
                    run_config["torch"] = torch.__version__
                    weights = args.weights / regime / f"group{group}_seed{seed}_{objective}.pt"
                    fitted_stats = weights.with_suffix(".json")
                    stats = read_config(fitted_stats) if weights.is_file() and fitted_stats.is_file() else None
                    if stats is not None and stats["config"] == run_config:
                        model = Velocity(settings["width"], settings["depth"]).to(device).eval()
                        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
                    else:
                        print(f"Fit {regime}: OT-{group}, {objective}, seed {seed}", flush=True)
                        model, stats = fit(settings, args, group=group, seed=seed, objective=objective, device=device)
                        stats["config"] = run_config
                        weights.parent.mkdir(parents=True, exist_ok=True)
                        temporary = weights.with_suffix(".tmp.pt")
                        torch.save({k: x.cpu() for k, x in model.state_dict().items()}, temporary)
                        temporary.replace(weights)
                        write_json(fitted_stats, stats)
                    width, depth = settings["width"], settings["depth"]
                    macs = 3 * width + (depth - 1) * width**2 + 2 * width
                    for budget in args.budgets:
                        key = f"joint_ot{group}_{objective}_euler_{budget}"
                        archive = args.output / key / regime / f"seed{seed}.npz"
                        predictions = {
                            split: solve(model, cloud.reshape(-1, 2), "euler", budget).reshape(tuple(cloud.shape))
                            for split, cloud in splits.items()
                        }
                        save_arrays(archive, predictions)
                        meta = {
                            "method": "joint" if objective != "velocity" else "baseline",
                            "nfe": budget,
                            "teacher_group": group,
                            "fit_seconds": stats["fit_seconds"],
                            "starts_sha256": start_hash,
                            "sample_calls": {"flow": budget},
                            "macs_per_sample": budget * macs,
                            "slurm_job": os.environ.get("SLURM_JOB_ID"),
                            "weights": str(weights),
                            "training": stats,
                        }
                        if args.timing_repetitions:
                            meta["sample_ms_per_batch"] = measure(
                                model, splits["selection"][0], ("euler",) * budget,
                                tuple(np.linspace(0, 1, budget + 1)), device, args.timing_repetitions
                            )
                            meta["timing_batch_size"] = splits["selection"].shape[1]
                        write_json(archive.with_suffix(".json"), meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--data", type=Path, default=ROOT / "overnight/data")
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/methods")
    parser.add_argument("--weights", type=Path, default=ROOT / "reproduction/overnight/joint_weights")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--regimes", nargs="+", default=["moons_002", "ring8_002"])
    parser.add_argument("--groups", nargs="+", type=int, choices=(1, 16, 64), default=[16])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 61, 89])
    parser.add_argument("--objectives", nargs="+", choices=("velocity", "global", "local"), default=["global", "local"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--updates", type=int, default=6500)
    parser.add_argument("--warmup", type=int, default=800)
    parser.add_argument("--ramp", type=int, default=600)
    parser.add_argument("--endpoint-batch", type=int, default=128)
    parser.add_argument("--projections", type=int, default=32)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--local-weight", type=float, default=0.35)
    parser.add_argument("--bandwidth-seed", type=int, default=659131)
    parser.add_argument("--timing-repetitions", type=int, default=5)
    args = parser.parse_args()
    if min(args.budgets) < 1 or min(args.ramp, args.endpoint_batch, args.projections, args.updates) < 1:
        parser.error("Budgets, ramp, endpoint batch, projections, and updates must be positive.")
    if args.warmup < 0 or (args.warmup >= args.updates and any(x != "velocity" for x in args.objectives)):
        parser.error("At least one training update must follow the warmup for the rollout objectives.")
    run(args, configure_device(args.device))
