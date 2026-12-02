"""Compare full-space and train-PCA endpoint kernels on rotated noisy moons."""

import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from digit_transfer import DigitVelocity
from flow import ROOT, assignment, moons, read_config, write_json
from joint_rollout import local_discrepancy, projected_error, rollout
from regimes import target_distance
from train import configure_device, synchronize


ARMS = ("global", "ambient", "projected")
SPLITS = ("selection", "audit")
MAX_DIM = 64


def rng_for(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def rotation(dim, seed):
    basis, triangular = np.linalg.qr(rng_for(seed, 0, dim).normal(size=(dim, dim)))
    return basis * np.where(np.diag(triangular) < 0, -1, 1)


def target_cloud(basis, args, stream, cloud, count):
    latent = moons(rng_for(args.data_seed, 1, stream, cloud), count, args.noise)
    nuisance_dim = basis.shape[0] - 2
    noise = rng_for(args.data_seed, 2, stream, cloud).normal(size=(count, MAX_DIM - 2))[:, :nuisance_dim]
    noise *= args.orth_rms / np.sqrt(nuisance_dim)
    return (latent @ basis[:, :2].T + noise @ basis[:, 2:].T).astype(np.float32)


def source_cloud(rng, count, dim):
    # Equal total source power (E||x||^2 = 2) across dimensions. Coordinates
    # and nuisance draws are coupled across dimensions by fixed-width streams.
    return rng.standard_normal((count, MAX_DIM), dtype=np.float32)[:, :dim] * np.float32(np.sqrt(2 / dim))


def normalized_directions(rng, dim, count):
    directions = rng.standard_normal((dim, count), dtype=np.float32)
    return directions / np.linalg.norm(directions, axis=0, keepdims=True)


def bandwidths(points, neighbors):
    distances, _ = cKDTree(points).query(points, k=neighbors + 1)
    scale = float(np.median(distances[:, -1]))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Training clouds must have a positive finite neighbor scale.")
    return (scale, 2 * scale, 4 * scale)


def calibrate(train, neighbors):
    center = train.mean(axis=0)
    centered = train - center
    _, directions = np.linalg.eigh(centered.T @ centered)
    pca = np.ascontiguousarray(directions[:, -2:])
    return {
        "pca": pca,
        "center": center,
        "power": float(np.mean(np.sum(centered**2, axis=1))),
        "bandwidths": {
            "ambient": bandwidths(centered, neighbors),
            "projected": bandwidths(centered @ pca, neighbors),
        },
    }


def fit(train, calibration, args, seed, objective, device):
    dim = train.shape[1]
    torch.manual_seed(seed)
    model = DigitVelocity(dim, args.width, args.depth).to(device)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, fused=device.type == "cuda")
    draws = rng_for(args.data_seed, 3, seed)
    projection_rng = rng_for(args.data_seed, 4, seed)
    basis = torch.as_tensor(calibration["pca"], device=device) if objective == "projected" else None
    center = torch.as_tensor(calibration["center"], device=device)
    if objective != "global":
        kernel_scales = tuple(0.5 / sigma**2 for sigma in calibration["bandwidths"][objective])
    history = []
    synchronize(device)
    started = perf_counter()
    for step in range(args.updates):
        start = source_cloud(draws, args.batch, dim)
        target = train[draws.integers(len(train), size=args.batch)]
        times = draws.random((args.batch, 1), dtype=np.float32)
        delta = target[assignment(start, target, args.group)] - start
        interpolate = torch.as_tensor(start + times * delta, device=device)
        times_tensor = torch.as_tensor(times, device=device)
        velocities = torch.as_tensor(delta, device=device)
        flow_loss = (model(interpolate, times_tensor) - velocities).square().sum(dim=1).mean()
        loss = flow_loss
        projection = kernel = loss.new_zeros(())
        if step >= args.warmup:
            budget = args.budgets[(step - args.warmup) % len(args.budgets)]
            count = args.endpoint_batch
            points = rollout(model, torch.as_tensor(start[:count], device=device), budget)
            truth = torch.as_tensor(target[:count], device=device)
            directions = torch.as_tensor(normalized_directions(projection_rng, dim, args.projections),
                                         device=device)
            projection = projected_error(points, truth, directions) * (dim / calibration["power"])
            if objective != "global":
                points_local, truth_local = points - center, truth - center
                if basis is not None:
                    points_local, truth_local = points_local @ basis, truth_local @ basis
                kernel = local_discrepancy(points_local, truth_local, kernel_scales)
            ramp = min(1.0, (step - args.warmup + 1) / args.ramp)
            loss = loss + ramp * (args.global_weight * projection + args.kernel_weight * kernel)
        fraction = step / max(1, args.updates - 1)
        scale = 0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * fraction))
        optimizer.param_groups[0]["lr"] = args.learning_rate * scale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        average.update_parameters(model)
        if (step + 1) % 250 == 0 or step + 1 == args.updates:
            terms = torch.stack((flow_loss, projection, kernel)).detach().cpu().tolist()
            if not all(math.isfinite(value) for value in terms):
                raise RuntimeError(f"Non-finite training losses: {dim=} {seed=} {objective=}.")
            history.append({"update": step + 1, "flow": terms[0], "global_sw2_squared": terms[1],
                            "kernel": terms[2]})
    synchronize(device)
    return average.module.eval(), {"fit_seconds": perf_counter() - started, "history": history}


def sw2(points, sorted_target, directions):
    return float(np.sqrt(np.mean((np.sort(points @ directions, axis=0) - sorted_target) ** 2)))


def orth_rms(points, basis):
    nuisance = points @ basis[:, 2:]
    return float(np.sqrt(np.mean(np.sum(nuisance**2, axis=1))))


def prepare_split(basis, args, stream, count):
    dim = len(basis)
    ambient_directions = normalized_directions(rng_for(args.data_seed, 5, stream), dim, args.eval_projections)
    latent_directions = normalized_directions(rng_for(args.data_seed, 6, stream), 2, args.eval_projections)
    clouds = []
    for index in range(count):
        target = target_cloud(basis, args, stream, index, args.eval_points)
        latent = target @ basis[:, :2]
        clouds.append({
            "starts": source_cloud(rng_for(args.data_seed, 7, stream, index), args.eval_points, dim),
            "target": target,
            "ambient_projections": np.sort(target @ ambient_directions, axis=0),
            "latent_projections": np.sort(latent @ latent_directions, axis=0),
            "target_orth_rms": orth_rms(target, basis),
            "target_spill": float(np.mean(target_distance(latent, "moons") > 2 * args.noise)),
        })
    return clouds, ambient_directions, latent_directions


@torch.inference_mode()
def evaluate(model, basis, split, args, steps, device):
    clouds, ambient_directions, latent_directions = split
    start = torch.as_tensor(np.concatenate([item["starts"] for item in clouds]), device=device)
    generated = rollout(model, start, steps).cpu().numpy().reshape(len(clouds), args.eval_points, -1)
    records = []
    for points, context in zip(generated, clouds, strict=True):
        latent = points @ basis[:, :2]
        spill = float(np.mean(target_distance(latent, "moons") > 2 * args.noise))
        orthogonal = orth_rms(points, basis)
        records.append({
            "ambient_sw2_scaled": np.sqrt(len(basis)) * sw2(points, context["ambient_projections"], ambient_directions),
            "latent_sw2": sw2(latent, context["latent_projections"], latent_directions),
            "excess_spill": spill - context["target_spill"],
            "orthogonal_rms": orthogonal,
            "orthogonal_rms_error": abs(orthogonal - context["target_orth_rms"]),
        })
    return records


def kernel_probe(basis, args, calibration, device):
    """Perturb held-out points with equal norm along or across the latent plane."""
    count = min(args.eval_points, 512)
    target = target_cloud(basis, args, 23, 0, count)
    target = torch.as_tensor(target - calibration["center"], device=device)
    pca = torch.as_tensor(calibration["pca"], device=device)
    responses = {}
    for condition, subspace in (("latent", basis[:, :2]), ("orthogonal", basis[:, 2:])):
        dimension = subspace.shape[1]
        coefficients = rng_for(args.data_seed, 8, dimension).normal(size=(count, dimension))
        coefficients *= 2 * args.noise / np.linalg.norm(coefficients, axis=1, keepdims=True)
        delta = torch.as_tensor(coefficients @ subspace.T, dtype=torch.float32, device=device)
        responses[condition] = {}
        for objective in ("ambient", "projected"):
            generated = (target + delta).detach().requires_grad_(True)
            x, y = (generated @ pca, target @ pca) if objective == "projected" else (generated, target)
            scales = tuple(0.5 / sigma**2 for sigma in calibration["bandwidths"][objective])
            loss = local_discrepancy(x, y, scales)
            gradient, = torch.autograd.grad(loss, generated)
            responses[condition][objective] = {
                "mmd2": float(loss.detach()),
                "restorative_directional_derivative": float((gradient * delta).sum()),
            }
    return responses


def interval(values, seed_resampling, cloud_resampling):
    replicated = values[seed_resampling[:, :, None], cloud_resampling[:, None, :]].mean(axis=(1, 2))
    return {"mean": float(values.mean()), "ci": np.quantile(replicated, [0.025, 0.975]).tolist()}


def summarize(records, args):
    by_arm, contrasts, values = {}, {}, {}
    for split, count in zip(SPLITS, (args.selection_clouds, args.audit_clouds), strict=True):
        rng = rng_for(args.data_seed, 9, count)
        shape = (args.bootstrap_draws, len(args.seeds))
        seed_ids = rng.integers(len(args.seeds), size=shape)
        cloud_ids = rng.integers(count, size=(args.bootstrap_draws, count))
        by_arm[split], contrasts[split], values[split] = {}, {}, {}
        for budget in map(str, args.budgets):
            values[split][budget] = {
                arm: {metric: np.array([
                    [row[metric] for row in records[arm][str(seed)][split][budget]] for seed in args.seeds
                ]) for metric in records[arm][str(args.seeds[0])][split][budget][0]}
                for arm in args.objectives
            }
            data = values[split][budget]
            by_arm[split][budget] = {
                arm: {metric: interval(array, seed_ids, cloud_ids) for metric, array in metrics.items()}
                for arm, metrics in data.items()
            }
            contrasts[split][budget] = {
                f"{left}_minus_{right}": {
                    metric: interval(array - data[right][metric], seed_ids, cloud_ids)
                    for metric, array in data[left].items()
                } for left, right in (("ambient", "global"), ("projected", "ambient"), ("projected", "global"))
                if left in data and right in data
            }
    return by_arm, contrasts, values


def run(args, device):
    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    fields = (
        "dims", "seeds", "objectives", "updates", "warmup", "ramp", "width", "depth", "batch",
        "endpoint_batch", "group", "noise", "orth_rms", "train_points", "neighbors", "learning_rate",
        "global_weight", "kernel_weight", "budgets", "projections", "eval_projections", "eval_points",
        "selection_clouds", "audit_clouds", "bootstrap_draws", "data_seed",
    )
    specification = {key: getattr(args, key) for key in fields}
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary = {"settings": specification, "training_device": device_label,
               "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "source_sha256": code_sha, "dimensions": {}}
    all_values = {}
    for dim in args.dims:
        basis = rotation(dim, args.data_seed)
        train = target_cloud(basis, args, 10, 0, args.train_points)
        calibration = calibrate(train, args.neighbors)
        splits = {
            split: prepare_split(basis, args, stream, count)
            for split, stream, count in (("selection", 20, args.selection_clouds), ("audit", 21, args.audit_clouds))
        }
        records, timing = {}, {}
        for objective in args.objectives:
            records[objective], timing[objective] = {}, {}
            for seed in args.seeds:
                checkpoint = args.output / "weights" / f"d{dim}" / objective / f"seed{seed}.pt"
                metadata_path = checkpoint.with_suffix(".json")
                settings = {**specification, "objective": objective, "dim": dim, "seed": seed,
                            "device": device_label, "torch": torch.__version__, "source_sha256": code_sha}
                cached = read_config(metadata_path) if checkpoint.exists() and metadata_path.exists() else {}
                if cached.get("settings") == settings:
                    model = DigitVelocity(dim, args.width, args.depth).to(device).eval()
                    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                    metadata = cached
                    print(f"Reuse {dim}D {objective} seed {seed}", flush=True)
                else:
                    print(f"Fit {dim}D {objective} seed {seed}", flush=True)
                    model, metadata = fit(train, calibration, args, seed, objective, device)
                    metadata["settings"] = settings
                    checkpoint.parent.mkdir(parents=True, exist_ok=True)
                    temp = checkpoint.with_suffix(".partial.pt")
                    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, temp)
                    temp.replace(checkpoint)
                    write_json(metadata_path, metadata)
                records[objective][str(seed)] = {
                    split: {str(budget): evaluate(model, basis, pack, args, budget, device)
                            for budget in args.budgets}
                    for split, pack in splits.items()
                }
                timing[objective][str(seed)] = metadata["fit_seconds"]
        results, contrasts, all_values[dim] = summarize(records, args)
        macs = args.width * (2 * dim + 1) + (args.depth - 1) * args.width**2
        summary["dimensions"][str(dim)] = {
            "training_pca_oracle_plane_overlap": float(np.mean(np.sum(
                (calibration["pca"].T @ basis[:, :2])**2, axis=1))),
            "train_orthogonal_rms": orth_rms(train, basis),
            "training_bandwidths": calibration["bandwidths"],
            "training_target_power": calibration["power"],
            "kernel_probe": kernel_probe(basis, args, calibration, device),
            "target_clouds": {
                split: [{key: cloud[key] for key in ("target_spill", "target_orth_rms")}
                        for cloud in context[0]]
                for split, context in splits.items()
            },
            "per_seed_cloud": records,
            "summary": results,
            "contrasts": contrasts,
            "fit_seconds": timing,
            "inference_macs_per_sample": {str(budget): budget * macs for budget in args.budgets},
        }
    if len(args.dims) == 2 and {"ambient", "projected"}.issubset(args.objectives):
        lower, upper = sorted(args.dims)
        summary["dimension_interaction"] = {}
        for split, count in zip(SPLITS, (args.selection_clouds, args.audit_clouds), strict=True):
            rng = rng_for(args.data_seed, 9, count)
            seed_ids = rng.integers(len(args.seeds), size=(args.bootstrap_draws, len(args.seeds)))
            cloud_ids = rng.integers(count, size=(args.bootstrap_draws, count))
            estimates = {}
            for budget in map(str, args.budgets):
                low, high = [all_values[dim][split][budget] for dim in (lower, upper)]
                estimates[budget] = {
                    metric: interval(
                        (high["projected"][metric] - high["ambient"][metric])
                        - (low["projected"][metric] - low["ambient"][metric]),
                        seed_ids, cloud_ids,
                    )
                    for metric in low["projected"]
                }
            summary["dimension_interaction"][split] = estimates
    write_json(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction" / "overnight" / "ambient")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dims", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--objectives", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--ramp", type=int, default=400)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--endpoint-batch", type=int, default=96)
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--train-points", type=int, default=4096)
    parser.add_argument("--neighbors", type=int, default=12)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--orth-rms", type=float, default=0.18)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--kernel-weight", type=float, default=0.35)
    parser.add_argument("--projections", type=int, default=32)
    parser.add_argument("--eval-projections", type=int, default=128)
    parser.add_argument("--eval-points", type=int, default=2048)
    parser.add_argument("--selection-clouds", type=int, default=3)
    parser.add_argument("--audit-clouds", type=int, default=8)
    parser.add_argument("--bootstrap-draws", type=int, default=4000)
    parser.add_argument("--data-seed", type=int, default=517509)
    args = parser.parse_args()
    counts = (args.updates, args.ramp, args.width, args.depth, args.batch, args.endpoint_batch,
              args.group, args.neighbors, args.projections, args.eval_projections, args.eval_points,
              args.selection_clouds, args.audit_clouds, args.bootstrap_draws, *args.budgets)
    lists = (args.dims, args.seeds, args.objectives, args.budgets)
    if (min(counts) < 1 or args.batch % args.group or args.endpoint_batch > args.batch
            or args.neighbors >= args.train_points or not 0 <= args.warmup < args.updates
            or any(not 2 < dim <= MAX_DIM for dim in args.dims)
            or any(len(values) != len(set(values)) for values in lists)):
        parser.error("Use positive valid sizes, unique grids, dimensions from 3 to 64, and a divisible OT group.")
    if min(args.noise, args.orth_rms, args.learning_rate) <= 0 or min(args.global_weight, args.kernel_weight) < 0:
        parser.error("Use positive noise and learning rate and nonnegative loss weights.")
    try:
        device = configure_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    run(args, device)


if __name__ == "__main__":
    main()
