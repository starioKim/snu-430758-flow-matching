"""Test train-only source covariance and PCA conditioning at equal sampler calls."""

import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from ambient_transfer import (
    MAX_DIM, SPLITS, interval, normalized_directions, orth_rms, prepare_split,
    rng_for, rotation, source_cloud, sw2, target_cloud,
)
from digit_transfer import DigitVelocity
from flow import ROOT, assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from regimes import target_distance
from train import configure_device, solve, synchronize


ARMS = ("isotropic", "covariance", "pca", "misaligned")
DEFAULT_ARMS = ARMS[:3]
COMPARISONS = (
    ("covariance", "isotropic"), ("pca", "covariance"), ("pca", "isotropic"),
    ("misaligned", "covariance"), ("misaligned", "isotropic"),
)


def calibration(train, args):
    """Estimate a regularized covariance using ambient training samples only."""
    started = perf_counter()
    center = train.mean(axis=0)
    residual = train.astype(np.float64) - center
    target_power = float(np.mean(np.sum(residual**2, axis=1)))
    dim = train.shape[1]
    covariance = residual.T @ residual / len(train)
    spectrum, directions = np.linalg.eigh(covariance)
    estimate_seconds = perf_counter() - started
    spectrum = np.maximum(spectrum, args.cov_floor * target_power / dim)
    spectrum *= target_power / spectrum.sum()
    source_scale = np.sqrt(dim * spectrum / target_power)
    source = (directions * source_scale) @ directions.T
    whiten = np.sqrt((target_power / dim) / spectrum)
    encode = directions * whiten
    decode = (directions / whiten).T
    optional = {}
    if "misaligned" in args.arms:
        independent = rotation(dim, args.data_seed + 337_297)
        optional["misaligned_source"] = ((independent * source_scale) @ independent.T).astype(np.float32)
    elapsed = perf_counter() - started
    return {
        "center": center,
        "target_power": target_power,
        "spectrum": spectrum,
        "directions": directions.astype(np.float32),
        "covariance_source": source.astype(np.float32),
        "pca_encode": encode.astype(np.float32),
        "pca_decode": decode.astype(np.float32),
        "covariance_estimation_seconds": estimate_seconds,
        "covariance_setup_seconds": elapsed,
        **optional,
    }


class CoordinateMap:
    def __init__(self, arm, transforms, device):
        self.arm = arm
        self.source_transform = None
        if arm != "isotropic":
            key = "misaligned_source" if arm == "misaligned" else "covariance_source"
            self.source_transform = transforms[key]
        self.forward = None
        if arm == "pca":
            self.forward = torch.as_tensor(transforms["pca_encode"], device=device)
            self.backward = torch.as_tensor(transforms["pca_decode"], device=device)
            self.center = torch.as_tensor(transforms["center"], device=device)

    def source(self, points):
        return points if self.source_transform is None else points @ self.source_transform

    def encode(self, points):
        return points if self.forward is None else (points - self.center) @ self.forward

    def decode(self, points):
        return points if self.forward is None else points @ self.backward + self.center

    def velocity_in(self, velocity):
        return velocity if self.forward is None else velocity @ self.forward

    def velocity_out(self, velocity):
        return velocity if self.forward is None else velocity @ self.backward


def fit(train, coordinates, target_power, args, seed, device):
    dim = train.shape[1]
    torch.manual_seed(seed)
    model = DigitVelocity(dim, args.width, args.depth).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, fused=device.type == "cuda")
    draws = rng_for(args.data_seed, 3, seed)
    direction_rng = rng_for(args.data_seed, 4, seed)
    history = []
    matched_cost = 0.0
    assignment_seconds = 0.0
    synchronize(device)
    started = perf_counter()
    for step in range(args.updates):
        source = coordinates.source(source_cloud(draws, args.batch, dim))
        target = train[draws.integers(len(train), size=args.batch)]
        times = draws.random((args.batch, 1), dtype=np.float32)
        matching = perf_counter()
        # Pair in ambient coordinates. Covariance and PCA therefore receive
        # the same match before any coordinates are transformed.
        partner = assignment(source, target, args.group)
        assignment_seconds += perf_counter() - matching
        delta = target[partner] - source
        matched_cost += float(np.mean(np.sum(delta**2, axis=1)))
        points = coordinates.encode(torch.as_tensor(source + times * delta, device=device))
        velocities = coordinates.velocity_in(torch.as_tensor(delta, device=device))
        residual = model(points, torch.as_tensor(times, device=device)) - velocities
        if args.pca_loss == "ambient":
            residual = coordinates.velocity_out(residual)
        flow_loss = residual.square().sum(dim=1).mean()
        projection = flow_loss.new_zeros(())
        loss = flow_loss
        if args.global_weight and step >= args.warmup:
            budget = args.budgets[(step - args.warmup) % len(args.budgets)]
            count = args.endpoint_batch
            start = coordinates.encode(torch.as_tensor(source[:count], device=device))
            sample = coordinates.decode(rollout(model, start, budget))
            truth = torch.as_tensor(target[:count], device=device)
            directions = torch.as_tensor(normalized_directions(direction_rng, dim, args.projections),
                                         device=device)
            projection = projected_error(sample, truth, directions) * (dim / target_power)
            weight = min(1.0, (step - args.warmup + 1) / args.ramp)
            loss = flow_loss + weight * args.global_weight * projection
        fraction = step / max(1, args.updates - 1)
        optimizer.param_groups[0]["lr"] = args.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        ema.update_parameters(model)
        if (step + 1) % 250 == 0 or step + 1 == args.updates:
            terms = torch.stack((flow_loss, projection)).detach().cpu().tolist()
            if not all(math.isfinite(value) for value in terms):
                raise RuntimeError(f"Non-finite fit in {dim}D {coordinates.arm} seed {seed}.")
            history.append({"step": step + 1, "flow": terms[0], "global_sw2_squared": terms[1]})
    synchronize(device)
    return ema.module.eval(), {
        "fit_seconds": perf_counter() - started,
        "assignment_seconds": assignment_seconds,
        "mean_squared_pair_cost": matched_cost / args.updates,
        "history": history,
    }


def metrics(outputs, context, basis, ambient_directions, latent_directions, args, reference):
    latent = outputs @ basis[:, :2]
    spill = float(np.mean(target_distance(latent, "moons") > 2 * args.noise))
    orthogonal = orth_rms(outputs, basis)
    record = {
        "ambient_sw2_scaled": math.sqrt(len(basis)) * sw2(
            outputs, context["ambient_projections"], ambient_directions),
        "latent_sw2": sw2(latent, context["latent_projections"], latent_directions),
        "excess_spill": spill - context["target_spill"],
        "orthogonal_rms": orthogonal,
        "orthogonal_rms_error": abs(orthogonal - context["target_orth_rms"]),
    }
    if reference is not None:
        record["endpoint_rmse"] = float(np.sqrt(np.mean(np.sum((outputs - reference)**2, axis=1))))
    return record


@torch.inference_mode()
def evaluate(model, coordinates, basis, pack, args, device):
    clouds, ambient_directions, latent_directions = pack
    balanced = coordinates.source(np.concatenate([item["starts"] for item in clouds]))
    start = coordinates.encode(torch.as_tensor(balanced, device=device))
    generated = {
        str(budget): coordinates.decode(rollout(model, start, budget)).cpu().numpy()
        for budget in args.budgets
    }
    reference_error = None
    if args.reference_steps:
        reference = coordinates.decode(solve(
            model, start, "rk4", args.reference_steps, device_output=True)).cpu().numpy()
        check_count = min(256, len(start))
        coarse = coordinates.decode(solve(
            model, start[:check_count], "rk4", args.reference_steps // 2, device_output=True)).cpu().numpy()
        reference_error = float(np.sqrt(np.mean(np.sum((reference[:check_count] - coarse)**2, axis=1))))
        generated["reference"] = reference
        reference_clouds = reference.reshape(len(clouds), args.eval_points, -1)
    else:
        reference_clouds = [None] * len(clouds)
    results = {}
    for label, sample in generated.items():
        if not np.isfinite(sample).all():
            raise RuntimeError(f"Non-finite evaluation output in {coordinates.arm}, budget {label}.")
        results[label] = [
            metrics(points, context, basis, ambient_directions, latent_directions, args, ref)
            for points, context, ref in zip(sample.reshape(len(clouds), args.eval_points, -1),
                                            clouds, reference_clouds, strict=True)
        ]
    return results, reference_error


def bootstrap_ids(args, cloud_count):
    rng = rng_for(args.data_seed, 9, cloud_count)
    return (
        rng.integers(len(args.seeds), size=(args.bootstrap_draws, len(args.seeds))),
        rng.integers(cloud_count, size=(args.bootstrap_draws, cloud_count)),
    )


def summarize(raw, args):
    summary, contrasts, values = {}, {}, {}
    for split, count in zip(SPLITS, (args.selection_clouds, args.audit_clouds), strict=True):
        indices = bootstrap_ids(args, count)
        summary[split], contrasts[split], values[split] = {}, {}, {}
        budgets = raw[args.arms[0]][str(args.seeds[0])][split]
        for budget in budgets:
            data = {
                arm: {metric: np.array([
                    [entry[metric] for entry in raw[arm][str(seed)][split][budget]] for seed in args.seeds
                ]) for metric in raw[arm][str(args.seeds[0])][split][budget][0]}
                for arm in args.arms
            }
            values[split][budget] = data
            summary[split][budget] = {
                arm: {metric: interval(samples, *indices) for metric, samples in entries.items()}
                for arm, entries in data.items()
            }
            contrasts[split][budget] = {
                f"{a}_minus_{b}": {metric: interval(samples - data[b][metric], *indices)
                                   for metric, samples in data[a].items()}
                for a, b in COMPARISONS if a in data and b in data
            }
    return summary, contrasts, values


def source_summary(coordinates, basis):
    dim = len(basis)
    factor = coordinates.source_transform
    covariance = (2 / dim) * (np.eye(dim) if factor is None else factor.T @ factor)
    along = basis[:, :2]
    latent_power = float(np.trace(along.T @ covariance @ along))
    return {
        "source_covariance_trace": float(np.trace(covariance)),
        "oracle_latent_power": latent_power,
        "oracle_orthogonal_rms": float(np.sqrt(np.trace(covariance) - latent_power)),
    }


def configure_summary(args):
    return {key: value for key, value in vars(args).items() if key not in ("output", "device")}


def save_calibration(output, arrays):
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial.npz")
    np.savez_compressed(temp, **{key: value for key, value in arrays.items() if isinstance(value, np.ndarray)})
    temp.replace(output)


def load_or_fit(checkpoint, config, train, coordinates, target_power, args, seed, device):
    metadata_path = checkpoint.with_suffix(".json")
    metadata = read_config(metadata_path) if checkpoint.exists() and metadata_path.exists() else {}
    if metadata.get("settings") == config:
        model = DigitVelocity(train.shape[1], args.width, args.depth).to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        print(f"Reuse {train.shape[1]}D {coordinates.arm} seed {seed}", flush=True)
        return model, metadata
    print(f"Fit {train.shape[1]}D {coordinates.arm} seed {seed}", flush=True)
    model, metadata = fit(train, coordinates, target_power, args, seed, device)
    metadata["settings"] = config
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint.with_suffix(".partial.pt")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
    temp.replace(checkpoint)
    write_json(metadata_path, metadata)
    return model, metadata


def run(args, device):
    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    settings = configure_summary(args)
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary = {"settings": settings, "device": device_label, "torch": torch.__version__,
               "source_sha256": code_sha, "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "dimensions": {}}
    values = {}
    for dim in args.dims:
        oracle = rotation(dim, args.data_seed)
        train = target_cloud(oracle, args, 10, 0, args.train_points)
        transforms = calibration(train, args)
        training_sha = hashlib.sha256(train.tobytes()).hexdigest()
        save_calibration(args.output / f"d{dim}" / "training_calibration.npz", transforms)
        splits = {
            split: prepare_split(oracle, args, stream, count)
            for split, stream, count in (("selection", 20, args.selection_clouds), ("audit", 21, args.audit_clouds))
        }
        raw, training_times, sources, convergence = {}, {}, {}, {}
        model_macs = args.width * (2 * dim + 1) + (args.depth - 1) * args.width**2
        compute = {}
        for arm in args.arms:
            coordinates = CoordinateMap(arm, transforms, device)
            sources[arm] = source_summary(coordinates, oracle)
            raw[arm], training_times[arm], convergence[arm] = {}, {}, {}
            source_macs = dim**2 if arm != "isotropic" else 0
            representation_macs = 2 * dim**2 if arm == "pca" else 0
            compute[arm] = {
                str(budget): {
                    "nfe": budget,
                    "source_transform_macs_per_sample": source_macs,
                    "representation_transform_macs_per_sample": representation_macs,
                    "network_macs_per_sample": budget * model_macs,
                    "total_macs_per_sample": budget * model_macs + source_macs + representation_macs,
                } for budget in args.budgets
            }
            for seed in args.seeds:
                config = {**settings, "arm": arm, "dim": dim, "seed": seed,
                          "training_sha256": training_sha, "device": device_label,
                          "torch": torch.__version__, "source_sha256": code_sha}
                checkpoint = args.output / f"d{dim}" / "weights" / arm / f"seed{seed}.pt"
                model, metadata = load_or_fit(
                    checkpoint, config, train, coordinates, transforms["target_power"], args, seed, device)
                raw[arm][str(seed)], convergence[arm][str(seed)] = {}, {}
                training_times[arm][str(seed)] = {
                    key: metadata[key] for key in ("fit_seconds", "assignment_seconds", "mean_squared_pair_cost")
                }
                for split, pack in splits.items():
                    local, error = evaluate(model, coordinates, oracle, pack, args, device)
                    raw[arm][str(seed)][split] = local
                    convergence[arm][str(seed)][split] = error
        by_arm, contrasts, values[dim] = summarize(raw, args)
        summary["dimensions"][str(dim)] = {
            "training_array_sha256": training_sha,
            "training_target_centered_power": transforms["target_power"],
            "training_target_orthogonal_rms": orth_rms(train, oracle),
            "training_covariance_eigenvalues": transforms["spectrum"].tolist(),
            "covariance_estimation_seconds": transforms["covariance_estimation_seconds"],
            "covariance_setup_seconds": transforms["covariance_setup_seconds"],
            "sources": sources,
            "compute": compute,
            "rk4_step_doubling_endpoint_rmse": convergence,
            "summary": by_arm,
            "contrasts": contrasts,
            "per_seed_cloud": raw,
            "training_times": training_times,
        }
    if len(args.dims) == 2:
        low, high = sorted(args.dims)
        summary["dimension_interaction"] = {}
        for split, count in zip(SPLITS, (args.selection_clouds, args.audit_clouds), strict=True):
            indices = bootstrap_ids(args, count)
            conditions = summary["dimensions"][str(low)]["contrasts"][split]
            summary["dimension_interaction"][split] = {
                budget: {
                    f"{a}_minus_{b}": {
                        metric: interval(
                            (values[high][split][budget][a][metric] - values[high][split][budget][b][metric])
                            - (sample - values[low][split][budget][b][metric]), *indices)
                        for metric, sample in values[low][split][budget][a].items()
                    }
                    for a, b in COMPARISONS if f"{a}_minus_{b}" in rows
                } for budget, rows in conditions.items()
            }
    write_json(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction" / "overnight" / "ambient_precondition")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dims", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(DEFAULT_ARMS))
    parser.add_argument("--budgets", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--updates", type=int, default=6500)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--ramp", type=int, default=400)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--endpoint-batch", type=int, default=96)
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--train-points", type=int, default=4096)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--orth-rms", type=float, default=0.18)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--pca-loss", choices=("standardized", "ambient"), default="standardized")
    parser.add_argument("--cov-floor", type=float, default=1e-5)
    parser.add_argument("--projections", type=int, default=32)
    parser.add_argument("--eval-projections", type=int, default=128)
    parser.add_argument("--eval-points", type=int, default=2048)
    parser.add_argument("--reference-steps", type=int, default=64,
                        help="Positive even RK4 reference step count, or zero to skip.")
    parser.add_argument("--selection-clouds", type=int, default=3)
    parser.add_argument("--audit-clouds", type=int, default=8)
    parser.add_argument("--bootstrap-draws", type=int, default=4000)
    parser.add_argument("--data-seed", type=int, default=517509)
    args = parser.parse_args()
    counts = (args.updates, args.ramp, args.width, args.depth, args.batch, args.endpoint_batch,
              args.group, args.projections, args.eval_projections, args.eval_points,
              args.selection_clouds, args.audit_clouds, args.bootstrap_draws, args.train_points, *args.budgets)
    lists = (args.dims, args.seeds, args.arms, args.budgets)
    if (min(counts) < 1 or args.batch % args.group or args.endpoint_batch > args.batch
            or args.train_points <= max(args.dims) or not 0 <= args.warmup < args.updates
            or any(not 2 < dim <= MAX_DIM for dim in args.dims)
            or any(len(items) != len(set(items)) for items in lists)
            or args.reference_steps < 0 or args.reference_steps % 2):
        parser.error("Use positive valid sizes, unique grids, dimensions from 3 to 64, and an even reference count.")
    if (min(args.noise, args.orth_rms, args.learning_rate) <= 0 or args.global_weight < 0
            or not 0 < args.cov_floor <= 1):
        parser.error("Use positive noise and learning rate, nonnegative loss weight, and a covariance floor in (0, 1].")
    try:
        device = configure_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    run(args, device)


if __name__ == "__main__":
    main()
