"""Fit empirical cluster transports with zero or a few neural evaluations."""

import argparse
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn.functional import one_hot
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, assignment, config_hash, write_json
from prototype_affine import SORTED_BATCH_MINIMUM, sorted_affine
from regimes import regime_configs, target_sampler
from terminal_transport import read_starts, write_candidate
from train import configure_device, solve, synchronize


K = 8
_DATA_SEED = 394811
_CALLS = {"euler": 1, "midpoint": 2}


class ClusterPrior(nn.Module):
    """Allocate one Gaussian coordinate to a cluster and recycle its residual."""

    def __init__(self, probabilities, means, factors):
        super().__init__()
        self.sort_by_prototype = False
        self.register_buffer("probabilities", torch.as_tensor(probabilities, dtype=torch.float64))
        self.register_buffer("means", torch.as_tensor(means, dtype=torch.float32))
        self.register_buffer("factors", torch.as_tensor(factors, dtype=torch.float32))

    def route(self, starts):
        # Float64 avoids CDF saturation near the tails of ordinary Gaussian inputs.
        uniform = torch.special.ndtr(starts[:, 0].double())
        boundaries = self.probabilities.cumsum(dim=0)
        clusters = torch.bucketize(uniform, boundaries[:-1], right=True)
        left = (boundaries - self.probabilities)[clusters]
        within = (uniform - left) / self.probabilities[clusters]
        precision = torch.finfo(within.dtype).eps
        first = torch.special.ndtri(within.clamp(precision, 1 - precision)).to(starts.dtype)
        return torch.cat((first[:, None], starts[:, 1:]), dim=1), clusters

    def decode(self, whitened, clusters):
        if (self.sort_by_prototype and whitened.device.type == "cpu"
                and len(whitened) >= SORTED_BATCH_MINIMUM):
            return sorted_affine(whitened, clusters, self.factors.to(whitened.dtype), self.means.to(whitened.dtype))
        factors = self.factors[clusters].to(whitened.dtype)
        return self.means[clusters].to(whitened.dtype) + torch.bmm(factors, whitened.unsqueeze(2)).squeeze(2)


class LocalVelocity(nn.Module):
    def __init__(self, dimensions, width, depth):
        super().__init__()
        layers = []
        inputs = dimensions + 1 + K
        for _ in range(depth):
            layers.extend((nn.Linear(inputs, width), nn.SiLU()))
            inputs = width
        self.network = nn.Sequential(*layers, nn.Linear(inputs, dimensions))

    def forward(self, points, times, clusters):
        return self.network(torch.cat((points, times, clusters), dim=1))


class ConditionedField:
    def __init__(self, model, condition):
        self.model = model
        self.condition = condition

    def at(self, time, points):
        return self.model(points, points.new_full((len(points), 1), time), self.condition)


@torch.inference_mode()
def sample_clusters(prior, model, starts, solver="euler", nfe=0):
    points, clusters = prior.route(starts)
    if model is not None:
        calls = _CALLS[solver]
        if nfe <= 0 or nfe % calls:
            raise ValueError("The neural budget must fit complete solver steps.")
        conditioned = ConditionedField(model, one_hot(clusters, num_classes=K).to(points.dtype))
        steps = nfe // calls
        points = solve(conditioned, points, solver, steps, device_output=True)
    elif nfe != 0:
        raise ValueError("The affine mixture has zero neural evaluations.")
    return prior.decode(points, clusters)


def stream(seed, stage):
    return np.random.default_rng(np.random.SeedSequence([_DATA_SEED, seed, stage]))


def fit_prior(settings, args, seed, device):
    started = perf_counter()
    sampler = target_sampler(settings["target_kind"])
    sample = sampler(stream(seed, 0), args.train_points, settings["data_noise"])
    fit = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(sample)
    labels = fit.labels_
    counts = np.bincount(labels, minlength=K)
    if not np.all(counts):
        raise ValueError("K-means returned an empty cluster.")
    probabilities = counts / counts.sum()
    means, factors, bank, ridges = [], [], [], []
    dimensions = sample.shape[1]
    for cluster in range(K):
        points = sample[labels == cluster]
        center = points.mean(axis=0)
        centered = points - center
        covariance = centered.T @ centered / max(len(points) - 1, 1)
        ridge = max(args.ridge * np.trace(covariance) / dimensions, 1e-8)
        lower = np.linalg.cholesky(covariance + ridge * np.eye(dimensions))
        means.append(center)
        factors.append(lower)
        ridges.append(ridge)
        bank.append(np.linalg.solve(lower, centered.T).T.astype(np.float32))
    prior = ClusterPrior(probabilities, np.stack(means), np.stack(factors)).to(device)
    synchronize(device)
    return prior, bank, {
        "prior_fit_seconds": perf_counter() - started,
        "cluster_counts": counts.tolist(),
        "cluster_probabilities": probabilities.tolist(),
        "cluster_ridges": ridges,
        "training_points": len(sample),
        "kmeans_inertia": float(fit.inertia_),
        "relative_covariance_ridge": args.ridge,
    }


def fit_local(prior, bank, args, group, seed, device):
    torch.manual_seed(seed)
    rng = stream(seed, 1)
    dimensions = bank[0].shape[1]
    model = LocalVelocity(dimensions, args.width, args.depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, fused=device.type == "cuda")
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    probabilities = prior.probabilities.cpu().numpy()
    indicators = torch.eye(K, device=device)
    shape = (args.batch, dimensions)
    assignment_seconds = assigned_cost = random_cost = 0.0
    visits = np.zeros(K, dtype=np.int64)
    synchronize(device)
    started = perf_counter()
    for update in range(args.updates):
        cluster = rng.choice(K, p=probabilities)
        visits[cluster] += 1
        source = rng.standard_normal(shape, dtype=np.float32)
        samples = bank[cluster][rng.integers(len(bank[cluster]), size=args.batch)]
        times = rng.random((args.batch, 1), dtype=np.float32)
        before = perf_counter()
        targets = samples[assignment(source, samples, group)]
        assignment_seconds += perf_counter() - before
        displacement = targets - source
        random_cost += float(np.sum((samples - source) ** 2) / args.batch)
        assigned_cost += float(np.sum(displacement**2) / args.batch)
        x = torch.from_numpy(source + times * displacement).to(device)
        t = torch.from_numpy(times).to(device)
        expected = torch.from_numpy(displacement).to(device)
        indicator = indicators[cluster].expand(args.batch, K)
        fraction = update / max(args.updates - 1, 1)
        optimizer.param_groups[0]["lr"] = 0.0001 + 0.0019 * (1 + math.cos(math.pi * fraction)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x, t, indicator) - expected).square().mean()
        loss.backward()
        optimizer.step()
        average.update_parameters(model)
    synchronize(device)
    return average.module.eval(), {
        "flow_fit_seconds": perf_counter() - started,
        "assignment_seconds": assignment_seconds,
        "assigned_squared_pair_cost_in_whitened_space": assigned_cost / args.updates,
        "random_squared_pair_cost_in_whitened_space": random_cost / args.updates,
        "cluster_update_counts": visits.tolist(),
        "optimizer_updates": args.updates,
        "final_velocity_mse": float(loss.detach()),
    }


def measure(prior, model, starts, solver, nfe, device, repeats):
    for _ in range(4):
        sample_clusters(prior, model, starts, solver, nfe)
    synchronize(device)
    intervals = []
    for _ in range(repeats):
        before = perf_counter()
        sample_clusters(prior, model, starts, solver, nfe)
        synchronize(device)
        intervals.append(1000 * (perf_counter() - before))
    return float(np.median(intervals))


def save_weights(root, regime, name, seed, prior, model):
    path = root / regime / f"{name}_seed{seed}.pt"
    states = {"probabilities": prior.probabilities.cpu(), "means": prior.means.cpu(),
              "factors": prior.factors.cpu()}
    if model is not None:
        states["flow"] = {name: value.cpu() for name, value in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(states, temp)
    temp.replace(path)
    return path.relative_to(root).as_posix()


def load_clusters(path, device, width=64, depth=2):
    states = torch.load(path, weights_only=True, map_location="cpu")
    prior = ClusterPrior(states["probabilities"], states["means"], states["factors"]).to(device)
    if "flow" not in states:
        return prior, None
    model = LocalVelocity(prior.means.shape[1], width, depth).to(device).eval()
    model.load_state_dict(states["flow"])
    return prior, model


def export(args, regime, setting, seed, starts, shapes, prior, model, solver, nfe, metadata, device):
    outputs = {split: sample_clusters(prior, model, points, solver, nfe) for split, points in starts.items()}
    dimensions = prior.means.shape[1]
    flow_macs = args.width * (dimensions * 2 + 1 + K) + (args.depth - 1) * args.width**2
    ledger = dict(metadata, nfe=nfe, solver=solver, sample_calls={"flow": nfe},
                  macs_per_sample=nfe * flow_macs + dimensions**2,
                  non_neural_work="Gaussian CDF, cluster lookup, inverse CDF, and affine decoding.",
                  timing_batch_size=shapes["selection"][1])
    if args.timing_repetitions:
        timing_input = starts["selection"][:shapes["selection"][1]]
        ledger["sample_ms_per_batch"] = measure(
            prior, model, timing_input, solver, nfe, device, args.timing_repetitions)
    write_candidate(args.output, regime, setting, seed, outputs, shapes, ledger)


def run(args):
    device = configure_device(args.device)
    available = dict(regime_configs(args.config))
    unknown = set(args.regimes or []) - available.keys()
    if unknown:
        raise ValueError(f"Unknown target regimes: {', '.join(sorted(unknown))}")
    for regime, config in available.items():
        if args.regimes and regime not in args.regimes:
            continue
        settings = config["experiment"]
        starts, shapes, start_hash = read_starts(args.data, regime, device)
        seeds = args.seeds if args.seeds is not None else settings["seeds"]
        for seed in seeds:
            prior, bank, costs = fit_prior(settings, args, seed, device)
            common = dict(costs, starts_sha256=start_hash, config_hash=config_hash(config), cluster_count=K,
                          slurm_job=os.environ.get("SLURM_JOB_ID"), training_device=str(device),
                          torch_version=torch.__version__)
            affine = dict(common, method="mixture", objective="empirical_affine",
                          fit_seconds=costs["prior_fit_seconds"])
            if args.weights is not None:
                affine["weights"] = save_weights(args.weights, regime, "mixture_k8_affine", seed, prior, None)
            export(args, regime, "mixture_k8_affine", seed, starts, shapes, prior, None, "affine", 0, affine, device)
            if args.mixture_only:
                print(f"{regime} seed={seed} affine mixture exported", flush=True)
                continue
            for group in args.groups:
                model, stats = fit_local(prior, bank, args, group, seed, device)
                metadata = dict(common, **stats, method="cluster_flow", objective="within_cluster_ot",
                                teacher_group=group, fit_seconds=costs["prior_fit_seconds"] + stats["flow_fit_seconds"],
                                width=args.width, depth=args.depth, batch=args.batch)
                if args.weights is not None:
                    metadata["weights"] = save_weights(args.weights, regime, f"cluster_ot{group}", seed, prior, model)
                for solver, calls in _CALLS.items():
                    for nfe in args.budgets:
                        if nfe % calls:
                            continue
                        setting = f"cluster_ot{group}_{solver}_{nfe}"
                        export(args, regime, setting, seed, starts, shapes, prior, model, solver, nfe, metadata, device)
                print(f"{regime} seed={seed} cluster OT-{group}, fit {metadata['fit_seconds']:.1f}s", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--config", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--data", type=Path, default=ROOT / "overnight" / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "overnight" / "methods")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--groups", type=int, choices=(16, 64), nargs="+", default=[16])
    parser.add_argument("--budgets", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--updates", type=int, default=2800)
    parser.add_argument("--train-points", type=int, default=16384)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--ridge", type=float, default=0.003)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--mixture-only", action="store_true")
    args = parser.parse_args(argv)
    if args.train_points < K or min(args.updates, args.width, args.depth, args.batch, *args.budgets) <= 0:
        parser.error("Training and solver sizes must be positive, with at least K empirical samples.")
    if not args.mixture_only and any(args.batch % group for group in args.groups):
        parser.error("The optimizer batch must be divisible by every requested OT group.")
    if not np.isfinite(args.ridge) or args.ridge <= 0 or args.timing_repetitions < 0:
        parser.error("Use a positive covariance ridge and nonnegative timing repetitions.")
    return args


if __name__ == "__main__":
    run(parse_args())
