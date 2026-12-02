"""Check a fixed-budget contrast with nested sample and projection counts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, read_config, write_json
from overnight_baselines import open_teacher
from overnight_evaluation import bootstrap_weights, cloud_metrics, summarize
from regimes import target_distance, target_sampler
from train import configure_device, solve


def clouds_for(regime, master, count, clouds):
    sample = target_sampler(regime["target_kind"])
    starts, real, replicated = [], [], []
    for cloud in range(clouds):
        streams = np.random.SeedSequence([master, cloud]).spawn(3)
        starts.append(np.random.default_rng(streams[0]).standard_normal((count, 2), dtype=np.float32))
        real.append(sample(np.random.default_rng(streams[1]), count, regime["sigma"]))
        replicated.append(sample(np.random.default_rng(streams[2]), count, regime["sigma"]))
    return tuple(np.stack(values) for values in (starts, real, replicated))


def reference(points, directions, regime):
    angles = np.arange(directions) * (np.pi / directions)
    projections = np.stack((np.cos(angles), np.sin(angles)))
    radii = np.sort(np.stack([target_distance(cloud, regime["target_kind"]) for cloud in points])
                    / regime["sigma"], axis=1)
    return {
        "targets": points, "directions": projections, "projections": np.sort(points @ projections, axis=1),
        "support": radii, "outside_2sigma": (radii > 2).mean(axis=1),
    }


@torch.inference_mode()
def endpoints(model, starts, device, batch):
    initial = torch.as_tensor(starts.reshape(-1, starts.shape[-1]), device=device)
    return {
        name: torch.cat([solve(model, x, name, steps, device_output=True)
                         for x in initial.split(batch)]).cpu().numpy().reshape(starts.shape)
        for name, steps in (("euler", 4), ("midpoint", 2))
    }


def compare_regime(args, regime, number, device):
    name = regime["name"]
    seeds = regime["training_seeds"]
    starts, target, real_replicate = clouds_for(regime, args.seed + number, max(args.points), args.clouds)
    sampled, receipts = [], []
    for seed in seeds:
        model, receipt = open_teacher(args.teachers / name, 16, seed, device)
        sampled.append(endpoints(model, starts, device, args.solve_batch))
        receipts.append({"training_seed": seed, "teacher_sha256": receipt["teacher_sha256"]})
        print(f"{name}: replayed OT-16 seed {seed}", flush=True)
    weights = bootstrap_weights(len(seeds), args.clouds, args.draws, np.random.default_rng(args.bootstrap_seed))
    results = {}
    for size in args.points:
        variants = {}
        for projections in args.projections:
            truth = reference(target[:, :size], projections, regime)
            metrics = {
                method: [cloud_metrics(item[method][:, :size], truth, regime) for item in sampled]
                for method in ("euler", "midpoint")
            }
            keys = ("sw2", "support_w1_sigma", "excess_outside_2sigma")
            matrices = {method: {key: np.stack([sample[key] for sample in values]) for key in keys}
                        for method, values in metrics.items()}
            real_floor = cloud_metrics(real_replicate[:, :size], truth, regime)
            reports = {method: {key: summarize(value, weights) for key, value in values.items()}
                       for method, values in matrices.items()}
            reports["midpoint_minus_euler"] = {
                key: summarize(matrices["midpoint"][key] - matrices["euler"][key], weights) for key in keys
            }
            reports["real_vs_real"] = {
                key: summarize(np.broadcast_to(real_floor[key], (len(seeds), args.clouds)), weights) for key in keys
            }
            variants[projections] = reports
        results[size] = variants
    return {"teacher_receipts": receipts, "scores": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "overnight/confirm/index.json")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/confirm_teachers_cpu")
    parser.add_argument("--regimes", nargs="+", default=("moons_002", "moons_012"))
    parser.add_argument("--points", nargs="+", type=int, default=(512, 2048, 8192))
    parser.add_argument("--projections", nargs="+", type=int, default=(128, 512))
    parser.add_argument("--clouds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=712243)
    parser.add_argument("--solve-batch", type=int, default=4096)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=916547)
    parser.add_argument("--output", type=Path, default=ROOT / "overnight/sample_size_robustness.json")
    args = parser.parse_args()
    if min(args.clouds, *args.points, *args.projections) < 2 or min(args.solve_batch, args.draws) < 1:
        parser.error("Use at least two clouds, samples and directions, and positive simulation budgets.")
    chosen = [(i, row) for i, row in enumerate(read_config(args.index)["regimes"]) if row["name"] in args.regimes]
    if {row["name"] for _, row in chosen} != set(args.regimes):
        parser.error("Each requested regime must exist in the evaluation index.")
    device = configure_device(args.device)
    report = {
        "group": 16, "calls_per_method": 4,
        "draw_seed": args.seed, "clouds": args.clouds, "projection_grid": "uniform over [0,pi)",
        "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed,
        "samples": "Each size takes the same prefix of independent starts and real target draws.",
        "regimes": {row["name"]: compare_regime(args, row, i, device) for i, row in chosen},
    }
    write_json(args.output, report)


if __name__ == "__main__":
    main()
