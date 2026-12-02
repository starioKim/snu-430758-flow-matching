"""Measure warmed-up serial sampler latency on a single CUDA device."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, config_hash, read_config, write_json
from train import Velocity, solve

COST_PER_STEP = {"euler": 1, "midpoint": 2}


def time_blocks(config, runs, output):
    if not torch.cuda.is_available():
        raise RuntimeError("The latency benchmark requires a CUDA device.")
    settings = config["experiment"]
    timing = config["latency"]
    device = torch.device("cuda")
    rng = np.random.default_rng(timing["seed"])
    initial = {
        size: torch.tensor(rng.standard_normal((size, 2), dtype=np.float32), device=device)
        for size in timing["batch_sizes"]
    }
    combinations = [(size, method, nfe) for size in timing["batch_sizes"]
                    for method in COST_PER_STEP for nfe in settings[f"{method}_nfe"]]
    pairs = [(seed, group) for seed in settings["seeds"] for group in settings["group_sizes"]]
    models = {}
    training = []
    for seed, group in pairs:
        stem = f"group{group}_seed{seed}"
        metadata = read_config(runs / f"{stem}.json")
        if metadata["config_hash"] != config_hash(config):
            raise ValueError(f"Configuration mismatch for {stem}.")
        training.append({"seed": seed, "group": group, "seconds": metadata["training_seconds"]})
        model = Velocity(settings["width"], settings["depth"]).to(device).eval()
        model.load_state_dict(torch.load(runs / f"{stem}.pt", map_location="cpu", weights_only=True))
        models[(seed, group)] = model

    jobs = [(seed, group, size, method, nfe) for seed, group in pairs
            for size, method, nfe in combinations]
    records = {job: [] for job in jobs}
    requests = timing["requests_per_block"]
    # Randomize condition order across repeated blocks to reduce timing drift bias.
    for block in range(timing["blocks"]):
        for index in rng.permutation(len(jobs)):
            job = jobs[index]
            seed, group, size, method, nfe = job
            model = models[(seed, group)]
            start = initial[size]
            steps = nfe // COST_PER_STEP[method]
            for _ in range(timing["warmups"]):
                solve(model, start, method, steps, device_output=True)
            torch.cuda.synchronize()
            measured = time.perf_counter()
            for _ in range(requests):
                solve(model, start, method, steps, device_output=True)
                torch.cuda.synchronize()
            records[job].append((time.perf_counter() - measured) / requests)
        print(f"Latency block {block + 1}/{timing['blocks']}", flush=True)

    write_json(output, {
        "experiment_hash": config_hash(config),
        "settings": timing,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "training": training,
        "records": [
            {"seed": seed, "group": group, "batch": size, "method": method, "nfe": nfe,
             "seconds_per_batch_blocks": durations}
            for (seed, group, size, method, nfe), durations in records.items()
        ],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "latency.json")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    time_blocks(read_config(args.config), args.runs, args.output)
