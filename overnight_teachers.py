"""Materialize fitted EMA fields for method comparisons without solving evaluation clouds."""

import argparse
import os
from pathlib import Path

import torch

from flow import ROOT, config_hash, read_config, write_json
from regimes import regime_configs
from train import configure_device, fit


def run(args, device):
    for name, config in regime_configs(args.manifest):
        if args.regime and name not in args.regime:
            continue
        settings = config["experiment"]
        directory = args.output / name
        runs = directory / "runs"
        write_json(directory / "config.json", config)
        runs.mkdir(exist_ok=True)
        fingerprint = config_hash(config)
        for seed in args.seeds:
            for group in args.groups:
                stem = runs / f"group{group}_seed{seed}"
                weights, metadata = stem.with_suffix(".pt"), stem.with_suffix(".json")
                if weights.exists() and metadata.exists() and read_config(metadata)["config_hash"] == fingerprint:
                    print(f"Reuse {name}, OT-{group}, seed {seed}", flush=True)
                    continue
                model, stats = fit(settings, seed, group, device)
                temporary = weights.with_suffix(".tmp.pt")
                torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
                temporary.replace(weights)
                write_json(metadata, {
                    "config_hash": fingerprint, "group": group, "seed": seed,
                    "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    "torch": torch.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID"), **stats,
                })
                print(f"{name}, OT-{group}, seed {seed}: {stats['training_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--regime", nargs="+")
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43, 61, 89])
    args = parser.parse_args()
    run(args, configure_device(args.device))
