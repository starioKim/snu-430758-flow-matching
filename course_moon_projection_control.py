"""Fit the matched thin-moon controls with only the projected endpoint penalty."""

import argparse
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import torch

from course_moon_rollout_factorial import ENDPOINTS
from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from regimes import regime_configs
from synthetic_endpoint_bridge import file_digest, frozen_json
from train import configure_device


BASE = ROOT / "results/overnight/moon_rollout_factorial.json"
SOLVERS = {"euler_projection": "euler_2", "midpoint_projection": "midpoint_2"}


def fit_one(work, plan, settings, arm, seed, device):
    solver = SOLVERS[arm]
    path = work / "weights" / arm / f"seed{seed}.pt"
    meta = path.with_suffix(".json")
    identity = {
        "seed": seed, "arm": arm, "training_solver": solver,
        "updates": plan["standard_updates"], "protocol_sha256": file_digest(work / "protocol.json"),
        "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
    }
    if meta.exists():
        existing = read_config(meta)
        if existing["identity"] != identity or existing["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached checkpoint differs from its receipt: {path}.")
        return
    objective = SimpleNamespace(**plan["objective"], updates=plan["standard_updates"])
    model, stats = fit(settings, objective, plan["group"], seed, "global", device,
                       endpoint_rollout=ENDPOINTS[solver])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(path)
    write_json(meta, {
        "identity": identity, "fit_seconds": stats["fit_seconds"], "checkpoint": str(path.relative_to(work)),
        "checkpoint_sha256": file_digest(path), "node": platform.node(),
        "partition": os.environ["SLURM_JOB_PARTITION"], "slurm_job": os.environ["SLURM_JOB_ID"],
    })
    print(arm, seed, f"{stats['fit_seconds']:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "combine"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--audit-pack", type=Path, required=True)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    old = read_config(BASE)
    prior = old["protocol"]
    config = dict(regime_configs(ROOT / "regimes_config.json"))[prior["regime"]]
    if (config_hash(config) != prior["config_sha256"] or file_digest(args.audit_pack) != old["audit_sha256"]
            or any(file_digest(ROOT / name) != digest for name, digest in prior["source_sha256"].items())):
        raise ValueError("The factorial code, configuration, or audit inputs changed.")
    plan = {name: prior[name] for name in ("regime", "config_sha256", "group", "standard_updates",
                                           "objective", "fit_seed_shards")}
    plan.update({"width_weight": 0, "coverage_weight": 0, "arms": SOLVERS,
                 "factorial_receipt_sha256": file_digest(BASE),
                 "source_sha256": file_digest(Path(__file__))})
    lock = args.work / "protocol.json"
    if args.phase == "freeze":
        frozen_json(lock, plan)
        return
    if read_config(lock) != plan:
        raise ValueError("Freeze the matched protocol before fitting.")
    if args.phase == "fit":
        shards = plan["fit_seed_shards"]
        if args.shard not in range(len(shards)):
            parser.error("fit requires one of the frozen shard indices")
        if os.environ.get("SLURM_JOB_PARTITION") != "a6000" or "cxl" in platform.node().lower():
            raise ValueError("Use the a6000 partition.")
        device = configure_device("cuda")
        if "RTX A6000" not in torch.cuda.get_device_name(device):
            raise ValueError("An RTX A6000 is required.")
        for index, seed in enumerate(shards[args.shard]):
            arms = tuple(SOLVERS)
            for arm in arms if (index + args.shard) % 2 == 0 else reversed(arms):
                fit_one(args.work, plan, config["experiment"], arm, seed, device)
    else:
        fits = {}
        seeds = [seed for shard in plan["fit_seed_shards"] for seed in shard]
        for arm in SOLVERS:
            fits[arm] = []
            for seed in seeds:
                row = read_config(args.work / "weights" / arm / f"seed{seed}.json")
                identity = row["identity"]
                if ((identity["seed"], identity["arm"], identity["training_solver"], identity["updates"],
                     identity["protocol_sha256"], row["partition"]) !=
                    (seed, arm, SOLVERS[arm], plan["standard_updates"], file_digest(lock), "a6000")
                        or row["checkpoint_sha256"] != file_digest(args.work / row["checkpoint"])):
                    raise ValueError(f"Unexpected checkpoint for {arm}/{seed}.")
                fits[arm].append(row)
        write_json(args.work / "fit_manifest.json", {"protocol": plan, "audit_sha256": old["audit_sha256"],
                                                     "fits": fits})


if __name__ == "__main__":
    main()
