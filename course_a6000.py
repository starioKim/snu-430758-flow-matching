"""Calibrate and audit a matched-training-time OT comparison on one RTX A6000."""

import argparse
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch

import course_cost_control as cpu
from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import prepare, select_regimes
from regimes import regime_configs
from train import configure_device, fit, synchronize


REGIMES = ("moons_002", "ring8_002")
TIME_TOLERANCE = .05


def settings_digest(settings):
    return config_hash({"benchmark": {}, "experiment": settings})


def fit_on_device(path, settings, group, seed, environment, device):
    checkpoint = path.with_suffix(".pt")
    identity = {
        "settings": settings_digest(settings), "group": group, "seed": seed,
        "updates": settings["updates"], "environment": environment,
    }
    if path.exists():
        record = read_config(path)
        if record["identity"] != identity or record["checkpoint_sha256"] != cpu.file_digest(checkpoint):
            raise ValueError(f"Existing fit differs from the requested fit at {path}.")
        return record
    synchronize(device)
    started = time.process_time()
    model, stats = fit(settings, seed, group, device)
    host_seconds = time.process_time() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp.pt")
    torch.save({name: tensor.cpu() for name, tensor in model.state_dict().items()}, temporary)
    temporary.replace(checkpoint)
    record = {
        "identity": identity, "checkpoint_sha256": cpu.file_digest(checkpoint),
        "process_cpu_seconds": host_seconds, "training_wall_seconds": stats["training_seconds"],
        "assignment_wall_seconds": stats["assignment_seconds"], "loss_at_intervals": stats["loss_at_intervals"],
    }
    write_json(path, record)
    print(f"{path.parent.name} seed {seed}: {stats['training_seconds']:.3f}s fit, "
          f"{stats['assignment_seconds']:.3f}s assignment.", flush=True)
    return record


def mean_fit_seconds(records):
    return float(np.mean([record["training_wall_seconds"] for record in records]))


def update_count(updates, ratio):
    return max(100, round(updates * ratio / 100) * 100)


def calibrate(root, settings, environment, device, budget_receipt):
    lock = root / "fit_budget_lock.json"
    signature = {"settings": settings_digest(settings), "environment": environment,
                 "replayed_budget_sha256": cpu.file_digest(budget_receipt) if budget_receipt else None}
    if lock.is_file():
        receipt = read_config(lock)
        if receipt["signature"] != signature:
            raise ValueError(f"Timing lock differs from this trainer or device at {lock}.")
        return receipt
    if budget_receipt:
        saved = read_config(budget_receipt)["calibration"]
        if saved["signature"]["settings"] != signature["settings"]:
            raise ValueError("Budget receipt belongs to a different training configuration.")
        receipt = {**saved, "signature": signature}
        write_json(lock, receipt)
        return receipt

    fit(dict(settings, updates=100), cpu.CALIBRATION_SEEDS[0], 16, device)
    baseline = {"ot16": [], "ot64": []}
    for i, seed in enumerate(cpu.CALIBRATION_SEEDS):
        for group in ((16, 64) if i % 2 == 0 else (64, 16)):
            arm = f"ot{group}"
            path = root / "calibration" / arm / f"seed{seed}.json"
            baseline[arm].append(fit_on_device(path, settings, group, seed, environment, device))
    reference_time = mean_fit_seconds(baseline["ot64"])
    initial = update_count(settings["updates"], reference_time / mean_fit_seconds(baseline["ot16"]))
    pilot = []
    for seed in cpu.CALIBRATION_SEEDS:
        path = root / "calibration" / f"ot16_{initial}" / f"seed{seed}.json"
        pilot.append(fit_on_device(path, dict(settings, updates=initial), 16, seed, environment, device))
    final = update_count(initial, reference_time / mean_fit_seconds(pilot))
    receipt = {
        "signature": signature, "calibration_seeds": list(cpu.CALIBRATION_SEEDS), "baseline": baseline,
        "initial_ot16_updates": initial, "initial_ot16_fits": pilot, "final_ot16_updates": final,
        "matching_rule": "Estimate the OT-16 budget from 6500-update calibration fits and refine once with timed fits at that budget. Round to the nearest 100 updates.",
        "relative_time_tolerance": TIME_TOLERANCE,
    }
    write_json(lock, receipt)
    return receipt


def train_regime(args, settings, experiment_hash):
    device = configure_device("cuda")
    device_name = torch.cuda.get_device_name(device)
    if "RTX A6000" not in device_name or "cxl" in platform.node().lower():
        raise ValueError(f"An RTX A6000 on a standard node is required. Found {device_name}.")
    environment = {
        "device": device_name, "host": platform.node(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "numpy": np.__version__, "scipy": scipy.__version__, "cpu_threads": torch.get_num_threads(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "trainer_sha256": cpu.file_digest(ROOT / "train.py"),
    }
    root = args.work / args.regime
    calibration = calibrate(root, settings, environment, device, args.budget_receipt)
    updates = dict.fromkeys(cpu.ARMS, settings["updates"])
    updates["ot16_time_matched"] = calibration["final_ot16_updates"]
    print(f"{args.regime}: frozen update budgets {updates} before scoring.", flush=True)
    records = {arm: [] for arm in cpu.ARMS}
    for i, seed in enumerate(cpu.FIT_SEEDS):
        offset = i % len(cpu.ARMS)
        for arm in (*cpu.ARMS[offset:], *cpu.ARMS[:offset]):
            group = 64 if arm == "ot64" else 16
            path = root / arm / f"seed{seed}.json"
            records[arm].append(fit_on_device(path, dict(settings, updates=updates[arm]), group,
                                               seed, environment, device))
    wall = {arm: mean_fit_seconds(values) for arm, values in records.items()}
    ratio = wall["ot16_time_matched"] / wall["ot64"]
    write_json(root / "training.json", {
        "regime": args.regime, "experiment_sha256": experiment_hash, "environment": environment,
        "calibration": calibration, "updates": updates, "fit_seeds": list(cpu.FIT_SEEDS), "fit_receipts": records,
        "mean_training_loop_wall_seconds": wall,
        "mean_cpu_assignment_wall_seconds": {
            arm: float(np.mean([record["assignment_wall_seconds"] for record in values]))
            for arm, values in records.items()
        },
        "matched_ot16_to_ot64_wall_ratio": ratio, "within_five_percent": abs(ratio - 1) <= TIME_TOLERANCE,
    })
    print(f"{args.regime}: realized wall-time ratio {ratio:.4f}; fits sealed.", flush=True)


def score_regime(args, settings, experiment_hash):
    configure_device("cpu")
    training = read_config(args.work / args.regime / "training.json")
    if training["experiment_sha256"] != experiment_hash or training["fit_seeds"] != list(cpu.FIT_SEEDS):
        raise ValueError("Saved training receipts do not match the audit protocol.")
    data = args.work / "data"
    prepare(data, args.manifest, cpu.AUDIT_SEED, cpu.POINTS, (3, cpu.AUDIT_CLOUDS), list(cpu.FIT_SEEDS))
    protocol = read_config(data / "index.json")
    regime, = select_regimes(protocol, (args.regime,))
    results = cpu.score(args.work, settings, regime, training["fit_receipts"])
    archive = read_config(ROOT / f"results/overnight/course_cost_{args.regime}.json")
    if (archive["audit_protocol"] != protocol
            or archive["audit"]["test_starts_sha256"] != results["test_starts_sha256"]):
        raise ValueError("A6000 and archived CPU results must use the same audit draws.")
    write_json(args.work / args.regime / "result.json", {
        **training, "audit_protocol": protocol, "bootstrap_seed": cpu.BOOTSTRAP_SEED,
        "bootstrap_draws": cpu.DRAWS, "audit": results, "evaluation_device": "CPU",
        "cpu_comparison": {
            "receipt_sha256": cpu.file_digest(ROOT / f"results/overnight/course_cost_{args.regime}.json"),
            "timing_basis": "CPU process time", "contrast": archive["audit"]["ot16_minus_ot64"]["ot16_time_matched"],
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "score"))
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--budget-receipt", type=Path, help="Replay the frozen update budget of a published A6000 result.")
    args = parser.parse_args()
    if args.budget_receipt and args.phase != "train":
        parser.error("--budget-receipt only applies to the training phase.")
    config = dict(regime_configs(args.manifest))[args.regime]
    operation = train_regime if args.phase == "train" else score_regime
    operation(args, config["experiment"], config_hash(config))


if __name__ == "__main__":
    main()
