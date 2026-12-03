"""Compare OT groups at equal updates and approximately equal CPU fit time."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from course_clock_audit import REGIMES, sample_scores
from flow import ROOT, config_hash, read_config, write_json
from overnight_baselines import integrate
from overnight_evaluation import bootstrap_weights, prepare, select_regimes, summarize, targets_for
from regimes import regime_configs
from train import Velocity, fit


FIT_SEEDS = (1213, 1223, 1231, 1237, 1249, 1259, 1277, 1279, 1283, 1289)
CALIBRATION_SEEDS = (1151, 1153, 1163)
AUDIT_SEED = 528127
BOOTSTRAP_SEED = 528413
DRAWS = 10_000
AUDIT_CLOUDS = 12
POINTS = 2_048
DEVICE = torch.device("cpu")
ARMS = ("ot16", "ot64", "ot16_time_matched")


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fit_record(path, settings, group, seed):
    checkpoint = path.with_suffix(".pt")
    settings_hash = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    identity = {"training_config_sha256": settings_hash, "group": group, "seed": seed,
                "updates": settings["updates"], "torch": torch.__version__}
    if path.exists() and checkpoint.exists():
        receipt = read_config(path)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(checkpoint):
            raise ValueError(f"Conflicting checkpoint and fit receipt under {path.parent}.")
        return receipt
    started = time.process_time()
    model, stats = fit(settings, seed, group, DEVICE)
    cpu_seconds = time.process_time() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp.pt")
    torch.save(model.state_dict(), temporary)
    temporary.replace(checkpoint)
    receipt = {"identity": identity, "checkpoint_sha256": file_digest(checkpoint),
               "process_cpu_seconds": cpu_seconds, "training_wall_seconds": stats["training_seconds"],
               "assignment_wall_seconds": stats["assignment_seconds"]}
    write_json(path, receipt)
    return receipt


def calibrate(work, settings, name):
    # Compare process CPU time under the same one-thread setting. Balance fit order.
    fit(dict(settings, updates=100), CALIBRATION_SEEDS[0], 16, DEVICE)
    rows = {16: [], 64: []}
    for i, seed in enumerate(CALIBRATION_SEEDS):
        for group in ((16, 64) if i % 2 == 0 else (64, 16)):
            path = work / name / "calibration" / f"ot{group}_seed{seed}.json"
            rows[group].append(fit_record(path, settings, group, seed))
    averages = {group: float(np.mean([r["process_cpu_seconds"] for r in values]))
                for group, values in rows.items()}
    ratio = averages[64] / averages[16]
    updates = round(settings["updates"] * ratio / 100) * 100
    return {"calibration_seeds": CALIBRATION_SEEDS, "times": rows, "cpu_seconds_means": averages,
            "long_ot16_updates": updates, "original_updates": settings["updates"],
            "rule": "round(standard updates × calibration mean OT64 CPU / mean OT16 CPU, nearest 100)"}


def fit_all(work, settings, name, calibration):
    lock = work / name / "fit_budget_lock.json"
    if lock.exists():
        previous = read_config(lock)
        if any(previous[key] != calibration[key] for key in ("original_updates", "long_ot16_updates")):
            raise ValueError(f"Fit budget has already been locked for {name}. Use a separate work directory.")
    else:
        write_json(lock, calibration)
    print(f"{name}: calibrated OT-16 for {calibration['long_ot16_updates']} updates.", flush=True)
    updates = {arm: settings["updates"] for arm in ARMS}
    updates["ot16_time_matched"] = calibration["long_ot16_updates"]
    records = {arm: [] for arm in ARMS}
    for i, seed in enumerate(FIT_SEEDS):
        # Cycle the order to spread any runtime drift across arms.
        for arm in (*ARMS[i % len(ARMS):], *ARMS[:i % len(ARMS)]):
            group = 64 if arm == "ot64" else 16
            path = work / name / arm / f"seed{seed}.json"
            records[arm].append(fit_record(path, dict(settings, updates=updates[arm]), group, seed))
        print(f"{name}: fit all arms for seed {seed}.", flush=True)
    return calibration, records


def generate(field, starts, solver, steps):
    edges = np.linspace(0., 1., steps + 1).tolist()
    values = torch.cat([
        integrate(field, points, (solver,) * steps, edges)
        for points in starts.reshape(-1, 2).split(4_096)
    ])
    return values.numpy().astype(np.float64).reshape(starts.shape)


def score(work, settings, regime, records):
    name = regime["name"]
    data = work / "data"
    target = targets_for(data, regime, "audit")
    with np.load(data / "data" / name / "starts.npz") as pack:
        starts = torch.as_tensor(pack["audit"], dtype=torch.float32)
    weights = bootstrap_weights(len(FIT_SEEDS), len(starts), DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    all_scores = {}
    for arm, receipts in records.items():
        rows = []
        for seed, receipt in zip(FIT_SEEDS, receipts, strict=True):
            checkpoint = work / name / arm / f"seed{seed}.pt"
            if receipt["checkpoint_sha256"] != file_digest(checkpoint):
                raise ValueError(f"Fit receipt mismatch for {checkpoint}.")
            field = Velocity(settings["width"], settings["depth"]).eval()
            field.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            reference = generate(field, starts, "rk4", 128)
            rows.append({f"euler_{n}": sample_scores(generate(field, starts, "euler", n), reference, target, regime)
                         for n in (2, 4)})
        all_scores[arm] = {solver: {metric: np.stack([row[solver][metric] for row in rows])
                                   for metric in metrics}
                           for solver, metrics in rows[0].items()}
        print(f"{name}: evaluated {arm} on the sealed test clouds.", flush=True)
    reference = all_scores["ot64"]
    timings = {arm: [record["process_cpu_seconds"] for record in receipts] for arm, receipts in records.items()}
    return {
        "means": {arm: {solver: {m: summarize(value, weights) for m, value in by_metric.items()}
                        for solver, by_metric in scores.items()} for arm, scores in all_scores.items()},
        "ot16_minus_ot64": {
            arm: {solver: {m: summarize(matrix - reference[solver][m], weights) for m, matrix in by_metric.items()}
                  for solver, by_metric in all_scores[arm].items()}
            for arm in ("ot16", "ot16_time_matched")
        },
        "long_minus_standard_ot16": {
            solver: {m: summarize(matrix - all_scores["ot16"][solver][m], weights)
                     for m, matrix in by_metric.items()}
            for solver, by_metric in all_scores["ot16_time_matched"].items()
        },
        "cpu_seconds_means": {arm: float(np.mean(values)) for arm, values in timings.items()},
        "ot16_cpu_fraction_of_ot64": {arm: float(np.mean(timings[arm]) / np.mean(timings["ot64"]))
                                      for arm in ("ot16", "ot16_time_matched")},
        "test_starts_sha256": target["starts_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-receipt", type=Path, help="Replay the update count in a published result.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = dict(regime_configs(args.manifest))[args.regime]
    settings = config["experiment"]
    if args.budget_receipt is None:
        calibration = calibrate(args.work, settings, args.regime)
        replayed_budget_sha256 = None
    else:
        source = read_config(args.budget_receipt)
        calibration = source["calibration"]
        archived_regime, = select_regimes(source["audit_protocol"], (args.regime,))
        if (source["regime"] != args.regime or calibration["original_updates"] != settings["updates"]
                or calibration["long_ot16_updates"] <= 0
                or archived_regime["training_config_hash"] != config_hash(config)):
            raise ValueError("The published budget receipt does not match this regime and trainer.")
        replayed_budget_sha256 = file_digest(args.budget_receipt)
    calibration, receipts = fit_all(args.work, settings, args.regime, calibration)
    data = args.work / "data"
    prepare(data, args.manifest, AUDIT_SEED, POINTS, (3, AUDIT_CLOUDS), list(FIT_SEEDS))
    protocol = read_config(data / "index.json")
    regime, = select_regimes(protocol, (args.regime,))
    write_json(args.out, {
        "regime": args.regime,
        "calibration": calibration,
        "replayed_budget_sha256": replayed_budget_sha256,
        "audit_protocol": protocol,
        "fit_receipts": receipts,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "audit": score(args.work, settings, regime, receipts),
    })


if __name__ == "__main__":
    main()
