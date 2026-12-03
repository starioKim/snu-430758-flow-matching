"""Prospective thin-moons audit of four frozen training budgets."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from course_clock_audit import sample_scores
from course_cost_control import file_digest, fit_record, generate
from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import bootstrap_weights, prepare, select_regimes, summarize, targets_for
from regimes import regime_configs
from train import Velocity


REGIME = "moons_002"
SEEDS = (3163, 3167, 3169, 3181, 3187, 3191, 3203, 3209)
AUDIT_SEED = 639823
AUDIT_CLOUDS, POINTS_PER_CLOUD = 12, 2048
DRAWS, BOOTSTRAP_SEED = 10000, 639911
ARMS = {"ot16_6500": (16, 6500), "ot16_9300": (16, 9300), "ot16_13000": (16, 13000), "ot64_6500": (64, 6500)}
SOLVERS = {"euler_2": ("euler", 2), "euler_4": ("euler", 4), "rk4_512": ("rk4", 128)}
HORIZON_PAIRS = (("ot16_9300", "ot16_6500"), ("ot16_13000", "ot16_9300"), ("ot16_13000", "ot16_6500"))
REFERENCE_PAIRS = tuple((arm, "ot64_6500") for arm in ARMS if arm != "ot64_6500")


def design(args, config):
    base = config["experiment"]
    if base["updates"] != 6500 or base["data_noise"] != 0.02 or base["target_kind"] != "moons":
        raise ValueError("The fixed design requires the original 6500-update thin-moons recipe.")
    return {
        "regime": REGIME, "noise": base["data_noise"], "seeds": list(SEEDS),
        "arms": {arm: {"group": group, "updates": updates} for arm, (group, updates) in ARMS.items()},
        "base_config_sha256": config_hash(config), "manifest_sha256": file_digest(args.manifest),
        "source_commit": args.source_commit,
        "source_sha256": {name: file_digest(ROOT / name) for name in (
            "course_fit_horizon.py", "course_cost_control.py", "train.py", "regimes.py",
            "course_clock_audit.py", "overnight_baselines.py", "overnight_evaluation.py", "flow.py",
        )},
        "audit": {"master_seed": AUDIT_SEED, "selection_clouds": 3, "disjoint_clouds": AUDIT_CLOUDS,
                  "points_per_cloud": POINTS_PER_CLOUD, "solvers": {key: list(value) for key, value in SOLVERS.items()},
                  "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED},
        "primary": {
            "euler_4_support_w1_sigma": [list(pair) for pair in HORIZON_PAIRS],
            "euler_2_sw2": [list(pair) for pair in REFERENCE_PAIRS],
        },
        "schedule": "Every arm is a cold fit with the same paired RNG seed and its own cosine horizon.",
        "selection": "Arms and contrasts are fixed before fitting. All models are frozen before test draws are prepared.",
        "fit_threads": 1,
    }


def receipt_path(work, arm, seed):
    return work / "weights" / arm / f"seed{seed}.json"


def train_shard(args, settings):
    arms = tuple(ARMS)
    for i, seed in enumerate(SEEDS):
        if i % 2 != args.shard:
            continue
        order = arms[i % len(arms):] + arms[:i % len(arms)]
        for arm in order:
            group, updates = ARMS[arm]
            receipt = fit_record(receipt_path(args.work, arm, seed), dict(settings, updates=updates), group, seed)
            print(f"{arm} seed {seed}: {receipt['process_cpu_seconds']:.2f}s process CPU.", flush=True)


def frozen_fits(args, settings):
    frozen = {}
    for arm, (group, updates) in ARMS.items():
        frozen[arm] = {}
        for seed in SEEDS:
            path = receipt_path(args.work, arm, seed)
            if not path.is_file() or not path.with_suffix(".pt").is_file():
                raise ValueError(f"Audit requires all frozen fits, including {arm}/{seed}.")
            frozen[arm][str(seed)] = fit_record(path, dict(settings, updates=updates), group, seed)
    fit_lock = args.work / "fit_completion_lock.json"
    write_json(fit_lock, {"prospective_design_sha256": file_digest(args.work / "design_lock.json"), "fits": frozen})
    return frozen, file_digest(fit_lock)


def audit_arms(args, settings, fits):
    data = args.work / "data"
    prepare(data, args.manifest, AUDIT_SEED, POINTS_PER_CLOUD, (3, AUDIT_CLOUDS), list(SEEDS))
    protocol = read_config(data / "index.json")
    regime, = select_regimes(protocol, (REGIME,))
    target = targets_for(data, regime, "audit")
    with np.load(data / "data" / REGIME / "starts.npz", allow_pickle=False) as cloud:
        starts = torch.from_numpy(cloud["audit"])
    values, sample_hashes = {}, {}
    for arm, receipts in fits.items():
        sample_hashes[arm] = {}
        rows = []
        for seed, receipt in receipts.items():
            checkpoint = receipt_path(args.work, arm, seed).with_suffix(".pt")
            if file_digest(checkpoint) != receipt["checkpoint_sha256"]:
                raise ValueError(f"Frozen teacher changed at {checkpoint}.")
            field = Velocity(settings["width"], settings["depth"]).eval()
            field.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            output = {name: generate(field, starts, solver, steps) for name, (solver, steps) in SOLVERS.items()}
            reference = output["rk4_512"]
            rows.append({name: sample_scores(sample, reference, target, regime) for name, sample in output.items()})
            sample_hashes[arm][seed] = {name: hashlib.sha256(sample.tobytes()).hexdigest()
                                        for name, sample in output.items()}
        values[arm] = {name: {metric: np.stack([row[name][metric] for row in rows])
                              for metric in rows[0][name]} for name in SOLVERS}
        print(f"Scored {arm}, all eight paired seeds and 12 sealed clouds.", flush=True)
    return values, sample_hashes, target["starts_sha256"]


def estimates(values, fits):
    weights = bootstrap_weights(len(SEEDS), AUDIT_CLOUDS, DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    means = {arm: {solver: {metric: summarize(x, weights) for metric, x in row.items()}
                   for solver, row in settings.items()} for arm, settings in values.items()}

    def difference(left, right, solver, metric):
        delta = values[left][solver][metric] - values[right][solver][metric]
        return {**summarize(delta, weights), "seed_means": delta.mean(axis=1).tolist()}

    paired = {f"{left}_minus_{right}": {
        solver: {metric: difference(left, right, solver, metric) for metric in values[left][solver]}
        for solver in SOLVERS
    } for left, right in (*HORIZON_PAIRS, *REFERENCE_PAIRS)}
    cpu = {"mean_seconds": {}, "relative_to_ot64": {}}
    for arm, receipts in fits.items():
        seconds = np.array([receipt["process_cpu_seconds"] for receipt in receipts.values()])
        cpu["mean_seconds"][arm] = summarize(np.repeat(seconds[:, None], AUDIT_CLOUDS, axis=1), weights)
    base_time = cpu["mean_seconds"]["ot64_6500"]["mean"]
    cpu["relative_to_ot64"] = {arm: item["mean"] / base_time for arm, item in cpu["mean_seconds"].items()}
    return {"arm_means": means, "paired_candidate_minus_reference": paired, "fit_cpu": cpu}


def run(args):
    config = dict(regime_configs(args.manifest))[REGIME]
    plan = design(args, config)
    lock = args.work / "design_lock.json"
    if args.phase == "freeze" and not lock.exists():
        write_json(lock, plan)
    if read_config(lock) != plan:
        raise ValueError("Reproduction settings differ from the prospective design lock.")
    if args.phase == "freeze":
        print(f"Frozen design {file_digest(lock)}.", flush=True)
        return
    settings = config["experiment"]
    if args.phase == "fit":
        train_shard(args, settings)
        return
    fits, locked_sha = frozen_fits(args, settings)
    values, sample_hashes, starts_sha = audit_arms(args, settings, fits)
    report = {
        "design": plan, "design_lock_sha256": file_digest(lock), "fit_completion_lock_sha256": locked_sha,
        "test_starts_sha256": starts_sha, "audit_threads": args.threads,
        "checkpoint_sha256_by_seed": {arm: {seed: row["checkpoint_sha256"] for seed, row in fitted.items()}
                                      for arm, fitted in fits.items()},
        "sample_sha256_by_seed": sample_hashes,
        **estimates(values, fits),
        "scope": "Absolute scores and pointwise crossed seed/cloud intervals on a new thin-moons cohort. "
                 "Fit time is process CPU time under one thread; inference costs here are fixed neural calls "
                 "with the same network architecture. Each horizon includes its full planned cosine schedule.",
    }
    write_json(args.out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "audit"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_fit_horizon.json")
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.phase == "fit" and (args.shard is None or args.threads != 1):
        parser.error("A fit invocation requires a shard and one thread.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        run(args)
