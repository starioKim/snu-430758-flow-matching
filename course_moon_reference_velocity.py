"""Fit the paired velocity-only controls for the Moon factorial reference-flow audit."""

import argparse
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from course_moon_midpoint import scaled_updates
from course_moon_rollout_factorial import SEED_SHARDS, STANDARD
from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json
from synthetic_width_repair import REGIME
from train import configure_device


ARMS = ("velocity", "velocity_time_matched")
CALIBRATION_SEEDS = ((18301, 18307), (18311, 18313), (18329, 18341))
TARGET_SECONDS = 27.75
TIME_TOLERANCE = .05
FACTORIAL_RECEIPT = ROOT / "results/overnight/moon_rollout_factorial.json"
FACTORIAL_REFERENCE = ROOT / "results/overnight/moon_flow_reference.json"
OUTPUT = ROOT / "results/overnight/moon_flow_reference_velocity.json"
QUALITY = ("sw2", "true_width_w1_sigma", "true_angular_bin_mass_tv")
SOLVERS = ("euler_2", "midpoint_2", "rk4_1024")


def frozen_plan(factorial_work, config):
    receipt = read_config(FACTORIAL_RECEIPT)
    original = receipt["protocol"]
    if (original != read_config(factorial_work / "protocol.json") or original["regime"] != REGIME
            or original["group"] != GROUP or original["standard_updates"] != STANDARD
            or original["fit_seed_shards"] != [list(shard) for shard in SEED_SHARDS]
            or original["objective"] != OBJECTIVE or original["config_sha256"] != config_hash(config)
            or original["source_sha256"]["joint_rollout.py"] != file_digest(ROOT / "joint_rollout.py")):
        raise ValueError("The archived Moon factorial protocol does not match the shared trainer and seed shards.")
    seed_lists = [*original["fit_seed_shards"], original["timing_seeds"], *CALIBRATION_SEEDS]
    seeds = [seed for draw in seed_lists for seed in draw]
    if len(set(seeds)) != len(seeds):
        raise ValueError("All companion timing seeds must be distinct from the factorial and audit fit seeds.")
    audit_pack = factorial_work / "clouds/audit.npz"
    if file_digest(audit_pack) != receipt["audit_sha256"]:
        raise ValueError("The original frozen Moon factorial audit pack changed.")
    return {
        "regime": REGIME, "config_sha256": config_hash(config), "group": GROUP,
        "objective": OBJECTIVE, "objective_name": "velocity", "standard_updates": STANDARD,
        "fit_seed_shards": [list(shard) for shard in SEED_SHARDS], "audit": original["audit"],
        "factorial_receipt_sha256": file_digest(FACTORIAL_RECEIPT), "audit_sha256": receipt["audit_sha256"],
        "factorial_work": str(factorial_work.resolve()),
        "archived_width_only_seconds": {name: receipt["mean_fit_seconds"][name]
                                        for name in ("euler_width", "midpoint_width")},
        "target_seconds": TARGET_SECONDS, "absolute_relative_match_tolerance": TIME_TOLERANCE,
        "calibration_seeds": [list(value) for value in CALIBRATION_SEEDS],
        "calibration": "Warm up for 300 velocity updates. Use one 6500-update calibration fit to predict a longer "
                       "count. Time that count on a second seed, then apply one proportional correction. Round "
                       "both predictions to the nearest 100 and use at least 6600 updates for the longer arm.",
        "target_rationale": "27.75 seconds approximates the midpoint of the archived standard Euler and midpoint "
                            "width-only A6000 fit times. The target uses archived fit timing alone.",
        "trainer_sha256": file_digest(ROOT / "joint_rollout.py"),
    }


def fit_record(work, settings, stage, arm, seed, updates, device):
    path = work / "weights" / stage / arm / f"seed{seed}.pt"
    meta = path.with_suffix(".json")
    identity = {"arm": arm, "seed": seed, "updates": updates, "objective": "velocity", "training_solver": None,
                "protocol_sha256": file_digest(work / "protocol.json"), "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(device), "host_threads": torch.get_num_threads()}
    if meta.is_file():
        receipt = read_config(meta)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"A cached fit differs from its receipt at {path}.")
        return receipt
    model, stats = fit(settings, SimpleNamespace(**OBJECTIVE, updates=updates), GROUP, seed, "velocity", device)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temp)
    temp.replace(path)
    receipt = {"identity": identity, "checkpoint_sha256": file_digest(path), "checkpoint": str(path.relative_to(work)),
               "fit_seconds": stats["fit_seconds"], "node": platform.node(), "slurm_job": os.environ["SLURM_JOB_ID"],
               "partition": os.environ["SLURM_JOB_PARTITION"], "assignment_group": GROUP}
    write_json(meta, receipt)
    print(f"{stage}: {arm}, seed {seed}, {updates} updates, {receipt['fit_seconds']:.2f}s.", flush=True)
    return receipt


def calibrate(work, settings, shard, device):
    path = work / "timing" / f"shard{shard}.json"
    if path.exists():
        return read_config(path)
    base_seed, check_seed = CALIBRATION_SEEDS[shard]
    fit(settings, SimpleNamespace(**OBJECTIVE, updates=300), GROUP, base_seed, "velocity", device)
    base = fit_record(work, settings, "calibration", "standard", base_seed, STANDARD, device)
    proposed = max(STANDARD + 100, scaled_updates(STANDARD, TARGET_SECONDS, base["fit_seconds"]))
    check = fit_record(work, settings, "calibration", "predicted_long", check_seed, proposed, device)
    longer = max(STANDARD + 100, scaled_updates(proposed, TARGET_SECONDS, check["fit_seconds"]))
    timing = {"shard": shard, "calibration_seeds": [base_seed, check_seed], "target_seconds": TARGET_SECONDS,
              "standard_fit": base, "predicted_long_fit": check, "frozen_updates": {ARMS[0]: STANDARD, ARMS[1]: longer},
              "calibration_node": platform.node()}
    frozen_json(path, timing)
    print(f"Frozen shard {shard} update counts {timing['frozen_updates']}.", flush=True)
    return timing


def fit_shard(work, settings, shard):
    device = configure_device("cuda")
    if (os.environ.get("SLURM_JOB_PARTITION") != "a6000" or "cxl" in platform.node().lower()
            or torch.cuda.device_count() != 1 or "RTX A6000" not in torch.cuda.get_device_name(device)
            or torch.get_num_threads() != 1):
        raise ValueError("Run with one RTX A6000 and one CPU thread in the a6000 Slurm partition.")
    timing = calibrate(work, settings, shard, device)
    if timing["calibration_node"] != platform.node():
        raise ValueError("This shard's calibration was obtained on a different node. Use a new work directory.")
    for index, seed in enumerate(SEED_SHARDS[shard]):
        for arm in (ARMS if (index + shard) % 2 == 0 else ARMS[::-1]):
            fit_record(work, settings, "audit", arm, seed, timing["frozen_updates"][arm], device)


def combine(work, plan, output):
    fits = {arm: [] for arm in ARMS}
    timing = []
    protocol_sha = file_digest(work / "protocol.json")
    for shard, seeds in enumerate(SEED_SHARDS):
        receipt = read_config(work / "timing" / f"shard{shard}.json")
        if receipt["shard"] != shard or receipt["calibration_seeds"] != list(CALIBRATION_SEEDS[shard]):
            raise ValueError(f"Wrong calibration record for shard {shard}.")
        timing.append(receipt)
        for arm in ARMS:
            for seed in seeds:
                path = work / "weights" / "audit" / arm / f"seed{seed}.json"
                row = read_config(path)
                identity = row["identity"]
                if ((identity["arm"], identity["seed"], identity["updates"], identity["protocol_sha256"]) !=
                    (arm, seed, receipt["frozen_updates"][arm], protocol_sha)
                        or "RTX A6000" not in identity["gpu"] or row["partition"] != "a6000"
                        or receipt["calibration_node"] != row["node"] or row["assignment_group"] != GROUP
                        or row["checkpoint_sha256"] != file_digest(work / row["checkpoint"])):
                    raise ValueError(f"Invalid fit receipt at {path}.")
                fits[arm].append(row)
    means = {arm: float(np.mean([row["fit_seconds"] for row in rows])) for arm, rows in fits.items()}
    by_shard = [{"shard": value["shard"], "seconds": {
        arm: float(np.mean([row["fit_seconds"] for row in fits[arm] if row["identity"]["seed"] in seeds])) for arm in ARMS
    }} for value, seeds in zip(timing, SEED_SHARDS, strict=True)]
    calibrated_ratio = means[ARMS[1]] / TARGET_SECONDS
    write_json(output, {"protocol": plan, "fit_lock_sha256": protocol_sha, "fits": fits,
                        "audit_sha256": plan["audit_sha256"], "timing_shards": timing,
                        "mean_fit_seconds": means, "mean_fit_seconds_by_shard": by_shard,
                        "control_over_time_target_ratio": calibrated_ratio,
                        "mean_within_five_percent_of_target": abs(calibrated_ratio - 1) <= TIME_TOLERANCE,
                        "control_over_each_archived_width_arm_ratio": {
                            arm: means[ARMS[1]] / time for arm, time in plan["archived_width_only_seconds"].items()
                        }})
    print(f"Saved {output}. Mean seconds {means}.", flush=True)


def report(fit_path, velocity_path, factorial_path, output):
    fitted, velocity, factorial = [read_config(path) for path in (fit_path, velocity_path, factorial_path)]
    base = read_config(FACTORIAL_RECEIPT)
    plans = [doc["protocol"] for doc in (velocity, factorial)]
    common = ("regime", "config_sha256", "fit_seed_shards", "audit_sha256", "audit_shape",
              "solver_and_steps", "reference", "bootstrap_draws", "bootstrap_seed")
    if (any(plans[0][key] != plans[1][key] for key in common) or fitted["audit_sha256"] != plans[0]["audit_sha256"]
            or plans[0]["source_receipt_sha256"] != file_digest(fit_path)
            or plans[1]["source_receipt_sha256"] != file_digest(FACTORIAL_RECEIPT)
            or plans[0]["reference"] != "rk4_1024"):
        raise ValueError("Reference receipts must use the same frozen seed, target, start, solver and bootstrap protocol.")
    plan = plans[0]
    count = sum(map(len, plan["fit_seed_shards"]))
    shape = (count, plan["audit_shape"][0])
    weights = bootstrap_weights(*shape, plan["bootstrap_draws"], np.random.default_rng(plan["bootstrap_seed"]))

    def describe(values):
        return {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}

    def paired(left, ref, solver, metric):
        width = np.asarray(factorial["scores"][left][solver][metric]["by_seed_and_cloud"])
        control = np.asarray(velocity["scores"][ref][solver][metric]["by_seed_and_cloud"])
        if width.shape != shape or control.shape != shape:
            raise ValueError("Metric rows differ from the audited seed and cloud axes.")
        return width - control

    contrasts = {}
    for arm in ("euler_width", "midpoint_width"):
        for ref in ARMS:
            label = f"{arm}_minus_{ref}"
            coarse_penalty = {
                solver: {metric: describe(paired(arm, ref, solver, metric) - paired(arm, ref, SOLVERS[-1], metric))
                         for metric in QUALITY} for solver in SOLVERS[:-1]
            }
            velocity_seconds = np.asarray([row["fit_seconds"] for row in fitted["fits"][ref]])
            width_seconds = np.asarray([row["fit_seconds"] for row in base["fits"][arm]])
            ratios = (weights[0] @ velocity_seconds) / (weights[0] @ width_seconds)
            ratio = float(velocity_seconds.mean() / width_seconds.mean())
            contrasts[label] = {
                "budget_relation": "equal updates" if ref == ARMS[0] else "duration calibrated",
                "observed_velocity_over_width_time_ratio": ratio,
                "paired_time_ratio_ci95": np.quantile(ratios, [.025, .975]).tolist(),
                "mean_time_within_five_percent": abs(ratio - 1) <= TIME_TOLERANCE,
                "paired_width_training_minus_velocity_by_solver": {
                    solver: {metric: describe(paired(arm, ref, solver, metric)) for metric in QUALITY}
                    for solver in SOLVERS},
                "coarse_effect_minus_checked_flow_effect": coarse_penalty,
            }
    write_json(output, {
        "protocol": plan, "fit_manifest": fitted, "velocity_reference_sha256": file_digest(velocity_path),
        "factorial_reference_sha256": file_digest(factorial_path), "scores": velocity["scores"],
        "coarse_minus_fine": velocity["coarse_minus_fine"], "convergence": velocity["convergence"],
        "endpoint_receipts": velocity["endpoint_receipts"], "paired_contrasts": contrasts,
        "interpretation": "Negative score differences favor width training. The checked RK4 reference compares "
                          "the endpoints of the fitted flows. Subtracting this effect from the coarse-solver "
                          "effect measures how their relative performance changes at the chosen low call count.",
    })
    print(f"Wrote paired velocity controls and checked-flow contrasts to {output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "combine", "report"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--factorial-work", type=Path, help="Original frozen Moon factorial directory for freeze.")
    parser.add_argument("--shard", type=int, choices=range(len(SEED_SHARDS)))
    parser.add_argument("--out", type=Path, help="Override the combined fit manifest or final reference result path.")
    parser.add_argument("--factorial-reference", type=Path, default=FACTORIAL_REFERENCE)
    parser.add_argument("--velocity-reference", type=Path, help="Checked evaluator output. Defaults to reference.json in --work.")
    args = parser.parse_args()
    if args.phase == "report":
        report(args.work / "fit_manifest.json", args.velocity_reference or args.work / "reference.json",
               args.factorial_reference, args.out or OUTPUT)
        return
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    lock = args.work / "protocol.json"
    if args.phase == "freeze":
        if args.factorial_work is None:
            parser.error("freeze requires --factorial-work")
        frozen_json(lock, frozen_plan(args.factorial_work, config))
    else:
        plan = read_config(lock)
        if (plan["trainer_sha256"] != file_digest(ROOT / "joint_rollout.py")
                or plan["config_sha256"] != config_hash(config) or plan["objective"] != OBJECTIVE):
            raise ValueError("The shared velocity trainer or configuration differs from the frozen protocol.")
        if args.phase == "fit":
            if args.shard is None:
                parser.error("fit requires --shard")
            fit_shard(args.work, config["experiment"], args.shard)
        else:
            combine(args.work, plan, args.out or args.work / "fit_manifest.json")


if __name__ == "__main__":
    main()
