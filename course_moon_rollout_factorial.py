"""Isolate the train and evaluation solver effects at fixed thin-moon loss weights."""

import argparse
import math
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from course_moon_coverage import Coverage, evaluate, report_scores
from course_moon_midpoint import midpoint_endpoint, rotated, scaled_updates
from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit, rollout
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs, target_sampler
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json
from synthetic_width_repair import REGIME, SOLVERS, WidthProfile, cloud_pack
from train import configure_device, synchronize


SEED_SHARDS = ((18013, 18041, 18049), (18059, 18061, 18077), (18089, 18097, 18119))
TIMING_SEEDS = (18121, 18127, 18131)
REFERENCE_SEED, REFERENCE_POINTS = 5624909, 16384
AUDIT = {"seed": 5624917, "clouds": 16, "points": 2048}
BOOTSTRAP_SEED, DRAWS = 5624923, 10000
WIDTH, STANDARD = .04, 6500
TIME_TOLERANCE = .05
ARMS = {"euler_width": ("euler_2", 0.), "euler_coverage": ("euler_2", .25),
        "midpoint_width": ("midpoint_2", 0.), "midpoint_coverage": ("midpoint_2", .25),
        "mixed_width": ("mixed_euler", 0.)}
LONG = {"euler_width_time_matched": "euler_width", "midpoint_width_time_matched": "midpoint_width"}
EVAL = {name: SOLVERS[name] for name in ("euler_2", "midpoint_2")}
OUTPUT = ROOT / "results/overnight/moon_rollout_factorial.json"


def euler_endpoint(model, start, _budget):
    return rollout(model, start, 2)


ENDPOINTS = {"euler_2": euler_endpoint, "midpoint_2": midpoint_endpoint, "mixed_euler": None}


def protocol(config, profile):
    fixed_sources = ("course_moon_rollout_factorial.py", "joint_rollout.py", "course_moon_coverage.py",
                     "course_moon_midpoint.py", "synthetic_width_repair.py")
    return {
        "regime": REGIME, "config_sha256": config_hash(config), "group": GROUP,
        "source_sha256": {name: file_digest(ROOT / name) for name in fixed_sources},
        "width_weight": WIDTH, "standard_updates": STANDARD, "objective": OBJECTIVE,
        "arms": {name: list(values) for name, values in ARMS.items()}, "long_width_controls": LONG,
        "fit_seed_shards": [list(shard) for shard in SEED_SHARDS], "timing_seeds": list(TIMING_SEEDS),
        "audit": AUDIT, "evaluation_solvers": {name: list(recipe) for name, recipe in EVAL.items()},
        "support": profile.receipt, "coverage_reference_seed": REFERENCE_SEED,
        "coverage_reference_points": REFERENCE_POINTS,
        "coverage": {"cdf_knots": 15, "cdf_bandwidth": .035, "branch_temperature_in_bank_rms": 2.},
        "primary": "At coverage zero and 6500 updates, compare training on midpoint2 versus Euler2 "
                   "on each evaluation solver and subtract the two paired effects.",
        "training": "The factorial arms use exactly two additional network calls for each active endpoint loss. "
                    "The mixed-Euler bridge keeps the original 1/2/4 call cycle. Every arm shares fit RNG streams by seed.",
        "time_control": "On each A6000 shard, four 6500-update timings use one disjoint calibration seed. "
                        "If coverage costs >5% more than width-only at fixed updates, round the longer width-only "
                        "update count from the fit-time ratio to the nearest 100 and fit at that count. Otherwise "
                        "reuse the standard width-only arm. Match is checked against actual held-out fit times.",
        "time_tolerance": TIME_TOLERANCE, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
        "uncertainty": "Pointwise paired percentile intervals crossing the common fit-seed and independent "
                       "target-cloud axes. The same bootstrap weights are used for all scores and interactions.",
    }


def fit_record(work, settings, profile, coverage, device, stage, name, seed, count):
    base = LONG.get(name, name)
    integrator, mass = ARMS[base]
    checkpoint = work / "weights" / stage / name / f"seed{seed}.pt"
    meta = checkpoint.with_suffix(".json")
    identity = {"arm": name, "seed": seed, "updates": count, "training_solver": integrator,
                "protocol_sha256": file_digest(work / "protocol.json"),
                "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(device)}
    if checkpoint.is_file() and meta.is_file():
        receipt = read_config(meta)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(checkpoint):
            raise ValueError(f"Conflicting fit receipt at {meta}.")
        return receipt

    def penalty(samples, truth):
        points = torch.cat((samples.detach(), truth)).cpu().numpy()
        distances, nearest = profile.tree.query(points, k=1)
        n = len(samples)
        nodes = torch.as_tensor(profile.nodes.numpy()[nearest[:n]], dtype=samples.dtype, device=device)
        target = torch.as_tensor(np.sort(distances[n:]), dtype=samples.dtype, device=device)
        radius = torch.linalg.vector_norm(samples - nodes, dim=1).sort().values
        width = WIDTH * (radius - target).abs().mean() / profile.scale
        return width + mass * coverage.loss(samples) if mass else width

    synchronize(device)
    model, stats = fit(settings, SimpleNamespace(**OBJECTIVE, updates=count), GROUP, seed, "global", device,
                       endpoint_penalty=penalty, endpoint_rollout=ENDPOINTS[integrator])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".tmp.pt")
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
    temporary.replace(checkpoint)
    receipt = {"identity": identity, "fit_seconds": stats["fit_seconds"],
               "checkpoint_sha256": file_digest(checkpoint), "checkpoint": str(checkpoint.relative_to(work)),
               "node": platform.node(), "slurm_job": os.environ["SLURM_JOB_ID"], "partition": os.environ["SLURM_JOB_PARTITION"]}
    write_json(meta, receipt)
    print(f"{stage}: {name}, seed {seed}, {count} updates, {receipt['fit_seconds']:.2f}s.", flush=True)
    return receipt


def timing_lock(args, plan, settings, profile, coverage, device):
    index = args.shard
    if args.budget_receipt is not None:
        source = read_config(args.budget_receipt)
        previous = source["timing_shards"][index]
        if source["protocol"] != plan or previous["shard"] != index:
            raise ValueError("Budget replay must preserve the original factorial protocol and shard order.")
        return {"shard": index, "timing_seed": TIMING_SEEDS[index], "counts": previous["counts"],
                "replayed_budget_sha256": file_digest(args.budget_receipt)}

    seed = TIMING_SEEDS[index]
    fit(settings, SimpleNamespace(**OBJECTIVE, updates=300), GROUP, seed, "velocity", device)
    factorial = [name for name in ARMS if name != "mixed_width"]
    fits = {name: fit_record(args.work, settings, profile, coverage, device, "timing", name, seed, STANDARD)
            for name in rotated(factorial, index)}
    seconds = {name: row["fit_seconds"] for name, row in fits.items()}
    counts = dict.fromkeys(ARMS, STANDARD)
    for control, base in LONG.items():
        target = seconds[base.replace("_width", "_coverage")]
        observed = seconds[base]
        counts[control] = scaled_updates(STANDARD, target, observed) if target / observed > 1 + TIME_TOLERANCE else STANDARD
    return {"shard": index, "timing_seed": seed, "counts": counts, "calibration_fits": fits,
            "calibration_seconds": seconds, "replayed_budget_sha256": None}


def train_shard(args, plan, settings, profile):
    device = configure_device("cuda")
    if (os.environ.get("SLURM_JOB_PARTITION") != "a6000" or "cxl" in platform.node().lower()
            or "RTX A6000" not in torch.cuda.get_device_name(device)):
        raise ValueError("Fit only inside the a6000 Slurm partition on an RTX A6000.")
    coverage = Coverage(profile, settings, device)
    target = target_sampler(settings["target_kind"])(np.random.default_rng(REFERENCE_SEED), REFERENCE_POINTS,
                                                     settings["data_noise"])
    with torch.no_grad():
        coverage.reference = coverage.features(torch.as_tensor(target, dtype=torch.float32, device=device))
    timing = timing_lock(args, plan, settings, profile, coverage, device)
    frozen_json(args.work / "timing" / f"shard{args.shard}.json", timing)
    counts = timing["counts"]
    active = [name for name, count in counts.items() if name not in LONG or count != STANDARD]
    for index, seed in enumerate(SEED_SHARDS[args.shard]):
        for name in rotated(active, 2 * index + args.shard):
            fit_record(args.work, settings, profile, coverage, device, "audit", name, seed, counts[name])


def load_fits(work, timing, protocol_sha):
    fits = {name: [] for name in (*ARMS, *LONG)}
    for index, (seeds, locked) in enumerate(zip(SEED_SHARDS, timing, strict=True)):
        if locked["shard"] != index or locked["timing_seed"] != TIMING_SEEDS[index]:
            raise ValueError("The timing receipts changed shard order or timing seed.")
        for arm in fits:
            updates = locked["counts"][arm]
            if (arm in ARMS and updates != STANDARD) or updates < STANDARD:
                raise ValueError(f"Invalid frozen updates for {arm} in shard {index}.")
            name = LONG[arm] if arm in LONG and updates == STANDARD else arm
            for seed in seeds:
                receipt = read_config(work / "weights/audit" / name / f"seed{seed}.json")
                identity = receipt["identity"]
                if (identity["seed"], identity["arm"], identity["updates"], identity["protocol_sha256"]) != (
                    seed, name, updates, protocol_sha
                ) or receipt["partition"] != "a6000" or "RTX A6000" not in identity["gpu"]:
                    raise ValueError(f"Incompatible fit receipt for {arm}, seed {seed}.")
                fits[arm].append(receipt)
    return fits


def interactions(scores, weights):
    def delta(arm1, arm0, solver, metric):
        return scores[arm1][solver][metric] - scores[arm0][solver][metric]

    train_by_eval, train_by_coverage = {}, {}
    for level in ("width", "coverage"):
        train_by_eval[level] = {
            metric: summarize(delta(f"midpoint_{level}", f"euler_{level}", "midpoint_2", metric)
                              - delta(f"midpoint_{level}", f"euler_{level}", "euler_2", metric), weights)
            for metric in scores["euler_width"]["euler_2"]
        }
    for solver in EVAL:
        train_by_coverage[solver] = {
            metric: summarize(delta("midpoint_coverage", "midpoint_width", solver, metric)
                              - delta("euler_coverage", "euler_width", solver, metric), weights)
            for metric in scores["euler_width"][solver]
        }
    return {"train_midpoint_minus_euler_at_eval_midpoint_minus_euler": train_by_eval,
            "coverage_effect_train_midpoint_minus_euler": train_by_coverage}


def combine(args, plan, settings, profile):
    timing = [read_config(args.work / "timing" / f"shard{index}.json") for index in range(len(SEED_SHARDS))]
    fits = load_fits(args.work, timing, file_digest(args.work / "protocol.json"))
    _, cloud_sha = cloud_pack(args.work, profile, settings, "audit", design=AUDIT)
    results = {name: evaluate(args.work, rows, settings, "audit", EVAL) for name, rows in fits.items()}
    pairs = [
        ("midpoint_width", "euler_width"), ("midpoint_coverage", "euler_coverage"),
        ("euler_coverage", "euler_width"), ("midpoint_coverage", "midpoint_width"),
        ("euler_width", "mixed_width"), ("midpoint_width", "mixed_width"),
        ("euler_coverage", "euler_width_time_matched"), ("midpoint_coverage", "midpoint_width_time_matched"),
    ]
    weights = bootstrap_weights(sum(map(len, SEED_SHARDS)), AUDIT["clouds"], DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    seconds = {name: np.array([fit["fit_seconds"] for fit in rows]) for name, rows in fits.items()}
    matches = {}
    for name, base in LONG.items():
        coverage = base.replace("_width", "_coverage")
        ratio = float(seconds[name].mean() / seconds[coverage].mean())
        draws = (weights[0] @ seconds[name]) / (weights[0] @ seconds[coverage])
        matches[name] = {"coverage_arm": coverage, "control_over_coverage_mean_time_ratio": ratio,
                         "paired_seed_ratio_ci95": np.quantile(draws, [.025, .975]).tolist(),
                         "mean_within_five_percent": abs(ratio - 1) <= TIME_TOLERANCE}
    write_json(args.out, {"protocol": plan, "timing_shards": timing, "fits": fits, "audit_sha256": cloud_sha,
                          "mean_fit_seconds": {name: float(values.mean()) for name, values in seconds.items()},
                          "time_matches": matches, "interactions": interactions(results, weights),
                          **report_scores(results, pairs, weights)})
    print(f"Saved the held-out factorial and paired interactions at {args.out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "combine"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=range(len(SEED_SHARDS)))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--budget-receipt", type=Path, help="Replay published longer update counts instead of recalibrating.")
    args = parser.parse_args()
    if args.phase == "fit" and args.shard is None:
        parser.error("fit requires --shard")
    torch.set_num_threads(1)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    profile = WidthProfile(config)
    path = args.work / "protocol.json"
    plan = protocol(config, profile)
    if args.phase == "freeze":
        frozen_json(path, plan)
        return
    frozen = read_config(path)
    scale = "training_rms_nearest_bank_distance"
    if not math.isclose(profile.scale, frozen["support"][scale], rel_tol=1e-12):
        raise ValueError("The fixed training support scale changed.")
    profile.scale = plan["support"][scale] = frozen["support"][scale]
    if frozen != plan:
        raise ValueError("Freeze the unchanged protocol before running this phase.")
    if args.phase == "fit":
        train_shard(args, plan, config["experiment"], profile)
    else:
        combine(args, plan, config["experiment"], profile)


if __name__ == "__main__":
    main()
