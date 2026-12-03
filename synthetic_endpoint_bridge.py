"""Compare endpoint training on paired held-out thin-moon and ring samples."""

import argparse
import hashlib
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from flow import ROOT, assignment, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_evaluation import bootstrap_weights, cloud_metrics, prepare, summarize, targets_for
from regimes import regime_configs, target_sampler
from train import Velocity, solve


REGIMES = ("moons_002", "ring8_002")
SEEDS = (1009, 1013, 1019, 1021, 1031)
ARMS = ("velocity", "endpoint", "velocity_time_matched")
SOLVERS = {"midpoint_2": ("midpoint", 1), "euler_2": ("euler", 2),
           "euler_4": ("euler", 4), "rk4_512": ("rk4", 128)}
CONTRASTS = (("endpoint", "velocity"), ("endpoint", "velocity_time_matched"),
             ("velocity_time_matched", "velocity"))
GROUP = 16
AUDIT_SEED = 1870551
BOOTSTRAP_SEED = 1795201
COUNTS = (3, 12)
POINTS = 2048
OBJECTIVE = {"warmup": 800, "ramp": 600, "budgets": [1, 2, 4], "endpoint_batch": 128,
             "projections": 32, "global_weight": 2.0, "local_weight": 0.35,
             "bandwidth_seed": 1759127}


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_json(path, record):
    if path.exists():
        if read_config(path) != record:
            raise ValueError(f"Use a new work directory for a different protocol: {path}")
    else:
        write_json(path, record)


def fit_arm(work, name, config, arm, seed, updates, device):
    settings = config["experiment"]
    objective = "global" if arm == "endpoint" else "velocity"
    directory = work / "weights" / name / arm
    path = directory / f"seed{seed}.pt"
    metadata = path.with_suffix(".json")
    identity = {"config_sha256": config_hash(config), "fit_seed": seed, "group": GROUP, "arm": arm,
                "objective": objective, **OBJECTIVE, "updates": updates, "torch_version": torch.__version__}
    if metadata.exists():
        receipt = read_config(metadata)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached fit does not match its frozen receipt: {path}")
    else:
        model, stats = fit(settings, SimpleNamespace(**OBJECTIVE, updates=updates), GROUP, seed, objective, device)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.pt")
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)
        receipt = {"identity": identity, "checkpoint_sha256": file_digest(path), "fit": stats}
        write_json(metadata, receipt)
    print(f"{name}, {arm}, seed {seed}: {updates} updates, {receipt['fit']['fit_seconds']:.2f}s", flush=True)
    return receipt


def pairing_digest(settings, seed, updates, *, group=GROUP):
    """Recreate the source, target, time, and index stream used by joint_rollout.fit."""
    rng = np.random.default_rng(seed)
    sample_target = target_sampler(settings["target_kind"])
    batch, noise = settings["optimizer_batch"], settings["data_noise"]
    digest = hashlib.sha256()
    for _ in range(updates):
        source = rng.standard_normal((batch, 2), dtype=np.float32)
        target = sample_target(rng, batch, noise).astype(np.float32)
        times = rng.random((batch, 1), dtype=np.float32)
        pairs = assignment(source, target, group)
        for values in (source, target, times, pairs.astype("<i8", copy=False)):
            digest.update(values.tobytes())
    return digest.hexdigest()


def fit_regime(work, name, config, device, *, replayed_updates=None):
    settings = config["experiment"]
    updates = settings["updates"]
    receipts = {arm: {} for arm in ARMS}
    for index, seed in enumerate(SEEDS):
        # Alternate which of the two standard-length fits runs first.
        arm_order = ARMS[:2] if index % 2 == 0 else tuple(reversed(ARMS[:2]))
        for arm in arm_order:
            receipts[arm][str(seed)] = fit_arm(work, name, config, arm, seed, updates, device)

    means = {arm: float(np.mean([r["fit"]["fit_seconds"] for r in receipts[arm].values()])) for arm in ARMS[:2]}
    proposed = updates * means["endpoint"] / means["velocity"]
    matched = int(round(proposed / 100)) * 100
    plan = {"rule": "Round standard updates times endpoint/velocity mean measured fit time to the nearest 100.",
            "mean_fit_seconds": means, "standard_updates": updates, "unrounded_velocity_updates": proposed,
            "time_matched_velocity_updates": matched, "audit_scores_used": False}
    if replayed_updates is not None:
        matched = replayed_updates
        plan["rule"] = "Reuse archived update count and record current CPU fit times."
        plan["time_matched_velocity_updates"] = matched
    frozen_json(work / "plans" / f"{name}.json", plan)
    for seed in SEEDS:
        receipts["velocity_time_matched"][str(seed)] = fit_arm(
            work, name, config, "velocity_time_matched", seed, matched, device
        )
    return {"time_matching": plan, "fit_receipts": receipts,
            "paired_training_stream_replay": {
                "scope": "Recomputed from the shared seeded trainer's draw and assignment code. All arms use the same stream prefix. The rollout has a separate projection RNG.",
                "updates_in_common_prefix": min(updates, matched),
                "sha256_by_seed": {str(seed): pairing_digest(settings, seed, min(updates, matched)) for seed in SEEDS},
            }}


def evaluate_seed(work, regime, settings, target, starts, arm, seed, device):
    name = regime["name"]
    checkpoint = work / "weights" / name / arm / f"seed{seed}.pt"
    model = Velocity(settings["width"], settings["depth"]).to(device).eval()
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    flat = torch.from_numpy(starts.reshape(-1, 2)).to(device)
    generated = {label: solve(model, flat, method, steps).reshape(starts.shape)
                 for label, (method, steps) in SOLVERS.items()}
    reference = generated["rk4_512"]
    metrics = {}
    for label, sample in generated.items():
        metrics[label] = cloud_metrics(sample, target, regime)
        if label != "rk4_512":
            metrics[label]["endpoint_rmse_to_rk4_512"] = np.sqrt(np.mean(np.sum((sample - reference)**2, axis=2), axis=1))
    tight = solve(model, flat[:256], "rk4", 256)
    reference_difference = float(np.sqrt(np.mean(np.sum((reference[0, :len(tight)] - tight)**2, axis=1))))
    return metrics, reference_difference


def audit_regime(work, regime, config, fits, device, weights):
    name = regime["name"]
    target = targets_for(work / "clouds", regime, "audit")
    with np.load(work / "clouds" / "data" / name / "starts.npz") as archive:
        starts = archive["audit"]
    raw, reference_check = {}, {}
    for arm in ARMS:
        evaluated = [evaluate_seed(work, regime, config["experiment"], target, starts, arm, seed, device)
                     for seed in SEEDS]
        raw[arm] = {
            solver: {metric: np.stack([sample[0][solver][metric] for sample in evaluated])
                     for metric in evaluated[0][0][solver]} for solver in SOLVERS
        }
        reference_check[arm] = {str(seed): values[1] for seed, values in zip(SEEDS, evaluated, strict=True)}
        print(f"Audited {name}, {arm}", flush=True)
    stats = {arm: {solver: {metric: {**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                            for metric, matrix in values.items()} for solver, values in solvers.items()}
             for arm, solvers in raw.items()}
    contrasts = {f"{a}_minus_{b}": {solver: {metric: summarize(matrix - raw[b][solver][metric], weights)
                                            for metric, matrix in values.items()}
                                    for solver, values in raw[a].items()} for a, b in CONTRASTS}
    times = {arm: np.array([fits["fit_receipts"][arm][str(seed)]["fit"]["fit_seconds"] for seed in SEEDS])
             for arm in ARMS}
    mean_times = {arm: float(values.mean()) for arm, values in times.items()}
    time_difference = times["endpoint"] - times["velocity_time_matched"]
    return {
        **fits, "audit_start_pack_sha256": target["starts_sha256"],
        "audit_target_pack_sha256": file_digest(work / "clouds" / "evaluation_targets" / name / "targets.npz"),
        "mean_fit_seconds": mean_times,
        "endpoint_minus_time_matched_fit_seconds": {"mean": float(time_difference.mean()),
                                                       "ci95": np.quantile(weights[0] @ time_difference, [.025, .975]).tolist()},
        "rk4_512_vs_1024_endpoint_rmse_first_256_starts_by_fit": reference_check,
        "results": stats, "paired_contrasts": contrasts,
    }


def read_budget_receipt(path, expected):
    archived = read_config(path)
    protocol = archived["protocol"]
    for field, value in expected.items():
        if field not in ("threads", "reproduce") and protocol.get(field) != value:
            raise ValueError(f"Archived protocol differs at {field}: {path}")
    counts = {}
    for name in REGIMES:
        timing = archived["results"][name]["time_matching"]
        count = timing["time_matched_velocity_updates"]
        standard = expected["fit_configs"][name]["experiment"]["updates"]
        if timing["audit_scores_used"] or timing["standard_updates"] != standard or type(count) is not int or count < 1:
            raise ValueError(f"Invalid frozen training budget for {name}: {path}")
        counts[name] = count
    return counts


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    manifest = ROOT / "regimes_config.json"
    configs = dict(regime_configs(manifest))
    provenance = {
        "primary": {"regime": "moons_002", "solver": "midpoint_2", "metrics": ["sw2", "support_w1_sigma"],
                    "contrast": "endpoint_minus_velocity_time_matched"},
        "secondary": "Thin ring, same-update velocity control, and other fixed sampling solvers.",
        "fit_seeds": list(SEEDS), "group": GROUP, "threads": args.threads,
        "fit_configs": {name: configs[name] for name in REGIMES},
        "endpoint_objective": {**OBJECTIVE, "rollout_solver": "euler", "normalized_weight": 1.0,
                               "normalization": "joint_rollout uses total coordinate variance. Weight 2 in 2D gives the same normalization by mean coordinate variance as MNIST."},
        "audit": {"seed": AUDIT_SEED, "independent_target_and_source_draws": True, "solvers": {k: list(v) for k, v in SOLVERS.items()},
                  "clouds": COUNTS[1], "points_per_cloud": POINTS, "directions": 128,
                  "bootstrap_draws": 10000, "bootstrap_seed": BOOTSTRAP_SEED,
                  "uncertainty": "Crossed resampling of paired fit seeds and independent audit clouds."},
        "timing_scope": "CPU wall time inside the existing synthetic trainer includes setup and minibatch OT. Each cosine schedule spans that arm's update count.",
        "reproduce": f"python synthetic_endpoint_bridge.py --threads {args.threads}",
    }
    replayed_updates = {}
    if args.budget_receipt is not None:
        replayed_updates = read_budget_receipt(args.budget_receipt, provenance)
        provenance["archived_budgets"] = {
            "receipt_sha256": file_digest(args.budget_receipt),
            "time_matched_velocity_updates": replayed_updates,
        }
    frozen_json(args.work / "protocol.json", provenance)
    fitted = {name: fit_regime(args.work, name, configs[name], device, replayed_updates=replayed_updates.get(name))
              for name in REGIMES}
    # Generate and open evaluation clouds only after all update counts and checkpoint receipts exist.
    prepare(args.work / "clouds", manifest, AUDIT_SEED, POINTS, COUNTS, list(SEEDS))
    index = read_config(args.work / "clouds" / "index.json")
    regimes = {regime["name"]: regime for regime in index["regimes"]}
    weights = bootstrap_weights(len(SEEDS), COUNTS[1], 10000, np.random.default_rng(BOOTSTRAP_SEED))
    results = {name: audit_regime(args.work, regimes[name], configs[name], fitted[name], device, weights)
               for name in REGIMES}
    write_json(args.output, {"protocol": provenance, "results": results,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--work", type=Path, default=ROOT / "reproduction/overnight/synthetic_endpoint_bridge")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_endpoint_bridge.json")
    parser.add_argument("--budget-receipt", type=Path, help="Reuse velocity update counts from a published result.")
    options = parser.parse_args()
    if options.threads < 1:
        parser.error("Threads must be positive.")
    if options.budget_receipt is not None and options.budget_receipt.resolve() == options.output.resolve():
        parser.error("Choose a separate --output when replaying an archived budget.")
    run(options)
