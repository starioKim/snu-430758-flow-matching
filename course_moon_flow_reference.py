"""Trace each frozen thin-moon field to its own checked RK4 endpoint."""

import argparse
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from course_error_decomposition import decompose, quantiles
from flow import ROOT, config_hash, read_config, write_json
from overnight_baselines import integrate
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from regimes import regime_configs
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import sector_mass
from train import Velocity, configure_device


DEFAULT_SOURCE = ROOT / "reproduction/overnight/course_moon_rollout_factorial.BSDwPi"
DEFAULT_RECEIPT = ROOT / "results/overnight/moon_rollout_factorial.json"
OUTPUT = ROOT / "results/overnight/moon_flow_reference.json"
COARSE = {"euler_2": ("euler", 2), "midpoint_2": ("midpoint", 1)}
SUBJECT = {**COARSE, "rk4_512": ("rk4", 128), "rk4_1024": ("rk4", 256)}
CURVE = {**{f"euler_{n}": ("euler", n) for n in (4, 8, 16)},
         **{f"midpoint_{n}": ("midpoint", n // 2) for n in (4, 8, 16)}}
CURVE_ARMS = ("euler_width", "midpoint_width")
REFERENCE = "rk4_1024"
PRECISION = "rk4_1024_fp64_subset"
FP64_CLOUDS = (0, 5, 10, 15)
FP64_POINTS = tuple(range(0, 2048, 32))
DRAWS, BOOTSTRAP_SEED = 10000, 5624933
RMS = "endpoint_rmse_to_rk4_1024"
QUALITY = ("sw2", "true_width_w1_sigma", "true_angular_bin_mass_tv")


def source_manifest(args):
    receipt = read_config(args.source_receipt)
    prior = receipt["protocol"]
    regime = prior["regime"]
    config = dict(regime_configs(ROOT / "regimes_config.json"))[regime]
    if config_hash(config) != prior["config_sha256"] or regime != "moons_002":
        raise ValueError("The trained configuration does not match the frozen thin-moon source.")
    seeds = [seed for shard in prior["fit_seed_shards"] for seed in shard]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("The source requires at least two distinct fit seeds without shard overlap.")
    cloud_sha = file_digest(args.audit_pack)
    if receipt["audit_sha256"] != cloud_sha:
        raise ValueError("The shared audit cloud file differs from the source receipt.")
    for name, rows in receipt["fits"].items():
        if [row["identity"]["seed"] for row in rows] != seeds:
            raise ValueError(f"The model seeds in {name} are not in frozen shard order.")
    sources = ("course_moon_flow_reference.py", "course_error_decomposition.py", "synthetic_width_repair.py",
               "overnight_baselines.py", "train.py", "overnight_conditional.py", "regimes.py")
    plan = {
        "regime": regime, "config_sha256": prior["config_sha256"], "fit_seed_shards": prior["fit_seed_shards"],
        "source_receipt_sha256": file_digest(args.source_receipt), "audit_sha256": cloud_sha,
        "source_code_sha256": {path: file_digest(ROOT / path) for path in sources},
        "source_checkpoints": {name: {str(row["identity"]["seed"]): {
            "path": row["checkpoint"], "sha256": row["checkpoint_sha256"]} for row in rows}
            for name, rows in receipt["fits"].items()},
        "solver_and_steps": {name: list(recipe) for name, recipe in SUBJECT.items()},
        "extra_solver_and_steps": {name: list(recipe) for name, recipe in CURVE.items()},
        "extra_budget_arms": [name for name in CURVE_ARMS if name in receipt["fits"]],
        "reference": REFERENCE, "precision_subset": {"cloud_indices": list(FP64_CLOUDS),
                                                       "point_indices": list(FP64_POINTS), "dtype": "float64"},
        "full_path_dtype": "float32, TF32 disabled", "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
        "uncertainty": "Pointwise paired bootstrap resampling of shared seed and cloud axes. The precision subset "
                       "uses the same rule on its four fixed clouds as a numerical diagnostic.",
        "audit_shape": [16, 2048, 2],
    }
    return plan, receipt, config["experiment"]


def cloud_arrays(args, plan):
    with np.load(args.audit_pack, allow_pickle=False) as pack:
        source, target, directions = (pack[key] for key in ("source", "target", "directions"))
    if (list(source.shape) != plan["audit_shape"] or source.shape != target.shape or source.dtype != np.float32
            or directions.shape[0] != 2 or any(not np.isfinite(a).all() for a in (source, target, directions))):
        raise ValueError("Unexpected shapes or values in the frozen audit pack.")
    return source, target, directions


def endpoint(model, starts, recipe):
    method, steps = recipe
    return integrate(model, starts.reshape(-1, 2), (method,) * steps, np.linspace(0., 1., steps + 1).tolist()).reshape(starts.shape)


def validate_checkpoint(args, record):
    checkpoint = args.source_work / record["path"]
    if file_digest(checkpoint) != record["sha256"]:
        raise ValueError(f"The frozen checkpoint changed: {checkpoint}.")
    return checkpoint


def solve_shard(args, plan, settings):
    device = configure_device("cuda")
    gpu = torch.cuda.get_device_name(device)
    if (os.environ.get("SLURM_JOB_PARTITION") != "a6000" or "RTX A6000" not in gpu
            or "cxl" in platform.node().lower()):
        raise ValueError("Reference integrations must run on A6000s allocated by the a6000 partition.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    starts = torch.as_tensor(cloud_arrays(args, plan)[0], device=device)
    subset = starts[list(FP64_CLOUDS)][:, list(FP64_POINTS)].double()
    for seed in plan["fit_seed_shards"][args.shard]:
        for arm, by_seed in plan["source_checkpoints"].items():
            row = by_seed[str(seed)]
            checkpoint = validate_checkpoint(args, row)
            path = args.work / "endpoints" / arm / f"seed{seed}.npz"
            metadata = path.with_suffix(".json")
            identity = {"protocol_sha256": file_digest(args.work / "protocol.json"), "checkpoint_sha256": row["sha256"],
                        "torch": str(torch.__version__), "gpu": gpu, "arm": arm, "seed": seed}
            if path.is_file() and metadata.is_file():
                previous = read_config(metadata)
                if previous["identity"] != identity or previous["archive_sha256"] != file_digest(path):
                    raise ValueError(f"Unexpected cached endpoint archive at {path}.")
                continue
            began = perf_counter()
            model = Velocity(settings["width"], settings["depth"]).to(device).eval()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            recipes = {**SUBJECT, **CURVE} if arm in CURVE_ARMS else SUBJECT
            arrays = {name: endpoint(model, starts, recipe).cpu().numpy() for name, recipe in recipes.items()}
            arrays[PRECISION] = endpoint(model.double(), subset, SUBJECT[REFERENCE]).cpu().numpy()
            write_arrays(path, **arrays)
            write_json(metadata, {"identity": identity, "archive_sha256": file_digest(path),
                                  "path": str(path.relative_to(args.work)), "node": platform.node(),
                                  "partition": os.environ["SLURM_JOB_PARTITION"], "slurm_job": os.environ["SLURM_JOB_ID"],
                                  "run_seconds_including_archive": perf_counter() - began})
            print(f"Verified and integrated {arm}/seed{seed} in {perf_counter() - began:.1f}s.", flush=True)


def endpoint_errors(sample, reference):
    norm = np.linalg.norm(sample.astype(np.float64) - reference, axis=-1)
    return np.sqrt(np.mean(np.square(norm), axis=1)), norm.max(axis=1)


def score_one(work, protocol_sha, arm, seed, checkpoint_sha, targets, settings):
    path = work / "endpoints" / arm / f"seed{seed}.npz"
    receipt = read_config(path.with_suffix(".json"))
    identity = receipt["identity"]
    if ((identity["protocol_sha256"], identity["checkpoint_sha256"], identity["arm"], identity["seed"])
            != (protocol_sha, checkpoint_sha, arm, seed) or receipt["archive_sha256"] != file_digest(path)
            or receipt["partition"] != "a6000" or "RTX A6000" not in identity["gpu"]):
        raise ValueError(f"Endpoint provenance changed at {path}.")
    with np.load(path, allow_pickle=False) as pack:
        samples = {key: pack[key] for key in pack.files}
    subset = samples.pop(PRECISION)
    expected = set(SUBJECT) | (set(CURVE) if arm in CURVE_ARMS else set())
    if (set(samples) != expected or any(a.shape != targets["shape"] or a.dtype != np.float32
                                        or not np.isfinite(a).all() for a in samples.values())
            or subset.shape != (len(FP64_CLOUDS), len(FP64_POINTS), 2)
            or subset.dtype != np.float64 or not np.isfinite(subset).all()):
        raise ValueError(f"Malformed endpoint arrays at {path}.")

    reference = samples[REFERENCE]
    regime = {"target_kind": settings["target_kind"], "sigma": settings["data_noise"]}
    fine = quantiles(reference, targets, regime)
    scores, decomposition = {}, {}
    for name, values in samples.items():
        projection, radius = fine if name == REFERENCE else quantiles(values, targets, regime)
        errors, maximum = endpoint_errors(values, reference)
        scores[name] = {"sw2": np.sqrt(np.square(projection - targets["projections"]).mean(axis=(1, 2))),
                        "true_width_w1_sigma": np.abs(radius - targets["support"]).mean(axis=1),
                        "true_angular_bin_mass_tv": .5 * np.abs(sector_mass(values, settings) - targets["mass"]).sum(axis=1),
                        RMS: errors, "endpoint_max_distance_to_rk4_1024": maximum}
        if name in COARSE:
            decomposition[name] = decompose(fine, (projection, radius), targets)
    fp32_subset = reference[list(FP64_CLOUDS)][:, list(FP64_POINTS)]
    fp64_rms, fp64_max = endpoint_errors(subset, fp32_subset)
    return scores, decomposition, {"endpoint_rmse": fp64_rms, "endpoint_max_distance": fp64_max}, receipt


def score_arm(entry, *, work, protocol_sha, expected, targets, settings):
    arm, seeds = entry
    rows = [score_one(work, protocol_sha, arm, int(seed), record["sha256"], targets, settings)
            for seed, record in seeds.items()]
    measures, decompositions, precision, receipts = zip(*rows, strict=True)
    scores = {
        solver: {metric: np.stack([row[solver][metric] for row in measures]) for metric in metrics}
        for solver, metrics in measures[0].items()
    }
    replay = {}
    if arm in expected:
        for solver in COARSE:
            replay[solver] = {}
            for metric in QUALITY:
                values = np.asarray(expected[arm][solver][metric]["by_seed_and_cloud"])
                discrepancy = float(np.abs(scores[solver][metric] - values).max())
                threshold = {"sw2": 2e-5, "true_width_w1_sigma": 1e-4,
                             "true_angular_bin_mass_tv": 2 / targets["shape"][1]}[metric]
                if discrepancy > threshold:
                    raise ValueError(f"The A6000 coarse replay differs from the frozen CPU audit for {arm}/{solver}/{metric}.")
                replay[solver][metric] = discrepancy
    decomposition = {solver: {metric: {term: np.stack([row[solver][metric][term] for row in decompositions])
                                        for term in terms} for metric, terms in metrics.items()}
                     for solver, metrics in decompositions[0].items()}
    spot = {metric: np.stack([row[metric] for row in precision]) for metric in precision[0]}
    print(f"Scored all frozen fields in {arm}.", flush=True)
    return arm, scores, decomposition, spot, receipts, replay


def combine(args, plan, prior, settings):
    source, real, directions = cloud_arrays(args, plan)
    targets = {"directions": directions, "shape": source.shape}
    regime = {"target_kind": settings["target_kind"], "sigma": settings["data_noise"]}
    targets["projections"], targets["support"] = quantiles(real, targets, regime)
    targets["mass"] = sector_mass(real, settings)
    worker = partial(score_arm, work=args.work, protocol_sha=file_digest(args.work / "protocol.json"),
                     expected=prior.get("scores", {}), targets=targets, settings=settings)
    with ProcessPoolExecutor(max_workers=args.scoring_workers) as executor:
        rows = list(executor.map(worker, plan["source_checkpoints"].items()))

    seeds = sum(map(len, plan["fit_seed_shards"]))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = bootstrap_weights(seeds, len(source), DRAWS, rng)
    spot_weights = bootstrap_weights(seeds, len(FP64_CLOUDS), DRAWS, rng)

    def describe(values):
        return {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}

    raw, absolute, signed, decomp, spot, convergence, provenance, replay = {}, {}, {}, {}, {}, {}, {}, {}
    for arm, scores, decomposition, precision, receipts, replay_error in rows:
        raw[arm] = scores
        absolute[arm] = {name: {metric: describe(values) for metric, values in metrics.items()}
                         for name, metrics in scores.items()}
        signed[arm] = {name: {metric: describe(scores[name][metric] - scores[REFERENCE][metric]) for metric in QUALITY}
                       for name in scores if name != REFERENCE}
        decomp[arm] = {solver: {metric: {term: describe(value) for term, value in terms.items()}
                               for metric, terms in metrics.items()} for solver, metrics in decomposition.items()}
        spot[arm] = {metric: {**summarize(value, spot_weights), "by_seed_and_cloud": value.tolist(),
                              "max_observed": float(value.max())} for metric, value in precision.items()}
        convergence[arm] = {"rk4_512_minus_rk4_1024_scores": signed[arm]["rk4_512"],
                            "rk4_512_endpoint_rms": absolute[arm]["rk4_512"][RMS],
                            "rk4_512_max_point_distance": float(scores["rk4_512"]["endpoint_max_distance_to_rk4_1024"].max()),
                            "fp64_rk4_1024_minus_fp32_subset": spot[arm]}
        provenance[arm], replay[arm] = receipts, replay_error
    contrasts = {}
    for pair in prior.get("paired_contrasts", {}):
        left, right = pair.split("_minus_")
        contrasts[pair] = {
            solver: {metric: describe(raw[left][solver][metric] - raw[right][solver][metric]) for metric in QUALITY}
            for solver in SUBJECT
        }
    write_json(args.out, {"protocol": plan, "scores": absolute, "coarse_minus_fine": signed,
                          "decomposition": decomp, "convergence": convergence, "paired_arm_contrasts": contrasts,
                          "endpoint_receipts": provenance, "max_coarse_replay_error_by_metric": replay})
    print(f"Saved the checked flow reference at {args.out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "solve", "combine"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source-work", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--audit-pack", type=Path)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--scoring-workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.audit_pack is None:
        args.audit_pack = args.source_work / "clouds/audit.npz"
    torch.set_num_threads(1)
    plan, receipt, settings = source_manifest(args)
    path = args.work / "protocol.json"
    if args.phase == "freeze":
        cloud_arrays(args, plan)
        for by_seed in plan["source_checkpoints"].values():
            for row in by_seed.values():
                validate_checkpoint(args, row)
        frozen_json(path, plan)
    elif read_config(path) != plan:
        raise ValueError("Freeze the source checkpoints and shared audit pack before scoring.")
    elif args.phase == "solve":
        if args.shard not in range(len(plan["fit_seed_shards"])):
            parser.error("solve requires one of the frozen shard indices")
        solve_shard(args, plan, settings)
    else:
        combine(args, plan, receipt, settings)


if __name__ == "__main__":
    main()
