"""Condition normal quantiles on train-only coordinates along two support chains."""

import argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import torch
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from regimes import regime_configs, target_sampler
from synthetic_angular_cost_control import TIMED_BLOCKS, WARMUP_BLOCKS, fixed_map
from synthetic_angular_transport import (
    CALIBRATION_POINTS, CLOUDS, DRAWS, POINTS, REAL_SEED, START_SEED, correct, digest, load_fields, measures,
    reference_scores,
)
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import AUDIT_SEEDS, REGIME, WidthProfile
from train import solve


BINS, MIN_BIN_COUNT, MAX_BIN_ATOM = 8, 128, 0.10
AUDIT_SEED, BOOTSTRAP_SEED, TIMING_SEED = 2190491, 2190493, 2190497
DIRECT = "direct_conditional_quantiles"
NORMAL = "conditional_midpoint_2"
TANGENT = "tangent_midpoint_2"
EULER = "width_euler_4"
ARMS = {DIRECT: 0, NORMAL: 2, TANGENT: 2, EULER: 4}
PAIRS = ((NORMAL, TANGENT), (DIRECT, NORMAL), (DIRECT, TANGENT), (DIRECT, EULER), (NORMAL, EULER))


def along_rank(chain, coordinate, along):
    rank = np.empty(len(chain))
    for k, (values, midranks) in enumerate(along[0]):
        mask = chain == k
        rank[mask] = np.interp(coordinate[mask], values, midranks)
    return rank


def percentile_bins(rank):
    return np.minimum((rank * BINS).astype(np.intp), BINS - 1)


def normal_tables(encoded, along, label):
    chain, coordinate, parallel, normal = encoded
    bins = percentile_bins(along_rank(chain, coordinate, along))
    tables, counts, atoms = {}, [], []
    for k in range(2):
        counts.append([])
        atoms.append([])
        for b in range(BINS):
            sample = np.sort(normal[(chain == k) & (bins == b)])
            if len(sample) < MIN_BIN_COUNT:
                raise ValueError(f"{label} chain {k} bin {b} has only {len(sample)} calibration items.")
            values, first, count = np.unique(sample, return_index=True, return_counts=True)
            fraction = float(count.max() / len(sample))
            if fraction > MAX_BIN_ATOM:
                raise ValueError(f"{label} chain {k} bin {b} exceeds the frozen normal-atom cap ({fraction}).")
            tables[k, b] = values, (first + count / 2) / len(sample)
            counts[k].append(len(sample))
            atoms[k].append(fraction)
    return tables, {"counts": counts, "max_atoms": atoms,
                    "parallel_residual_rms": float(np.sqrt(np.mean(parallel**2))),
                    "nonzero_parallel_share": float(np.mean(np.abs(parallel) > 1e-6))}


def assign_quantile(chain, rank, source_normal=None, residual=None, *, target_normal, target_along):
    coordinate = np.empty(len(chain))
    normal = np.empty(len(chain))
    bins = percentile_bins(rank)
    for k, (along_values, along_ranks) in enumerate(target_along[0]):
        members = chain == k
        coordinate[members] = np.interp(rank[members], along_ranks, along_values)
        for b in range(BINS):
            mask = members & (bins == b)
            target_values, target_ranks = target_normal[k, b]
            if source_normal is None:
                quantile = residual[mask]
            else:
                values, ranks = source_normal[k, b]
                quantile = np.interp(residual[mask], values, ranks)
            normal[mask] = np.interp(quantile, target_ranks, target_values)
    return coordinate, normal


def bind_sampler(field, support, source_along, target_along, source_normal, target_normal):
    def apply(arm, start):
        if arm == DIRECT:
            uniform = ndtr(start.numpy().astype(np.float64))
            mass = target_along[1]
            chain = (uniform[:, 0] >= mass[0]).astype(np.intp)
            rank = ((uniform[:, 0] - np.where(chain == 0, 0, mass[0])) / mass[chain]).clip(0, 1)
            coordinate, normal = assign_quantile(chain, rank, residual=uniform[:, 1],
                                                  target_normal=target_normal, target_along=target_along)
            return support.decode(chain, coordinate, np.zeros_like(normal), normal)
        if arm == EULER:
            return solve(field, start, "euler", 4)
        endpoints = solve(field, start, "midpoint", 1)
        if arm == TANGENT:
            return correct(endpoints, support, source_along, target_along, "within_chain")[0]
        chain, coordinate, parallel, residual = support.encode(endpoints)
        rank = along_rank(chain, coordinate, source_along)
        coordinate, normal = assign_quantile(chain, rank, source_normal, residual,
                                              target_normal=target_normal, target_along=target_along)
        return support.decode(chain, coordinate, parallel, normal)

    return apply


def lock_quantiles(args, fields, angular, calibration, settings):
    def pack(prefix, tables):
        return {f"{prefix}_{k}_{b}_{name}": values for (k, b), row in tables.items()
                for name, values in zip(("normal", "midrank"), row, strict=True)}

    began = perf_counter()
    support, _, target_along = fixed_map(args, calibration, AUDIT_SEEDS[0])
    target_train = target_sampler(settings["target_kind"])(np.random.default_rng(REAL_SEED), CALIBRATION_POINTS,
                                                            settings["data_noise"])
    starts = np.random.default_rng(START_SEED).standard_normal((CALIBRATION_POINTS, 2), dtype=np.float32)
    if (digest(target_train) != calibration["training_target"]["points_sha256"]
            or digest(starts) != calibration["generated_starts_sha256"]):
        raise ValueError("The earlier training calibration did not replay.")
    target_normal, target_evidence = normal_tables(support.encode(target_train), target_along, "training target")
    arrays = pack("target", target_normal)
    arrays.update({f"target_along_{k}_{name}": values for k, row in enumerate(target_along[0])
                   for name, values in zip(("coordinate", "midrank"), row, strict=True)})
    arrays["target_mass"] = target_along[1]
    target_time = perf_counter() - began
    case, bindings, times = {}, {}, {}
    for seed, model in fields.items():
        began = perf_counter()
        local_support, source_along, alternative = fixed_map(args, calibration, seed)
        if (not np.array_equal(local_support.start, support.start)
                or not np.array_equal(local_support.length, support.length)
                or not np.array_equal(alternative[1], target_along[1])
                or any(not np.array_equal(x, y) for left, right in zip(alternative[0], target_along[0], strict=True)
                       for x, y in zip(left, right, strict=True))):
            raise ValueError("The frozen midpoint maps use different target charts or target quantiles.")
        endpoints = solve(model, torch.from_numpy(starts), "midpoint", 1)
        if digest(endpoints) != calibration["map_receipts"]["midpoint_2"][str(seed)]["proposal_sha256"]:
            raise ValueError(f"The archived midpoint calibration changed at seed {seed}.")
        normals, evidence = normal_tables(support.encode(endpoints), source_along, f"width field {seed}")
        arrays.update(pack(f"source_{seed}", normals))
        bindings[seed] = bind_sampler(model, support, source_along, target_along, normals, target_normal)
        case[str(seed)] = evidence
        times[str(seed)] = perf_counter() - began
    path = args.work / "conditional_normal_tables.npz"
    write_arrays(path, **arrays)
    frozen_json(args.work / "conditional_fit_lock.json", {
        "normal_tables_archive_sha256": file_digest(path),
        "source_atlas_lock_sha256": angular["calibration_lock_sha256"],
        "target_calibration": target_evidence, "source_calibration": case,
    })
    return bindings, {"target_fit_wall_seconds": target_time, "fit_wall_seconds_by_width_seed": times}


def audit_draws(settings):
    starts, real = [], []
    draw = target_sampler(settings["target_kind"])
    for i in range(CLOUDS):
        latent, target = np.random.SeedSequence([AUDIT_SEED, i]).spawn(2)
        starts.append(np.random.default_rng(latent).standard_normal((POINTS, 2), dtype=np.float32))
        real.append(draw(np.random.default_rng(target), POINTS, settings["data_noise"]))
    return np.stack(starts), np.stack(real)


def benchmark(sampler, starts, seed):
    values = {arm: [] for arm in ARMS}
    rng = np.random.default_rng([TIMING_SEED, seed])
    for i in range(-WARMUP_BLOCKS, TIMED_BLOCKS):
        batch = starts[i % CLOUDS]
        for arm in rng.permutation(tuple(ARMS)):
            began = perf_counter_ns()
            sampler(arm, batch)
            elapsed_ms = (perf_counter_ns() - began) / 1e6
            if i >= 0:
                values[arm].append(elapsed_ms)
    return values


def audit(args, bindings, settings):
    starts, real = audit_draws(settings)
    path = args.work / "audit_inputs.npz"
    write_arrays(path, starts=starts, real=real)
    points = torch.from_numpy(starts)
    theta = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(theta), np.sin(theta)))
    reference = reference_scores(real, settings, directions)
    stats, timing = {arm: [] for arm in ARMS}, {}
    direct_digest = None
    for seed, sampler in bindings.items():
        timing[seed] = benchmark(sampler, points, seed)
        for arm in ARMS:
            samples = sampler(arm, points.reshape(-1, 2))
            if arm == DIRECT:
                sha = digest(samples)
                if direct_digest and sha != direct_digest:
                    raise ValueError("The data-only arm changed with the frozen teacher seed.")
                direct_digest = sha
            stats[arm].append(measures(samples, reference, settings, directions))
        print(f"Scored all locked arms for seed {seed}.", flush=True)
    weights = bootstrap_weights(len(bindings), CLOUDS, DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    matrices = {arm: {metric: np.stack([r[metric] for r in rows]) for metric in rows[0]}
                for arm, rows in stats.items()}
    return {
        "audit_inputs_sha256": file_digest(path), "direct_samples_sha256": direct_digest,
        "scores": {arm: {key: summarize(value, weights) for key, value in row.items()} for arm, row in matrices.items()},
        "paired_differences": {
            f"{left}_minus_{right}": {key: summarize(value - matrices[right][key], weights)
                                      for key, value in matrices[left].items()} for left, right in PAIRS},
        "timing_ms_for_2048": {arm: {
            "median_seed_ms": float(np.median([np.median(row[arm]) for row in timing.values()])),
            "median_seed_ratio_to_euler4": float(np.median([np.median(np.asarray(row[arm]) / row[EULER])
                                                           for row in timing.values()])),
            "median_ms_by_seed": [float(np.median(row[arm])) for row in timing.values()],
        } for arm in ARMS},
    }


def run(args):
    angular = read_config(args.angular_receipt)
    lock_path = args.angular_work / "calibration_lock.json"
    width = read_config(args.width_receipt)
    if (angular["status"] != "audited" or angular["calibration_lock_sha256"] != file_digest(lock_path)
            or angular["design"]["source_sha256"] != file_digest(args.width_receipt)
            or angular["design"]["audit_seed"] == AUDIT_SEED):
        raise ValueError("The existing training atlas or its audit provenance changed.")
    design = {
        "source_angular_receipt_sha256": file_digest(args.angular_receipt),
        "source_width_receipt_sha256": file_digest(args.width_receipt),
        "source_script_sha256": file_digest(Path(__file__)), "fit_seeds": list(AUDIT_SEEDS),
        "audit_seed": AUDIT_SEED, "clouds": CLOUDS, "points_per_cloud": POINTS,
        "arms_and_neural_calls": ARMS, "conditional_percentile_bins_per_chain": BINS,
        "minimum_calibration_rows_per_bin": MIN_BIN_COUNT, "maximum_normal_atom": MAX_BIN_ATOM,
        "calibration": "Replay the locked data-only atlas cloud and Gaussian solver starts. "
                       "Fit one signed normal empirical CDF per chain and equal-tangent-percentile bin.",
        "conditional": "Both midpoint arms share the same along-chain quantile map and preserve the original "
                       "parallel residual. Conditional transport additionally matches the within-bin normal rank.",
        "direct": "Map two independent Gaussian coordinates to uniforms. Choose chain and along-chain percentile "
                  "with the first uniform, and conditional normal percentile with the second. Parallel residual is zero.",
        "uncertainty": "Crossed paired seed/cloud. The data-only arm is fixed across model seeds; repeated rows "
                       "enable pairing and add no independent data-only fits.",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
        "timing": {"threads": 2, "warmup_blocks": WARMUP_BLOCKS, "timed_blocks": TIMED_BLOCKS,
                   "block_seed": TIMING_SEED, "scope": "End-to-end from common resident Gaussian draws to samples. "
                   "Includes Gaussian CDF, decoder and correction as applicable. Excludes quality scoring."},
        "scope": "Thin moons with a frozen atlas consisting of two unbranched training-data support chains.",
    }
    frozen_json(args.work / "design.json", design)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    fields, hashes = load_fields(args, width, config, WidthProfile(config))
    if {str(key): value for key, value in hashes.items()} != angular["checkpoint_sha256_by_seed"]:
        raise ValueError("The width fields differ from the archived angular study.")
    try:
        bindings, fit_cost = lock_quantiles(args, fields, angular, read_config(lock_path), config["experiment"])
    except ValueError as error:
        write_json(args.output, {"status": "rejected_before_audit", "design": design, "reason": str(error)})
        print(f"Stopped before opening held-out draws. {error}", flush=True)
        return
    results = audit(args, bindings, config["experiment"])
    write_json(args.output, {
        "status": "audited", "design": design, "design_sha256": file_digest(args.work / "design.json"),
        "fit_lock_sha256": file_digest(args.work / "conditional_fit_lock.json"),
        "fit_lock": read_config(args.work / "conditional_fit_lock.json"),
        "calibration_cost": fit_cost, **results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angular-work", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--width-work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_repair")
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--angular-receipt", type=Path, default=ROOT / "results/overnight/synthetic_angular_transport.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_conditional_quantiles.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run(args)
