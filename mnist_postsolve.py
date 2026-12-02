"""Calibrate frozen MNIST midpoint endpoints by unlabeled Gaussian transport."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from digit_transfer import DigitVelocity, coarse, measure, rng_for
from flow import ROOT, read_config, write_json
from mnist_transfer import (
    _TRAIN_COUNT,
    acquire_official,
    audit_metric_close,
    dataset_identity,
    load_audit,
    parse_args as parse_mnist_args,
    prepare_clouds,
    prepare_training,
    read_exclusion,
    read_replay_protocol,
    sha256,
    starts_digest,
)
from overnight_evaluation import bootstrap_weights, summarize
from prototype_affine import SORTED_BATCH_MINIMUM, sorted_affine
from train import configure_device, synchronize


_GROUP = 16
_FAMILIES = ("global_affine", "local_trace", "local_bures")
_STRENGTHS = (0.25, 0.5, 0.75, 1.0)
_METRICS = ("sw2", "nn_radius_w1", "class_tv", "sample_above_selection_p95",
            "prototype_mass_tv", "prototype_switch_rate")
_SOURCE_FIELDS = (
    "dataset_sha256", "split_seed", "generation_seed", "train_limit", "selection_limit", "audit_limit",
    "pca_global_scale", "explained_variance_ratio", "components", "width", "depth", "seeds", "groups",
    "directions", "anchor_points", "eval_points", "selection_repeats", "audit_repeats", "fit_updates",
)


def covariance(points, shrinkage):
    points = np.asarray(points, dtype=np.float64)
    mean = points.mean(axis=0)
    centered = points - mean
    cov = centered.T @ centered / max(len(points) - 1, 1)
    scale = max(float(np.trace(cov) / len(mean)), 1e-8)
    identity = np.eye(len(mean))
    cov = (1 - shrinkage) * cov + (shrinkage + 1e-5) * scale * identity
    return mean, cov


def symmetric_power(matrix, exponent):
    symmetric = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    floor = max(float(values[-1]) * 1e-10, 1e-14)
    return (vectors * np.maximum(values, floor) ** exponent) @ vectors.T


def bures(source, target):
    source_root = symmetric_power(source, 0.5)
    source_inverse_root = symmetric_power(source, -0.5)
    middle = symmetric_power(source_root @ target @ source_root, 0.5)
    transfer = source_inverse_root @ middle @ source_inverse_root
    return (transfer + transfer.T) / 2


def nearest(points, centers):
    return np.argmax(2 * (points @ centers.T) - np.sum(centers**2, axis=1), axis=1)


class EndpointCorrection(nn.Module):
    def __init__(self, source_mean, target_mean, mapping, centers=None):
        super().__init__()
        self.sort_by_prototype = False
        self.register_buffer("source_mean", torch.as_tensor(source_mean, dtype=torch.float32))
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer("mapping", torch.as_tensor(mapping, dtype=torch.float32))
        if centers is None:
            self.register_buffer("centers", None)
            self.register_buffer("center_norms", None)
        else:
            values = torch.as_tensor(centers, dtype=torch.float32)
            self.register_buffer("centers", values)
            self.register_buffer("center_norms", values.square().sum(dim=1))

    def route(self, endpoints):
        return (2 * (endpoints @ self.centers.T) - self.center_norms).argmax(dim=1)

    def apply_local(self, endpoints, route):
        if (self.sort_by_prototype and self.mapping.ndim == 3 and endpoints.device.type == "cpu"
                and len(endpoints) >= SORTED_BATCH_MINIMUM):
            return sorted_affine(endpoints, route, self.mapping, self.target_mean, self.source_mean)
        centered = endpoints - self.source_mean[route]
        if self.mapping.ndim == 1:
            return centered * self.mapping[route, None] + self.target_mean[route]
        return torch.bmm(self.mapping[route], centered.unsqueeze(2)).squeeze(2) + self.target_mean[route]

    def forward(self, endpoints):
        if self.centers is None:
            return (endpoints - self.source_mean) @ self.mapping.T + self.target_mean
        return self.apply_local(endpoints, self.route(endpoints))


def fit_prototypes(train, k, seed):
    before = perf_counter()
    model = MiniBatchKMeans(n_clusters=k, batch_size=2048, n_init=3, random_state=seed).fit(train)
    centers = model.cluster_centers_
    routes = nearest(train, centers)
    return centers, routes, perf_counter() - before


def fit_transports(train, generated, centers, target_routes, shrinkage, device, source_covariances=None):
    started = perf_counter()
    mean_g, cov_g = covariance(generated, shrinkage)
    mean_t, cov_t = covariance(train, shrinkage)
    global_full = bures(cov_g, cov_t)
    global_trace = np.sqrt(np.trace(cov_t) / np.trace(cov_g))
    global_seconds = perf_counter() - started
    started = perf_counter()
    generated_routes = nearest(generated, centers)
    min_count = 2 * train.shape[1]
    source_means, target_means, trace_maps, full_maps = [], [], [], []
    diagnostics = []
    for cell in range(len(centers)):
        truth = train[target_routes == cell]
        synthetic = generated[generated_routes == cell]
        valid = min(len(truth), len(synthetic)) >= min_count
        if valid:
            source_mean, source_cov = covariance(synthetic, shrinkage)
            target_mean, target_cov = covariance(truth, shrinkage)
            trace_map = np.sqrt(np.trace(target_cov) / np.trace(source_cov))
            full_map = bures(source_cov, target_cov)
        else:
            source_mean, source_cov = mean_g, cov_g
            target_mean, target_cov = mean_t, cov_t
            trace_map, full_map = global_trace, global_full
        source_means.append(source_mean)
        target_means.append(target_mean)
        trace_maps.append(trace_map)
        full_maps.append(full_map)
        if source_covariances is not None:
            source_covariances.append(source_cov)
        diagnostics.append({
            "target_count": len(truth),
            "generated_count": len(synthetic),
            "used_global_fallback": not valid,
            "mean_gap": float(np.linalg.norm(source_mean - target_mean)) if valid else None,
            "generated_to_target_trace_ratio": float(np.trace(source_cov) / np.trace(target_cov)) if valid else None,
        })
    trace_arrays = (np.stack(source_means), np.stack(target_means), np.asarray(trace_maps))
    full_arrays = (trace_arrays[0], trace_arrays[1], np.stack(full_maps))
    models = {
        "global_affine": EndpointCorrection(mean_g, mean_t, global_full).to(device),
        "local_trace": EndpointCorrection(*trace_arrays, centers=centers).to(device),
        "local_bures": EndpointCorrection(*full_arrays, centers=centers).to(device),
    }
    synchronize(device)
    target_mass = np.bincount(target_routes, minlength=len(centers)) / len(train)
    generated_mass = np.bincount(generated_routes, minlength=len(centers)) / len(generated)
    return models, {
        "global_fit_seconds": global_seconds,
        "local_fit_seconds": perf_counter() - started,
        "minimum_cell_count": min_count,
        "generated_to_train_prototype_tv": float(0.5 * np.abs(target_mass - generated_mass).sum()),
        "global_generated_to_target_trace_ratio": float(np.trace(cov_g) / np.trace(cov_t)),
        "cells": diagnostics,
    }


@torch.inference_mode()
def query_model(model, starts, device, batch=4096):
    values = torch.from_numpy(starts).to(device)
    return torch.cat([coarse(model, chunk, "midpoint", 2) for chunk in values.split(batch)])


def manifest(families=_FAMILIES, fixed_families=()):
    candidates = {"identity": ("identity", 0.0)}
    for family in families:
        for strength in _STRENGTHS:
            candidates[f"{family}_s{round(strength * 100):03d}"] = (family, strength)
    for family in fixed_families:
        candidates[f"{family}_s100"] = (family, 1.0)
    return candidates


@torch.inference_mode()
def predict(endpoint, models, name, choices):
    family, strength = choices[name]
    if family == "identity":
        return endpoint
    return endpoint + strength * (models[family](endpoint) - endpoint)


def save_models(path, models):
    arrays = {f"{name}_{key}": value.cpu().numpy()
              for name, model in models.items() for key, value in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def reference_masses(pool, clouds, centers):
    features, _, identifiers = pool
    positions = {int(identifier): pos for pos, identifier in enumerate(identifiers)}
    return [np.bincount(nearest(features[[positions[int(i)] for i in ids]], centers),
                        minlength=len(centers)) / len(ids) for ids in clouds[2]]


@torch.inference_mode()
def scores_for(endpoint, models, candidates, chosen, cloud_context, anchors, directions, centers, masses):
    contexts = cloud_context[0]
    shape = (len(contexts), contexts[0]["size"], endpoint.shape[1])
    unmodified = endpoint.cpu().numpy().reshape(shape)
    base_routes = [nearest(points, centers) for points in unmodified]
    result = {}
    for name in chosen:
        revised = predict(endpoint, models, name, candidates).cpu().numpy().reshape(shape)
        rows = []
        for points, context, original, target_mass in zip(revised, contexts, base_routes, masses, strict=True):
            metrics = measure(points, context, anchors, directions)
            labels = nearest(points, centers)
            mass = np.bincount(labels, minlength=len(centers)) / len(labels)
            metrics["prototype_mass_tv"] = float(0.5 * np.abs(mass - target_mass).sum())
            metrics["prototype_switch_rate"] = float(np.mean(labels != original))
            rows.append(metrics)
        result[name] = {key: [row[key] for row in rows] for key in _METRICS}
    return result


def choose_policies(selection, candidates, slack, families=_FAMILIES):
    def score(name, key):
        return float(np.mean([row[name][key] for row in selection.values()]))

    cap = score("identity", "sw2") + slack
    calibrated = {"identity": "identity"}
    for family in families:
        pool = [name for name, (which, _) in candidates.items() if which == family and score(name, "sw2") <= cap]
        calibrated[family] = min(pool + ["identity"], key=lambda name: (
            score(name, "nn_radius_w1"), candidates[name][1], name))
    overall = min(set(calibrated.values()), key=lambda name: (score(name, "nn_radius_w1"), candidates[name][1], name))
    return {"sw2_ceiling": cap, "by_family": calibrated, "support_first": overall,
            "sw2_first": min(candidates, key=lambda name: (score(name, "sw2"), candidates[name][1], name))}


def load_network(path, args, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = DigitVelocity(args.components, args.width, args.depth).to(device).eval()
    model.load_state_dict(state["teacher"])
    return model


def verify_sources(args):
    directories = {"velocity": args.velocity, "global": args.global_run}
    protocols = {key: read_config(path / "protocol.json") for key, path in directories.items()}
    base = protocols["velocity"]
    kind = getattr(args, "dataset_kind", "mnist")
    if base.get("dataset_kind", "mnist") != kind or base["dataset_sha256"] != dataset_identity(kind)[0]:
        raise ValueError("Frozen source checkpoint uses a different official dataset.")
    excluded = read_exclusion(directories["velocity"], base)
    for key, protocol in protocols.items():
        if (protocol["fit_objective"] != key or protocol.get("dataset_kind", "mnist") != kind
                or any(protocol[name] != base[name] for name in _SOURCE_FIELDS)):
            raise ValueError(f"Frozen protocol for {key} does not match the comparison.")
        if _GROUP not in protocol["groups"]:
            raise ValueError("OT-16 checkpoints are required.")
        if not read_config(directories[key] / "locked_policy.json")["selection_only"]:
            raise ValueError(f"Frozen protocol for {key} does not include a locked selection record.")
        candidate = read_exclusion(directories[key], protocol)
        if not np.array_equal(candidate, excluded):
            raise ValueError(f"Official test exclusions differ for the {key} source.")
    if args.seeds is not None and not set(args.seeds).issubset(base["seeds"]):
        raise ValueError("Requested training seeds must be present in both source protocols.")
    return directories, base, excluded


def validate_cloud(directory, clouds, split):
    expected = clouds[2] + (_TRAIN_COUNT if split == "audit" else 0)
    with np.load(directory / "split_indices.npz") as original:
        if not np.array_equal(original[f"{split}_cloud_indices"], expected):
            raise ValueError(f"The {split} indices do not match {directory}.")
    receipt = directory / "cloud_provenance.json"
    if receipt.is_file() and read_config(receipt)[f"{split}_starts_sha256"] != starts_digest(clouds):
        raise ValueError(f"The {split} Gaussian starts do not match {directory}.")


@torch.inference_mode()
def measured_sampler(model, maps, candidate, candidates, starts, repetitions, device):
    start = torch.from_numpy(starts).to(device)
    for _ in range(4):
        predict(coarse(model, start, "midpoint", 2), maps, candidate, candidates)
    synchronize(device)
    readings = []
    for _ in range(repetitions):
        before = perf_counter()
        predict(coarse(model, start, "midpoint", 2), maps, candidate, candidates)
        synchronize(device)
        readings.append(1000 * (perf_counter() - before))
    return float(np.median(readings)) if readings else None


@torch.inference_mode()
def measured_correction(endpoint, maps, candidate, candidates, repetitions, device):
    for _ in range(4):
        predict(endpoint, maps, candidate, candidates)
    synchronize(device)
    readings = []
    for _ in range(repetitions):
        before = perf_counter()
        predict(endpoint, maps, candidate, candidates)
        synchronize(device)
        readings.append(1000 * (perf_counter() - before))
    return float(np.median(readings)) if readings else None


def ledger(candidate, candidates, args, dims, rank_specifications=None):
    family, _ = candidates[candidate]
    distance = args.prototypes * dims if family.startswith("local_") else 0
    transform = 0 if family == "identity" else (dims if family == "local_trace" else dims**2)
    result = {"nfe": 2, "extra_neural_calls": 0, "extra_distance_macs_per_sample": distance,
              "extra_transform_macs_per_sample": transform,
              "scalar_interpolation_products_per_sample": dims if transform else 0}
    if family == "local_quantile":
        from bures_quantile import KNOTS

        result["extra_transform_macs_per_sample"] += 2 * dims**2
        result["axis_knot_searches_per_sample"] = dims
        result["knots_per_axis"] = KNOTS
        result["quantile_interpolation_products_per_sample"] = dims
    if rank_specifications and family in rank_specifications:
        method, rank = rank_specifications[family]
        result["factorization"] = method
        result["rank"] = rank
        result["extra_transform_macs_per_sample"] = 2 * dims * rank
        result["residual_additions_per_sample"] = dims
    return result


def aggregate(audit, seeds, weights):
    names = audit[seeds[0]].keys()
    values = {name: {metric: np.asarray([audit[seed][name][metric] for seed in seeds]) for metric in _METRICS}
              for name in names}
    return {name: {"means": {metric: summarize(vals, weights) for metric, vals in metrics.items()},
                   "minus_identity": {metric: summarize(vals - values["identity"][metric], weights)
                                      for metric, vals in metrics.items()}}
            for name, metrics in values.items()}


def ablation_against_bures(audit, seeds, weights, candidate):
    return {metric: summarize(
        np.asarray([audit[seed][candidate][metric] for seed in seeds])
        - np.asarray([audit[seed]["local_bures_s100"][metric] for seed in seeds]), weights)
            for metric in _METRICS}


def run(args):
    directories, proto, excluded = verify_sources(args)
    kind = getattr(args, "dataset_kind", "mnist")
    acquire_official(args.dataset, kind)
    regime = parse_mnist_args(["--out", str(args.velocity), "--dataset", str(args.dataset), "--dataset-kind", kind])
    read_replay_protocol(regime)
    if not np.array_equal(regime.audit_exclusion, excluded):
        raise ValueError("The regenerated protocol does not use the verified test exclusions.")
    device = configure_device(args.device)
    pca, scale, train, anchors, selection_pool, _ = prepare_training(regime)
    if not np.isclose(scale, proto["pca_global_scale"], rtol=1e-6):
        raise ValueError("Reconstructed train-only PCA scale differs from frozen training.")
    if args.prototypes > len(train):
        raise ValueError("Prototype count cannot exceed training sample count.")
    centers, target_routes, prior_seconds = fit_prototypes(train, args.prototypes, regime.split_seed)
    directions = rng_for(regime.split_seed, 2, regime.generation_seed).normal(
        size=(regime.components, regime.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    selection_clouds = prepare_clouds(selection_pool, anchors, directions, "selection", regime)
    selection_masses = reference_masses(selection_pool, selection_clouds, centers)
    for folder in directories.values():
        validate_cloud(folder, selection_clouds, "selection")
    seeds = proto["seeds"] if args.seeds is None else args.seeds
    include_quantile = getattr(args, "include_quantile", False)
    rank_specs = {}
    if getattr(args, "include_low_rank", False):
        from bures_low_rank import fit_low_rank, specifications

        rank_specs = specifications(regime.components)
    families = _FAMILIES + ("local_quantile",) if include_quantile else _FAMILIES
    candidates = manifest(families, rank_specs)
    families += tuple(rank_specs)
    fits, policies = {}, {}
    for objective, folder in directories.items():
        selection, fits[objective] = {}, {}
        for seed in seeds:
            checkpoint = folder / "weights" / f"group{_GROUP}_seed{seed}.pt"
            model = load_network(checkpoint, regime, device)
            rng = rng_for(seed, 45, regime.generation_seed)
            before = perf_counter()
            z = rng.standard_normal((args.calibration_points, regime.components), dtype=np.float32)
            generated = query_model(model, z, device).cpu().numpy()
            query_seconds = perf_counter() - before
            source_covariances = [] if rank_specs else None
            maps, calibration = fit_transports(train, generated, centers, target_routes, args.shrinkage, device,
                                               source_covariances)
            if include_quantile:
                from bures_quantile import fit_quantile

                maps["local_quantile"], calibration["quantile"] = fit_quantile(
                    train, generated, target_routes, maps["local_bures"], calibration["cells"],
                    args.shrinkage, covariance, device,
                )
            if rank_specs:
                rank_maps, calibration["low_rank"] = fit_low_rank(
                    maps["local_bures"], source_covariances, calibration["cells"], rank_specs, device,
                )
                maps.update(rank_maps)
            if getattr(args, "sort_by_prototype", False):
                maps["local_bures"].sort_by_prototype = True
                calibration["cpu_sorted_affine_minimum_batch"] = SORTED_BATCH_MINIMUM
            calibration.update(query_seconds=query_seconds, prototype_fit_seconds=prior_seconds,
                               teacher_sha256=sha256(checkpoint),
                               calibration_latent_sha256=hashlib.sha256(z.tobytes()).hexdigest())
            output = args.out / objective / f"seed{seed}"
            save_models(output.with_suffix(".npz"), maps)
            write_json(output.with_suffix(".json"), calibration)
            endpoint = query_model(model, selection_clouds[1], device)
            selection[seed] = scores_for(endpoint, maps, candidates, candidates, selection_clouds,
                                         anchors, directions, centers, selection_masses)
            write_json(args.out / "selection" / objective / f"seed{seed}.json", selection[seed])
            fits[objective][seed] = (model, maps, calibration)
        policies[objective] = choose_policies(selection, candidates, args.sw2_slack, families)
    write_json(args.out / "locked_policy.json", {
        "selection_only": True, "candidates": candidates, "policies": policies,
        "selection_starts_sha256": starts_digest(selection_clouds),
        "selection_sw2_slack_vs_identity": args.sw2_slack,
        "audit_exclusion_sha256": proto.get("audit_exclusion_sha256"),
    })
    print(f"Correction strengths locked. Opening official {proto['dataset']} audit clouds.", flush=True)

    audit_pool = load_audit(regime, pca, scale)
    audit_clouds = prepare_clouds(audit_pool, anchors, directions, "audit", regime, selection_clouds[-1])
    if np.intersect1d(audit_clouds[2].ravel(), excluded).size:
        raise ValueError("A regenerated audit cloud uses an excluded official test image.")
    if len(excluded):
        temporary = args.out / "excluded_test_indices.tmp.npy"
        np.save(temporary, excluded)
        temporary.replace(args.out / "excluded_test_indices.npy")
    audit_masses = reference_masses(audit_pool, audit_clouds, centers)
    for folder in directories.values():
        validate_cloud(folder, audit_clouds, "audit")
    weights = bootstrap_weights(len(seeds), len(audit_clouds[0]), args.draws, np.random.default_rng(501713))
    summary = {}
    timing_batch = selection_clouds[1][:selection_clouds[0][0]["size"]]
    for objective, folder in directories.items():
        policy = policies[objective]
        # Full-strength controls are fixed independent of model selection.
        chosen = sorted(set(["identity", policy["sw2_first"], *policy["by_family"].values(),
                             *(f"{family}_s100" for family in families)]))
        audit, ledgers = {}, {}
        source_summary = read_config(folder / "summary.json")
        for seed, (model, maps, calibration) in fits[objective].items():
            endpoint = query_model(model, audit_clouds[1], device)
            audit[seed] = scores_for(endpoint, maps, candidates, chosen, audit_clouds, anchors,
                                     directions, centers, audit_masses)
            reference = read_config(folder / "audit" / f"group{_GROUP}_seed{seed}.json")["midpoint_2"]
            if any(not audit_metric_close(key, np.mean(audit[seed]["identity"][key]), reference[key],
                                          len(audit_clouds[1]))
                   for key in ("sw2", "nn_radius_w1", "class_tv")):
                raise ValueError(f"Identity endpoints do not match the frozen audit for {objective}/{seed}.")
            write_json(args.out / "audit" / objective / f"seed{seed}.json", audit[seed])
            teacher_seconds = source_summary["fit_costs"][str(_GROUP)][str(seed)]["train_seconds"]
            ledgers[seed] = {}
            timing_endpoint = query_model(model, timing_batch, device) if rank_specs else None
            for candidate in chosen:
                family, strength = candidates[candidate]
                extra = 0.0
                if strength:
                    extra = calibration["query_seconds"] + calibration["global_fit_seconds"]
                    if family.startswith("local_"):
                        extra += prior_seconds + calibration["local_fit_seconds"]
                    if family == "local_quantile":
                        extra += calibration["quantile"]["fit_seconds"]
                    if family in rank_specs:
                        extra += calibration["low_rank"]["variants"][family]["fit_seconds"]
                calls = ledger(candidate, candidates, args, regime.components, rank_specs)
                ledgers[seed][candidate] = dict(
                    calls, teacher_fit_seconds=teacher_seconds, extra_fit_seconds=extra,
                    total_fit_seconds=teacher_seconds + extra,
                    warmed_ms_per_batch=measured_sampler(model, maps, candidate, candidates, timing_batch,
                                                         args.timing_repetitions, device),
                )
                if rank_specs and candidate == f"{family}_s100" and (family in rank_specs or family == "local_bures"):
                    ledgers[seed][candidate]["warmed_correction_ms_per_batch"] = measured_correction(
                        timing_endpoint, maps, candidate, candidates, args.timing_repetitions, device,
                    )
        summary[objective] = {
            "locked_policy": policy, "audit": aggregate(audit, seeds, weights),
            "per_seed_costs": ledgers, "fit_diagnostics": {seed: fit[-1] for seed, fit in fits[objective].items()},
        }
        if include_quantile:
            summary[objective]["quantile_minus_bures_at_full_strength"] = ablation_against_bures(
                audit, seeds, weights, "local_quantile_s100",
            )
        if rank_specs:
            summary[objective]["low_rank_minus_bures_at_full_strength"] = {
                family: ablation_against_bures(audit, seeds, weights, f"{family}_s100") for family in rank_specs
            }
    write_json(args.out / "summary.json", {
        "dataset_sha256": proto["dataset_sha256"], "protocol": proto, "group": _GROUP, "solver": "midpoint",
        "neural_nfe": 2, "seeds": seeds, "prototypes": args.prototypes,
        "calibration_points_per_seed": args.calibration_points, "covariance_shrinkage": args.shrinkage,
        "audit_starts_sha256": starts_digest(audit_clouds),
        "audit_cloud_indices": (audit_clouds[2] + _TRAIN_COUNT).tolist(),
        "audit_exclusion_sha256": proto.get("audit_exclusion_sha256"),
        "audit_excluded_count": len(excluded),
        "warm_timing_batch": len(timing_batch), "timing_repetitions": args.timing_repetitions,
        "timing_device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "crossed_bootstrap_draws": args.draws, "objectives": summary,
    })


def parse_args(argv=None):
    base = ROOT / "reproduction" / "overnight"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--velocity", type=Path)
    parser.add_argument("--global", dest="global_run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--prototypes", type=int, default=32)
    parser.add_argument("--calibration-points", type=int, default=32768)
    parser.add_argument("--shrinkage", type=float, default=0.05)
    parser.add_argument("--sw2-slack", type=float, default=0.025)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--include-quantile", action="store_true",
                        help="Enable bounded quantile refinement after the same local Bures map.")
    parser.add_argument("--include-low-rank", action="store_true",
                        help="Compare fixed-strength spectral and covariance-weighted Bures residual factors.")
    parser.add_argument("--sort-by-prototype", action="store_true",
                        help="Group exact CPU local affine maps by prototype at batches of 1,024 and up.")
    args = parser.parse_args(argv)
    sizes = (args.prototypes, args.calibration_points, args.draws)
    if min(sizes) < 2 or args.timing_repetitions < 0:
        parser.error("Use at least two calibration/prototype/bootstrap records and nonnegative timing repeats.")
    if not 0 <= args.shrinkage < 1 or not np.isfinite(args.sw2_slack) or args.sw2_slack < 0:
        parser.error("Use shrinkage in [0,1) and finite nonnegative SW₂ slack.")
    if args.seeds is not None and (len(args.seeds) < 2 or len(args.seeds) != len(set(args.seeds))):
        parser.error("Use at least two distinct paired training seeds.")
    if args.sort_by_prototype and args.device != "cpu":
        parser.error("--sort-by-prototype is a CPU backend.")
    if args.dataset is None:
        artifact = "mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist"
        args.dataset = base / "datasets" / artifact
    if args.velocity is None:
        args.velocity = base / f"{args.dataset_kind}_velocity"
    if args.global_run is None:
        args.global_run = base / f"{args.dataset_kind}_global"
    if args.out is None:
        suffix = "_quantile" if args.include_quantile else ""
        if args.include_low_rank:
            suffix += "_low_rank"
        args.out = base / f"{args.dataset_kind}_postsolve{suffix}"
    return args


if __name__ == "__main__":
    run(parse_args())
