"""Repeat the data-only thin-moon atlas fit with a frozen recipe and gates."""

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

import synthetic_angular_transport as angular
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, resampled, summarize, write_arrays
from quadratic_chart_audit import fitted_charts
from regimes import regime_configs, target_sampler
from surrogate_support_audit import FIT_SEED, KMEANS_RESTARTS, TRAIN_POINTS, fit_support_bank
from synthetic_angular_cost_control import fixed_map
from synthetic_conditional_quantiles import BINS, DIRECT, MAX_BIN_ATOM, MIN_BIN_COUNT, bind_sampler, normal_tables
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import REGIME, SURROGATE_ROOT, WidthProfile
from train import solve


FIT_SEEDS = (2200019, 2200033, 2200049, 2200061, 2200093)
CALIBRATION_STREAM = 1
AUDIT_SEED, BOOTSTRAP_SEED = 2200111, 2200133
OTHER_BANKS = ("moons_012", "ring8_002", "ring8_012")
K = 32


def profile_for(nodes):
    bank = torch.as_tensor(nodes, dtype=torch.float32)
    tree = cKDTree(bank.numpy())
    return SimpleNamespace(nodes=bank, distance=lambda x: tree.query(x)[0])


def original_order(profile, root, regime):
    # Redirect only the bank receipt lookup. Run the archived order and gate code verbatim.
    with patch.object(angular, "SURROGATE_ROOT", root), patch.object(angular, "REGIME", regime):
        return angular.ordered_paths(profile)


def target_fit(paths, graph, profile, real):
    atlas = angular.Support(paths)
    chain, along, parallel, normal = encoded = atlas.encode(real)
    identity = float(np.abs(atlas.decode(*encoded) - real).max())
    bank_rms = float(np.sqrt(np.mean(profile.distance(real)**2)))
    path_rms = float(np.sqrt(np.mean(parallel**2 + normal**2)))
    ratio = path_rms / bank_rms
    evidence = {**graph, "real_polyline_rms": path_rms, "real_bank_rms": bank_rms,
                "real_training_rms_ratio": ratio, "frame_roundtrip_max_abs": identity}
    if ratio > angular.GATES["real_polyline_to_bank_rms"] or identity > 1e-10:
        raise angular.GateFailure("The ordered support fails the real-training reconstruction gate.", evidence)
    target_along = angular.empirical(chain, along, "Target")
    target_normal, normal_receipt = normal_tables(encoded, target_along, "Target")
    receipt = {**evidence, "along_calibration": target_along[2], "normal_calibration": normal_receipt,
               "target_training_sha256": angular.digest(real)}
    sampler = bind_sampler(None, atlas, None, target_along, None, target_normal)
    return sampler, receipt


def refit(args, config, seed):
    settings = config["experiment"]
    draw = target_sampler(settings["target_kind"])
    rng = np.random.default_rng([seed, 0])
    train = draw(rng, TRAIN_POINTS, settings["data_noise"])
    evidence = {"training_sha256": angular.digest(train), "seed": seed}
    try:
        labels = KMeans(n_clusters=K, n_init=KMEANS_RESTARTS, random_state=FIT_SEED).fit_predict(train)
        charts, _, _ = fitted_charts(train, labels, K)
        nodes, cells = fit_support_bank(train, labels, charts["affine"], charts["quadratic"])
        stage = args.work / f"atlas-{seed}"
        write_json(stage / "fit_lock.json", {"regimes": {REGIME: {"selected_k": K, "by_k": {str(K): {"cells": cells}}}}})
        write_arrays(stage / "bank.npz", nodes=nodes)
        evidence.update(bank_sha256=file_digest(stage / "bank.npz"),
                        num_quadratic_cells=sum(cell["type"] == "quadratic" for cell in cells))
        profile = profile_for(nodes)
        paths, graph = original_order(profile, stage, REGIME)
        evidence.update(graph)
        real = draw(np.random.default_rng([seed, CALIBRATION_STREAM]), angular.CALIBRATION_POINTS,
                    settings["data_noise"])
        sampler, receipt = target_fit(paths, graph, profile, real)
        return sampler, {"status": "passed", **evidence, **receipt}
    except ValueError as failure:
        return None, {"status": "rejected_before_audit", "reason": str(failure), **evidence,
                      **getattr(failure, "observed", {})}


def check_other_banks(configs, locked):
    results = {}
    for i, name in enumerate(OTHER_BANKS):
        bank = SURROGATE_ROOT / "banks" / f"{name}.npz"
        choice = locked["regimes"][name]
        if file_digest(bank) != choice["banks_sha256"]:
            raise ValueError(f"The archived support bank changed for {name}.")
        k = choice["selected_k"]
        details = {"selected_k": k, "bank_sha256": file_digest(bank),
                   "quadratic_cells": choice["by_k"][str(k)]["quadratic_cells"]}
        try:
            with np.load(bank, allow_pickle=False) as pack:
                profile = profile_for(pack[f"k{k}"])
            paths, graph = original_order(profile, SURROGATE_ROOT, name)
            settings = configs[name]["experiment"]
            real = target_sampler(settings["target_kind"])(
                np.random.default_rng([2200121, i]), angular.CALIBRATION_POINTS, settings["data_noise"])
            _, diagnostics = target_fit(paths, graph, profile, real)
            results[name] = {"status": "passed_training_gate", **details, **diagnostics}
        except ValueError as exc:
            results[name] = {"status": "rejected_before_audit", "reason": str(exc), **details,
                             **getattr(exc, "observed", {})}
    return results


def canonical(args):
    from synthetic_angular_cost_control import fixed_map

    angular_report = read_config(args.angular_receipt)
    conditional = read_config(args.conditional_receipt)
    lock = args.angular_work / "calibration_lock.json"
    maps = args.conditional_work / "conditional_normal_tables.npz"
    fit_lock = args.conditional_work / "conditional_fit_lock.json"
    if (angular_report["calibration_lock_sha256"] != file_digest(lock)
            or conditional["fit_lock_sha256"] != file_digest(fit_lock)
            or file_digest(maps) != conditional["fit_lock"]["normal_tables_archive_sha256"]
            or conditional["design"]["source_angular_receipt_sha256"] != file_digest(args.angular_receipt)):
        raise ValueError("Canonical data-only law does not match the earlier audit.")
    support, _, target_along = fixed_map(args, read_config(lock), angular_report["design"]["fit_seeds"][0])
    with np.load(maps, allow_pickle=False) as archive:
        normal = {(k, b): (archive[f"target_{k}_{b}_normal"], archive[f"target_{k}_{b}_midrank"])
                  for k in range(2) for b in range(BINS)}
    return bind_sampler(None, support, None, target_along, None, normal)


def independent_audit(args, config, samplers, comparison):
    settings = config["experiment"]
    width = read_config(args.width_receipt)
    fields, hashes = angular.load_fields(args, width, config, WidthProfile(config))
    with patch.object(angular, "AUDIT_SEED", AUDIT_SEED):
        starts, real = angular.audit_clouds(settings)
    path = args.work / "fresh_audit.npz"
    write_arrays(path, starts=starts, real=real)
    points = torch.from_numpy(starts.reshape(-1, 2))
    angles = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(angles), np.sin(angles)))
    reference = angular.reference_scores(real, settings, directions)
    old = angular.measures(comparison(DIRECT, points), reference, settings, directions)
    scores = {seed: angular.measures(sample(DIRECT, points), reference, settings, directions)
              for seed, sample in samplers.items()}
    raw = [angular.measures(solve(model, points, "euler", 4), reference, settings, directions) for model in fields.values()]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(scores)
    if n > 1:
        atlas_weights, cloud_weights = bootstrap_weights(n, angular.CLOUDS, angular.DRAWS, rng)
    else:
        atlas_weights = np.ones((angular.DRAWS, 1))
        cloud_weights = rng.multinomial(angular.CLOUDS, np.full(angular.CLOUDS, 1 / angular.CLOUDS),
                                        size=angular.DRAWS) / angular.CLOUDS
    width_weights = rng.multinomial(len(fields), np.full(len(fields), 1 / len(fields)), size=angular.DRAWS) / len(fields)
    weights, field_weights = (atlas_weights, cloud_weights), (width_weights, cloud_weights)
    results = {}
    for metric, baseline in old.items():
        replicas = np.stack([value[metric] for value in scores.values()])
        euler = np.stack([value[metric] for value in raw])
        spread = np.ptp(replicas.mean(1))
        independent_difference = resampled(replicas, weights) - resampled(euler, field_weights)
        results[metric] = {
            "canonical_atlas": summarize(baseline[None, :], (np.ones_like(atlas_weights[:, :1]), cloud_weights)),
            "passing_atlases": summarize(replicas, weights), "width_euler4": summarize(euler, field_weights),
            "passing_minus_canonical": summarize(replicas - baseline, weights),
            "passing_minus_euler4": {"mean": float(replicas.mean() - euler.mean()),
                                    "ci95": np.quantile(independent_difference, [.025, .975]).tolist()},
            "passing_atlas_mean_span": float(spread),
            "per_atlas_mean": {str(seed): float(row.mean()) for seed, row in zip(scores, replicas, strict=True)},
        }
    return {"input_sha256": file_digest(path), "width_checkpoint_sha256_by_seed": hashes, "metrics": results}


def run(args):
    plan = {
        "fit_seeds": list(FIT_SEEDS), "geometry_stream": 0, "quantile_calibration_stream": CALIBRATION_STREAM,
        "k": K, "train_rows": TRAIN_POINTS, "kmeans_restarts": KMEANS_RESTARTS, "kmeans_seed": FIT_SEED,
        "calibration_rows": angular.CALIBRATION_POINTS, "gates": angular.GATES, "conditional_bins_per_chain": BINS,
        "minimum_bin_rows": MIN_BIN_COUNT, "maximum_bin_atom": MAX_BIN_ATOM, "audit_seed": AUDIT_SEED,
        "audit_clouds": angular.CLOUDS, "audit_points": angular.POINTS, "other_archived_banks": list(OTHER_BANKS),
        "order_code_sha256": file_digest(Path(angular.__file__)),
        "archived_conditional_sha256": file_digest(args.conditional_receipt),
        "scope": "Data-only atlas refits. Gates run before test draws, failed fits stay in the denominator. "
                 "Quality is conditional on passing; comparison to Euler4 resamples model seeds independently "
                 "for the two families with common test-cloud weights.",
    }
    frozen_json(args.work / "design.json", plan)
    cfgs = dict(regime_configs(ROOT / "regimes_config.json"))
    samplers, outcomes = {}, {}
    for seed in FIT_SEEDS:
        model, receipt = refit(args, cfgs[REGIME], seed)
        outcomes[str(seed)] = receipt
        if model is not None:
            samplers[seed] = model
        print(f"Atlas {seed}: {receipt['status']}.", flush=True)
    other = check_other_banks(cfgs, read_config(SURROGATE_ROOT / "fit_lock.json"))
    fit_lock = args.work / "fit_lock.json"
    frozen_json(fit_lock, {"thin_moon_refits": outcomes, "other_archived_bank_gate": other})
    report = {"design": plan, "fit_lock_sha256": file_digest(fit_lock), "passes": len(samplers),
              "prespecified_refits": len(FIT_SEEDS), "thin_moon_refits": outcomes, "other_archived_bank_gate": other}
    if samplers:
        report["heldout"] = independent_audit(args, cfgs[REGIME], samplers, canonical(args))
    write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--angular-work", type=Path, required=True)
    parser.add_argument("--conditional-work", type=Path, required=True)
    parser.add_argument("--angular-receipt", type=Path, default=ROOT / "results/overnight/synthetic_angular_transport.json")
    parser.add_argument("--conditional-receipt", type=Path,
                        default=ROOT / "results/overnight/synthetic_conditional_quantiles.json")
    parser.add_argument("--width-work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_repair")
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_atlas_replay.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run(args)
