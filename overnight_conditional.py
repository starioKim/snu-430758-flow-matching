"""Compare held-out local geometry conditional on where generated samples land."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, resampled, select_regimes
from regimes import ring8_centers


FIXED = {"euler": "fm_16_euler_4", "midpoint": "fm_16_midpoint_4"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def support_coordinates(points, kind, sigma, sectors_per_arc):
    """Return nearest-support bin, normalized radius, and optional signed arc residual."""
    if kind == "ring8":
        squared = np.sum((points[:, None] - ring8_centers()[None])**2, axis=-1)
        bins = np.argmin(squared, axis=1)
        return bins, np.sqrt(squared[np.arange(len(points)), bins]) / sigma, None, None
    if kind != "moons":
        raise ValueError(f"Target geometry not recognized: {kind}.")

    # Express each target in its own upper semicircle coordinates.
    relative = np.stack((points, (1.0, 0.5) - points), axis=1)
    x, y = np.moveaxis(relative, -1, 0)
    norms = np.hypot(x, y)
    endpoint = y < 0
    distances = np.where(endpoint, np.hypot(np.abs(x) - 1.0, y), np.abs(norms - 1.0))
    rows = np.arange(len(points))
    nearest = np.argmin(distances, axis=1)
    angles = np.where(endpoint, np.where(x >= 0, 0.0, np.pi), np.arctan2(np.abs(y), x))
    projected_angle = angles[rows, nearest]
    sectors = np.minimum(np.floor(projected_angle * sectors_per_arc / np.pi).astype(int),
                         sectors_per_arc - 1)
    return (nearest * sectors_per_arc + sectors, distances[rows, nearest] / sigma,
            endpoint[rows, nearest], (norms[rows, nearest] - 1.0) / sigma)


def target_names(kind, sectors):
    if kind == "ring8":
        return [f"center_{i}" for i in range(8)]
    return [f"arc_{arc}_sector_{sector}" for arc in range(2) for sector in range(sectors)]


def distributions(points, regime, sectors):
    return support_coordinates(points, regime["target_kind"], regime["sigma"], sectors)


def summarize(values, weights, seeds, valid=None):
    valid = np.isfinite(values) if valid is None else valid & np.isfinite(values)
    if not valid.any():
        return {"mean": None, "ci95": None, "cells": 0, "seed_means": dict.fromkeys(seeds)}
    observed = np.where(valid, values, 0.0)
    amounts = resampled(valid, weights)
    nonempty = amounts > 0
    replicates = resampled(observed, weights)[nonempty] / amounts[nonempty]
    interval = np.quantile(replicates, (0.025, 0.975)).tolist() if len(replicates) else None
    by_seed = {seed: float(row[mask].mean()) if mask.any() else None
               for seed, row, mask in zip(seeds, values, valid, strict=True)}
    return {
        "mean": float(values[valid].mean()), "ci95": interval,
        "cells": int(valid.sum()), "seed_means": by_seed,
        "empty_bootstrap_fraction": float(1 - nonempty.mean()),
    }


def covered_w1(values, target, minimum):
    if min(len(values), len(target)) < minimum:
        return np.nan
    return wasserstein_distance(values, target)


def measures(generated, target, number, minimum):
    gb, gr, ge, gs = generated
    tb, tr, te, ts = target
    gm = np.bincount(gb, minlength=number) / len(gr)
    tm = np.bincount(tb, minlength=number) / len(tr)
    sector_stats = {
        "target_mass": tm,
        "generated_mass": gm,
        "mass_bias": gm - tm,
        "conditional_radius_w1_sigma": np.full(number, np.nan),
        "conditional_radius_mean_bias_sigma": np.full(number, np.nan),
    }
    global_stats = {
        "support_radius_w1_sigma": wasserstein_distance(gr, tr),
        "sector_mass_tv": 0.5 * np.abs(gm - tm).sum(),
    }
    if ge is not None:
        for key in ("interior_target_mass", "interior_signed_w1_sigma",
                    "interior_signed_normal_mean_bias_sigma", "interior_signed_normal_std_bias_sigma"):
            sector_stats[key] = np.full(number, np.nan)
        global_stats["endpoint_projection_rate"] = np.mean(ge)
        global_stats["target_endpoint_projection_rate"] = np.mean(te)
    for i in range(number):
        gi, ti = gb == i, tb == i
        radius_generated, radius_target = gr[gi], tr[ti]
        sector_stats["conditional_radius_w1_sigma"][i] = covered_w1(
            radius_generated, radius_target, minimum)
        if min(len(radius_generated), len(radius_target)) >= minimum:
            sector_stats["conditional_radius_mean_bias_sigma"][i] = radius_generated.mean() - radius_target.mean()
        if ge is not None and np.any(~te):
            local_generated, local_target = gs[gi & ~ge], ts[ti & ~te]
            sector_stats["interior_target_mass"][i] = len(local_target) / np.count_nonzero(~te)
            sector_stats["interior_signed_w1_sigma"][i] = covered_w1(local_generated, local_target, minimum)
            if min(len(local_generated), len(local_target)) >= minimum:
                sector_stats["interior_signed_normal_mean_bias_sigma"][i] = local_generated.mean() - local_target.mean()
                sector_stats["interior_signed_normal_std_bias_sigma"][i] = local_generated.std() - local_target.std()
    return global_stats, sector_stats


def load_method(root, regime, name, targets, sectors, minimum, starts_hash):
    records, archive_hashes, budgets = [], {}, []
    for seed in regime["training_seeds"]:
        path = root / "methods" / name / regime["name"] / f"seed{seed}.npz"
        meta = read_config(path.with_suffix(".json"))
        if meta.get("starts_sha256") != starts_hash:
            raise ValueError(f"{path} does not identify the shared start cloud.")
        budgets.append(meta["nfe"])
        archive_hashes[seed] = sha256(path)
        with np.load(path) as pack:
            clouds = pack["audit"]
        if clouds.shape != targets.shape or not np.isfinite(clouds).all():
            raise ValueError(f"{path} has invalid audit samples of shape {clouds.shape}.")
        records.append([measures(distributions(cloud, regime, sectors), target,
                                 len(target_names(regime["target_kind"], sectors)), minimum)
                        for cloud, target in zip(clouds, regime["target_distributions"], strict=True)])
    if len(set(budgets)) != 1:
        raise ValueError(f"{name} has inconsistent NFE metadata.")
    global_values, sector_values = tuple({
        key: np.array([[cloud[i][key] for cloud in by_seed] for by_seed in records])
        for key in records[0][0][i]
    } for i in (0, 1))
    return {"setting": name, "nfe": budgets[0], "audit_archives_sha256": archive_hashes,
            "global": global_values, "sector": sector_values}


def comparison(left, right, seeds, names, weights):
    deltas, by_sector = {}, {}
    for key, a in left["global"].items():
        b = right["global"][key]
        deltas[key] = {"left": summarize(a, weights, seeds), "right": summarize(b, weights, seeds),
                       "right_minus_left": summarize(b - a, weights, seeds)}
    weighted_metrics = {
        "conditional_radius_w1_sigma": "target_mass",
        "conditional_radius_mean_bias_sigma": "target_mass",
        "interior_signed_w1_sigma": "interior_target_mass",
        "interior_signed_normal_mean_bias_sigma": "interior_target_mass",
        "interior_signed_normal_std_bias_sigma": "interior_target_mass",
    }
    for key, a in left["sector"].items():
        b = right["sector"][key]
        valid = np.isfinite(a) & np.isfinite(b)
        by_sector[key] = {
            name: {"left": summarize(a[:, :, i], weights, seeds, valid[:, :, i]),
                   "right": summarize(b[:, :, i], weights, seeds, valid[:, :, i]),
                   "right_minus_left": summarize((b - a)[:, :, i], weights, seeds, valid[:, :, i])}
            for i, name in enumerate(names)
        }
        if key not in weighted_metrics:
            continue
        mass = left["sector"][weighted_metrics[key]]
        # All target sectors must be usable for the primary aggregate. No
        # renormalization over whatever sectors a model manages to cover.
        mass_positive = mass > 0
        usable = np.isfinite(mass).all(axis=2) & (valid | ~mass_positive).all(axis=2)
        left_weighted = (np.where(mass_positive, a, 0.0) * mass).sum(axis=2)
        right_weighted = (np.where(mass_positive, b, 0.0) * mass).sum(axis=2)
        uncovered = np.where(~valid & mass_positive, mass, 0.0).sum(axis=2)
        deltas[key] = {"left": summarize(left_weighted, weights, seeds, usable),
                       "right": summarize(right_weighted, weights, seeds, usable),
                       "right_minus_left": summarize(right_weighted - left_weighted, weights, seeds, usable),
                       "uncovered_target_mass": summarize(uncovered, weights, seeds)}
    return {"left_setting": left["setting"], "right_setting": right["setting"], "aggregate": deltas,
            "sectors": by_sector}


def analyze(root, args, confirmation=None):
    index = read_config(root / "index.json")
    if confirmation and (not confirmation.get("confirmation") or confirmation["audit_data_index"] != index):
        raise ValueError("Frozen confirmation refers to another archive.")
    output = {"audit_index": index, "regimes": {}}
    for regime in select_regimes(index, args.regimes):
        name, seeds = regime["name"], regime["training_seeds"]
        pack_path = root / "evaluation_targets" / name / "targets.npz"
        with np.load(pack_path) as pack:
            targets = pack["audit"]
        values = [distributions(cloud, regime, args.sectors_per_arc) for cloud in targets]
        geometry = dict(regime, target_distributions=values)
        starts_hash = sha256(root / "data" / name / "starts.npz")
        settings = dict(FIXED)
        pairs = [("euler", "midpoint")]
        if confirmation:
            selected = confirmation["regimes"][name]["chosen_settings"]
            for family in ("baseline", "mixture", "cluster_flow"):
                settings[family] = selected[family]["2"]
            pairs.extend((("baseline", "mixture"), ("baseline", "cluster_flow"), ("mixture", "cluster_flow")))
        if any(x is None for x in settings.values()):
            raise ValueError(f"{name} is missing a frozen two-call decision.")
        rows = {label: load_method(root, geometry, setting, targets, args.sectors_per_arc, args.minimum,
                                   starts_hash) for label, setting in settings.items()}
        if any(rows[family]["nfe"] > 2 for family in set(settings) - FIXED.keys()):
            raise ValueError(f"{name} contains a higher-budget secondary method.")
        weights = bootstrap_weights(len(seeds), len(targets), args.bootstrap_draws,
                                    np.random.default_rng(args.bootstrap_seed))
        names = target_names(regime["target_kind"], args.sectors_per_arc)
        output["regimes"][name] = {
            "audit_targets_sha256": sha256(pack_path), "starts_sha256": starts_hash,
            "settings": {key: {field: row[field] for field in ("setting", "nfe", "audit_archives_sha256")}
                         for key, row in rows.items()},
            "comparisons": {f"{left}_vs_{right}": comparison(rows[left], rows[right], seeds, names, weights)
                            for left, right in pairs},
        }
        print(f"{root}: audited {name} ({len(seeds)} seeds × {len(targets)} clouds).", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    overnight = ROOT / "overnight"
    parser.add_argument("--root", type=Path, default=overnight)
    parser.add_argument("--confirm", type=Path, default=overnight / "confirm")
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--sectors-per-arc", type=int, default=4)
    parser.add_argument("--minimum", type=int, default=16)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=951573)
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/conditional_support.json")
    args = parser.parse_args()
    if min(args.sectors_per_arc, args.minimum, args.bootstrap_draws) < 2:
        parser.error("Use at least two sectors per arc, samples per conditional, and bootstrap draws.")
    confirmation = args.confirmation or args.confirm / "cluster_summary.json"
    output = {
        "protocol": {
            "bootstrap_draws": args.bootstrap_draws, "bootstrap_seed": args.bootstrap_seed,
            "sectors_per_arc": args.sectors_per_arc, "minimum_in_each_cloud_and_sector": args.minimum,
            "method": "Audit-only. Compare two-sided conditional support distance under nearest-geometry projection.",
            "aggregate": "Weight sector discrepancies by true audit-cloud sector mass. "
            "A cloud contributes only when all its target sectors have enough points in both samplers.",
            "interior": "Drop samples whose nearest semicircle projects to an endpoint across its half-plane; "
            "signed residual is radial norm minus one, divided by the target noise sigma.",
            "uncertainty": "Resample paired model seeds and shared audit clouds independently. "
            "Sector intervals are descriptive and do not adjust for multiple comparisons.",
            "confirmation_selection_sha256": sha256(confirmation),
        },
        "original": analyze(args.root, args),
        "confirmation": analyze(args.confirm, args, read_config(confirmation)),
    }
    write_json(args.output, output)


if __name__ == "__main__":
    main()
