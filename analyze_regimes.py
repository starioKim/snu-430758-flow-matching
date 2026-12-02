"""Audit solver and OT settings on independent clouds across the factorial study."""

import argparse
from pathlib import Path

import numpy as np

from analyze import bootstrap_mean, coordinate_rmse, sw2
from flow import ROOT, config_hash, read_config, write_json
from regimes import ring8_mode_indices, target_distance


REGIME_IDS = ("moons_002", "moons_012", "ring8_002", "ring8_012")
TOLERANCES = (0.01, 0.025, 0.05, 0.1)
PRIMARY_TOLERANCE = 0.025
METHODS = ("euler", "midpoint")
SPLITS = {"selection": "", "audit": "audit_"}
PROFILE_BATCH = 4096
SUPPORT_CUTOFFS = {"out_of_band_1_5sigma": 1.5, "out_of_band": 2, "out_of_band_3sigma": 3}


def timing_profile(base_config, raw, experiment):
    """Pool seed/group timings for the same dense architecture and output size."""
    base = base_config["experiment"]
    if raw["experiment_hash"] != config_hash(base_config):
        raise ValueError("Archived latency must come from the original experiment.")
    if any(experiment[key] != base[key] for key in ("width", "depth", "euler_nfe", "midpoint_nfe")):
        raise ValueError("The archived latency profile requires matching architecture and solver budgets.")
    by_setting = {}
    for row in raw["records"]:
        if row["batch"] == PROFILE_BATCH:
            setting = f"{row['method']}_{row['nfe']}"
            by_setting.setdefault(setting, []).append(np.median(row["seconds_per_batch_blocks"]))
    return {key: float(1000 * np.median(times)) for key, times in by_setting.items()}


def bootstrap_indices(settings):
    count = len(settings["seeds"])
    rng = np.random.default_rng(settings["bootstrap_seed"])
    return rng.integers(count, size=(settings["bootstrap_draws"], count))


def target_stats(arrays, kind, noise):
    target = arrays["target"]
    directions = arrays["directions"]
    projection = np.sort(target @ directions, axis=0)
    distances = np.sort(target_distance(target, kind) / noise)
    centered = target - target.mean(axis=0)
    return projection, distances, {
        "rms": coordinate_rmse(centered),
        **{key: float(np.mean(distances > cutoff)) for key, cutoff in SUPPORT_CUTOFFS.items()},
        "target_vs_target_sw2": sw2(arrays["independent_target"], projection, directions),
        "mode_mass_tv": ring_mass_tv(target) if kind == "ring8" else None,
    }


def ring_mass_tv(points):
    observed = np.bincount(ring8_mode_indices(points), minlength=8) / len(points)
    return float(0.5 * np.abs(observed - 1 / len(observed)).sum())


def read_samples(directory, config, setting_names):
    settings = config["experiment"]
    fingerprint = config_hash(config)
    kind, noise = settings["target_kind"], settings["data_noise"]
    packs = {}
    target_metrics = {}
    for split, prefix in SPLITS.items():
        with np.load(directory / f"{prefix}evaluation.npz") as loaded:
            pack = dict(loaded)
        expected_shape = (settings["evaluation_points"], 2)
        for name in ("target", "independent_target", "initial"):
            values = pack[name]
            if values.shape != expected_shape or not np.isfinite(values).all():
                raise ValueError(f"Bad {split} {name} array in {directory}.")
        projected, target_distances, diagnostics = target_stats(pack, kind, noise)
        packs[split] = (len(pack["target"]), pack["directions"], projected, target_distances)
        target_metrics[split] = diagnostics

    records = {split: {} for split in SPLITS}
    train = {}
    reference_check = {split: 0.0 for split in SPLITS}
    for group in settings["group_sizes"]:
        train[group] = []
        for split in SPLITS:
            records[split][group] = {key: [] for key in setting_names}
        for seed in settings["seeds"]:
            stem = directory / "runs" / f"group{group}_seed{seed}"
            stats = read_config(stem.with_suffix(".json"))
            if (stats["config_hash"], stats["group"], stats["seed"]) != (fingerprint, group, seed):
                raise ValueError(f"Configuration, group, or seed mismatch for {stem}.")
            train[group].append({key: stats[key] for key in (
                "training_seconds", "assignment_seconds", "evaluation_seconds")})

            with np.load(stem.with_suffix(".npz")) as run:
                for split, prefix in SPLITS.items():
                    count, directions, projected, target_distances = packs[split]
                    reference = run[f"{prefix}reference"]
                    reference_check[split] = max(
                        reference_check[split],
                        coordinate_rmse(run[f"{prefix}rk4_coarse"] - reference),
                    )
                    for key in setting_names:
                        sample = run[f"{prefix}{key}"]
                        if sample.shape != (count, 2) or not np.isfinite(sample).all():
                            raise ValueError(f"Bad evaluation array {stem}: {prefix}{key}.")
                        normalized_distances = target_distance(sample, kind) / noise
                        values = {
                            "sw2": sw2(sample, projected, directions),
                            "support_distance_w1_sigma": float(np.mean(np.abs(
                                np.sort(normalized_distances) - target_distances))),
                            "endpoint_rmse": coordinate_rmse(sample - reference),
                        }
                        for label, cutoff in SUPPORT_CUTOFFS.items():
                            outside = float(np.mean(normalized_distances > cutoff))
                            values[label] = outside
                            values[f"excess_{label}"] = outside - target_metrics[split][label]
                        if kind == "ring8":
                            values["mode_mass_tv"] = ring_mass_tv(sample)
                        records[split][group][key].append(values)
    return records, train, target_metrics, reference_check


def within_groups(groups, keys, bootstrap):
    contrasts = {}
    for setting in keys:
        independent, small, large = [groups[group][setting] for group in (1, 16, 64)]
        full_gain = independent["sw2"] - large["sw2"]
        small_gain = independent["sw2"] - small["sw2"]
        denominator = full_gain[bootstrap].mean(axis=1)
        numerator = small_gain[bootstrap].mean(axis=1)
        positive = denominator > 0
        ratios = numerator[positive] / denominator[positive]
        contrasts[setting] = {
            "16_minus_64_sw2": bootstrap_mean(small["sw2"] - large["sw2"], bootstrap),
            "16_minus_64_endpoint_rmse": bootstrap_mean(
                small["endpoint_rmse"] - large["endpoint_rmse"], bootstrap),
            "16_minus_64_excess_out_of_band": bootstrap_mean(
                small["excess_out_of_band"] - large["excess_out_of_band"], bootstrap),
            "1_minus_64_sw2": bootstrap_mean(full_gain, bootstrap),
            "1_minus_16_sw2": bootstrap_mean(small_gain, bootstrap),
            "gain_fraction": {
                "estimate": float(small_gain.mean() / full_gain.mean()) if full_gain.mean() > 0 else None,
                "ci": np.quantile(ratios, [0.025, 0.975]).tolist() if len(ratios) else None,
                "nonpositive_denominator_resample_fraction": float(np.mean(~positive)),
            },
        }
    return contrasts


def compare_solvers(groups, primary, bootstrap):
    differences = {}
    for group, data in groups.items():
        euler, midpoint = data[f"euler_{primary}"], data[f"midpoint_{primary}"]
        metrics = ("sw2", "endpoint_rmse", "support_distance_w1_sigma",
                   *(f"excess_{label}" for label in SUPPORT_CUTOFFS))
        differences[group] = {key: bootstrap_mean(midpoint[key] - euler[key], bootstrap) for key in metrics}
    return differences


def audit_setting(setting, group, values, profile, ceiling, bootstrap):
    if setting is None:
        return {"status": "not_eligible"}
    test = values["audit"][group][setting]
    validation = values["selection"][group][setting]
    excess = test["sw2"] - ceiling
    method, nfe = setting.split("_")
    audit_summary = {metric: bootstrap_mean(seed_vals, bootstrap) for metric, seed_vals in test.items()}
    return {
        "status": "passed" if audit_summary["sw2"]["mean"] <= ceiling else "failed",
        "setting": setting,
        "method": method,
        "nfe": int(nfe),
        "latency_proxy_ms": profile[setting],
        "selection_sw2": float(validation["sw2"].mean()),
        "selection_excess_out_of_band": float(validation["excess_out_of_band"].mean()),
        "audit_sw2": audit_summary["sw2"],
        "audit_meets_ceiling": bool(audit_summary["sw2"]["mean"] <= ceiling),
        "audit_seed_passes": int(np.count_nonzero(excess <= 0)),
        "audit_minus_ceiling": bootstrap_mean(excess, bootstrap),
        "audit_excess_out_of_band": audit_summary["excess_out_of_band"],
        "audit_endpoint_rmse": audit_summary["endpoint_rmse"],
        "audit_mode_mass_tv": audit_summary.get("mode_mass_tv"),
    }


def eligible_settings(settings, selection, ceiling, methods):
    return [
        f"{method}_{nfe}" for method in methods for nfe in settings[f"{method}_nfe"]
        if selection[f"{method}_{nfe}"]["sw2"].mean() <= ceiling
    ]


def compare_choices(selected, audit, profile, bootstrap):
    small = selected[16].get("setting")
    large = selected[64].get("setting")
    if not small or not large:
        return {}
    small_v, large_v = audit[16][small], audit[64][large]
    return {
        "16_over_64_latency_proxy": profile[small] / profile[large],
        "16_minus_64_sw2": bootstrap_mean(small_v["sw2"] - large_v["sw2"], bootstrap),
        "16_minus_64_excess_out_of_band": bootstrap_mean(
            small_v["excess_out_of_band"] - large_v["excess_out_of_band"], bootstrap),
        "both_pass_audit": selected[16]["status"] == selected[64]["status"] == "passed",
    }


def select_frontiers(settings, values, profile, rms, bootstrap):
    groups = settings["group_sizes"]
    splitter = values["selection"]
    reference_group = min(groups, key=lambda group: splitter[group]["reference"]["sw2"].mean())
    reference_sw2 = float(splitter[reference_group]["reference"]["sw2"].mean())
    references = {
        "selection_group": reference_group,
        "selection_sw2": reference_sw2,
        "audit_sw2_same_reference_group": bootstrap_mean(
            values["audit"][reference_group]["reference"]["sw2"], bootstrap),
    }
    frontiers = {"euler": {}, "either": {}}
    for mode, thresholds in frontiers.items():
        methods = ("euler",) if mode == "euler" else METHODS
        for tolerance in TOLERANCES:
            ceiling = reference_sw2 + tolerance * rms
            selected = {}
            for group in groups:
                eligible = eligible_settings(settings, splitter[group], ceiling, methods)
                ranked = min(eligible, key=profile.__getitem__, default=None) if mode == "either" else (
                    eligible[0] if eligible else None
                )
                selected[group] = audit_setting(ranked, group, values, profile, ceiling, bootstrap)
            thresholds[str(tolerance)] = {
                "ceiling": ceiling,
                "selected": selected,
                "comparisons": compare_choices(selected, values["audit"], profile, bootstrap),
                "audit_reference_meets_ceiling": references["audit_sw2_same_reference_group"]["mean"] <= ceiling,
            }
    return frontiers, references


def select_support_first(settings, values, profile, latency_first, bootstrap):
    ceiling = latency_first["ceiling"]
    selected = {}
    changes = {}
    for group in settings["group_sizes"]:
        selection = values["selection"][group]
        eligible = eligible_settings(settings, selection, ceiling, METHODS)
        setting = min(eligible, key=lambda key: (selection[key]["excess_out_of_band"].mean(), profile[key]),
                      default=None)
        selected[group] = audit_setting(setting, group, values, profile, ceiling, bootstrap)
        prior = latency_first["selected"][group].get("setting")
        if setting and prior:
            audit = values["audit"][group]
            changes[group] = {
                "latency_ratio": profile[setting] / profile[prior],
                "audit_sw2_delta": bootstrap_mean(audit[setting]["sw2"] - audit[prior]["sw2"], bootstrap),
                "audit_excess_out_of_band_delta": bootstrap_mean(
                    audit[setting]["excess_out_of_band"] - audit[prior]["excess_out_of_band"], bootstrap),
            }
    return {
        "ceiling": ceiling,
        "selected": selected,
        "comparisons": compare_choices(selected, values["audit"], profile, bootstrap),
        "relative_to_latency_first": changes,
    }


def across_seeds(rows):
    return {metric: np.array([row[metric] for row in rows]) for metric in rows[0]}


def analyze_regime(directory, config, profile):
    settings = config["experiment"]
    primary = settings["primary_nfe"]
    primary_settings = [f"euler_{primary}", f"midpoint_{primary}", "reference"]
    keys = [f"{method}_{nfe}" for method in METHODS for nfe in settings[f"{method}_nfe"]] + ["reference"]
    records, training, target_metrics, reference_check = read_samples(directory, config, keys)
    bootstrap = bootstrap_indices(settings)
    values = {
        split: {group: {key: across_seeds(rows) for key, rows in group_values.items()}
                for group, group_values in groups.items()}
        for split, groups in records.items()
    }
    rms = target_metrics["selection"]["rms"]
    frontiers, references = select_frontiers(settings, values, profile, rms, bootstrap)
    report = {
        "target": settings["target_kind"],
        "noise": settings["data_noise"],
        "rms": rms,
        "counts": {"points_per_split": settings["evaluation_points"], "seeds": len(settings["seeds"])},
        "training_environment": read_config(directory / "training_environment.json"),
        "target_metrics": target_metrics,
        "references": references,
        "reference_check_worst_rmse": reference_check,
        "train_stats": {group: {metric: bootstrap_mean(seed_vals, bootstrap)
                                for metric, seed_vals in across_seeds(rows).items()}
                        for group, rows in training.items()},
        "per_seed": records,
        "metrics": {split: {group: {key: {metric: bootstrap_mean(seed_vals, bootstrap)
                                          for metric, seed_vals in metric_values.items()}
                                    for key, metric_values in group_values.items()}
                            for group, group_values in groups.items()}
                    for split, groups in values.items()},
        "contrasts": {split: within_groups(groups, primary_settings, bootstrap)
                      for split, groups in values.items()},
        "midpoint_minus_euler": {split: compare_solvers(groups, primary, bootstrap)
                                 for split, groups in values.items()},
        "frontier": frontiers,
        "exploratory_support_first": select_support_first(
            settings, values, profile, frontiers["either"][str(PRIMARY_TOLERANCE)], bootstrap),
    }
    return report, values


def width_analysis(reports, raw_values, settings):
    bootstrap = bootstrap_indices(settings)
    primary = settings["primary_nfe"]
    effects = {}
    for kind in ("moons", "ring8"):
        thin, thick = f"{kind}_002", f"{kind}_012"
        effects[kind] = {}
        for split in SPLITS:
            effects[kind][split] = {}
            for key in (f"euler_{primary}", f"midpoint_{primary}", "reference"):
                gaps = []
                for regime in (thin, thick):
                    groups = raw_values[regime][split]
                    gap = groups[16][key]["sw2"] - groups[64][key]["sw2"]
                    gaps.append(gap / reports[regime]["rms"])
                effects[kind][split][key] = gaps[0] - gaps[1]
    effects["ring8_minus_moons"] = {
        split: {key: values - effects["moons"][split][key]
                for key, values in ring_values.items()}
        for split, ring_values in effects["ring8"].items()
    }
    return {
        kind: {split: {key: bootstrap_mean(seed_vals, bootstrap) for key, seed_vals in by_setting.items()}
               for split, by_setting in by_split.items()}
        for kind, by_split in effects.items()
    }


def reliability(reports):
    counts = {}
    for group in (1, 16, 64):
        counts[group] = {}
        for mode in ("euler", "either"):
            counts[group][mode] = {}
            for tolerance in TOLERANCES:
                statuses = [regime["frontier"][mode][str(tolerance)]["selected"][group]["status"]
                            for regime in reports.values()]
                counts[group][mode][str(tolerance)] = {name: statuses.count(name)
                                                        for name in ("passed", "failed", "not_eligible")}
    return counts


def run(base_config, raw_timing, regimes_dir, output):
    reports, values = {}, {}
    for name in REGIME_IDS:
        directory = regimes_dir / name
        config = read_config(directory / "config.json")
        settings = config["experiment"]
        base_settings = base_config["experiment"]
        if any(settings[key] != base_settings[key] for key in ("seeds", "primary_nfe", "group_sizes")):
            raise ValueError(f"{name} must use the same seed, group, and primary solver grid as the base case.")
        profile = timing_profile(base_config, raw_timing, settings)
        reports[name], values[name] = analyze_regime(directory, config, profile)
    summary = {
        "tolerances": list(TOLERANCES),
        "primary_tolerance": PRIMARY_TOLERANCE,
        "primary_nfe": base_config["experiment"]["primary_nfe"],
        "seeds": base_config["experiment"]["seeds"],
        "latency_proxy": {"gpu": raw_timing["gpu"], "batch": PROFILE_BATCH,
                          "slurm_job": raw_timing["slurm_job"], "ms_by_setting": profile,
                          "rule": "Archived median across seed/group median blocks; no new latency measurements."},
        "regimes": reports,
        "width_effect": width_analysis(reports, values, base_config["experiment"]),
        "audit_reliability": reliability(reports),
    }
    write_json(output, summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--latency", type=Path, default=ROOT / "results" / "latency.json")
    parser.add_argument("--regimes", type=Path, default=ROOT / "results" / "regimes")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "regimes_summary.json")
    args = parser.parse_args()
    run(read_config(args.config), read_config(args.latency), args.regimes, args.output)
