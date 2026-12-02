"""Prepare paired evaluation clouds and freeze solver choices before audit."""

import argparse
import fnmatch
import hashlib
import math
from pathlib import Path

import numpy as np

from flow import ROOT, config_hash, read_config, write_json
from regimes import regime_configs, ring8_mode_indices, target_distance, target_sampler


DEFAULT_ROOT = ROOT / "overnight"
CALL_BUDGETS = (2, 3, 4, 8)
METRICS = ("sw2", "support_w1_sigma", "excess_outside_2sigma", "mode_mass_tv")
SPLITS = ("selection", "audit")
SUPPORT_ALLOWANCE = 0.25
SW2_SPREAD_ALLOWANCE = 0.025


def write_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def prepare(root, manifest, seed, points, counts, model_seeds=None):
    if points < 16 or min(counts) < 2:
        raise ValueError("Use at least 16 points and two clouds per split.")
    records = []
    conditions = list(regime_configs(manifest))
    for name, config in conditions:
        experiment = config["experiment"]
        records.append({
            "name": name,
            "target_kind": experiment["target_kind"],
            "sigma": experiment["data_noise"],
            "training_seeds": model_seeds or experiment["seeds"],
            "projections": experiment["projection_count"],
            "training_config_hash": config_hash(config),
        })
    index = {"schema": 1, "seed": seed, "points_per_cloud": points,
             "cloud_counts": dict(zip(SPLITS, counts, strict=True)), "regimes": records}
    index_path = root / "index.json"
    if index_path.is_file() and read_config(index_path) != index:
        raise ValueError(f"{root} has a different evaluation protocol. Use a new --root.")
    for n, info in enumerate(records):
        name, sampler = info["name"], target_sampler(info["target_kind"])
        starts, targets = {}, {}
        for split_id, (split, count) in enumerate(zip(SPLITS, counts, strict=True)):
            sources, truth = [], []
            for cloud in range(count):
                seed_sequence = np.random.SeedSequence([seed, n, split_id, cloud])
                source_seed, target_seed = seed_sequence.spawn(2)
                sources.append(np.random.default_rng(source_seed).standard_normal((points, 2), dtype=np.float32))
                truth.append(sampler(np.random.default_rng(target_seed), points, info["sigma"]))
            starts[split] = np.stack(sources)
            targets[split] = np.stack(truth)
        angles = np.arange(info["projections"], dtype=float) * (np.pi / info["projections"])
        targets["directions"] = np.stack((np.cos(angles), np.sin(angles)))
        write_arrays(root / "data" / name / "starts.npz", **starts)
        write_arrays(root / "evaluation_targets" / name / "targets.npz", **targets)
    write_json(index_path, index)
    print(f"Prepared {len(records)} regimes with {counts[0]} selection and {counts[1]} audit clouds.")


def targets_for(root, regime, split):
    path = root / "evaluation_targets" / regime["name"] / "targets.npz"
    with np.load(path) as pack:
        targets, directions = pack[split], pack["directions"]
    sigma, kind = regime["sigma"], regime["target_kind"]
    normalized = np.stack([target_distance(cloud, kind) / sigma for cloud in targets])
    support = np.sort(normalized, axis=1)
    spread = np.sqrt(np.mean(np.sum((targets - targets.mean(axis=1, keepdims=True))**2, axis=-1), axis=1))
    return {
        "starts_sha256": hashlib.sha256((root / "data" / regime["name"] / "starts.npz").read_bytes()).hexdigest(),
        "targets": targets,
        "directions": directions,
        "projections": np.sort(targets @ directions, axis=1),
        "support": support,
        "outside_2sigma": np.mean(support > 2, axis=1),
        "spread": spread,
    }


def cloud_metrics(samples, target, regime):
    """Return one metric value per cloud, preserving its paired draw index."""
    if samples.shape != target["targets"].shape or not np.isfinite(samples).all():
        raise ValueError(f"Bad sample array {samples.shape}; expected {target['targets'].shape} and finite values.")
    projections = np.sort(samples @ target["directions"], axis=1)
    support = np.sort(np.stack([target_distance(cloud, regime["target_kind"])
                                for cloud in samples]) / regime["sigma"], axis=1)
    result = {
        "sw2": np.sqrt(np.mean((projections - target["projections"])**2, axis=(1, 2))),
        "support_w1_sigma": np.mean(np.abs(support - target["support"]), axis=1),
        "excess_outside_2sigma": np.mean(support > 2, axis=1) - target["outside_2sigma"],
    }
    if regime["target_kind"] == "ring8":
        masses = np.stack([np.bincount(ring8_mode_indices(cloud), minlength=8) / len(cloud)
                           for cloud in samples])
        result["mode_mass_tv"] = 0.5 * np.abs(masses - 0.125).sum(axis=1)
    return result


def discovered_settings(root, includes):
    paths = sorted((root / "methods").glob("*"))
    eligible = [p.name for p in paths if p.is_dir() and any(fnmatch.fnmatchcase(p.name, g) for g in includes)]
    if not eligible:
        raise ValueError(f"No method settings under {root / 'methods'} match {includes}.")
    return eligible


def read_setting(root, regime, setting, split, target, allow_partial=False):
    filename = root / "methods" / setting / regime["name"]
    metric_rows, descriptions = [], []
    for seed in regime["training_seeds"]:
        path = filename / f"seed{seed}.npz"
        if not path.is_file() or not path.with_suffix(".json").is_file():
            if allow_partial:
                return None
            raise FileNotFoundError(f"Missing generated cloud or metadata for {path}.")
        description = read_config(path.with_suffix(".json"))
        if "starts_sha256" in description and description["starts_sha256"] != target["starts_sha256"]:
            raise ValueError(f"Generated arrays refer to a different start pack: {path}.")
        family = description["method"]
        nfe = description["nfe"]
        if not isinstance(family, str) or not family or not isinstance(nfe, int) or nfe < 0:
            raise ValueError(f"Invalid method or nfe for {path}.")
        with np.load(path) as pack:
            metric_rows.append(cloud_metrics(pack[split], target, regime))
        descriptions.append(description)
    first = descriptions[0]
    for description in descriptions[1:]:
        if any(description.get(k) != first.get(k) for k in
               ("method", "nfe", "teacher_group", "sample_calls", "macs_per_sample", "timing_batch_size")):
            raise ValueError(f"Inconsistent cost or method metadata across seeds for {filename}.")
    costs = {k: first[k] for k in ("nfe", "teacher_group", "sample_calls", "macs_per_sample",
                                  "timing_batch_size") if k in first}
    for key in ("fit_seconds", "sample_ms_per_batch"):
        values = [row.get(key) for row in descriptions]
        if all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in values):
            costs[key] = {"mean": float(np.mean(values)), "per_seed": values}
    details = {key: first[key] for key in ("objective", "variant", "base", "strength", "solver")
               if key in first}
    return {"method": first["method"], "costs": costs, "details": details,
            "metrics": {key: np.stack([row[key] for row in metric_rows]) for key in metric_rows[0]}}


def is_reference(setting, record):
    return record["method"] == "baseline" and "rk4" in setting.lower() and record["costs"]["nfe"] >= 512


def joint_values(records, limits):
    return {key: records[key] / limits[key] for key in ("sw2", "support_w1_sigma")}


def passes(metrics, limits):
    ratios = joint_values(metrics, limits)
    return (ratios["sw2"] <= 1) & (ratios["support_w1_sigma"] <= 1)


def select_choices(settings, limits):
    by_family = {}
    for name, record in settings.items():
        if is_reference(name, record):
            continue
        metrics = {key: float(matrix.mean()) for key, matrix in record["metrics"].items()}
        ratios = joint_values(metrics, limits)
        score = max(ratios.values())
        by_family.setdefault(record["method"], []).append((name, record["costs"]["nfe"], score))
    result = {}
    for family, options in sorted(by_family.items()):
        acceptable = [option for option in options if option[2] <= 1]
        result[family] = {
            "lowest_calls_passing_both": min(acceptable, key=lambda o: (o[1], o[2], o[0]), default=(None,))[0],
            "best_under_call_budget": {
                str(budget): min((o for o in options if o[1] <= budget),
                                 key=lambda o: (o[2], o[1], o[0]), default=(None,))[0]
                for budget in CALL_BUDGETS
            },
        }
    return result


def select_regimes(index, requested, eligible=None):
    records = {regime["name"]: regime for regime in index["regimes"]}
    allowed = set(records if eligible is None else eligible)
    if requested is None:
        return [record for name, record in records.items() if name in allowed]
    if len(requested) != len(set(requested)):
        raise ValueError("Each --regimes name must appear only once.")
    unavailable = set(requested) - (allowed & records.keys())
    if unavailable:
        raise ValueError(f"Unprepared or unselected regimes: {', '.join(sorted(unavailable))}.")
    wanted = set(requested)
    return [record for name, record in records.items() if name in wanted]


def select(root, includes, allow_partial, sw2_allowance, support_allowance, model_seeds=None,
           only_regimes=None):
    if sw2_allowance <= 0 or support_allowance <= 0:
        raise ValueError("Both allowances must be positive.")
    index = read_config(root / "index.json")
    settings = discovered_settings(root, includes)
    regimes = {}
    for regime in select_regimes(index, only_regimes):
        if model_seeds:
            if not set(model_seeds).issubset(regime["training_seeds"]):
                raise ValueError("An explicit seed subset must appear in the prepared index.")
            regime = dict(regime, training_seeds=model_seeds)
        name = regime["name"]
        target = targets_for(root, regime, "selection")
        records = {s: r for s in settings
                   if (r := read_setting(root, regime, s, "selection", target, allow_partial)) is not None}
        references = [s for s, r in records.items() if is_reference(s, r)]
        if not references:
            raise ValueError(f"Missing high-NFE baseline RK4 reference in {name}.")
        anchor = min(references, key=lambda s: float(records[s]["metrics"]["sw2"].mean()))
        spread = float(target["spread"].mean())
        reference = {key: float(values.mean()) for key, values in records[anchor]["metrics"].items()}
        limits = {
            "sw2": reference["sw2"] + sw2_allowance * spread,
            "support_w1_sigma": reference["support_w1_sigma"] + support_allowance,
        }
        baseline_groups = {str(r["costs"]["teacher_group"]) for r in records.values()
                           if r["method"] == "baseline" and "teacher_group" in r["costs"]}
        regimes[name] = {
            "selection_reference": anchor,
            "selection_reference_metrics": reference,
            "selection_target_spread": spread,
            "limits": limits,
            "choices": select_choices(records, limits),
            "baseline_by_teacher_group": {
                group: select_choices({
                    s: r for s, r in records.items()
                    if r["method"] == "baseline" and str(r["costs"].get("teacher_group")) == group
                }, limits).get("baseline", {}) for group in sorted(baseline_groups)
            },
            "candidates": {s: {
                "method": r["method"],
                "costs": r["costs"],
                "details": r["details"],
                "selection_means": {key: float(matrix.mean()) for key, matrix in r["metrics"].items()},
            } for s, r in records.items()},
        }
        print(f"Selected frozen choices for {name} among {len(records)} settings.", flush=True)
    return {"index": index, "model_seed_subset": model_seeds, "call_budgets": CALL_BUDGETS,
            "sw2_spread_allowance": sw2_allowance,
            "support_allowance_sigma": support_allowance, "regimes": regimes}


def bootstrap_weights(seeds, clouds, draws, rng):
    if seeds < 2 or clouds < 2:
        raise ValueError("Paired resampling requires at least two training seeds and clouds.")
    return (rng.multinomial(seeds, np.full(seeds, 1 / seeds), size=draws) / seeds,
            rng.multinomial(clouds, np.full(clouds, 1 / clouds), size=draws) / clouds)


def resampled(values, weights):
    seed_weights, cloud_weights = weights
    return np.einsum("ij,jk,ik->i", seed_weights, values, cloud_weights, optimize=True)


def summarize(values, weights):
    """Crossed seed × draw bootstrap; pairing is retained in any input differences."""
    samples = resampled(values, weights)
    return {"mean": float(values.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def setting_report(record, limits, weights):
    matrices = record["metrics"]
    stats = {key: summarize(matrix, weights) for key, matrix in matrices.items()}
    event = passes(matrices, limits)
    return {"method": record["method"], "costs": record["costs"], "details": record["details"],
            "metrics": stats,
            "joint_pass_rate": summarize(event, weights),
            "paired_pass_count": int(event.sum()), "paired_total": int(event.size),
            "means_meet_both": bool(all(stats[key]["mean"] <= cap for key, cap in limits.items())),
            "per_seed_and_cloud": {k: matrix.tolist() for k, matrix in matrices.items()}}


def conditional_differences(differences, mask, weights):
    if not mask.any():
        return None
    counts = resampled(mask, weights)
    nonempty = counts > 0
    report = {}
    for key, value in differences.items():
        draws = resampled(value * mask, weights)[nonempty] / counts[nonempty]
        interval = np.quantile(draws, [0.025, 0.975]).tolist() if len(draws) else None
        report[key] = {"mean": float(value[mask].mean()), "ci95": interval}
    return {"deltas": report, "empty_resample_fraction": float(1 - np.mean(nonempty))}


def paired_compare(candidate, baseline, limits, weights):
    matrices, reference = candidate["metrics"], baseline["metrics"]
    candidate_pass = passes(matrices, limits)
    baseline_pass = passes(reference, limits)
    outcomes = {
        "both_pass": candidate_pass & baseline_pass,
        "only_candidate_passes": candidate_pass & ~baseline_pass,
        "only_baseline_passes": ~candidate_pass & baseline_pass,
        "both_fail": ~candidate_pass & ~baseline_pass,
    }
    deltas = {key: matrices[key] - reference[key] for key in matrices if key in reference}
    candidate_cost, baseline_cost = candidate["costs"], baseline["costs"]
    direct_costs = {key: {"candidate": candidate_cost[key], "baseline": baseline_cost[key]}
                    for key in ("nfe", "macs_per_sample") if key in candidate_cost and key in baseline_cost}
    for key in ("fit_seconds", "sample_ms_per_batch"):
        if key in candidate_cost and key in baseline_cost:
            batch = candidate_cost.get("timing_batch_size")
            if key == "sample_ms_per_batch" and (batch is None or batch != baseline_cost.get("timing_batch_size")):
                continue
            direct_costs[key] = {name: value[key]["mean"] for name, value in
                                 (("candidate", candidate_cost), ("baseline", baseline_cost))}
    return {
        "candidate_minus_baseline": {key: summarize(values, weights) for key, values in deltas.items()},
        "joint_pass_rate_difference": summarize(candidate_pass.astype(float) - baseline_pass, weights),
        "paired_outcomes": {name: int(mask.sum()) for name, mask in outcomes.items()},
        "deltas_conditioned_on_outcome": {
            name: conditional_differences({k: deltas[k] for k in limits}, mask, weights)
            for name, mask in outcomes.items()
        },
        "costs": direct_costs,
    }


def confirm_index(selection_index, new_index):
    if selection_index["seed"] == new_index["seed"]:
        raise ValueError("Confirmation data must use a different master draw seed.")
    if selection_index["points_per_cloud"] != new_index["points_per_cloud"]:
        raise ValueError("Changing cloud size changes the empirical score ceiling.")
    fields = ("name", "target_kind", "sigma", "projections", "training_config_hash")
    original = [tuple(regime[key] for key in fields) for regime in selection_index["regimes"]]
    new = [tuple(regime[key] for key in fields) for regime in new_index["regimes"]]
    if original != new:
        raise ValueError("Confirmation must preserve the target regimes and training settings.")
    for old, new in zip(selection_index["regimes"], new_index["regimes"], strict=True):
        if set(old["training_seeds"]).intersection(new["training_seeds"]):
            raise ValueError(f"Confirmation needs fresh training seeds for {new['name']}.")


def audit(root, selection, draws, seed, confirm=False, only_regimes=None):
    data_index = read_config(root / "index.json")
    if confirm:
        confirm_index(selection["index"], data_index)
    elif selection["index"] != data_index:
        raise ValueError("Frozen selection does not match the evaluation dataset index.")
    rng = np.random.default_rng(seed)
    reports = {}
    for regime in select_regimes(data_index, only_regimes, eligible=selection["regimes"]):
        if not confirm and selection.get("model_seed_subset"):
            regime = dict(regime, training_seeds=selection["model_seed_subset"])
        name = regime["name"]
        frozen = selection["regimes"][name]
        targets = targets_for(root, regime, "audit")
        limits = frozen["limits"]
        flat = {
            family: {"joint": choices["lowest_calls_passing_both"], **choices["best_under_call_budget"]}
            for family, choices in frozen["choices"].items()
        }
        same_group = {
            group: {"joint": choices["lowest_calls_passing_both"], **choices["best_under_call_budget"]}
            for group, choices in frozen["baseline_by_teacher_group"].items() if choices
        }
        chosen = {key for picks in flat.values() for key in picks.values() if key}
        used_groups = {
            str(frozen["candidates"][setting]["costs"].get("teacher_group")) for setting in chosen
        }
        chosen.update(s for group in used_groups for s in same_group.get(group, {}).values() if s)
        chosen.add(frozen["selection_reference"])
        weights = bootstrap_weights(len(regime["training_seeds"]), len(targets["targets"]), draws, rng)
        records = {s: read_setting(root, regime, s, "audit", targets) for s in sorted(chosen)}
        for s, record in records.items():
            prepared = frozen["candidates"][s]
            cost_key_change = any(record["costs"].get(key) != prepared["costs"].get(key) for key in
                                  ("nfe", "teacher_group", "sample_calls", "macs_per_sample"))
            if cost_key_change or any(record[key] != prepared[key] for key in ("method", "details")):
                raise ValueError(f"Changed method or costs between selection and audit for {name}/{s}.")
            if not confirm and record["costs"] != prepared["costs"]:
                raise ValueError(f"Changed fit or latency metadata between selection and audit for {name}/{s}.")
        comparisons = {}
        original = flat.get("baseline", {})
        for family, picks in flat.items():
            if family == "baseline":
                continue
            comparisons[family] = {}
            for policy, candidate in picks.items():
                baseline = original.get(policy)
                comparisons[family][policy] = {"candidate": candidate, "baseline": baseline,
                                                "paired_comparison": None}
                if candidate and baseline:
                    comparisons[family][policy]["paired_comparison"] = paired_compare(
                        records[candidate], records[baseline], limits, weights)
                if candidate:
                    group = str(records[candidate]["costs"].get("teacher_group"))
                    matching = same_group.get(group, {}).get(policy)
                    if matching and matching != baseline:
                        comparisons[family][policy]["same_teacher_baseline"] = matching
                        comparisons[family][policy]["paired_comparison_same_teacher_group"] = paired_compare(
                            records[candidate], records[matching], limits, weights)
        reports[name] = {
            "limits": limits,
            "chosen_settings": flat,
            "reference_setting": frozen["selection_reference"],
            "setting_reports": {s: setting_report(record, limits, weights) for s, record in records.items()},
            "comparisons": comparisons,
        }
        print(f"Audited {len(records)} frozen settings for {name}.", flush=True)
    return {"protocol": selection, "audit_data_index": data_index, "confirmation": confirm,
            "bootstrap_draws": draws, "bootstrap_seed": seed, "regimes": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare", help="Write evaluation inputs without running a model.")
    prepare_cmd.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    prepare_cmd.add_argument("--seed", type=int, default=691103)
    prepare_cmd.add_argument("--selection-clouds", type=int, default=3)
    prepare_cmd.add_argument("--audit-clouds", type=int, default=12)
    prepare_cmd.add_argument("--points", type=int, default=2048)
    select_cmd = commands.add_parser("select", help="Freeze the choices using the selection clouds only.")
    audit_cmd = commands.add_parser("audit", help="Audit already-frozen choices on the separate clouds.")
    audit_cmd.add_argument("--confirm", action="store_true",
                           help="Apply another root's frozen selections to independently drawn audit clouds.")
    full_cmd = commands.add_parser("analyze", help="Freeze choices, then audit them.")
    for child in (prepare_cmd, select_cmd, audit_cmd, full_cmd):
        child.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    for child in (prepare_cmd, select_cmd, full_cmd):
        child.add_argument("--model-seeds", type=int, nargs="+")
    for child in (select_cmd, full_cmd):
        child.add_argument("--include", nargs="+", default=["*"])
        child.add_argument("--allow-partial", action="store_true")
        child.add_argument("--sw2-spread-allowance", type=float, default=SW2_SPREAD_ALLOWANCE)
        child.add_argument("--support-allowance", type=float, default=SUPPORT_ALLOWANCE)
    for child in (select_cmd, audit_cmd, full_cmd):
        child.add_argument("--selection", type=Path)
        child.add_argument("--regimes", nargs="+",
                           help="Restrict the comparison to named regimes in the prepared index or frozen selection.")
    for child in (audit_cmd, full_cmd):
        child.add_argument("--summary", type=Path)
        child.add_argument("--bootstrap-draws", type=int, default=5000)
        child.add_argument("--bootstrap-seed", type=int, default=30981)
    args = parser.parse_args()
    if getattr(args, "model_seeds", None) and (len(set(args.model_seeds)) != len(args.model_seeds)
                                               or len(args.model_seeds) < 2):
        parser.error("--model-seeds requires at least two distinct seeds")
    root = args.root
    if args.command == "prepare":
        prepare(root, args.manifest, args.seed, args.points, (args.selection_clouds, args.audit_clouds),
                args.model_seeds)
        return
    frozen = args.selection or root / "selection.json"
    if args.command in {"select", "analyze"}:
        choices = select(root, args.include, args.allow_partial, args.sw2_spread_allowance,
                         args.support_allowance, args.model_seeds, args.regimes)
        write_json(frozen, choices)
    if args.command in {"audit", "analyze"}:
        result = audit(root, read_config(frozen), args.bootstrap_draws, args.bootstrap_seed,
                       getattr(args, "confirm", False), args.regimes)
        write_json(args.summary or root / "summary.json", result)


if __name__ == "__main__":
    main()
