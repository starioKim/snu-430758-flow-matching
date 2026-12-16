"""Prepare shared evaluation clouds and compute paired solver statistics."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from flow import ROOT, config_hash, read_config, write_json
from regimes import regime_configs, ring8_mode_indices, target_distance, target_sampler


DEFAULT_ROOT = ROOT / "overnight"
SPLITS = ("selection", "audit")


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


def setting_metrics(root, regime, setting, split, target):
    filename = root / "methods" / setting / regime["name"]
    metric_rows, descriptions = [], []
    for seed in regime["training_seeds"]:
        path = filename / f"seed{seed}.npz"
        if not path.is_file() or not path.with_suffix(".json").is_file():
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
    return {key: np.stack([row[key] for row in metric_rows]) for key in metric_rows[0]}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_cmd = commands.add_parser("prepare", help="Write evaluation inputs without running a model.")
    prepare_cmd.add_argument("--manifest", type=Path, default=ROOT / "regimes_config.json")
    prepare_cmd.add_argument("--seed", type=int, default=691103)
    prepare_cmd.add_argument("--selection-clouds", type=int, default=3)
    prepare_cmd.add_argument("--audit-clouds", type=int, default=12)
    prepare_cmd.add_argument("--points", type=int, default=2048)
    prepare_cmd.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    prepare_cmd.add_argument("--model-seeds", type=int, nargs="+")
    args = parser.parse_args()
    if args.model_seeds and (len(set(args.model_seeds)) != len(args.model_seeds) or len(args.model_seeds) < 2):
        parser.error("--model-seeds requires at least two distinct seeds")
    prepare(args.root, args.manifest, args.seed, args.points, (args.selection_clouds, args.audit_clouds),
            args.model_seeds)


if __name__ == "__main__":
    main()
