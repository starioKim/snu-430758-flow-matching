"""Audit MNIST nearest-anchor radii within common classifier-predicted classes."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from cluster_image_transfer import restore, sample, verify_indices
from digit_transfer import DigitVelocity, coarse, rng_for
from flow import ROOT, read_config, write_json
from mnist_postsolve import EndpointCorrection, predict, validate_cloud, verify_sources
from mnist_transfer import (
    _TRAIN_COUNT, acquire, audit_metric_close, load_audit, parse_args as parse_mnist,
    prepare_clouds, prepare_training, read_replay_protocol, sha256, starts_digest,
)
from overnight_conditional import summarize
from overnight_evaluation import bootstrap_weights


DEFAULT_BASE = ROOT / "reproduction/overnight"
GROUP = 16
CLASSES = np.arange(10)


def class_profile(points, anchors):
    classifier = anchors["classifier"]
    probability = classifier.predict_proba(points)
    best = probability.argmax(axis=1)
    radii = anchors["neighbors"].kneighbors(points, return_distance=True)[0].ravel()
    return classifier.classes_[best], probability[np.arange(len(points)), best], radii


def conditional(generated, truth, minimum, confidence):
    labels, confidence_generated, radii = generated
    expected, confidence_real, target_radii = truth
    generated_counts = np.bincount(labels, minlength=10)
    target_counts = np.bincount(expected, minlength=10)
    mass = generated_counts / len(labels)
    target_mass = target_counts / len(expected)
    class_w1 = np.full(10, np.nan)
    class_confident_w1 = np.full(10, np.nan)
    conditional_mean_radius_delta = np.full(10, np.nan)
    predicted_confidence = np.full(10, np.nan)
    for label in CLASSES:
        generated_class = labels == label
        true_class = expected == label
        a, b = radii[generated_class], target_radii[true_class]
        if len(a) >= minimum and len(b) >= minimum:
            class_w1[label] = wasserstein_distance(a, b)
            conditional_mean_radius_delta[label] = a.mean() - b.mean()
        if len(a):
            predicted_confidence[label] = confidence_generated[generated_class].mean()
        a = radii[generated_class & (confidence_generated >= confidence)]
        b = target_radii[true_class & (confidence_real >= confidence)]
        if len(a) >= minimum and len(b) >= minimum:
            class_confident_w1[label] = wasserstein_distance(a, b)

    def weight(values):
        valid = np.isfinite(values) | (target_mass == 0)
        covered = float(target_mass[valid].sum())
        estimate = np.nansum(values * target_mass) if valid.all() else np.nan
        return estimate, covered

    conditional_w1, coverage = weight(class_w1)
    confident_w1, confident_coverage = weight(class_confident_w1)
    return {
        "radius_w1": wasserstein_distance(radii, target_radii),
        "conditional_radius_w1": conditional_w1,
        "confident_conditional_radius_w1": confident_w1,
        "conditional_covered_real_mass": coverage,
        "confident_covered_real_mass": confident_coverage,
        "predicted_class_tv": float(0.5 * np.abs(mass - target_mass).sum()),
        "mean_confidence": confidence_generated.mean(),
        "confident_fraction": np.mean(confidence_generated >= confidence),
        "classes_at_least_one_percent": np.count_nonzero(mass >= 0.01),
        "by_class": {
            "radius_w1": class_w1, "confident_radius_w1": class_confident_w1,
            "mean_radius_delta": conditional_mean_radius_delta,
            "generated_mass": mass, "real_mass": target_mass, "mass_delta": mass - target_mass,
            "generated_count": generated_counts, "real_count": target_counts,
            "mean_generated_confidence": predicted_confidence,
        },
    }


def prepare(args, folders, protocol, excluded):
    if acquire(args.dataset) != protocol["dataset_sha256"]:
        raise ValueError("Unexpected original dataset archive.")
    config = parse_mnist(["--out", str(folders["velocity"]), "--dataset", str(args.dataset)])
    read_replay_protocol(config)
    if not np.array_equal(excluded, config.audit_exclusion):
        raise ValueError("Frozen audit exclusions disagree.")
    pca, scale, _, anchors, selection, indices = prepare_training(config)
    if not np.isclose(scale, protocol["pca_global_scale"], rtol=1e-6):
        raise ValueError("Training-only PCA scale differs from the archives.")
    directions = rng_for(config.split_seed, 2, config.generation_seed).normal(
        size=(config.components, config.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    selected = prepare_clouds(selection, anchors, directions, "selection", config)
    pool = load_audit(config, pca, scale)
    audit = prepare_clouds(pool, anchors, directions, "audit", config, selected[-1])
    contexts, starts, rows, _ = audit
    for directory in folders.values():
        validate_cloud(directory, selected, "selection")
        validate_cloud(directory, audit, "audit")
    verify_indices(folders, {**indices, "audit": pool[2] + _TRAIN_COUNT})
    # The eligible pool is sorted by official index only for the full dataset.
    positions = {int(identifier): position for position, identifier in enumerate(pool[2])}
    positions_by_cloud = np.array([[positions[int(identifier)] for identifier in ids] for ids in rows])
    truth = [class_profile(pool[0][positions], anchors) for positions in positions_by_cloud]
    true_labels = pool[1][positions_by_cloud]
    for (predicted, _, _), labels, context in zip(truth, true_labels, contexts, strict=True):
        if (not np.array_equal(np.bincount(predicted, minlength=10) / len(labels), context["classifier_class_mass"])
                or np.mean(predicted == labels) != context["classifier_accuracy"]):
            raise ValueError("Classifier predictions differ from the shared metric implementation.")
    checks = {"archive_sha256": {family: {
        file: sha256(folder / file) for file in ("split_indices.npz", "protocol.json", "locked_policy.json")
    } for family, folder in folders.items()},
              "audit_cloud_indices": (rows + _TRAIN_COUNT).tolist(),
              "audit_starts_sha256": starts_digest(audit)}
    return config, anchors, directions, contexts, starts, truth, true_labels, checks


def load_base(folder, config, seed):
    path = folder / "weights" / f"group{GROUP}_seed{seed}.pt"
    model = DigitVelocity(config.components, config.width, config.depth).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["teacher"])
    return model, sha256(path)


def load_correction(archive, family):
    if family == "identity":
        return {}
    prefix = family + "_"
    with np.load(archive, allow_pickle=False) as arrays:
        state = {key.removeprefix(prefix): torch.tensor(arrays[key])
                 for key in arrays.files if key.startswith(prefix)}
    model = EndpointCorrection(state["source_mean"], state["target_mean"], state["mapping"], state.get("centers"))
    model.load_state_dict(state)
    return {family: model.eval()}


def check_postsolve(folder, provenance):
    policy = read_config(folder / "locked_policy.json")
    summary = read_config(folder / "summary.json")
    if (not policy["selection_only"] or summary["audit_starts_sha256"] != provenance["audit_starts_sha256"]
            or summary["audit_cloud_indices"] != provenance["audit_cloud_indices"]):
        raise ValueError("Postsolve archive refers to a different or unlocked audit.")
    return policy, sha256(folder / "locked_policy.json")


def check_cluster(folder, starts, provenance):
    policy = read_config(folder / "locked_protocol.json")
    summary = read_config(folder / "summary.json")
    if (not policy["selection_only"] or not policy["prior_choice_uses_inner_train_density_only"]
            or summary["starts_sha256"]["audit"] != provenance["audit_starts_sha256"]
            or summary["frozen_lock_sha256"] != sha256(folder / "locked_protocol.json")
            or summary["audit_inputs_sha256"] != sha256(folder / "audit_inputs.npz")):
        raise ValueError("Cluster archive refers to a different or unlocked audit.")
    with np.load(folder / "audit_inputs.npz", allow_pickle=False) as pack:
        if not (np.array_equal(pack["audit_starts"], starts)
                and np.array_equal(pack["audit_cloud_indices"], provenance["audit_cloud_indices"])):
            raise ValueError("Cluster official-test indices or Gaussian starts changed.")
    return summary, read_config(folder / "audit_by_seed.json")


def audit_arm(draws, expected, config, contexts, anchors, directions, truth, args):
    expected = {key: np.asarray(expected[key]).mean() for key in
                ("sw2", "nn_radius_w1", "class_tv", "class_tv_from_classifier_on_real") if key in expected}
    if draws.shape != (len(truth) * contexts[0]["size"], config.components) or not np.isfinite(draws).all():
        raise ValueError("The shape or values of an audit replay are invalid.")
    clouds = draws.reshape(len(truth), contexts[0]["size"], -1)
    rows = [conditional(class_profile(cloud, anchors), real, args.minimum, args.confidence)
            for cloud, real in zip(clouds, truth, strict=True)]
    projection_scores = [
        float(np.sqrt(np.mean((np.sort(cloud @ directions, axis=0) - context["target_projection"])**2)))
        for cloud, context in zip(clouds, contexts, strict=True)
    ]
    replay = {
        "sw2": float(np.mean(projection_scores)),
        "nn_radius_w1": float(np.mean([row["radius_w1"] for row in rows])),
        "class_tv_from_classifier_on_real": float(np.mean([row["predicted_class_tv"] for row in rows])),
        "class_tv": float(np.mean([0.5 * np.abs(row["by_class"]["generated_mass"] - context["class_mass"]).sum()
                                    for row, context in zip(rows, contexts, strict=True)])),
    }
    if any(not audit_metric_close(name, replay[name], value, len(draws)) for name, value in expected.items()):
        raise ValueError(f"CPU replay fails archived scores. Replayed {replay}, archived {expected}.")
    check = {name: replay[name] - value for name, value in expected.items()}
    for row, sw2 in zip(rows, projection_scores, strict=True):
        row["sw2"] = sw2
    return rows, check


@torch.inference_mode()
def audit_seed(args, seed, folders, config, replay, post, cluster):
    anchors, directions, contexts, starts, truth = replay
    initial = torch.tensor(starts)
    outputs, checks, hashes = {}, {}, {}

    def save(name, values, archived):
        outputs[name], checks[name] = audit_arm(values.numpy(), archived, config, contexts, anchors,
                                              directions, truth, args)

    for family, directory in folders.items():
        model, hashes[family] = load_base(directory, config, seed)
        endpoints = coarse(model, initial, "midpoint", 2)
        archived = read_config(directory / "audit" / f"group{GROUP}_seed{seed}.json")
        save(family, endpoints, archived["midpoint_2"])
        if post:
            maps_archive = args.postsolve / family / f"seed{seed}.npz"
            if read_config(maps_archive.with_suffix(".json"))["teacher_sha256"] != hashes[family]:
                raise ValueError(f"Postsolve archive used different {family} teacher weights.")
            hashes[f"{family}_maps"] = sha256(maps_archive)
            archived = read_config(args.postsolve / "audit" / family / f"seed{seed}.json")
            for kind in ("local_trace", "local_bures"):
                choice = post["policies"][family]["by_family"][kind]
                map_type = post["candidates"][choice][0]
                result = predict(endpoints, load_correction(maps_archive, map_type), choice, post["candidates"])
                save(f"{family}_{kind}", result, archived[choice])
    if cluster:
        study, receipts = cluster
        path = args.cluster / "weights" / f"seed{seed}.pt"
        hashes["cluster"] = sha256(path)
        if study["fit_by_seed"][str(seed)]["weights_sha256"] != hashes["cluster"]:
            raise ValueError("Cluster weights differ from the audit receipt.")
        mixture, winner, model = restore(path, config, SimpleNamespace(**study["settings"]), torch.device("cpu"))
        archived = receipts[str(seed)]["metrics"]
        save("affine", sample(mixture[winner], None, initial), archived["affine_selected"])
        save("cluster", sample(mixture[winner], model, initial, "midpoint", 1), archived["cluster_midpoint_2"])
    print(f"Replayed {len(outputs)} validated CPU arms for seed {seed}.", flush=True)
    return outputs, checks, hashes


def arrays_by_arm(records):
    return {name: {
        key: np.array([[row[key] for row in replicate[name]] for replicate in records])
        for key in records[0][name][0] if key != "by_class"
    } | {"by_class": {
        key: np.array([[row["by_class"][key] for row in replicate[name]] for replicate in records])
        for key in records[0][name][0]["by_class"]
    }} for name in records[0]}


def summarize_arm(a, weights, seeds):
    return {key: summarize(values, weights, seeds) for key, values in a.items() if key != "by_class"} | {
        "by_class": {key: {str(label): summarize(values[:, :, label], weights, seeds) for label in CLASSES}
                     for key, values in a["by_class"].items()}
    }


def contrasts(a, b, weights, seeds):
    return summarize_arm({key: values - b[key] for key, values in a.items() if key != "by_class"} | {
        "by_class": {key: values - b["by_class"][key] for key, values in a["by_class"].items()}
    }, weights, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_BASE / "datasets/mnist.npz")
    parser.add_argument("--velocity", type=Path, default=DEFAULT_BASE / "mnist_velocity")
    parser.add_argument("--global", dest="global_run", type=Path, default=DEFAULT_BASE / "mnist_global")
    parser.add_argument("--postsolve", type=Path, default=DEFAULT_BASE / "mnist_postsolve")
    parser.add_argument("--cluster", type=Path, default=DEFAULT_BASE / "mnist_cluster")
    parser.add_argument("--skip-postsolve", action="store_true")
    parser.add_argument("--skip-cluster", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/mnist/class_conditional.json")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=521197)
    parser.add_argument("--minimum", type=int, default=16)
    parser.add_argument("--confidence", type=float, default=0.8)
    args = parser.parse_args()
    if args.draws < 2 or args.minimum < 2 or not 0 <= args.confidence <= 1 or (
        args.seeds is not None and (len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds))
    ):
        parser.error("Use at least two draws, observations per class and distinct seeds, and confidence in [0, 1].")
    folders, protocol, excluded = verify_sources(args)
    config, anchors, directions, contexts, starts, truth, true_labels, provenance = prepare(
        args, folders, protocol, excluded)
    seeds = args.seeds or protocol["seeds"]
    post, cluster = None, None
    if not args.skip_postsolve:
        post, provenance["postsolve_policy_sha256"] = check_postsolve(args.postsolve, provenance)
    if not args.skip_cluster:
        cluster = check_cluster(args.cluster, starts, provenance)
        provenance["cluster_policy_sha256"] = sha256(args.cluster / "locked_protocol.json")
    torch.set_num_threads(3)
    replay = (anchors, directions, contexts, starts, truth)
    records, receipts, hashes = zip(*(audit_seed(args, seed, folders, config, replay, post, cluster)
                                      for seed in seeds), strict=True)
    weights = bootstrap_weights(len(seeds), len(truth), args.draws, np.random.default_rng(args.bootstrap_seed))
    values = arrays_by_arm(records)
    pairs = [(name, "velocity") for name in values if name != "velocity"]
    pairs.extend((name, "global") for name in values if name.startswith("global_") or name in ("affine", "cluster"))
    if not args.skip_cluster:
        pairs.append(("cluster", "affine"))
    write_json(args.output, {
        "protocol": {
            "dataset_sha256": protocol["dataset_sha256"], "ot_group": GROUP, "solver": "midpoint", "flow_nfe": 2,
            "affine_nfe": 0, "seeds": seeds, "audit_excluded_count": len(excluded),
            "audit_exclusion_sha256": protocol.get("audit_exclusion_sha256"),
            "clouds": len(truth), "points_per_cloud": contexts[0]["size"], "bootstrap_draws": args.draws,
            "bootstrap_seed": args.bootstrap_seed, "minimum_per_class": args.minimum,
            "confidence_threshold": args.confidence,
            "method": "NN radii use frozen training anchors. Both sides use the same train-only classifier. "
            "Conditional W1 is weighted by the real cloud's predicted class distribution. "
            "A cloud is excluded from the aggregate if either side has too few samples in a nonempty real class. "
            "Confidence sensitivity conditions both sides on the same predicted class and confidence threshold.",
        },
        "provenance": {**provenance, "checkpoint_sha256": dict(zip(seeds, hashes, strict=True))},
        "cpu_minus_archived_metrics": dict(zip(seeds, receipts, strict=True)),
        "real_metrics": {
            "mean_confidence_per_cloud": [float(conf.mean()) for _, conf, _ in truth],
            "confident_fraction_per_cloud": [float(np.mean(conf >= args.confidence)) for _, conf, _ in truth],
            "classifier_accuracy_per_cloud": [float(np.mean(labels == raw)) for (labels, _, _), raw in
                                              zip(truth, true_labels, strict=True)],
        },
        "postsolve_frozen_by_family": {name: item["by_family"] for name, item in post["policies"].items()} if post else {},
        "methods": {name: summarize_arm(value, weights, seeds) for name, value in values.items()},
        "paired": {f"{left}_minus_{right}": contrasts(values[left], values[right], weights, seeds)
                   for left, right in pairs},
    })


if __name__ == "__main__":
    main()
