"""Audit both directions of image coverage using two frozen train-only CNNs."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha
from evaluate_pixel_completion import load_frozen_cnn, read_sources, verify_and_replay
from flow import read_config, write_json
from mnist_decoded_features import array_digest, encode
from overnight_evaluation import bootstrap_weights, summarize


CLASSES = {"mnist": tuple(str(k) for k in range(10)), "fashion": (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)}


def embeddings(evaluator, pixels, shape):
    model, (center, scale, _, _), _, _ = evaluator
    features, prediction = encode(model, pixels)
    standardized = (features - center) / scale
    return standardized.astype(np.float64).reshape(*shape, -1), prediction.reshape(shape)


def squared_distances(first, second):
    values = -2 * (first @ second.T)
    values += np.sum(first**2, axis=1)[:, None]
    values += np.sum(second**2, axis=1)[None, :]
    return np.maximum(values, 0, out=values)


def class_matched_nearest(distances, query_labels, bank_predictions):
    result = np.full(len(query_labels), np.inf)
    for label in range(10):
        queries, candidates = query_labels == label, bank_predictions == label
        if candidates.any():
            result[queries] = distances[np.ix_(queries, candidates)].min(axis=1)
    return np.sqrt(result)


def profile(values):
    return {"mean": float(values.mean()), "q50": float(np.median(values)), "q90": float(np.quantile(values, 0.9))}


def real_controls(features, predicted, truth):
    # The fixed forward neighbor calibrates radii; the backward neighbor is an equal-sized real competitor.
    distances = [squared_distances(features[cloud], features[(cloud + 1) % len(features)])
                 for cloud in range(len(features))]
    controls = []
    for cloud, forward in enumerate(distances):
        forward_pred = predicted[(cloud + 1) % len(features)]
        backward = distances[cloud - 1].T
        backward_pred = predicted[cloud - 1]
        controls.append({
            "same_target_real_queries": np.sqrt(forward.min(axis=0)),
            "competitor_to_target_distances": np.sqrt(backward.min(axis=0)),
            "calibration_distances": np.sqrt(forward.min(axis=1)),
            "competitor_distances": np.sqrt(backward.min(axis=1)),
            "semantic_reference_distances": class_matched_nearest(forward, truth[cloud], forward_pred),
            "semantic_competitor_distances": class_matched_nearest(backward, truth[cloud], backward_pred),
            "competitor_predictions": backward_pred,
        })
    return controls


def coverage_metrics(queries, bank_predictions, forward, backward, matched, control):
    unconditional = forward <= control["calibration_distances"]
    # A missing predicted class gives no semantic hit even if a real reference bank also misses it.
    semantic = np.isfinite(matched) & (matched <= control["semantic_reference_distances"])
    if not np.isfinite(control["semantic_reference_distances"]).all():
        raise ValueError("A real calibration bank has no predicted match for a present query class.")
    record = {}
    for direction, values, baseline in (("bank_to_real", backward, control["same_target_real_queries"]),
                                        ("real_to_bank", forward, control["calibration_distances"])):
        reference_profile = profile(baseline)
        for key, value in profile(values).items():
            record[f"{direction}_{key}"] = value
            record[f"{direction}_minus_real_reference_{key}"] = value - reference_profile[key]
    counts = np.bincount(bank_predictions, minlength=10)
    record["nonempty_predicted_classes"] = int(np.count_nonzero(counts))
    record["coverage"] = float(unconditional.mean())
    record["semantic_coverage"] = float(semantic.mean())
    class_coverages, class_semantic_coverages = [], []
    for label, count in enumerate(counts):
        rows = queries == label
        if not rows.any():
            raise ValueError(f"No official query images of class {label} in an audit cloud.")
        hit, semantic_hit = float(unconditional[rows].mean()), float(semantic[rows].mean())
        record.update({f"class{label}_real_count": int(rows.sum()), f"class{label}_bank_pred_count": int(count),
                      f"class{label}_coverage": hit, f"class{label}_semantic_coverage": semantic_hit,
                      f"class{label}_real_to_bank_q50": float(np.median(forward[rows]))})
        class_coverages.append(hit)
        class_semantic_coverages.append(semantic_hit)
    record["macro_class_coverage"] = float(np.mean(class_coverages))
    record["macro_semantic_coverage"] = float(np.mean(class_semantic_coverages))
    return record


def real_baselines(controls, truth):
    rows = []
    for control, labels in zip(controls, truth, strict=True):
        rows.append(coverage_metrics(labels, control["competitor_predictions"], control["competitor_distances"],
                                     control["competitor_to_target_distances"],
                                     control["semantic_competitor_distances"], control))
    return rows


def image_coverage(generated, generated_predictions, real, truth, controls):
    rows = []
    for cloud, control in enumerate(controls):
        distances = squared_distances(real[cloud], generated[cloud])
        predicted = generated_predictions[cloud]
        matched = class_matched_nearest(distances, truth[cloud], predicted)
        rows.append(coverage_metrics(truth[cloud], predicted, np.sqrt(distances.min(axis=1)),
                                     np.sqrt(distances.min(axis=0)), matched, control))
    return rows


def aggregate(records, real, weights):
    keys = [key for key in real[0] if not key.endswith("_count")]
    values = {name: {key: np.asarray([[row[key] for row in cloud] for cloud in seeds]) for key in keys}
              for name, seeds in records.items()}
    real_values = {key: np.asarray([cloud[key] for cloud in real]) for key in keys}

    def estimate(array):
        return summarize(array, weights) if weights is not None else {"mean": float(array.mean()), "ci95": None}

    pairs = [("local_mean", "pca"), ("local_mean", "local_gaussian")]
    pairs += [(method, "local_gaussian") for method in ("residual_euler_1", "residual_midpoint_2") if method in values]
    return {
        "means": {name: {key: estimate(array) for key, array in metrics.items()} for name, metrics in values.items()},
        "real_control_means": {key: float(array.mean()) for key, array in real_values.items()},
        "minus_real_control": {name: {key: estimate(array - real_values[key]) for key, array in metrics.items()}
                              for name, metrics in values.items()},
        "paired_differences": {f"{left}_minus_{right}": {key: estimate(values[left][key] - values[right][key])
                                                            for key in keys} for left, right in pairs},
    }


def run(args):
    ready = {name: SimpleNamespace(**vars(args), evaluator=folder, smoke=False)
             for name, folder in zip(("primary", "secondary"), args.evaluators, strict=True)}
    first = ready["primary"]
    fit, cnn, frozen, audit, anchors, ids, starts, methods = read_sources(first)
    other_fit, other_cnn, _, _, other_anchors, other_ids, other_starts, other_methods = read_sources(
        ready["secondary"])
    if (fit != other_fit or methods != other_methods or any(not np.array_equal(left, right) for left, right in (
        (anchors, other_anchors), (ids, other_ids), (starts, other_starts),
    )) or ids.shape != (3, 1024) or cnn["image_evaluator_sha256"] == other_cnn["image_evaluator_sha256"]):
        raise ValueError("Expected two independent CNNs on the same full frozen official audit and train anchors.")
    if fit.get("residual_flow") is not None:
        original_path = args.archive_root / f"{args.dataset_kind}_pixel_completion" / "fit_lock.json"
        original = read_config(original_path)
        if (archive_sha(original_path) != fit["source_gaussian_fit_lock_sha256"]
                or any(row["decoder_sha256"] != original["by_seed"][seed]["decoder_sha256"]
                       for seed, row in fit["by_seed"].items())):
            raise ValueError("The residual-flow archive changed one of the original Gaussian completion decoders.")
    evaluators = {name: load_frozen_cnn(ready[name], lock, anchors)
                  for name, lock in (("primary", cnn), ("secondary", other_cnn))}
    if not all(np.array_equal(a, b) for a, b in zip(evaluators["primary"][3], evaluators["secondary"][3], strict=True)):
        raise ValueError("The two CNN archives disagree on the retained PCA used by the saved samples.")
    seeds = fit["seeds"] if args.seeds is None else args.seeds
    if not set(seeds).issubset(fit["seeds"]):
        raise ValueError("Requested seeds are outside the frozen audit.")
    raw, labels = official.load_partition(args.dataset, args.dataset_kind, "test")
    official_rows = ids - official._TRAIN_COUNT
    pixels, truth = official.flatten(raw[official_rows.ravel()]), labels[official_rows]
    real = {name: embeddings(evaluator, pixels, ids.shape) for name, evaluator in evaluators.items()}
    controls = {name: real_controls(*values, truth) for name, values in real.items()}
    baseline = {name: real_baselines(controls[name], truth) for name in real}
    records = {name: {method: [] for method in methods} for name in evaluators}
    for seed in seeds:
        _, images, _ = verify_and_replay(first, seed, fit, audit, ids, starts, evaluators["primary"][3], methods=methods)
        for name, evaluator in evaluators.items():
            for method, values in images.items():
                features, predicted = embeddings(evaluator, values, ids.shape)
                records[name][method].append(image_coverage(features, predicted, real[name][0], truth, controls[name]))
        print(f"Audited {args.dataset_kind} seed {seed}, {len(images)} arms and both frozen CNNs.", flush=True)
    weights = (bootstrap_weights(len(seeds), len(ids), args.draws, np.random.default_rng(args.bootstrap_seed))
               if len(seeds) > 1 else None)
    write_json(args.output, {
        "dataset": args.dataset_kind, "dataset_sha256": fit["dataset_sha256"], "class_names_in_label_order": CLASSES[args.dataset_kind],
        "seeds": seeds, "audit_shape": ids.shape, "audit_cloud_ids_sha256": array_digest(ids),
        "official_32d_starts_sha256": array_digest(starts), "excluded_official_images": frozen["excluded_official_images"],
        "completion_fit_lock_sha256": archive_sha(args.completion / "fit_lock.json"),
        "source_gaussian_fit_lock_sha256": fit.get("source_gaussian_fit_lock_sha256"),
        "sample_archives_sha256": {seed: audit["by_seed"][str(seed)]["samples_sha256"] for seed in seeds},
        "frozen_cnn_sha256": {"primary": cnn["image_evaluator_sha256"], "secondary": other_cnn["image_evaluator_sha256"]},
        "audit_reference_sha256": {name: archive_sha(options.evaluator / "summary.json") for name, options in ready.items()},
        "metric_scope": "Euclidean distance in train-anchored standardized CNN features. Distances preserve separate "
                        "bank-to-real and real-to-bank query directions over equal 1024-image banks. Class conditional "
                        "coverage uses official query labels and the same CNN predictions for real and generated banks.",
        "cyclic_control": "For real query cloud i, cloud i+1 calibrates nearest distance per query, and cloud i-1 is the "
                          "real competitor. A coverage hit requires a candidate within that independent real radius. "
                          "Class-conditioned hits use a matched predicted label and missing classes count as misses. "
                          "Bank-to-real control compares independent real queries against the same real target bank.",
        "resampling": "Paired crossed seed/cloud resampling on the same fixed cyclic banks and trained evaluator. "
                      "Clouds share real controls through the cycle, so these intervals describe sensitivity to "
                      "reweighting the observed seeds and clouds, with no independent-cloud sampling assumption.",
        "bootstrap_draws": args.draws if weights is not None else 0, "bootstrap_seed": args.bootstrap_seed,
        "evaluation_runtime": {"torch": torch.__version__, "cpu_threads": args.threads},
        "real_controls_by_cloud": baseline, "raw_by_seed_and_cloud": records,
        "metrics": {name: aggregate(items, baseline[name], weights) for name, items in records.items()},
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--completion", type=Path)
    parser.add_argument("--cluster", type=Path)
    parser.add_argument("--evaluators", nargs=2, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--residual-flow", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=498271)
    args = parser.parse_args(argv)
    if args.threads < 1 or args.draws < 2 or args.bootstrap_seed < 0 or (
        args.seeds is not None and len(args.seeds) != len(set(args.seeds))
    ):
        parser.error("Use at least two draws, positive threads, a nonnegative bootstrap seed, and distinct fit seeds.")
    base, kind = args.archive_root, args.dataset_kind
    args.dataset = args.dataset or base / "datasets" / ("mnist.npz" if kind == "mnist" else "fashion_mnist")
    args.cluster = args.cluster or base / f"{kind}_confirm_cluster"
    suffix = "residual_pixel_flow" if args.residual_flow else "pixel_completion"
    args.completion = args.completion or base / f"{kind}_{suffix}"
    args.evaluators = args.evaluators or (base / f"{kind}_decoded_features", base / f"{kind}_decoded_features_second")
    args.output = args.output or base / f"{kind}_{suffix}_coverage.json"
    return args


if __name__ == "__main__":
    arguments = parse_args()
    torch.set_num_threads(arguments.threads)
    with threadpool_limits(limits=arguments.threads):
        run(arguments)
