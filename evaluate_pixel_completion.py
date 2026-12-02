"""Score frozen residual decoders with the archived train-only image CNN."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

import mnist_transfer as official
from cluster_flow import ClusterPrior
from cluster_image_transfer import BASE, archive_sha
from flow import read_config, write_json
from mnist_decoded_features import (
    CNN_SEED, ImageFeatures, array_digest, encode, image_distances, image_profiles, projection_directions,
)
from overnight_evaluation import bootstrap_weights, summarize
from pixel_completion import METHODS, PixelCompletion
from residual_pixel_flow import ALL_METHODS, FLOW_CALLS, decode_method, load_velocity


def check_equal(actual, expected, message):
    if not np.array_equal(actual, expected):
        raise ValueError(message)


def read_sources(args):
    fit_path = args.completion / "fit_lock.json"
    cnn_path = args.evaluator / "locked_protocol.json"
    cluster_path = args.cluster / "locked_protocol.json"
    fit, cnn, cluster = [read_config(path) for path in (fit_path, cnn_path, cluster_path)]
    export = read_config(args.completion / "summary.json")
    frozen = read_config(args.evaluator / "summary.json")
    study = read_config(args.cluster / "summary.json")
    dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
    if (not fit["fit_before_opening_audit_inputs"] or not cnn["fit_and_metrics_locked_before_loading_official_test_images"]
            or cnn["smoke"] or export["fit_lock_sha256"] != archive_sha(fit_path)
            or fit["cluster_lock_sha256"] != study["frozen_lock_sha256"]
            or study["frozen_lock_sha256"] != archive_sha(cluster_path)
            or frozen["frozen_lock_sha256"] != archive_sha(cnn_path)):
        raise ValueError("Decoder, cluster or image evaluator does not match its frozen receipt.")
    if any(doc["dataset"] != args.dataset_kind for doc in (fit, cnn, export, frozen, study)) or any(
        doc["dataset_sha256"] != dataset_sha for doc in (fit, cnn, frozen)
    ):
        raise ValueError("Archives do not use the same official image dataset.")
    flow_protocol = fit.get("residual_flow")
    methods = ALL_METHODS if flow_protocol is not None else METHODS
    if (flow_protocol is not None and flow_protocol["network_calls"] != FLOW_CALLS):
        raise ValueError("Residual velocity call counts differ from the fixed sampler budgets.")
    if len(set(fit["seeds"])) != len(fit["seeds"]) or not fit["seeds"] or (
        fit["seeds"] != export["seeds"] or not set(fit["seeds"]).issubset(cnn["seeds"])
        or tuple(export["methods"]) != methods
    ):
        raise ValueError("Decoder arms or seeds do not match the frozen specification.")
    selection_path, audit_path = [args.cluster / f"{split}_inputs.npz" for split in ("selection", "audit")]
    if (archive_sha(selection_path) != cluster["selection_inputs_sha256"]
            or archive_sha(audit_path) != study["audit_inputs_sha256"]):
        raise ValueError("Source cluster cloud archives have changed.")
    with np.load(selection_path, allow_pickle=False) as arrays:
        train, anchors, excluded = [arrays[key].copy() for key in ("train", "anchors", "excluded_test_indices")]
    old = official.prior_audit_indices(args.archive_root / f"{args.dataset_kind}_velocity/split_indices.npz")
    check_equal(old, excluded, "Frozen exclusions do not match the earlier official audit.")
    excluded_sha = official.exclusion_fingerprint(excluded)
    if (any(item["audit_exclusion_sha256"] != excluded_sha for item in (fit, cnn, cluster, study))
            or array_digest(anchors) != cnn["train_anchor_indices_sha256"]
            or array_digest(train) != cnn["fit"]["training_indices_sha256"]):
        raise ValueError("Source official train/anchor rows or test exclusions differ across fits.")
    with np.load(audit_path, allow_pickle=False) as arrays:
        pool, ids, starts = [arrays[key].copy() for key in ("audit", "audit_cloud_indices", "audit_starts")]
    expected_pool = np.setdiff1d(np.arange(official._TEST_COUNT), excluded) + official._TRAIN_COUNT
    check_equal(np.sort(pool), expected_pool, "Source pool is not exactly the earlier audit complement.")
    if not np.isin(ids, pool).all() or len(np.unique(ids)) != ids.size or ids.ndim != 2:
        raise ValueError("Source audit IDs are invalid or overlap.")
    audit = export["files"]["audit"]
    starts_sha = array_digest(starts)
    if (starts_sha != audit["canonical_starts_sha256"] or starts_sha != frozen["audit_starts_sha256"]
            or starts_sha != study["starts_sha256"]["audit"]
            or array_digest(ids) != frozen["audit_cloud_indices_sha256"]):
        raise ValueError("The decoder and frozen CNN used different original audit IDs or Gaussian starts.")
    if not args.smoke and (fit["seeds"] != cnn["seeds"] or array_digest(ids) != audit["image_ids_sha256"]
                           or fit["shared_basis"]["train_images"] != len(train)
                           or fit["fit_train_image_ids_sha256"] != array_digest(train)):
        raise ValueError("The full audit requires all frozen seeds, all cloud rows and only the complete train pool.")
    if (flow_protocol is not None and not args.smoke and (flow_protocol["training_images"] != len(train)
            or flow_protocol["training_image_ids_sha256"] != array_digest(train))):
        raise ValueError("The full residual velocity audit requires the complete frozen train pool.")
    for seed in fit["seeds"]:
        key = str(seed)
        if fit["by_seed"][key]["cluster_weights_sha256"] != cnn["cluster_weight_sha256"][key] or (
            fit["by_seed"][key]["family"] != cluster["choices_by_seed"][key]["winner"]
        ):
            raise ValueError("Decoder did not use the same density-selected latent prior as the frozen CNN audit.")
    return fit, cnn, frozen, audit, anchors, ids, starts.reshape(*ids.shape, -1), methods


def load_frozen_cnn(args, lock, anchors):
    path = args.evaluator / "image_evaluator.pt"
    if archive_sha(path) != lock["image_evaluator_sha256"]:
        raise ValueError("The image evaluator checkpoint has changed.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ImageFeatures().eval()
    model.load_state_dict(state["cnn"])
    raw_train, _ = official.load_partition(args.dataset, args.dataset_kind, "train")
    features, _ = encode(model, raw_train[anchors])
    center, scale = state["feature_center"].numpy(), state["feature_scale"]
    if (len(anchors) != lock["train_raw_anchor_count"] or not np.allclose(center, features.mean(axis=0), atol=2e-6)
            or not np.isclose(scale, np.sqrt(np.mean((features - center)**2)), rtol=2e-6)):
        raise ValueError("The frozen CNN anchors or feature scale could not be reproduced.")
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit((features - center) / scale)
    count = lock["feature_directions"]
    directions = projection_directions(CNN_SEED + 1, lock["feature_dimension"], count)
    if array_digest(directions) != lock["feature_directions_sha256"]:
        raise ValueError("Frozen CNN-feature directions could not be reproduced.")
    pixel_directions = None
    if lock["pixel_directions_sha256"]:
        pixel_directions = projection_directions(CNN_SEED + 2, 784, count)
        if array_digest(pixel_directions) != lock["pixel_directions_sha256"]:
            raise ValueError("Frozen pixel directions could not be reproduced.")
    pca = state["pca_components"].numpy(), state["pca_mean"].numpy()
    return model, (center, scale, neighbors, directions), pixel_directions, pca


@torch.inference_mode()
def verify_and_replay(args, seed, fit, audit, canonical_ids, canonical_starts, pca, methods=METHODS):
    key = str(seed)
    receipt = fit["by_seed"][key]
    checkpoint = args.cluster / "weights" / f"seed{seed}.pt"
    decoder_path = args.completion / "decoders" / f"seed{seed}.npz"
    output_path = args.completion / "audit" / f"seed{seed}.npz"
    scores = audit["by_seed"][key]
    if (archive_sha(checkpoint) != receipt["cluster_weights_sha256"]
            or archive_sha(decoder_path) != receipt["decoder_sha256"]
            or archive_sha(output_path) != scores["samples_sha256"]):
        raise ValueError(f"An archived prior, decoder or sample file changed for seed {seed}.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["winner"] != receipt["family"]:
        raise ValueError("The decoder used a different mixture than the selected prior.")
    prior = ClusterPrior(**state["priors"][state["winner"]])
    with np.load(decoder_path, allow_pickle=False) as arrays:
        fields = dict(arrays)
    fields["scale"] = float(fields["scale"])
    decoder = PixelCompletion(**fields)
    velocity = None
    if methods == ALL_METHODS:
        path = args.completion / "residual_velocities" / f"seed{seed}.pt"
        velocity = load_velocity(path, receipt["residual_flow"])
    if (not np.allclose(decoder.retained, pca[0], atol=2e-6, rtol=2e-6)
            or not np.allclose(decoder.pixel_mean, pca[1], atol=2e-6, rtol=2e-6)
            or float(decoder.scale) != fit["retained_scale"]):
        raise ValueError("Frozen residual decoder and image evaluator disagree on the retained PCA basis.")
    output = np.load(output_path, allow_pickle=False)
    with output as arrays:
        ids = arrays["image_indices"]
        if ids.ndim != 2 or ids.shape[1] < 2:
            raise ValueError("Saved audit cloud is too small or malformed.")
        keep = ids.shape[1]
        check_equal(ids, canonical_ids[:, :keep], "Saved sample images are not prefixes of the frozen audit clouds.")
        if array_digest(ids) != audit["image_ids_sha256"] or (not args.smoke and ids.shape != canonical_ids.shape):
            raise ValueError("Exported audit IDs do not match the recorded audit cohort.")
        starts = torch.from_numpy(canonical_starts[:, :keep].copy()).reshape(ids.size, -1)
        whitened, routed = prior.route(starts)
        latents, components = prior.decode(whitened, routed).numpy(), routed.numpy()
        check_equal(arrays["components"], components.reshape(ids.shape), "Latent component route changed.")
        if not np.allclose(latents.reshape(*ids.shape, -1), arrays["latents"], atol=2e-6, rtol=2e-6):
            raise ValueError("Saved affine latents could not be replayed from the exact archived Gaussian starts.")
        seed_stream = [fit["shared_basis"]["residual_basis_seed"], 2, seed]
        noise = np.random.default_rng(seed_stream).standard_normal((ids.size, decoder.rank), dtype=np.float32)
        if array_digest(noise) != arrays["residual_noise_sha256"].item():
            raise ValueError("Residual methods no longer share the archived noise stream.")
        images, controls = {}, {}
        for method in methods:
            before = decode_method(decoder, velocity, latents, components, noise, method)
            clipped = np.clip(before, 0, 1)
            saved = arrays[method].reshape(ids.size, 784)
            if saved.dtype != np.float32 or not np.allclose(clipped, saved, atol=2e-6, rtol=2e-6):
                raise ValueError(f"Saved {method} samples differ from identical frozen decoder inputs.")
            images[method] = saved
            pre = (before - decoder.pixel_mean) @ decoder.retained.T / decoder.scale - latents
            post = (saved - decoder.pixel_mean) @ decoder.retained.T / decoder.scale - latents
            outside = (before < 0) | (before > 1)
            archived = scores["controls"][method]
            for metric, actual in (
                ("preclip_max_abs_retained_score_error", np.abs(pre).max()),
                ("fraction_of_pixels_clipped", outside.mean()),
                ("postclip_retained_score_rmse", np.sqrt(np.mean(post**2))),
            ):
                if metric in archived and not np.isclose(actual, archived[metric], rtol=2e-5, atol=2e-6):
                    raise ValueError(f"Archived clipping diagnostic differs for {method}/{metric}.")
            controls[method] = {
                "preclip_max_abs_retained_score_error": np.abs(pre).reshape(*ids.shape, -1).max(axis=(1, 2)).tolist(),
                "fraction_of_pixels_clipped": outside.reshape(*ids.shape, -1).mean(axis=(1, 2)).tolist(),
                "postclip_retained_score_rmse": np.sqrt(np.mean(post.reshape(*ids.shape, -1)**2, axis=(1, 2))).tolist(),
            }
    return ids, images, controls


def aggregate(records, weights):
    matrices = {name: {metric: np.asarray(values) for metric, values in stats.items()} for name, stats in records.items()}

    def estimate(values):
        return summarize(values, weights) if weights is not None else {"mean": float(values.mean()), "ci95": None}

    report = {
        "means": {name: {metric: estimate(value) for metric, value in row.items()} for name, row in matrices.items()},
        "minus_pca": {name: {metric: estimate(value - matrices["pca"][metric]) for metric, value in row.items()}
                      for name, row in matrices.items() if name != "pca"},
    }
    if all(name in matrices for name in FLOW_CALLS):
        report["residual_flow_minus_controls"] = {
            f"{method}_minus_{reference}": {
                metric: estimate(value - matrices[reference][metric]) for metric, value in matrices[method].items()
            } for method in FLOW_CALLS for reference in ("local_mean", "local_gaussian")
        }
    return report


def run(args):
    fit, cnn, frozen, audit, anchors, canonical_ids, starts, methods = read_sources(args)
    model, metrics, pixels_directions, pca = load_frozen_cnn(args, cnn, anchors)
    raw_test, labels = official.load_partition(args.dataset, args.dataset_kind, "test")
    records = {ref: {method: {} for method in methods} for ref in ("raw", "pca_roundtrip")}
    clipping = {method: {} for method in methods}
    seeds, refs, ids, max_baseline_error = fit["seeds"], None, None, {}
    for seed in seeds:
        rows, images, controls = verify_and_replay(args, seed, fit, audit, canonical_ids, starts, pca, methods)
        if refs is None:
            ids = rows - official._TRAIN_COUNT
            raw = official.flatten(raw_test[ids.ravel()])
            components, mean = pca
            retained = raw @ components.T - mean[None, :] @ components.T
            recon = np.clip(retained @ components + mean, 0, 1)
            refs = {name: image_profiles(model, value, ids.shape, metrics, pixels_directions)
                    for name, value in (("raw", raw), ("pca_roundtrip", recon))}
        else:
            check_equal(rows, ids + official._TRAIN_COUNT, "Different seeds use different audit image rows.")
        for method in methods:
            profile = image_profiles(model, images[method], ids.shape, metrics, pixels_directions)
            for ref, target in refs.items():
                measured = image_distances(profile, target)
                for name, values in measured.items():
                    records[ref][method].setdefault(name, []).append(values)
                    if method == "pca" and not args.smoke:
                        saved = frozen["raw_by_seed_and_cloud"][ref]["affine"][name][cnn["seeds"].index(seed)]
                        allowed = 1 / ids.shape[1] if name == "predicted_class_tv" else 2e-5
                        err = float(np.max(np.abs(np.asarray(values) - saved)))
                        if err > allowed:
                            raise ValueError(f"Frozen CNN score does not reproduce for {ref}/{name}/{seed}.")
                        max_baseline_error[name] = max(max_baseline_error.get(name, 0.0), err)
            for name, values in controls[method].items():
                clipping[method].setdefault(name, []).append(values)
        print(f"Verified and scored {args.dataset_kind} residual arms for seed {seed}.", flush=True)
    weights = (bootstrap_weights(len(seeds), len(ids), args.draws, np.random.default_rng(args.bootstrap_seed))
               if len(seeds) > 1 else None)
    write_json(args.output, {
        "dataset": args.dataset_kind, "smoke": args.smoke, "seeds": seeds, "audit_clouds": len(ids),
        "audit_images_per_cloud": ids.shape[1], "excluded_official_images": frozen["excluded_official_images"],
        "audit_cloud_indices_sha256": array_digest(ids + official._TRAIN_COUNT),
        "canonical_audit_starts_sha256": audit["canonical_starts_sha256"],
        "completion_fit_lock_sha256": archive_sha(args.completion / "fit_lock.json"),
        "frozen_cnn_checkpoint_sha256": cnn["image_evaluator_sha256"],
        "frozen_cnn_fit": cnn["fit"], "frozen_cnn_pca_control_max_absolute_score_diff": max_baseline_error,
        "same_latent_and_component_paths_verified": True, "shared_residual_noise_verified": True,
        "audit_accuracy_by_cloud": {name: (values["labels"] == labels[ids]).mean(axis=1).tolist()
                                    for name, values in refs.items()},
        "pca_roundtrip_vs_same_raw_images_by_cloud": image_distances(refs["pca_roundtrip"], refs["raw"]),
        "bootstrap_draws": args.draws if weights is not None else 0, "bootstrap_seed": args.bootstrap_seed,
        "scope": "Crossed intervals use common fit seed and disjoint official-image cloud indices. "
                 "All methods start from the same density-selected affine latents. "
                 "Clipping drift is in the scaled retained PCA coordinates. Image-feature scores "
                 "use one frozen CNN and raw train anchors. A one-seed smoke reports means only.",
        "comparisons": {name: aggregate(stats, weights) for name, stats in records.items()},
        "clipping": aggregate(clipping, weights),
        "raw_by_seed_and_cloud": records, "clipping_by_seed_and_cloud": clipping,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--completion", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--cluster", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=534941)
    parser.add_argument("--smoke", action="store_true", help="Allow partial verified prefix clouds and a subset of seeds.")
    args = parser.parse_args()
    if args.threads < 1 or args.draws < 2 or args.bootstrap_seed < 0 or (args.smoke and args.output is None):
        parser.error("Use positive threads, at least two draws and an explicit output for smoke checks.")
    args.dataset = args.dataset or args.archive_root / "datasets" / (
        "mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist")
    args.evaluator = args.evaluator or args.archive_root / f"{args.dataset_kind}_decoded_features"
    args.cluster = args.cluster or args.archive_root / f"{args.dataset_kind}_confirm_cluster"
    args.output = args.output or args.archive_root / f"{args.dataset_kind}_completion_features.json"
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=args.threads):
        run(args)
