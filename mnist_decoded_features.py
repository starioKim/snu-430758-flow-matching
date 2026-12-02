"""Evaluate decoded 32D image generators in independently trained CNN features."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from torch import nn

import digit_transfer as digits
import mnist_transfer as mnist
from cluster_image_transfer import (
    BASE, archive_sha, baseline_samplers, read_baselines, restore, sample,
    verify_cloud_starts, verify_indices, verify_official_domain,
)
from compare_mnist_objectives import PROTOCOL_FIELDS
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize


GROUP = 16
OBJECTIVES = ("velocity", "global", "capped_anisotropic")
ARMS = OBJECTIVES + ("affine", "cluster")
PAIRS = (("global", "velocity"), ("capped_anisotropic", "global"), ("affine", "global"),
         ("cluster", "affine"), ("cluster", "global"))
CNN_SEED = 381347
CNN_DIMENSIONS = 64
LEARNING_RATE = 0.002


class ImageFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, CNN_DIMENSIONS), nn.ReLU(),
        )
        self.classify = nn.Linear(CNN_DIMENSIONS, 10)

    def forward(self, images):
        return self.classify(self.encoder(images))


def image_tensor(images):
    tensor = torch.from_numpy(np.ascontiguousarray(images)).reshape(-1, 1, 28, 28)
    normalized = tensor.float() / 255 if tensor.dtype == torch.uint8 else tensor.float()
    return normalized - 0.5


@torch.inference_mode()
def encode(model, images, batch=256):
    features, labels = [], []
    for begin in range(0, len(images), batch):
        hidden = model.encoder(image_tensor(images[begin:begin + batch]))
        features.append(hidden.numpy())
        labels.append(model.classify(hidden).argmax(dim=1).numpy())
    return np.concatenate(features), np.concatenate(labels)


def fit_cnn(args, pixels, labels, train_rows, validation_rows):
    seed = getattr(args, "cnn_seed", CNN_SEED)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ImageFeatures()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    started = perf_counter()
    epochs = 1 if args.smoke else args.epochs
    if args.smoke:
        train_rows = mnist.stratified_limit(train_rows, labels, 2048, seed)
    losses = []
    for _ in range(epochs):
        indices = rng.permutation(train_rows)
        total_loss = 0.0
        for begin in range(0, len(indices), args.batch):
            batch = indices[begin:begin + args.batch]
            inputs = image_tensor(pixels[batch])
            targets = torch.from_numpy(labels[batch].astype(np.int64))
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        losses.append(total_loss / len(indices))
    fit_seconds = perf_counter() - started
    model.eval()
    _, predicted = encode(model, pixels[validation_rows], args.batch)
    return model, {
        "seed": seed, "epochs": epochs, "train_count": len(train_rows), "batch": args.batch,
        "training_indices_sha256": array_digest(train_rows), "learning_rate": LEARNING_RATE,
        "optimizer": "AdamW", "train_cross_entropy_by_epoch": losses, "fit_seconds": fit_seconds,
        "official_train_validation_count": len(validation_rows),
        "official_train_validation_accuracy": float(np.mean(predicted == labels[validation_rows])),
    }


def array_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def clipped_decode(pca, latents, scale):
    return np.clip(pca.inverse_transform(latents * scale), 0, 1)


def projection_directions(seed, dimensions, number):
    values = np.random.default_rng(seed).standard_normal((dimensions, number))
    return values / np.linalg.norm(values, axis=0, keepdims=True)


def build_feature_metrics(model, anchor_images, direction_count):
    anchors, _ = encode(model, anchor_images)
    center = anchors.mean(axis=0)
    scale = float(np.sqrt(np.mean((anchors - center)**2)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The learned train-only feature bank has no usable variation.")
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit((anchors - center) / scale)
    directions = projection_directions(CNN_SEED + 1, anchors.shape[1], direction_count)
    return center, scale, neighbors, directions


def image_profiles(model, images, shape, feature_metrics, pixel_directions=None):
    features, predicted = encode(model, images)
    center, scale, neighbors, directions = feature_metrics
    features = (features - center) / scale
    projection = np.sort((features @ directions).reshape(*shape, -1), axis=1)
    radius = np.sort(neighbors.kneighbors(features, return_distance=True)[0].reshape(shape), axis=1)
    classes = predicted.reshape(shape)
    profiles = {"feature_projection": projection, "feature_radius": radius, "labels": classes,
                "class_mass": np.stack([np.bincount(row, minlength=10) / len(row) for row in classes])}
    if pixel_directions is not None:
        profiles["pixel_projection"] = np.sort((images @ pixel_directions).reshape(*shape, -1), axis=1)
    return profiles


def image_distances(candidate, target):
    projection = candidate["feature_projection"] - target["feature_projection"]
    values = {
        "feature_sw2": np.sqrt(np.mean(projection**2, axis=(1, 2))),
        "feature_nn_radius_w1": np.mean(np.abs(candidate["feature_radius"] - target["feature_radius"]), axis=1),
        "predicted_class_tv": 0.5 * np.abs(candidate["class_mass"] - target["class_mass"]).sum(axis=1),
    }
    if "pixel_projection" in target:
        delta = candidate["pixel_projection"] - target["pixel_projection"]
        values["pixel_sw2"] = np.sqrt(np.mean(delta**2, axis=(1, 2)))
    return {name: value.tolist() for name, value in values.items()}


def source_plan(args):
    base, kind = args.archive_root, args.dataset_kind
    flow = {name: base / f"{kind}_confirm_cpu_{name}" for name in OBJECTIVES}
    protocols = {name: read_config(folder / "protocol.json") for name, folder in flow.items()}
    reference = protocols["velocity"]
    cluster = base / f"{kind}_confirm_cluster"
    cluster_stem = "mnist_confirm" if kind == "mnist" else "fashion_confirm_cpu"
    old_split = base / f"{kind}_velocity" / "split_indices.npz"
    baseline_args = SimpleNamespace(
        dataset=kind, group=GROUP, seeds=None, mnist_complement=True,
        velocity_baseline=base / f"{cluster_stem}_velocity", global_baseline=base / f"{cluster_stem}_global",
        old_mnist_split=old_split, old_fashion_split=old_split,
    )
    cluster_baselines, cluster_protocol, seeds = read_baselines(baseline_args)
    if reference["components"] != 32 or seeds != reference["seeds"] or len(seeds) < 2:
        raise ValueError("The complement requires paired seeds from the archived 32D generators.")
    for name, folder in flow.items():
        protocol = protocols[name]
        verify_official_domain(protocol, kind, folder)
        if (protocol["fit_objective"] != name or GROUP not in protocol["groups"]
                or any(reference.get(field) != protocol.get(field) for field in PROTOCOL_FIELDS)
                or not np.array_equal(mnist.read_exclusion(folder, protocol), cluster_protocol.audit_exclusion)):
            raise ValueError(f"Archive {folder} is not a matched complement flow fit.")
        lock = read_config(folder / "locked_policy.json")
        setting = lock["grid"]["midpoint_2"]
        if not lock["selection_only"] or (setting["base"], setting["nfe"]) != (["midpoint", 2], 2):
            raise ValueError(f"Midpoint policy or fixed NFE differs for {folder}.")
    selection = cluster / "selection_inputs.npz"
    lock = read_config(cluster / "locked_protocol.json")
    if (not lock["selection_only"] or not lock["prior_choice_uses_inner_train_density_only"]
            or not lock["all_budgets_fixed_before_official_audit"] or lock["seeds"] != seeds
            or lock["selection_inputs_sha256"] != archive_sha(selection)
            or lock["audit_exclusion_sha256"] != reference["audit_exclusion_sha256"]):
        raise ValueError("Cluster selection is not aligned to the fixed complement protocol.")
    seeds = seeds[:2] if args.smoke else seeds
    flow_hashes = {
        name: {str(seed): archive_sha(folder / "weights" / f"group{GROUP}_seed{seed}.pt") for seed in seeds}
        for name, folder in flow.items()
    }
    cluster_hashes = {str(seed): archive_sha(cluster / "weights" / f"seed{seed}.pt") for seed in seeds}
    if any(lock["choices_by_seed"][key]["weights_sha256"] != sha for key, sha in cluster_hashes.items()):
        raise ValueError("A density-selected checkpoint changed after its lock was written.")
    config = SimpleNamespace(**{**reference, "dataset": args.dataset, "dataset_kind": kind,
                                "audit_exclusion": cluster_protocol.audit_exclusion})
    return flow, cluster, cluster_baselines, cluster_protocol, config, seeds, flow_hashes, cluster_hashes


def verify_cluster_receipt(cluster, baselines, config, pack, indices):
    summary = read_config(cluster / "summary.json")
    inputs = cluster / "audit_inputs.npz"
    if (summary["dataset"] != config.dataset_kind or summary["components"] != config.components
            or summary["group"] != GROUP or summary["audit_exclusion_sha256"] != config.audit_exclusion_sha256
            or summary["frozen_lock_sha256"] != archive_sha(cluster / "locked_protocol.json")
            or summary["audit_inputs_sha256"] != archive_sha(inputs)
            or summary["starts_sha256"]["audit"] != mnist.starts_digest(pack)):
        raise ValueError("Cluster audit summary or inputs do not match the frozen policy.")
    for name, folder in baselines.items():
        if any(archive_sha(folder / field) != expected
               for field, expected in summary["baseline_archive_sha256"][name].items()):
            raise ValueError(f"Cluster baseline provenance changed at {folder}.")
    with np.load(inputs, allow_pickle=False) as archive:
        for key, values in {**indices, "audit_starts": pack[1]}.items():
            if not np.array_equal(archive[key], values):
                raise ValueError(f"Official audit array {key} differs from the archived cluster inputs.")
    return summary


def replay_error(latents, archived, contexts, metrics, directions):
    values = latents.reshape(len(contexts), contexts[0]["size"], -1)
    scores = [digits.measure(cloud, context, metrics, directions)
              for cloud, context in zip(values, contexts, strict=True)]
    errors = {}
    for key in ("sw2", "nn_radius_w1"):
        observed = np.asarray([row[key] for row in scores])
        expected = np.asarray(archived[key])
        if expected.shape != observed.shape or not mnist.audit_metric_close(key, observed, expected, len(latents)):
            raise ValueError(f"CPU replay disagrees with the archived latent {key}: {observed} vs {expected}.")
        errors[key] = float(np.max(np.abs(observed - expected)))
    return errors


@torch.inference_mode()
def replay_seed(seed, flow, cluster, config, cluster_config, cluster_receipts, hashes, pack, metrics, directions):
    starts = torch.from_numpy(pack[1])
    start_sha = mnist.starts_digest(pack)
    latent, errors = {}, {}
    for name, folder in flow.items():
        receipt = read_config(folder / "audit_clouds" / f"group{GROUP}_seed{seed}.json")
        if (receipt["group"], receipt["seed"], receipt["starts_sha256"], receipt["checkpoint_sha256"]) != (
            GROUP, seed, start_sha, hashes[name][str(seed)]
        ):
            raise ValueError(f"Unmatched midpoint teacher receipt for {name}, seed {seed}.")
        samplers = baseline_samplers(folder, SimpleNamespace(group=GROUP), config, seed, torch.device("cpu"))
        latent[name] = samplers["midpoint_2"](starts).numpy()
        errors[name] = replay_error(latent[name], receipt["metrics"]["midpoint_2"], pack[0], metrics, directions)
    settings, study = cluster_receipts
    priors, winner, model = restore(cluster / "weights" / f"seed{seed}.pt", cluster_config,
                                    SimpleNamespace(**settings), torch.device("cpu"))
    archived = study[str(seed)]
    if winner != archived["winner"]:
        raise ValueError("Density-selected winner differs from the archived audit.")
    prior = priors[winner]
    latent["affine"] = sample(prior, None, starts).numpy()
    latent["cluster"] = sample(prior, model, starts, "midpoint", 1).numpy()
    for name, control in (("affine", "affine_selected"), ("cluster", "cluster_midpoint_2")):
        errors[name] = replay_error(latent[name], archived["metrics"][control], pack[0], metrics, directions)
    return latent, errors


def describe(records, seeds, cloud_count, draws, seed):
    weights = bootstrap_weights(len(seeds), cloud_count, draws, np.random.default_rng(seed))
    aggregate = {}
    for ref, items in records.items():
        matrices = {arm: {metric: np.asarray(values) for metric, values in stats.items()}
                    for arm, stats in items.items()}
        aggregate[ref] = {
            "arm_scores": {arm: {metric: summarize(values, weights) for metric, values in stats.items()}
                           for arm, stats in matrices.items()},
            "paired_differences": {
                f"{left}_minus_{right}": {
                    metric: summarize(values - matrices[right][metric], weights)
                    for metric, values in matrices[left].items()
                } for left, right in PAIRS
            },
        }
    return aggregate


def run(args):
    flow, cluster, baselines, cluster_config, config, seeds, hashes, cluster_hashes = source_plan(args)
    folders = {**flow, **{f"cluster_{name}": path for name, path in baselines.items()}}
    if args.output.resolve() in {cluster.resolve(), *(path.resolve() for path in folders.values())}:
        raise ValueError("Use an output directory separate from the generator archives.")
    dataset_sha, _, _ = mnist.acquire_official(args.dataset, args.dataset_kind)
    pca, scale, _, latent_metrics, selection_pool, train_indices = mnist.prepare_training(config)
    if not np.allclose(scale, [config.pca_global_scale, cluster_config.pca_global_scale], rtol=1e-6):
        raise ValueError("The two frozen source PCA scales do not match the reconstructed training basis.")
    latent_directions = digits.rng_for(config.split_seed, 2, config.generation_seed).normal(
        size=(config.components, config.directions))
    latent_directions /= np.linalg.norm(latent_directions, axis=0, keepdims=True)
    selection = mnist.prepare_clouds(selection_pool, latent_metrics, latent_directions, "selection", config)
    verify_indices(folders, {**train_indices, "selection_cloud_indices": selection[2]})
    verify_cloud_starts(folders, config, "selection", selection[1])
    pixels, labels = mnist.load_partition(args.dataset, args.dataset_kind, "train")
    model, fit = fit_cnn(args, pixels, labels, train_indices["train"], train_indices["selection"])
    feature_metrics = build_feature_metrics(model, pixels[train_indices["anchors"]], args.directions)
    pixel_directions = projection_directions(CNN_SEED + 2, 784, args.directions) if args.image_sw2 else None
    checkpoint = args.output / "image_evaluator.pt"
    digits.atomic_torch_save(checkpoint, {
        "cnn": model.state_dict(), "pca_components": torch.from_numpy(pca.components_),
        "pca_mean": torch.from_numpy(pca.mean_), "feature_center": torch.from_numpy(feature_metrics[0]),
        "feature_scale": feature_metrics[1],
    })
    lock = args.output / "locked_protocol.json"
    write_json(lock, {
        "fit_and_metrics_locked_before_loading_official_test_images": True,
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "fit": fit, "image_evaluator_sha256": archive_sha(checkpoint), "flow_weight_sha256": hashes,
        "cluster_weight_sha256": cluster_hashes, "audit_exclusion_sha256": config.audit_exclusion_sha256,
        "feature_dimension": CNN_DIMENSIONS, "train_raw_anchor_count": len(train_indices["anchors"]),
        "train_anchor_indices_sha256": array_digest(train_indices["anchors"]),
        "feature_directions_sha256": array_digest(feature_metrics[3]), "feature_directions": args.directions,
        "pixel_directions_sha256": array_digest(pixel_directions) if args.image_sw2 else None,
        "pca_scales": {"recreated": scale, "flow": config.pca_global_scale, "cluster": cluster_config.pca_global_scale},
    })
    print(f"Frozen {args.dataset_kind} CNN, train validation accuracy {fit['official_train_validation_accuracy']:.3f}. "
          "Opening the official complement.", flush=True)

    pixels, labels = mnist.load_partition(args.dataset, args.dataset_kind, "test")
    rows = mnist.audit_indices(labels, config.audit_limit, config.split_seed + 4, config.audit_exclusion)
    complement = np.setdiff1d(np.arange(mnist._TEST_COUNT), config.audit_exclusion, assume_unique=True)
    if not np.array_equal(np.sort(rows), complement) or len(rows) != config.split_sizes["audit"]:
        raise ValueError("The official audit pool is not the complete frozen complement.")
    audit_pool = pca.transform(mnist.flatten(pixels[rows])) / scale, labels[rows], rows
    pack = mnist.prepare_clouds(audit_pool, latent_metrics, latent_directions, "audit", config, selection[-1])
    indices = {"audit": rows + mnist._TRAIN_COUNT, "audit_cloud_indices": pack[2] + mnist._TRAIN_COUNT}
    verify_indices(folders, indices)
    verify_cloud_starts(folders, config, "audit", pack[1])
    cluster_summary = verify_cluster_receipt(cluster, baselines, config, pack, indices)
    cluster_receipts = cluster_summary["settings"], read_config(cluster / "audit_by_seed.json")
    shape = pack[2].shape
    raw = mnist.flatten(pixels[pack[2].ravel()])
    label_clouds = labels[pack[2]]
    pca_roundtrip = clipped_decode(pca, pca.transform(raw), 1.0)
    references = {name: image_profiles(model, images, shape, feature_metrics, pixel_directions)
                  for name, images in (("raw", raw), ("pca_roundtrip", pca_roundtrip))}
    records = {ref: {arm: {} for arm in ARMS} for ref in references}
    evaluations = {}
    for seed in seeds:
        latents, evaluations[str(seed)] = replay_seed(seed, flow, cluster, config, cluster_config, cluster_receipts,
                                                     hashes, pack, latent_metrics, latent_directions)
        for arm, values in latents.items():
            source_scale = cluster_config.pca_global_scale if arm in ("affine", "cluster") else config.pca_global_scale
            decoded = clipped_decode(pca, values, source_scale)
            profile = image_profiles(model, decoded, shape, feature_metrics, pixel_directions)
            for ref, target in references.items():
                for key, cloud_values in image_distances(profile, target).items():
                    records[ref][arm].setdefault(key, []).append(cloud_values)
        print(f"Replayed {args.dataset_kind} seed {seed}, {len(latents)} frozen arms.", flush=True)
    write_json(args.output / "summary.json", {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "audit_clouds": shape[0], "images_per_cloud": shape[1], "excluded_official_images": len(config.audit_exclusion),
        "audit_cloud_indices_sha256": array_digest(indices["audit_cloud_indices"]),
        "audit_starts_sha256": mnist.starts_digest(pack), "frozen_lock_sha256": archive_sha(lock),
        "group": GROUP, "nfe": {arm: 0 if arm == "affine" else 2 for arm in ARMS},
        "fit": fit, "cnn_frozen_for_all_arms": True,
        "audit_accuracy_by_cloud": {name: np.mean(values["labels"] == label_clouds, axis=1).tolist()
                                    for name, values in references.items()},
        "pca_roundtrip_vs_same_raw_images_by_cloud": image_distances(references["pca_roundtrip"], references["raw"]),
        "scope": "CNN features come from raw train images. Both references use the same raw train anchor bank. "
                 "PCA inverses are clipped to [0, 1]. Class TV uses common CNN predictions on both sides. "
                 "Crossed 95% bootstrap intervals pair fit seeds and disjoint official audit clouds, "
                 "conditional on one frozen CNN. Feature/radius scores describe distributions in this representation.",
        "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed,
        "max_latent_replay_error_by_seed_and_arm": evaluations,
        "raw_by_seed_and_cloud": records,
        "comparisons": describe(records, seeds, shape[0], args.draws, args.bootstrap_seed),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--cnn-seed", type=int, default=CNN_SEED)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--directions", type=int, default=128)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=510971)
    parser.add_argument("--image-sw2", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One CNN epoch on 2048 train images and two archived seeds.")
    args = parser.parse_args()
    if (min(args.epochs, args.batch, args.threads, args.directions) < 1 or args.draws < 2
            or min(args.bootstrap_seed, args.cnn_seed) < 0 or (args.smoke and args.output is None)):
        parser.error("Use positive fit and evaluation sizes and an explicit output directory for smoke runs.")
    args.dataset = args.dataset or args.archive_root / "datasets" / (
        "mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist")
    args.output = args.output or ROOT / "reproduction/overnight" / f"{args.dataset_kind}_decoded_features"
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=args.threads):
        run(args)
