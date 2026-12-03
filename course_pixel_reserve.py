"""Score the three frozen native pixel fits on the remaining official test images."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import direct_pixel_transfer as direct
import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha
from course_pixel_endpoint_scope import FOLDERS, RANDOM_BASIS_SEEDS, verify_controls, verify_random
from evaluate_pixel_completion import load_frozen_cnn
from flow import ROOT, read_config, write_json
from mnist_decoded_features import array_digest, image_distances, image_profiles
from overnight_evaluation import bootstrap_weights, summarize


DRAW_SEEDS = {"mnist": 1796533, "fashion": 1796549}
DRAWS = 10_000
BOOTSTRAP_SEED = 1796569
N_CLOUDS = 4


def archived_image_ids(base, dataset):
    paths = [*base.glob(f"{dataset}*/split_indices.npz"), *base.glob(f"{dataset}*/audit_inputs.npz")]
    ids = []
    for path in sorted(paths):
        with np.load(path, allow_pickle=False) as pack:
            if "audit_cloud_indices" in pack:
                rows = pack["audit_cloud_indices"].ravel()
                if not np.issubdtype(rows.dtype, np.integer):
                    raise ValueError(f"Noninteger archived test IDs in {path}.")
                official_ids = rows[(rows >= official._TRAIN_COUNT)
                                    & (rows < official._TRAIN_COUNT + official._TEST_COUNT)]
                if official_ids.size:
                    ids.append(official_ids.astype(np.int64))
    if not ids:
        raise ValueError(f"No prior official test audit indices found for {dataset}.")
    return np.unique(np.concatenate(ids))


def audit_inputs(args, config, original_ids):
    old_ids = official._TRAIN_COUNT + config.audit_exclusion
    archived = archived_image_ids(args.archive_root, args.dataset_kind)
    seen = np.union1d(archived, np.union1d(old_ids, original_ids))
    all_test = official._TRAIN_COUNT + np.arange(official._TEST_COUNT)
    reserve = np.setdiff1d(all_test, seen, assume_unique=True)
    if len(reserve) != 784:
        raise ValueError(f"Expected the 784-image official reserve for {args.dataset_kind}; found {len(reserve)}.")
    id_rng, noise_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(DRAW_SEEDS[args.dataset_kind]).spawn(2))
    ids = id_rng.permutation(reserve).reshape(N_CLOUDS, -1)
    starts = noise_rng.standard_normal((*ids.shape, direct.PIXELS), dtype=np.float32)
    lock_path = args.work / f"{args.dataset_kind}_reserve_lock.json"
    record = {
        "prior_official_indices_sha256": array_digest(seen), "prior_official_images": len(seen),
        "reserve_ids": ids.tolist(), "reserve_indices_sha256": array_digest(ids),
        "starts_sha256": array_digest(starts), "draw_seed": DRAW_SEEDS[args.dataset_kind],
    }
    if lock_path.exists():
        if read_config(lock_path) != record:
            raise ValueError("The reserve was locked with different test exclusions. Use a fresh work directory.")
    else:
        write_json(lock_path, record)
    return ids, starts, len(seen)


def load_models(args, dataset_sha):
    base = args.archive_root
    locks, earlier, roots, fit_hashes = {}, {}, {}, {}
    folders = dict(FOLDERS)
    if args.rank_control:
        folders.update({f"random_{seed}": f"global_random32_seed{seed}" for seed in RANDOM_BASIS_SEEDS})
    for name, suffix in folders.items():
        root = base / f"{args.dataset_kind}_direct_pixel_{suffix}"
        locks[name], earlier[name], _ = direct.replay_plan(
            SimpleNamespace(**{**vars(args), "replay_from": root}), torch.device("cpu"), dataset_sha)
        roots[name] = root
        fit_hashes[name] = archive_sha(root / "fit_lock.json")
    verify_controls(earlier, locks)
    if args.rank_control:
        verify_random(locks)
    return locks, roots, fit_hashes


def evaluate(args, dataset_sha):
    first = direct.frozen_sources(args, dataset_sha)
    flow, folders, cluster, config, seeds, indices, first_lock, reference, study = first
    alternate = SimpleNamespace(**{**vars(args), "evaluator": args.second_evaluator})
    *_, second_lock, second_reference, _ = direct.frozen_sources(alternate, dataset_sha)
    if (first_lock["image_evaluator_sha256"] == second_lock["image_evaluator_sha256"]
            or reference["audit_cloud_indices_sha256"] != second_reference["audit_cloud_indices_sha256"]):
        raise ValueError("The two evaluators must be independent CNNs with the same original test rows.")
    original_ids, _ = direct.verify_audit(args, flow, folders, cluster, config, first_lock, reference, study)
    locks, roots, fit_hashes = load_models(args, dataset_sha)
    ids, starts, used = audit_inputs(args, config, np.unique(original_ids))
    reviewers = [(load_frozen_cnn(panel, lock, indices["anchors"]), lock["image_evaluator_sha256"])
                 for panel, lock in ((args, first_lock), (alternate, second_lock))]
    pixels, _ = official.load_partition(args.dataset, args.dataset_kind, "test")
    targets = [direct.image_references(*cnn, pixels, ids)["raw"] for cnn, _ in reviewers]
    samples = {
        name: [direct.audit_seed(roots[name], seed, lock, starts, ids.shape, torch.device("cpu"))[0]
               for seed in seeds]
        for name, lock in locks.items()
    }
    weights = bootstrap_weights(len(seeds), len(ids), DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    comparison_arms = ("pca_loss", "pixel_loss", *(name for name in locks if name.startswith("random_")))
    panels = {}
    for idx, ((cnn, digest), target) in enumerate(zip(reviewers, targets, strict=True), start=1):
        network, metrics, directions, _ = cnn
        raw = {
            name: [image_distances(image_profiles(network, image, ids.shape, metrics, directions), target)
                   for image in fits]
            for name, fits in samples.items()
        }
        values = {name: {m: np.stack([row[m] for row in fits]) for m in fits[0]}
                  for name, fits in raw.items()}
        panels[f"cnn_{idx}"] = {
            "checkpoint_sha256": digest,
            "means": {arm: {m: summarize(a, weights) for m, a in metrics.items()} for arm, metrics in values.items()},
            "loss_minus_velocity": {
                arm: {m: summarize(a - values["velocity"][m], weights) for m, a in values[arm].items()}
                for arm in comparison_arms
            },
        }
    return {
        "dataset": args.dataset_kind, "fit_seeds": seeds, "prior_seen_images": used,
        "reserve_indices_sha256": array_digest(ids), "native_starts_sha256": array_digest(starts),
        "draw_seed": DRAW_SEEDS[args.dataset_kind], "shape": list(ids.shape), "fit_lock_sha256": fit_hashes,
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", required=True, choices=tuple(DRAW_SEEDS))
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--work", type=Path, default=ROOT / "reproduction/overnight/course_pixel_reserve")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rank-control", action="store_true", help="Include the fixed random rank-32 MNIST controls.")
    args = parser.parse_args()
    if args.rank_control and args.dataset_kind != "mnist":
        parser.error("The two frozen random rank controls use MNIST.")
    args.dataset = args.archive_root / "datasets" / ("mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist")
    args.evaluator = args.first_evaluator = args.archive_root / f"{args.dataset_kind}_decoded_features"
    args.second_evaluator = args.evaluator.with_name(args.evaluator.name + "_second")
    suffix = "endpoint_rank_reserve" if args.rank_control else "pca_endpoint_reserve"
    args.out = args.out or ROOT / "results/overnight/direct_pixel" / f"{args.dataset_kind}_{suffix}.json"
    args.threads, args.seeds, args.smoke = 2, None, False
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=args.threads):
        dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
        report = evaluate(args, dataset_sha)
    write_json(args.out, {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS, **report})


if __name__ == "__main__":
    main()
