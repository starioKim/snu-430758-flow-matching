"""Test the fixed MNIST radius penalty on Fashion-MNIST and the MNIST test reserve."""

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

import mnist_decoded_features as decoded
import mnist_radius_repair as repair
import mnist_transfer as official
from flow import ROOT, read_config, write_json
from synthetic_endpoint_bridge import file_digest, frozen_json


FASHION_SEEDS = (2179, 2203, 2207, 2213, 2221)
FROZEN_STRENGTH = 0.08
RESERVE_START_SEED = 2904047
MNIST_RECEIPT = ROOT / "results/overnight/mnist/radius_repair.json"
NATIVE_RESERVE = ROOT / "results/overnight/direct_pixel/mnist_pca_endpoint_reserve.json"
TARGETS = {
    "fashion": ROOT / "results/overnight/fashion/radius_transfer.json",
    "mnist-reserve": ROOT / "results/overnight/mnist/radius_repair_reserve.json",
}


def archive_inputs(args, dataset_kind):
    archive = args.archive_root
    args.dataset = archive / "datasets" / ("mnist.npz" if dataset_kind == "mnist" else "fashion_mnist")
    args.split_reference = archive / f"{dataset_kind}_confirm_cpu_global"
    args.evaluator = archive / f"{dataset_kind}_decoded_features"
    args.second_evaluator = args.evaluator.with_name(args.evaluator.name + "_second")
    dataset_sha, _, _ = official.acquire_official(args.dataset, dataset_kind)
    return dataset_sha


def fashion_transfer(args, mnist_reference):
    dataset_sha = archive_inputs(args, "fashion")
    prepared = repair.prepare_training(args, dataset_kind="fashion")
    protocol = {
        "dataset": "Fashion-MNIST", "dataset_sha256": dataset_sha,
        "mnist_strength_receipt_sha256": file_digest(args.mnist_receipt), "strength": FROZEN_STRENGTH,
        "selection": "Reuse the MNIST development choice without Fashion-MNIST selection.",
        "fit_seeds": list(FASHION_SEEDS), "group": repair.GROUP, "recipe": repair.RECIPE,
        "standard_updates": repair.UPDATES, "preprocessing": prepared[5],
        "calibration_seed": repair.CALIBRATION_SEED,
        "training_generation_seed": repair.FIT_GENERATION_SEED, "latent_directions_seed": repair.LATENT_DIRECTIONS_SEED,
        "split_pack_sha256": file_digest(args.split_reference / "split_indices.npz"),
        "solvers": {name: list(recipe) for name, recipe in repair.SOLVERS.items()},
        "primary": "Radius minus longer global at midpoint2 in both frozen Fashion CNNs against raw official test images.",
        "audit_clouds": 3, "images_per_cloud": 1024,
        "bootstrap": {"seed": repair.BOOTSTRAP_SEED, "draws": repair.BOOTSTRAP_DRAWS, "scope": "Pointwise crossed paired seed/cloud."},
        "threads": args.threads,
    }
    if not set(FASHION_SEEDS).isdisjoint(mnist_reference["protocol"]["audit_fit_seeds"]):
        raise ValueError("The Fashion transfer must use new paired fit seeds.")
    budget = None
    if args.budget_receipt is not None:
        published = read_config(args.budget_receipt)
        timing = published["timing_lock"]
        budget = timing["global_updates"]
        if (published["protocol"] != protocol or timing["test_scores_used"] or type(budget) is not int or budget < 1):
            raise ValueError("Replay requires the published Fashion protocol and a positive frozen training budget.")
    frozen_json(args.work / "protocol.json", protocol)
    fits, timing = repair.train_audit(args, prepared, FROZEN_STRENGTH, budget, seeds=FASHION_SEEDS)
    print("Fashion fit receipts and training-time budget frozen. Opening official test rows.", flush=True)
    audit = repair.evaluate_audit(args, prepared, fits, dataset_sha, dataset_kind="fashion")
    return {"protocol": protocol, "timing_lock": timing, "audit": audit}


def reserve_rows(args, dataset_sha, mnist_reference):
    published = read_config(args.reserve_receipt)
    original, _, _ = repair.frozen_audit_rows(args, dataset_sha)
    excluded = np.load(args.split_reference / "excluded_test_indices.npy", allow_pickle=False)
    seen = np.union1d(original, 60000 + excluded)
    if (published["dataset"] != "mnist" or len(seen) != published["prior_seen_images"]
            or mnist_reference["audit"]["official_test_indices_sha256"] != decoded.array_digest(original)):
        raise ValueError("Original radius and native audits must match the official test exclusions.")
    remainder = np.setdiff1d(np.arange(60000, 70000), seen, assume_unique=True)
    ids_rng = np.random.default_rng(np.random.SeedSequence(published["draw_seed"]).spawn(2)[0])
    ids = ids_rng.permutation(remainder).reshape(published["shape"])
    if ids.shape != (4, 196) or decoded.array_digest(ids) != published["reserve_indices_sha256"]:
        raise ValueError("The reconstructed test reserve differs from the published native-pixel reserve.")
    return ids, original


def mnist_reserve(args, mnist_reference):
    dataset_sha = archive_inputs(args, "mnist")
    prepared = repair.prepare_training(args)
    old_protocol = mnist_reference["protocol"]
    if dataset_sha != old_protocol["dataset_sha256"] or prepared[5] != old_protocol["preprocessing"]:
        raise ValueError("The reserve must use the original PCA basis, train rows and radius calibration.")
    fit_work = args.mnist_fit_work or args.archive_root / "mnist_radius_repair"
    fits = mnist_reference["audit"]["fits"]
    for records in fits.values():
        for record in records:
            if file_digest(fit_work / record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError("A frozen MNIST radius-study fit has changed.")
    ids, original = reserve_rows(args, dataset_sha, mnist_reference)
    starts = np.random.default_rng(RESERVE_START_SEED).standard_normal((ids.size, repair.DIMENSIONS), dtype=np.float32)
    protocol = {
        "dataset": "MNIST official test reserve", "dataset_sha256": dataset_sha,
        "mnist_fit_receipt_sha256": file_digest(args.mnist_receipt),
        "native_pixel_reserve_receipt_sha256": file_digest(args.reserve_receipt),
        "fit_seeds": old_protocol["audit_fit_seeds"], "strength": FROZEN_STRENGTH,
        "official_test_indices_sha256": decoded.array_digest(ids),
        "previous_radius_test_indices_sha256": decoded.array_digest(original),
        "new_shared_latent_seed": RESERVE_START_SEED, "latent_starts_sha256": decoded.array_digest(starts),
        "solvers": {name: list(recipe) for name, recipe in repair.SOLVERS.items()},
        "audit_clouds": len(ids), "images_per_cloud": ids.shape[1],
        "bootstrap": old_protocol["bootstrap"], "threads": args.threads,
        "scope": "No refitting. The radius study has disjoint test rows. The native-pixel study previously used this reserve.",
    }
    frozen_json(args.work / "protocol.json", protocol)
    audit = repair.evaluate_rows(args, prepared, fits, dataset_sha, ids, starts,
                                 evaluator_cloud_hash=decoded.array_digest(original), fit_work=fit_work)
    return {"protocol": protocol, "audit": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(TARGETS))
    parser.add_argument("--archive-root", type=Path, default=repair.ARCHIVE)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--mnist-receipt", type=Path, default=MNIST_RECEIPT)
    parser.add_argument("--mnist-fit-work", type=Path)
    parser.add_argument("--reserve-receipt", type=Path, default=NATIVE_RESERVE)
    parser.add_argument("--budget-receipt", type=Path, help="Replay the frozen Fashion longer-global training budget.")
    args = parser.parse_args()
    args.work = args.work or args.archive_root / f"course_radius_transfer_{args.study}"
    args.output = args.output or TARGETS[args.study]
    if args.budget_receipt is not None:
        if args.study != "fashion":
            parser.error("The MNIST reserve reuses the original checkpoints.")
        if args.budget_receipt.resolve() == args.output.resolve():
            parser.error("Use a separate --output when replaying frozen training budgets.")
    torch.set_num_threads(args.threads)
    reference = read_config(args.mnist_receipt)
    if reference["strength_lock"]["strength"] != FROZEN_STRENGTH:
        raise ValueError("Expected the frozen MNIST radius coefficient .08.")
    result = fashion_transfer(args, reference) if args.study == "fashion" else mnist_reserve(args, reference)
    write_json(args.output, {**result, "environment": {"node": platform.node(), "torch": torch.__version__,
                                                        "numpy": np.__version__}})


if __name__ == "__main__":
    main()
