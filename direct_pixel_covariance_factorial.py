"""Separate a covariance-shaped source from regression coordinates in 784D OT-16."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import digit_transfer as digits
import direct_pixel_covariance as covariance
import direct_pixel_transfer as direct
import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha
from evaluate_pixel_completion import load_frozen_cnn
from flow import assignment, read_config, write_json
from mnist_decoded_features import array_digest
from mnist_postsolve import load_network
from overnight_evaluation import bootstrap_weights, summarize


RAW = "covariance_source_raw_velocity"
WHITE = "covariance_source_whitened_velocity"
NATIVE, ORIGINAL = covariance.ARMS[:2]
NEW = (RAW, WHITE)
PAIRS = ((RAW, NATIVE), (WHITE, RAW), (WHITE, ORIGINAL))


def frozen_map(args, planned, native, native_receipt, cnn_hashes):
    folder = args.covariance_archive
    lock_path = folder / "fit_lock.json"
    lock, summary = read_config(lock_path), read_config(folder / "summary.json")
    lock_hash = archive_sha(lock_path)
    if (lock["smoke"] or summary["smoke"] or not lock["fit_locked_before_reading_test_images"]
            or lock_hash != summary["fit_lock_sha256"] or lock["dataset"] != args.dataset_kind
            or lock["dataset_sha256"] != native["dataset_sha256"] or summary["dataset_sha256"] != native["dataset_sha256"]
            or lock["seeds"] != native["seeds"] or summary["seeds"] != native["seeds"]
            or lock["frozen_evaluator_sha256"] != cnn_hashes or summary["frozen_evaluator_sha256"] != cnn_hashes
            or lock["native_pixel_archive"] != native_receipt or summary["native_pixel_archive"] != native_receipt
            or lock["covariance"]["rank"] != covariance.RANK or lock["covariance"]["total_dimensions"] != direct.PIXELS
            or lock["covariance"]["fit_rows"] != native["normalization"]["fit_train_count"]
            or lock["cpu_threads"] != covariance.THREADS or lock["solver"] != "midpoint"
            or lock["nfe"] != direct.NFE or lock["group"] != direct.GROUP
            or any(lock["fit_settings"][field] != getattr(planned, field) for field in covariance.FIT_FIELDS)):
        raise ValueError("The original covariance arm differs from the frozen CPU2 784D velocity protocol.")
    path = folder / "covariance_map.pt"
    covariance.check_weights(path, lock["covariance_map_sha256"])
    transform = torch.load(path, weights_only=True, map_location=covariance.DEVICE)
    vectors, scales, residual = (transform[key] for key in ("vectors", "axis_scales", "residual_scale"))
    normal = native["normalization"]
    normal_fields = ("pixel_mean_sha256", "global_pixel_scale", "fit_train_count", "fit_train_ids_sha256")
    if (tuple(vectors.shape) != (direct.PIXELS, covariance.RANK) or tuple(scales.shape) != (covariance.RANK,)
            or not all(torch.isfinite(value).all() for value in (vectors, scales, transform["pixel_mean"]))
            or not torch.allclose(vectors.T @ vectors, torch.eye(covariance.RANK), rtol=0, atol=2e-6)
            or not np.isfinite(residual) or residual <= 0 or not (scales > 0).all()
            or array_digest(transform["pixel_mean"].numpy()) != normal["pixel_mean_sha256"]
            or transform["pixel_scale"] != normal["global_pixel_scale"]
            or any(lock["normalization"][field] != normal[field] for field in normal_fields)):
        raise ValueError("Frozen square root or pixel normalization changed.")
    return transform, lock, summary, {"fit_lock_sha256": lock_hash,
                                     "summary_sha256": archive_sha(folder / "summary.json"),
                                     "covariance_map_sha256": lock["covariance_map_sha256"]}


def training_data(args, config, indices, transform, native):
    if args.smoke:
        pixels, labels = official.load_partition(args.dataset, args.dataset_kind, "train")
        rows = official.stratified_limit(indices["train"], labels, 512, config.split_seed + 61)
        normalized = official.flatten(pixels[rows])
        normalized -= transform["pixel_mean"].numpy()
        normalized /= transform["pixel_scale"]
        return normalized, {"fit_train_count": len(rows), "fit_train_ids_sha256": array_digest(rows),
                            "normalization_from_full_frozen_train": True}
    normalized, _, _, receipt = direct.prepare_pixels(args, indices, config)
    if any(receipt[field] != native["normalization"][field] for field in (
        "fit_train_count", "fit_train_ids_sha256", "pixel_mean_sha256", "global_pixel_scale",
    )):
        raise ValueError("The official training rows or raw pixel units no longer match the native fit.")
    return normalized, receipt


def fit_matched(train, transform, seed, settings, arm):
    device = covariance.DEVICE
    torch.manual_seed(seed)
    rng = digits.rng_for(seed, 0, settings.generation_seed)
    field = digits.DigitVelocity(direct.PIXELS, settings.width, settings.depth).to(device)
    initial_weights = hashlib.sha256()
    for value in field.state_dict().values():
        initial_weights.update(value.numpy().tobytes())
    optimizer, ema = digits.optimizer_and_ema(field, device)
    vectors, scales, residual = (transform["vectors"].numpy(), transform["axis_scales"].numpy(),
                                 transform["residual_scale"])
    inverse, inv_residual = 1 / scales, 1 / residual
    coupling, raw_pair_values = hashlib.sha256(), hashlib.sha256()
    independent_cost = assigned_cost = pairing_seconds = source_seconds = coordinates_seconds = 0.0
    shape = (settings.batch, direct.PIXELS)
    started = perf_counter()
    for iteration in range(settings.fit_updates):
        noise = rng.standard_normal(shape, dtype=np.float32)
        rows = rng.integers(len(train), size=settings.batch)
        target = train[rows] + settings.jitter * rng.standard_normal(shape, dtype=np.float32)
        times = rng.random((settings.batch, 1), dtype=np.float32)
        before = perf_counter()
        source = covariance.spectral_map(noise, vectors, scales, residual)
        source_seconds += perf_counter() - before
        before = perf_counter()
        pairing = assignment(source, target, direct.GROUP)
        paired = target[pairing]
        pairing_seconds += perf_counter() - before
        coupling.update(rows.astype("<i8", copy=False).tobytes())
        coupling.update(pairing.astype("<i8", copy=False).tobytes())
        if iteration in (0, settings.fit_updates - 1):
            for array in (source, target, paired, times):
                raw_pair_values.update(array.tobytes())
        displacement = paired - source
        independent_cost += float(np.mean(np.sum((target - source)**2, axis=1)))
        assigned_cost += float(np.mean(np.sum(displacement**2, axis=1)))
        interpolant = source + times * displacement
        if arm == WHITE:
            before = perf_counter()
            interpolant = covariance.spectral_map(interpolant, vectors, inverse, inv_residual)
            displacement = covariance.spectral_map(displacement, vectors, inverse, inv_residual)
            coordinates_seconds += perf_counter() - before
        x, t, target_velocity = map(torch.from_numpy, (interpolant, times, displacement))
        loss = (field(x, t) - target_velocity).square().mean()
        digits.update(optimizer, ema, field, loss, iteration, settings.fit_updates)
    return ema.module.eval(), {
        "train_seconds": perf_counter() - started, "source_transform_seconds": source_seconds,
        "assignment_seconds": pairing_seconds, "regression_coordinate_transform_seconds": coordinates_seconds,
        "independent_squared_pair_cost_raw": independent_cost / settings.fit_updates,
        "assigned_squared_pair_cost_raw": assigned_cost / settings.fit_updates,
        "coupling_indices_sha256": coupling.hexdigest(), "first_and_last_raw_pair_values_sha256": raw_pair_values.hexdigest(),
        "initial_weights_sha256": initial_weights.hexdigest(),
    }


def lock_fits(args, settings, train, rows, transform, seeds, dataset_sha, digests, native_rcpt, map_rcpt):
    by_seed = {}
    for seed in seeds:
        records = {}
        for arm in NEW:
            print(f"Fit {args.dataset_kind} {arm}, seed {seed}.", flush=True)
            field, ledger = fit_matched(train, transform, seed, settings, arm)
            path = covariance.file_for_weights(args.out / arm, seed)
            digits.atomic_torch_save(path, {"teacher": field.state_dict()})
            records[arm] = {"fit": ledger, "checkpoint_sha256": archive_sha(path), "network": direct.network_work(field)}
        equal = ("coupling_indices_sha256", "first_and_last_raw_pair_values_sha256", "initial_weights_sha256",
                 "independent_squared_pair_cost_raw", "assigned_squared_pair_cost_raw")
        if any(records[RAW]["fit"][name] != records[WHITE]["fit"][name] for name in equal):
            raise ValueError(f"The two coordinate fits saw different raw training pairs for seed {seed}.")
        by_seed[seed] = records
    lock = {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "planned_arms": [NATIVE, ORIGINAL, *NEW], "planned_contrasts": PAIRS,
        "fit_settings": {name: getattr(settings, name) for name in covariance.FIT_FIELDS},
        "solver": "midpoint", "nfe": direct.NFE, "group": direct.GROUP, "device": "CPU",
        "cpu_threads": covariance.THREADS, "torch": torch.__version__, "training_rows": rows,
        "frozen_evaluator_sha256": digests, "native_archive": native_rcpt, "covariance_archive": map_rcpt,
        "fit_locked_before_reading_test_images": True, "identical_raw_coupling_verified": True, "by_seed": by_seed,
    }
    write_json(args.out / "fit_lock.json", lock)
    return lock


def samplers_for(args, lock, native, original, transform, settings, seed):
    device = covariance.DEVICE
    native_state = direct.read_pixel_checkpoint(args.direct_archive, seed, native)
    native_field = digits.DigitVelocity(direct.PIXELS, settings.width, settings.depth).eval()
    native_field.load_state_dict(native_state["teacher"])
    original_path = covariance.file_for_weights(args.covariance_archive, seed)
    covariance.check_weights(original_path, original["by_seed"][str(seed)]["checkpoint_sha256"])
    original_field = load_network(original_path, settings, device)
    models = {}
    for arm in NEW:
        path = covariance.file_for_weights(args.out / arm, seed)
        covariance.check_weights(path, lock["by_seed"][seed][arm]["checkpoint_sha256"])
        models[arm] = load_network(path, settings, device)

    def color(points):
        return covariance.spectral_map(points, transform["vectors"], transform["axis_scales"], transform["residual_scale"])

    def denormalize(points):
        return points * transform["pixel_scale"] + transform["pixel_mean"]

    def white_sampling(model, points):
        return denormalize(color(digits.coarse(model, points, "midpoint", direct.NFE)))

    samplers = {
        NATIVE: (direct.PIXELS, lambda points: direct.pixels_from_field(native_field, points, native_state["pixel_mean"],
                                                                       native_state["pixel_scale"])),
        ORIGINAL: (direct.PIXELS, lambda points: white_sampling(original_field, points)),
        RAW: (direct.PIXELS, lambda points: denormalize(digits.coarse(models[RAW], color(points), "midpoint", direct.NFE))),
        WHITE: (direct.PIXELS, lambda points: white_sampling(models[WHITE], points)),
    }
    return samplers, color


def paired(records, seeds, cloud_count, args):
    weights = None if args.smoke else bootstrap_weights(len(seeds), cloud_count, args.draws,
                                                        np.random.default_rng(args.bootstrap_seed))

    def estimate(values):
        return {"mean": float(values.mean()), "ci95": None} if weights is None else summarize(values, weights)

    return {f"{left}_minus_{right}": {name: estimate(np.asarray(values) - np.asarray(records[right][name]))
                                      for name, values in records[left].items()} for left, right in PAIRS}


def run(args):
    dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
    flow, folders, cluster, config, seeds, indices, cnn, reference, study = direct.frozen_sources(args, dataset_sha)
    second = SimpleNamespace(**{**vars(args), "evaluator": args.second_evaluator})
    *_, second_cnn, second_reference, _ = direct.frozen_sources(second, dataset_sha)
    compare_fields = ("flow_weight_sha256", "cluster_weight_sha256", "audit_exclusion_sha256", "train_anchor_indices_sha256",
                      "feature_directions_sha256", "pixel_directions_sha256")
    if (cnn["image_evaluator_sha256"] == second_cnn["image_evaluator_sha256"]
            or any(cnn[name] != second_cnn[name] for name in compare_fields)):
        raise ValueError("Two independent frozen CNNs must use the same official protocol.")
    full_ids, archive_starts = direct.verify_audit(args, flow, folders, cluster, config, cnn, reference, study)
    if (second_reference["audit_starts_sha256"] != archive_starts
            or second_reference["audit_cloud_indices_sha256"] != array_digest(full_ids)):
        raise ValueError("The second CNN uses different official audit inputs.")
    all_starts = digits.rng_for(config.split_seed, direct.AUDIT_STREAM, config.generation_seed).standard_normal(
        (*full_ids.shape, direct.PIXELS), dtype=np.float32)
    planned = direct.fit_settings(SimpleNamespace(**{**vars(args), "smoke": False}), config)
    recipe = (planned.width, planned.depth, planned.batch, planned.fit_updates, planned.jitter)
    if recipe != (128, 3, 256, 6500, 0.04) or len(cnn["seeds"]) != 5 or full_ids.shape != (3, 1024):
        raise ValueError("The paired experiment requires the fixed full CPU2 fit and 3×1024 official audit.")
    native, native_summary, native_rcpt = covariance.native_archive(
        args, planned, cnn, dataset_sha, all_starts, full_ids, archive_starts, config,
    )
    cnn_hashes = {"first": cnn["image_evaluator_sha256"], "second": second_cnn["image_evaluator_sha256"]}
    transform, original, original_summary, covariance_rcpt = frozen_map(args, planned, native, native_rcpt, cnn_hashes)
    if (original_summary["audit_cloud_indices_sha256"] != array_digest(full_ids)
            or original_summary["direct_784d_starts_sha256"] != array_digest(all_starts)
            or original_summary["official_32d_latent_starts_sha256"] != archive_starts):
        raise ValueError("The original covariance archive used different audit starts or images.")
    evaluators = {name: load_frozen_cnn(options, receipt, indices["anchors"])
                  for name, options, receipt in (("first", args, cnn), ("second", second, second_cnn))}
    if any(not np.array_equal(a, b) for a, b in zip(evaluators["first"][-1], evaluators["second"][-1], strict=True)):
        raise ValueError("The two frozen evaluators must share the same PCA reconstruction reference.")
    train, rows = training_data(args, config, indices, transform, native)
    settings = direct.fit_settings(args, config)
    lock = lock_fits(args, settings, train, rows, transform, seeds, dataset_sha, cnn_hashes, native_rcpt, covariance_rcpt)
    del train
    lock_hash = archive_sha(args.out / "fit_lock.json")
    for seed in seeds:
        for arm in NEW:
            covariance.check_weights(covariance.file_for_weights(args.out / arm, seed), lock["by_seed"][seed][arm]["checkpoint_sha256"])
    covariance.check_weights(args.covariance_archive / "covariance_map.pt", covariance_rcpt["covariance_map_sha256"])

    print("Matched arms and common covariance map locked. Opening official test images.", flush=True)
    pixels, _ = official.load_partition(args.dataset, args.dataset_kind, "test")
    ids = full_ids[:, :32] if args.smoke else full_ids
    starts = all_starts[:, :ids.shape[1]]
    points = {direct.PIXELS: torch.from_numpy(np.ascontiguousarray(starts.reshape(-1, direct.PIXELS)))}
    references = {name: direct.image_references(*item, pixels, ids) for name, item in evaluators.items()}
    records = {name: {target: {} for target in refs} for name, refs in references.items()}
    timings, clipping, hashes = {}, {}, {}
    cov_starts_sha = None
    for seed in seeds:
        samplers, color = samplers_for(args, lock, native, original, transform, settings, seed)
        mapped = array_digest(color(points[direct.PIXELS]).numpy())
        if cov_starts_sha is not None and mapped != cov_starts_sha:
            raise ValueError("Covariance pixel starts must be identical across seeds.")
        cov_starts_sha = mapped
        clipping[seed], hashes[seed] = covariance.score_seed(
            samplers, points, ids, evaluators, references, records,
            {"first": reference, "second": second_reference}, native_summary, args, seed,
        )
        timings[seed] = direct.timed_inference(samplers, settings, args, covariance.DEVICE)
        if not args.smoke:
            if hashes[seed][ORIGINAL] != original_summary["audit_sample_hashes"][str(seed)][ORIGINAL]:
                raise ValueError(f"The frozen original covariance samples changed for seed {seed}.")
            for name, targets in records.items():
                for target, observed in targets.items():
                    archived = original_summary["raw_by_seed_and_cloud"][name][target][ORIGINAL]
                    index = original_summary["seeds"].index(seed)
                    covariance.verify_scores({key: values[-1] for key, values in observed[ORIGINAL].items()},
                                             archived, ORIGINAL, index, ids.shape[1])
        print(f"Scored {args.dataset_kind} factorial audit, seed {seed}, both CNNs.", flush=True)

    write_json(args.out / "summary.json", {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "fit_lock_sha256": lock_hash, "native_archive": native_rcpt, "covariance_archive": covariance_rcpt,
        "frozen_evaluator_sha256": cnn_hashes, "audit_cloud_indices_sha256": array_digest(ids),
        "direct_784d_starts_sha256": array_digest(starts), "shared_covariance_pixel_starts_sha256": cov_starts_sha,
        "official_32d_latent_starts_sha256": archive_starts, "audit_clouds": len(ids), "images_per_cloud": ids.shape[1],
        "raw_by_seed_and_cloud": records, "paired_contrasts": {
            name: {target: paired(scores, seeds, len(ids), args) for target, scores in targets.items()}
            for name, targets in records.items()
        },
        "bootstrap_draws": 0 if args.smoke else args.draws, "bootstrap_seed": args.bootstrap_seed,
        "audit_clipping_by_seed_and_arm": clipping, "audit_sample_hashes": hashes, "warmed_cpu2_inference": timings,
        "compute": {"field_calls": 2, "spectral_map_macs_per_image": 2 * direct.PIXELS * covariance.RANK,
                    "spectral_map_location": {RAW: "source only", WHITE: "decoder only", ORIGINAL: "decoder only"}},
        "pairing": "Every covariance arm uses exactly the same underlying raw standardized pixel start S z. "
                   "Raw models consume S z, while whitened models consume z and map through S at decoding. "
                   "The two new arms independently reproduce the same OT-16 assignments and matched raw jitter. "
                   "Both frozen CNNs score both raw and PCA-reconstructed versions of the same official images.",
        "contrasts": {
            f"{RAW}_minus_{NATIVE}": "Change the source covariance and its induced assignment, with raw OT, jitter and regression held fixed.",
            f"{WHITE}_minus_{RAW}": "Change regression coordinates and the squared-error geometry on identical raw couplings.",
            f"{WHITE}_minus_{ORIGINAL}": "Hold source and regression coordinates fixed while jointly changing OT cost coordinates and raw jitter.",
        },
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--direct-archive", type=Path)
    parser.add_argument("--covariance-archive", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--second-evaluator", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--timing-batch", type=int, default=1024)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=419731)
    parser.add_argument("--smoke", action="store_true", help="Train on 512 official rows for six updates with the frozen full-size map.")
    args = parser.parse_args(argv)
    if min(args.timing_repetitions, args.timing_batch) < 1 or args.draws < 2 or args.bootstrap_seed < 0:
        parser.error("Use positive timing sizes, at least two draws, and a nonnegative bootstrap seed.")
    base, kind = args.archive_root, args.dataset_kind
    args.dataset = args.dataset or base / "datasets" / ("mnist.npz" if kind == "mnist" else "fashion_mnist")
    args.direct_archive = args.direct_archive or base / f"{kind}_direct_pixel_velocity"
    args.covariance_archive = args.covariance_archive or base / f"{kind}_direct_pixel_covariance"
    args.evaluator = args.evaluator or base / f"{kind}_decoded_features"
    args.second_evaluator = args.second_evaluator or base / f"{kind}_decoded_features_second"
    suffix = "_smoke" if args.smoke else ""
    args.out = args.out or base / f"{kind}_direct_pixel_covariance_factorial{suffix}"
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in (args.direct_archive, args.covariance_archive)):
        parser.error("Store the factorial fit separately from both frozen reference fits.")
    args.fit_objective, args.fit_updates, args.seeds = "velocity", None, None
    return args


if __name__ == "__main__":
    args = parse_args()
    torch.set_num_threads(covariance.THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=covariance.THREADS):
        run(args)
