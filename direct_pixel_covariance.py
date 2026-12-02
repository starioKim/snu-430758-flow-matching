"""Test train-only covariance preconditioning of the frozen 784D OT-16 M2 protocol."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

import digit_transfer as digits
import direct_pixel_transfer as direct
import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha
from evaluate_pixel_completion import load_frozen_cnn
from flow import read_config, write_json
from mnist_decoded_features import array_digest, image_distances, image_profiles
from mnist_postsolve import load_network
from overnight_evaluation import bootstrap_weights, summarize


RANK = 32
MIN_VARIANCE = 1e-6
THREADS = 2
DEVICE = torch.device("cpu")
ARMS = ("native_pixel_velocity", "covariance_pixel_velocity", "covariance_prior_zero_calls",
        "latent32_velocity", "latent32_global")
LATENT_ARMS = dict(zip(ARMS[3:], ("velocity", "global")))
PAIRS = tuple((ARMS[1], comparison) for comparison in (ARMS[0], *ARMS[2:]))
FIT_FIELDS = ("components", "width", "depth", "batch", "fit_updates", "fit_objective", "jitter",
              "split_seed", "generation_seed")


def spectral_map(points, vectors, axis_scales, residual_scale):
    return points * residual_scale + ((points @ vectors) * (axis_scales - residual_scale)) @ vectors.T


def fit_covariance(data, mean, scale):
    started = perf_counter()
    centered = data.astype(np.float64)
    centered -= centered.mean(axis=0)
    covariance = (centered.T @ centered) / (len(centered) - 1)
    del centered
    dimension = data.shape[1]
    eigenvalues, axes = eigh(covariance, subset_by_index=(dimension - RANK, dimension - 1), driver="evr")
    trace = float(np.trace(covariance))
    residual_variance = (trace - float(eigenvalues.sum())) / (dimension - RANK)
    floor = max(residual_variance, MIN_VARIANCE)
    axis_scales = np.sqrt(np.maximum(eigenvalues[::-1], floor)).astype(np.float32)
    vectors = np.ascontiguousarray(axes[:, ::-1], dtype=np.float32)
    residual_scale = float(np.sqrt(floor))
    state = {"vectors": torch.from_numpy(vectors), "axis_scales": torch.from_numpy(axis_scales),
             "residual_scale": residual_scale, "pixel_mean": torch.from_numpy(mean), "pixel_scale": scale}
    fit_seconds = perf_counter() - started
    started = perf_counter()
    white = spectral_map(data, vectors, 1 / axis_scales, 1 / residual_scale)
    whiten_seconds = perf_counter() - started
    normal = np.random.default_rng(24056).standard_normal((128, dimension), dtype=np.float32)
    reencoded = spectral_map(spectral_map(normal, vectors, axis_scales, residual_scale),
                             vectors, 1 / axis_scales, 1 / residual_scale)
    round_trip_error = float(np.max(np.abs(reencoded - normal)))
    if not np.isfinite(white).all() or round_trip_error > 1e-4:
        raise ValueError("The full-dimensional covariance map cannot be inverted to float32 tolerance.")
    receipt = {"rank": RANK, "total_dimensions": dimension, "fit_rows": len(data),
               "floor_rule": "max(mean discarded eigenvalue, 1e-6) in standardized pixel units",
               "covariance_ddof": 1, "residual_eigenvalue_mean": residual_variance,
               "applied_floor_variance": floor, "leading_eigenvalues": eigenvalues[::-1].tolist(),
               "leading_variance_fraction": float(eigenvalues.sum() / trace),
               "covariance_fit_seconds": fit_seconds, "train_whitening_seconds": whiten_seconds,
               "full_space_round_trip_max_abs_error": round_trip_error}
    return white, state, receipt


def native_archive(args, settings, cnn, dataset_sha, starts, ids, archive_starts_sha, config):
    root = args.direct_archive
    lock_path, summary_path = root / "fit_lock.json", root / "summary.json"
    lock, summary = read_config(lock_path), read_config(summary_path)
    lock_sha = archive_sha(lock_path)
    if (not lock["fit_locked_before_reading_test_images"] or lock["smoke"] or summary["smoke"]
            or lock_sha != summary["fixed_fit_lock_sha256"] or lock["dataset"] != args.dataset_kind
            or lock["dataset_sha256"] != dataset_sha or summary["dataset_sha256"] != dataset_sha
            or lock["cnn_checkpoint_sha256"] != cnn["image_evaluator_sha256"]
            or lock["audit_exclusion_sha256"] != cnn["audit_exclusion_sha256"]
            or lock["solver"] != "midpoint" or lock["nfe"] != direct.NFE or lock["group"] != direct.GROUP
            or lock["device"] != "CPU" or lock["cpu_threads"] != THREADS
            or lock["seeds"] != cnn["seeds"] or lock["seeds"] != summary["seeds"]
            or any(lock["fit_settings"][field] != getattr(settings, field) for field in FIT_FIELDS)):
        raise ValueError("The native 784D comparison differs from the planned full CPU2 velocity fit.")
    direct.verify_replay_clouds(summary, ids, starts, archive_starts_sha, config)
    lock["by_seed"] = {int(seed): item for seed, item in lock["by_seed"].items()}
    return lock, summary, {"fit_lock_sha256": lock_sha, "summary_sha256": archive_sha(summary_path)}


def lock_fits(args, settings, normal, seeds, data, mean, scale, native, dataset_sha, cnn, provenance):
    if not args.smoke and any(normal[field] != native["normalization"][field] for field in (
        "fit_train_count", "fit_train_ids_sha256", "pixel_mean_sha256", "global_pixel_scale",
    )):
        raise ValueError("Train-only normalization differs from the native pixel archive.")
    train, transform, covariance_receipt = fit_covariance(data, mean, scale)
    map_path = args.out / "covariance_map.pt"
    digits.atomic_torch_save(map_path, transform)
    records = {}
    for seed in seeds:
        print(f"Fit {args.dataset_kind} covariance-preconditioned 784D OT-16 M2, seed {seed}.", flush=True)
        field, fit = digits.fit_velocity(train, direct.GROUP, seed, settings, DEVICE)
        path = args.out / "weights" / f"group{direct.GROUP}_seed{seed}.pt"
        digits.atomic_torch_save(path, {"teacher": field.state_dict()})
        records[seed] = {"checkpoint_sha256": archive_sha(path), "fit": fit}
    specification = {field: getattr(settings, field) for field in FIT_FIELDS}
    lock = {"dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke,
            "fit_locked_before_reading_test_images": True, "seeds": seeds, "fit_settings": specification,
            "frozen_evaluator_sha256": cnn, "native_pixel_archive": provenance, "normalization": normal,
            "covariance": covariance_receipt, "covariance_map_sha256": archive_sha(map_path),
            "cpu_threads": THREADS, "torch": torch.__version__, "solver": "midpoint", "nfe": direct.NFE,
            "group": direct.GROUP, "by_seed": records}
    lock_path = args.out / "fit_lock.json"
    write_json(lock_path, lock)
    return lock, archive_sha(lock_path)


def check_weights(path, expected):
    if archive_sha(path) != expected:
        raise ValueError(f"Checkpoint changed before the official audit: {path}")


def file_for_weights(folder, seed):
    return folder / "weights" / f"group{direct.GROUP}_seed{seed}.pt"


def sampler_set(args, config, settings, flow, cnn, pca, native, lock, transform, seed):
    axes, pca_mean = (torch.from_numpy(values) for values in pca)
    native_state = direct.read_pixel_checkpoint(args.direct_archive, seed, native)
    native_field = digits.DigitVelocity(direct.PIXELS, settings.width, settings.depth).eval()
    native_field.load_state_dict(native_state["teacher"])
    path = file_for_weights(args.out, seed)
    check_weights(path, lock["by_seed"][seed]["checkpoint_sha256"])
    white_field = load_network(path, settings, DEVICE)

    def decode(points):
        restored = spectral_map(points, transform["vectors"], transform["axis_scales"], transform["residual_scale"])
        return restored * transform["pixel_scale"] + transform["pixel_mean"]

    samplers = {
        ARMS[0]: (direct.PIXELS, lambda points: direct.pixels_from_field(
            native_field, points, native_state["pixel_mean"], native_state["pixel_scale"])),
        ARMS[1]: (direct.PIXELS, lambda points: decode(digits.coarse(white_field, points, "midpoint", direct.NFE))),
        ARMS[2]: (direct.PIXELS, decode),
    }
    map_macs = 2 * direct.PIXELS * RANK
    costs = {ARMS[0]: {**direct.network_work(native_field), "decoder_projection_macs_per_image": 0},
             ARMS[1]: {**direct.network_work(white_field), "decoder_projection_macs_per_image": map_macs},
             ARMS[2]: {"neural_evaluations": 0, "linear_macs_per_image": 0,
                       "decoder_projection_macs_per_image": map_macs}}
    for arm, name in LATENT_ARMS.items():
        path = file_for_weights(flow[name], seed)
        check_weights(path, cnn["flow_weight_sha256"][name][str(seed)])
        field = load_network(path, config, DEVICE)
        samplers[arm] = (config.components, lambda points, model=field: (
            digits.coarse(model, points, "midpoint", direct.NFE) * config.pca_global_scale) @ axes + pca_mean)
        costs[arm] = {**direct.network_work(field), "decoder_projection_macs_per_image": axes.numel()}
    for work in costs.values():
        work["total_projection_and_linear_macs_per_image"] = (work["linear_macs_per_image"]
                                                               + work["decoder_projection_macs_per_image"])
    return samplers, costs


def paired(records, seeds, cloud_count, args):
    weights = None if args.smoke else bootstrap_weights(len(seeds), cloud_count, args.draws,
                                                        np.random.default_rng(args.bootstrap_seed))
    results = {}
    for candidate, baseline in PAIRS:
        comparisons = {}
        for metric, values in records[candidate].items():
            delta = np.asarray(values) - np.asarray(records[baseline][metric])
            comparisons[metric] = {"mean": float(delta.mean())} if weights is None else summarize(delta, weights)
        results[f"{candidate}_minus_{baseline}"] = comparisons
    return results


def verify_scores(scores, reference, arm, index, cloud_size):
    for metric, values in scores.items():
        tolerance = 1 / cloud_size + 1e-12 if metric == "predicted_class_tv" else 2e-5
        if not np.allclose(values, reference[metric][index], atol=tolerance, rtol=0):
            raise ValueError(f"The archived image score could not be replayed for {arm}/{metric}.")


@torch.inference_mode()
def score_seed(samplers, starts, ids, evaluator_sets, profiles, records, reference_summaries,
               native_summary, args, seed):
    clipping, hashes = {}, {}
    for arm, (dimension, sampler) in samplers.items():
        raw = sampler(starts[dimension]).numpy()
        if not np.isfinite(raw).all():
            raise ValueError(f"The sampler produced a nonfinite pixel: {arm}/{seed}")
        images = np.clip(raw, 0, 1)
        shape = (*ids.shape, direct.PIXELS)
        clipping[arm] = {"below_zero_fraction": (raw < 0).reshape(shape).mean((1, 2)).tolist(),
                         "above_one_fraction": (raw > 1).reshape(shape).mean((1, 2)).tolist(),
                         "clipping_rmse": np.sqrt(((raw - images)**2).reshape(shape).mean((1, 2))).tolist()}
        hashes[arm] = array_digest(images)
        if not args.smoke and arm == ARMS[0]:
            for metric, values in clipping[arm].items():
                expected = native_summary["direct_clipping_by_seed_and_cloud"][str(seed)][metric]
                if not np.allclose(values, expected, rtol=0, atol=1e-8):
                    raise ValueError(f"Native pixel clipping changed for {seed}/{metric}.")
        for name, (model, features, directions, _) in evaluator_sets.items():
            profile = image_profiles(model, images, ids.shape, features, directions)
            for target, reference in profiles[name].items():
                scores = image_distances(profile, reference)
                if not args.smoke and arm in LATENT_ARMS:
                    archived = reference_summaries[name]
                    source = archived["raw_by_seed_and_cloud"][target][LATENT_ARMS[arm]]
                    verify_scores(scores, source, arm, archived["seeds"].index(seed), ids.shape[1])
                if not args.smoke and name == "first" and arm == ARMS[0]:
                    verify_scores(scores, native_summary["raw_by_seed_and_cloud"][target], arm,
                                  native_summary["seeds"].index(seed), ids.shape[1])
                arm_record = records[name][target].setdefault(arm, {})
                for metric, values in scores.items():
                    arm_record.setdefault(metric, []).append(values)
    return clipping, hashes


def run(args):
    dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
    flow, folders, cluster, config, seeds, indices, cnn, reference, study = direct.frozen_sources(args, dataset_sha)
    second_args = SimpleNamespace(**{**vars(args), "evaluator": args.second_evaluator})
    *_, second_cnn, second_reference, _ = direct.frozen_sources(second_args, dataset_sha)
    same_fields = ("flow_weight_sha256", "cluster_weight_sha256", "audit_exclusion_sha256",
                   "train_anchor_indices_sha256", "feature_directions_sha256", "pixel_directions_sha256")
    if (second_cnn["image_evaluator_sha256"] == cnn["image_evaluator_sha256"]
            or any(second_cnn[field] != cnn[field] for field in same_fields)):
        raise ValueError("The replay requires two separately trained frozen CNNs with a common scoring protocol.")
    ids, archive_starts_sha = direct.verify_audit(args, flow, folders, cluster, config, cnn, reference, study)
    if (second_reference["audit_starts_sha256"] != archive_starts_sha
            or second_reference["audit_cloud_indices_sha256"] != array_digest(ids)):
        raise ValueError("The second evaluator references a different audit.")
    native_starts = digits.rng_for(config.split_seed, direct.AUDIT_STREAM, config.generation_seed).standard_normal(
        (*ids.shape, direct.PIXELS), dtype=np.float32)
    with np.load(cluster / "audit_inputs.npz", allow_pickle=False) as archive:
        latent_starts = archive["audit_starts"].reshape(*ids.shape, config.components)
    planned = direct.fit_settings(SimpleNamespace(**{**vars(args), "smoke": False}), config)
    if len(cnn["seeds"]) != 5 or planned.fit_updates != 6500 or config.components != RANK:
        raise ValueError("The full frozen audit must specify five seeds, 6500 updates, and 32 latent components.")
    native, native_summary, provenance = native_archive(args, planned, cnn, dataset_sha, native_starts,
                                                        ids, archive_starts_sha, config)
    evaluator_sets = {name: load_frozen_cnn(options, receipt, indices["anchors"])
                      for name, options, receipt in (("first", args, cnn), ("second", second_args, second_cnn))}
    pca = evaluator_sets["first"][-1]
    if any(not np.array_equal(a, b) for a, b in zip(pca, evaluator_sets["second"][-1])):
        raise ValueError("The frozen evaluators contain different PCA decoders.")
    digests = {"first": cnn["image_evaluator_sha256"], "second": second_cnn["image_evaluator_sha256"]}
    args.out.mkdir(parents=True, exist_ok=False)
    settings = direct.fit_settings(args, config)
    data, mean, scale, normal = direct.prepare_pixels(args, indices, config)
    lock, lock_sha = lock_fits(args, settings, normal, seeds, data, mean, scale, native, dataset_sha, digests, provenance)
    del data
    if args.smoke:
        ids, native_starts, latent_starts = ids[:, :32], native_starts[:, :32], latent_starts[:, :32]
    points = {values.shape[-1]: torch.from_numpy(np.ascontiguousarray(values.reshape(-1, values.shape[-1])))
              for values in (native_starts, latent_starts)}
    map_path = args.out / "covariance_map.pt"
    check_weights(map_path, lock["covariance_map_sha256"])
    transform = torch.load(map_path, weights_only=True, map_location=DEVICE)
    for seed in seeds:
        check_weights(file_for_weights(args.out, seed), lock["by_seed"][seed]["checkpoint_sha256"])
        direct.read_pixel_checkpoint(args.direct_archive, seed, native)
    print("Covariance map and all selected velocity fields are locked. Opening official test images.", flush=True)
    pixels, _ = official.load_partition(args.dataset, args.dataset_kind, "test")
    profiles = {name: direct.image_references(*values, pixels, ids) for name, values in evaluator_sets.items()}
    reference_summaries = {"first": reference, "second": second_reference}
    records = {name: {target: {} for target in profiles[name]} for name in evaluator_sets}
    timings, clipping, hashes = {}, {}, {}
    for seed in seeds:
        samplers, costs = sampler_set(args, config, settings, flow, cnn, pca, native, lock, transform, seed)
        timings[seed] = {str(batch): direct.timed_inference(samplers, config, SimpleNamespace(
            **{**vars(args), "timing_batch": batch}), DEVICE) for batch in (1, 32, 1024) if not args.smoke or batch <= 32}
        clipping[seed], hashes[seed] = score_seed(samplers, points, ids, evaluator_sets, profiles, records,
                                                 reference_summaries, native_summary, args, seed)
        print(f"Scored and timed {args.dataset_kind} covariance audit, seed {seed}.", flush=True)
    contrasts = {name: {target: paired(scores, seeds, len(ids), args) for target, scores in targets.items()}
                 for name, targets in records.items()}
    write_json(args.out / "summary.json", {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "fit_lock_sha256": lock_sha, "covariance": lock["covariance"], "native_pixel_archive": provenance,
        "frozen_evaluator_sha256": digests, "audit_cloud_indices_sha256": array_digest(ids),
        "direct_784d_starts_sha256": array_digest(native_starts), "official_32d_latent_starts_sha256": archive_starts_sha,
        "audit_clouds": len(ids), "images_per_cloud": ids.shape[1], "raw_by_seed_and_cloud": records,
        "paired_differences": contrasts, "audit_clipping_by_seed_and_arm": clipping, "audit_sample_hashes": hashes,
        "bootstrap_draws": 0 if args.smoke else args.draws, "bootstrap_seed": args.bootstrap_seed,
        "macs_by_arm": costs, "decoded_and_clipped_cpu2_timing_by_seed_and_batch": timings,
        "timing_scope": "Warm and interleaved midpoint, pixel decoding and clipping with resident Gaussian starts. "
                        "MACs count learned linear weights and decoder projections.",
        "pairing": "All 784D arms share exact archived native Gaussian starts. The 32D arms use their archived "
                   "Gaussian starts. All arms share the ordered official test-image clouds and training seed labels.",
        "coordinate_effects": "Covariance preconditioning changes the raw-pixel prior, the transport assignment "
                              "metric, the regression coordinates and the raw-pixel effect of scalar jitter.",
    })


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--direct-archive", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--second-evaluator", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=516843)
    parser.add_argument("--smoke", action="store_true", help="Use one seed, 512 training rows, six updates and short audit clouds.")
    args = parser.parse_args()
    if args.timing_repetitions < 1 or args.draws < 2 or args.bootstrap_seed < 0:
        parser.error("Use positive timing repetitions, at least two draws and a nonnegative bootstrap seed.")
    base, domain = args.archive_root, args.dataset_kind
    args.dataset = args.dataset or base / "datasets" / ("mnist.npz" if domain == "mnist" else "fashion_mnist")
    args.direct_archive = args.direct_archive or base / f"{domain}_direct_pixel_velocity"
    args.evaluator = args.evaluator or base / f"{domain}_decoded_features"
    args.second_evaluator = args.second_evaluator or base / f"{domain}_decoded_features_second"
    suffix = "_smoke" if args.smoke else ""
    args.out = args.out or base / f"{domain}_direct_pixel_covariance{suffix}"
    args.fit_objective, args.fit_updates, args.seeds = "velocity", None, None
    return args


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=THREADS):
        run(parse_args())
