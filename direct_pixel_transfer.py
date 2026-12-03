"""Fit an OT-16 flow directly on 784 image pixels and replay the frozen image audit."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn

import digit_transfer as digits
import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha, verify_cloud_starts, verify_indices
from evaluate_pixel_completion import load_frozen_cnn
from flow import read_config, write_json
from mnist_decoded_features import GROUP, array_digest, image_distances, image_profiles, source_plan
from mnist_postsolve import load_network
from overnight_evaluation import bootstrap_weights, summarize
from train import configure_device, synchronize


PIXELS = 28 * 28
NFE = 2
AUDIT_STREAM = 78431
TIMING_STREAM = 78432
ARM = "direct_pixel_m2"


def frozen_sources(args, dataset_sha):
    # A smoke uses the same source lock and all source checkpoint checks.
    plan = SimpleNamespace(**{**vars(args), "smoke": False})
    flow, cluster, cluster_baselines, _, config, seeds, hashes, cluster_hashes = source_plan(plan)
    source_folders = {**flow, **{f"cluster_{name}": folder for name, folder in cluster_baselines.items()}}
    if args.out.resolve() in {path.resolve() for path in (*source_folders.values(), cluster, args.evaluator)}:
        raise ValueError("Use another output directory for the direct pixel control.")
    cnn_path = args.evaluator / "locked_protocol.json"
    cnn, reference = read_config(cnn_path), read_config(args.evaluator / "summary.json")
    if (not cnn["fit_and_metrics_locked_before_loading_official_test_images"] or cnn["smoke"]
            or not cnn["pixel_directions_sha256"] or cnn["flow_weight_sha256"] != hashes
            or cnn["cluster_weight_sha256"] != cluster_hashes or reference["frozen_lock_sha256"] != archive_sha(cnn_path)
            or reference["smoke"] or reference["seeds"] != seeds or cnn["seeds"] != seeds
            or any(item["dataset_sha256"] != dataset_sha or item["dataset"] != args.dataset_kind
                   for item in (cnn, reference))):
        raise ValueError("The frozen image evaluator or its original model checkpoints differ.")
    study, cluster_lock = (read_config(cluster / filename) for filename in ("summary.json", "locked_protocol.json"))
    excluded = config.audit_exclusion
    if (study["frozen_lock_sha256"] != archive_sha(cluster / "locked_protocol.json")
            or any(item["audit_exclusion_sha256"] != official.exclusion_fingerprint(excluded)
                   for item in (cnn, study, cluster_lock)) or config.dataset_sha256 != dataset_sha):
        raise ValueError("The frozen cluster or evaluator uses different official test exclusions.")
    for name, folder in cluster_baselines.items():
        if any(archive_sha(folder / file) != digest for file, digest in study["baseline_archive_sha256"][name].items()):
            raise ValueError(f"The cluster baseline archive changed at {folder}.")
    selection_path = cluster / "selection_inputs.npz"
    with np.load(selection_path, allow_pickle=False) as arrays:
        indices = {key: arrays[key] for key in ("train", "selection", "anchors", "selection_cloud_indices")}
        if not np.array_equal(arrays["excluded_test_indices"], excluded):
            raise ValueError("Frozen exclusion indices changed.")
        if verify_cloud_starts(source_folders, config, "selection", arrays["selection_starts"]) != study["starts_sha256"]["selection"]:
            raise ValueError("The frozen selection starts differ.")
    verify_indices(source_folders, indices)
    if (array_digest(indices["train"]) != cnn["fit"]["training_indices_sha256"]
            or array_digest(indices["anchors"]) != cnn["train_anchor_indices_sha256"]):
        raise ValueError("The frozen CNN used a different official training or anchor bank.")
    selected = args.seeds if args.seeds is not None else (seeds[:1] if args.smoke else seeds)
    if not set(selected).issubset(seeds):
        raise ValueError("Each requested seed must be shared by the frozen 32D models.")
    return flow, source_folders, cluster, config, selected, indices, cnn, reference, study


def prepare_pixels(args, indices, config):
    started = perf_counter()
    pixels, labels = official.load_partition(args.dataset, args.dataset_kind, "train")
    rows = indices["train"]
    if pixels.shape != (official._TRAIN_COUNT, 28, 28) or len(rows) != 54000:
        raise ValueError("The reference does not specify the full official training pool.")
    if args.smoke:
        rows = official.stratified_limit(rows, labels, 512, config.split_seed + 61)
    values = official.flatten(pixels[rows])
    mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
    values -= mean
    scale = float(np.sqrt(np.mean(values**2, dtype=np.float64)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The training images have no usable pixel variation.")
    values /= scale
    stats = {"fit_train_count": len(rows), "fit_train_ids_sha256": array_digest(rows),
             "pixel_mean_sha256": array_digest(mean), "global_pixel_scale": scale,
             "standardization_seconds": perf_counter() - started}
    return values, mean, scale, stats


def fit_settings(args, config):
    updates = args.fit_updates if args.fit_updates is not None else (6 if args.smoke else config.fit_updates)
    batch = min(config.batch, 32) if args.smoke else config.batch
    warmup = min(config.rollout_warmup, updates // 2)
    settings = {**vars(config), "components": PIXELS, "fit_objective": args.fit_objective, "fit_updates": updates,
                "batch": batch, "rollout_warmup": warmup, "endpoint_batch": min(config.endpoint_batch, batch),
                "bandwidth_calibration_points": 512}
    if getattr(args, "cap_global_rollout", False):
        settings["cap_global_rollout"] = True
    return SimpleNamespace(**settings)


def network_work(field):
    macs = sum(layer.weight.numel() for layer in field.modules() if isinstance(layer, nn.Linear))
    return {"parameters": sum(parameter.numel() for parameter in field.parameters()), "neural_evaluations": NFE,
            "linear_macs_per_neural_evaluation": macs, "linear_macs_per_image": NFE * macs}


def pixels_from_field(field, starts, mean, scale):
    return digits.coarse(field, starts, "midpoint", NFE) * scale + mean


@torch.inference_mode()
def timed_inference(samplers, settings, args, device):
    batch = min(args.timing_batch, 32) if args.smoke else args.timing_batch
    initial, digests = {}, {}
    for name, (dimension, _) in samplers.items():
        starts = digits.rng_for(settings.split_seed, TIMING_STREAM + dimension, settings.generation_seed).standard_normal(
            (batch, dimension), dtype=np.float32)
        initial[name] = torch.from_numpy(starts).to(device)
        digests[name] = array_digest(starts)
    times = {name: [] for name in samplers}
    order = digits.rng_for(settings.split_seed, TIMING_STREAM, settings.generation_seed)
    synchronize(device)
    for step in range(args.timing_repetitions + 4):
        for name in order.permutation(tuple(samplers)):
            start = perf_counter()
            samplers[name][1](initial[name]).clamp_(0, 1)
            synchronize(device)
            if step >= 4:
                times[name].append(perf_counter() - start)
    result = {}
    for name, readings in times.items():
        median = float(np.median(readings)) if readings else None
        result[name] = {"batch_size": batch, "start_sha256": digests[name], "repetitions": args.timing_repetitions,
                        "warmed_seconds_per_batch": median,
                        "warmed_seconds_per_image": median / batch if median is not None else None}
    return result


def endpoint_rollout(args, config, cnn, pca, scale):
    random_seed = getattr(args, "random_endpoint_subspace", None)
    if random_seed is not None:
        matrix = np.random.default_rng(random_seed).standard_normal((PIXELS, 32))
        basis, triangular = np.linalg.qr(matrix, mode="reduced")
        components = np.ascontiguousarray((basis * np.sign(np.diag(triangular))).T, dtype=np.float32)
        receipt = {"coordinates": "random_orthonormal_32", "basis_seed": random_seed,
                   "basis_generator": "Gaussian matrix QR with positive diagonal in R"}
    elif getattr(args, "pca_endpoint_loss", False):
        components, pca_mean = pca
        receipt = {"coordinates": "official_train_pca32", "mean_sha256": array_digest(pca_mean)}
    else:
        return {}, None
    if components.shape != (32, PIXELS) or not np.allclose(components @ components.T, np.eye(32), atol=2e-6):
        raise ValueError("The frozen endpoint projection must have 32 orthonormal pixel axes.")
    rollout_scale = scale / config.pca_global_scale
    receipt.update({
        "evaluator_checkpoint_sha256": cnn["image_evaluator_sha256"],
        "training_rows_sha256": cnn["fit"]["training_indices_sha256"],
        "components_sha256": array_digest(components),
        "pca_global_scale": config.pca_global_scale, "native_to_pca_linear_scale": rollout_scale,
        "normalization": "Mean centered coordinate variance of the projected training images. The affine center "
                         "cancels in differences of sorted projections.",
        "directions": "Project the same 784D Gaussian draws used by the raw-pixel objective and normalize in 32D.",
    })
    return {"rollout_axes": components, "rollout_scale": rollout_scale}, receipt


def lock_fits(args, config, dataset_sha, cnn, flow, pca, seeds, data, mean, scale, normalization, device):
    settings = fit_settings(args, config)
    pixel_mean = torch.from_numpy(mean)
    mean_device = pixel_mean.to(device)
    axes, retained_mean = (torch.from_numpy(values).to(device) for values in pca)
    rollout_options, projection_receipt = endpoint_rollout(args, config, cnn, pca, scale)
    pca_folder = flow[settings.fit_objective]
    pca_source = read_config(pca_folder / "summary.json")
    archived_fit_costs = pca_source["fit_costs"][str(GROUP)]
    records = {}
    for seed in seeds:
        objective = "global with gradient cap" if getattr(settings, "cap_global_rollout", False) else settings.fit_objective
        if projection_receipt is not None:
            objective = f"global on {projection_receipt['coordinates']} endpoints"
        print(f"Fit {args.dataset_kind} direct {PIXELS}D {objective}, seed {seed}.", flush=True)
        field, fit = digits.fit_velocity(data, GROUP, seed, settings, device, **rollout_options)
        path = args.out / "weights" / f"group{GROUP}_seed{seed}.pt"
        digits.atomic_torch_save(path, {"teacher": {key: value.cpu() for key, value in field.state_dict().items()},
                                       "pixel_mean": pixel_mean, "pixel_scale": scale})
        reference_path = pca_folder / "weights" / f"group{GROUP}_seed{seed}.pt"
        pca_hash = archive_sha(reference_path)
        if pca_hash != cnn["flow_weight_sha256"][settings.fit_objective][str(seed)]:
            raise ValueError(f"The 32D checkpoint for timing changed for seed {seed}.")
        pca_field = load_network(reference_path, config, device)
        timings = timed_inference({
            "direct": (PIXELS, lambda starts: pixels_from_field(field, starts, mean_device, scale)),
            "pca": (config.components, lambda starts: (
                digits.coarse(pca_field, starts, "midpoint", NFE) * config.pca_global_scale
            ) @ axes + retained_mean),
        }, settings, args, device)
        pca_work = network_work(pca_field)
        pca_work["inverse_pca_macs_per_image"] = axes.numel()
        pca_work["linear_plus_inverse_pca_macs_per_image"] = pca_work["linear_macs_per_image"] + axes.numel()
        records[seed] = {"checkpoint_sha256": archive_sha(path), "fit": fit, "network": network_work(field),
                         "inference": timings["direct"], "matched_pca_control": {
                             "objective": settings.fit_objective, "checkpoint_sha256": pca_hash, "network": pca_work,
                             "archived_fit_seconds": archived_fit_costs[str(seed)]["train_seconds"],
                             "archived_fit_device": pca_source["protocol"].get("device_name"),
                             "same_device_inference": timings["pca"],
                         }}
    config_fields = ("components", "width", "depth", "batch", "fit_updates", "fit_objective", "jitter",
                     "split_seed", "generation_seed")
    spec = {field: getattr(settings, field) for field in config_fields}
    if settings.fit_objective == "global":
        for field in ("rollout_warmup", "rollout_ramp", "rollout_budgets", "endpoint_batch", "rollout_projections",
                      "bandwidth_neighbors", "bandwidth_calibration_points", "global_weight"):
            spec[field] = getattr(settings, field)
    if getattr(settings, "cap_global_rollout", False):
        spec["cap_global_rollout"] = True
    if projection_receipt is not None:
        spec["endpoint_projection"] = projection_receipt
    lock = {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "fit_locked_before_reading_test_images": True,
        "cnn_checkpoint_sha256": cnn["image_evaluator_sha256"], "audit_exclusion_sha256": config.audit_exclusion_sha256,
        "smoke": args.smoke, "seeds": seeds, "group": GROUP, "solver": "midpoint", "nfe": NFE,
        "normalization": normalization, "fit_settings": spec, "by_seed": records,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__, "cpu_threads": args.threads,
    }
    write_json(args.out / "fit_lock.json", lock)
    return lock


def verify_audit(args, flow, folders, cluster, config, cnn, reference, study):
    path = cluster / "audit_inputs.npz"
    if archive_sha(path) != study["audit_inputs_sha256"]:
        raise ValueError("The official audit input archive changed.")
    with np.load(path, allow_pickle=False) as source:
        pool, ids, starts = (source[key] for key in ("audit", "audit_cloud_indices", "audit_starts"))
    expected_pool = np.setdiff1d(np.arange(official._TEST_COUNT), config.audit_exclusion) + official._TRAIN_COUNT
    if (not np.array_equal(np.sort(pool), expected_pool) or ids.ndim != 2 or len(np.unique(ids)) != ids.size
            or not np.isin(ids, pool).all() or array_digest(ids) != reference["audit_cloud_indices_sha256"]):
        raise ValueError("Audit clouds should be distinct archived image rows from the official complement.")
    verify_indices(folders, {"audit": pool, "audit_cloud_indices": ids})
    archived_sha = verify_cloud_starts(folders, config, "audit", starts)
    if archived_sha != reference["audit_starts_sha256"] or archived_sha != study["starts_sha256"]["audit"]:
        raise ValueError("The audit starts in the evaluator and original PCA flows differ.")
    for name, folder in flow.items():
        for seed, expected in cnn["flow_weight_sha256"][name].items():
            receipt = read_config(folder / "audit_clouds" / f"group{GROUP}_seed{seed}.json")
            if (receipt["group"], str(receipt["seed"]), receipt["starts_sha256"], receipt["checkpoint_sha256"]) != (
                GROUP, seed, archived_sha, expected,
            ):
                raise ValueError(f"The PCA-space archived model receipt differs for {name}/{seed}.")
    return ids, archived_sha


def image_references(model, feature_metrics, pixel_directions, pca, pixels, ids):
    raw = official.flatten(pixels[(ids - official._TRAIN_COUNT).ravel()])
    axes, mean = pca
    retained = raw @ axes.T - mean @ axes.T
    roundtrip = np.clip(retained @ axes + mean, 0, 1)
    return {name: image_profiles(model, values, ids.shape, feature_metrics, pixel_directions)
            for name, values in (("raw", raw), ("pca_roundtrip", roundtrip))}


@torch.inference_mode()
def read_pixel_checkpoint(fit_root, seed, lock):
    path = fit_root / "weights" / f"group{GROUP}_seed{seed}.pt"
    if archive_sha(path) != lock["by_seed"][seed]["checkpoint_sha256"]:
        raise ValueError(f"The direct pixel checkpoint changed for seed {seed}.")
    state = torch.load(path, weights_only=True, map_location="cpu")
    normal = lock["normalization"]
    if array_digest(state["pixel_mean"].numpy()) != normal["pixel_mean_sha256"] or state["pixel_scale"] != normal[
        "global_pixel_scale"
    ]:
        raise ValueError(f"The direct pixel normalization changed for seed {seed}.")
    return state


@torch.inference_mode()
def audit_seed(fit_root, seed, lock, starts, shape, device):
    state = read_pixel_checkpoint(fit_root, seed, lock)
    settings = lock["fit_settings"]
    field = digits.DigitVelocity(PIXELS, settings["width"], settings["depth"]).to(device).eval()
    field.load_state_dict(state["teacher"])
    mean, scale = state["pixel_mean"].to(device), state["pixel_scale"]
    points = torch.from_numpy(np.ascontiguousarray(starts.reshape(-1, PIXELS))).to(device)
    raw = pixels_from_field(field, points, mean, scale).cpu().numpy()
    if not np.isfinite(raw).all():
        raise ValueError("Direct pixel flow produced a nonfinite endpoint.")
    clipped = np.clip(raw, 0, 1)
    stats = {"below_zero_fraction": (raw < 0).reshape(*shape, PIXELS).mean((1, 2)).tolist(),
             "above_one_fraction": (raw > 1).reshape(*shape, PIXELS).mean((1, 2)).tolist(),
             "clipping_rmse": np.sqrt(((raw - clipped)**2).reshape(*shape, PIXELS).mean((1, 2))).tolist()}
    return clipped, stats


def paired_scores(records, reference, seeds, cloud_count, args):
    weights = (bootstrap_weights(len(seeds), cloud_count, args.draws, np.random.default_rng(args.bootstrap_seed))
               if len(seeds) > 1 and not args.smoke else None)

    def estimate(values):
        return summarize(values, weights) if weights is not None else {"mean": float(values.mean()), "ci95": None}

    seed_rows = [reference["seeds"].index(seed) for seed in seeds]
    summary = {}
    for ref, direct in records.items():
        values = {key: np.asarray(result) for key, result in direct.items()}
        baselines = {} if args.smoke else {
            name: {key: np.asarray(items)[seed_rows] for key, items in row.items()}
            for name, row in reference["raw_by_seed_and_cloud"][ref].items()
        }
        summary[ref] = {
            "arm_scores": {arm: {key: estimate(result) for key, result in row.items()}
                           for arm, row in {ARM: values, **baselines}.items()},
            "direct_minus_archived": {
                arm: {key: estimate(result - row[key]) for key, result in values.items()} for arm, row in baselines.items()
            },
        }
    return summary


def replay_plan(args, device, dataset_sha):
    source = args.replay_from
    if any(args.out.resolve().is_relative_to(path.resolve()) for path in (source, args.first_evaluator, args.evaluator)):
        raise ValueError("Write checkpoint replay to a separate directory from the first fit and both evaluators.")
    fit_path, summary_path = source / "fit_lock.json", source / "summary.json"
    lock, original = read_config(fit_path), read_config(summary_path)
    evaluator_path = args.first_evaluator / "locked_protocol.json"
    first_cnn = read_config(evaluator_path)
    first_reference = read_config(args.first_evaluator / "summary.json")
    if (not lock["fit_locked_before_reading_test_images"] or archive_sha(fit_path) != original["fixed_fit_lock_sha256"]
            or original.get("checkpoint_replay") or lock["by_seed"] != original["fit_and_inference_by_seed"]
            or lock["seeds"] != original["seeds"] or lock["smoke"] != original["smoke"]
            or not first_cnn["fit_and_metrics_locked_before_loading_official_test_images"]
            or not first_cnn["pixel_directions_sha256"]
            or lock["cnn_checkpoint_sha256"] != first_cnn["image_evaluator_sha256"]
            or archive_sha(args.first_evaluator / "image_evaluator.pt") != first_cnn["image_evaluator_sha256"]
            or original["frozen_evaluator_sha256"] != first_cnn["image_evaluator_sha256"]
            or original["frozen_reference_summary_sha256"] != archive_sha(args.first_evaluator / "summary.json")
            or first_reference["frozen_lock_sha256"] != archive_sha(evaluator_path)
            or any(item["dataset_sha256"] != dataset_sha or item["dataset"] != args.dataset_kind
                   for item in (lock, original, first_cnn, first_reference))):
        raise ValueError("The source fit, audit report, or first evaluator does not match the frozen replay receipts.")
    if lock["group"] != GROUP or lock["solver"] != "midpoint" or lock["nfe"] != NFE or (
        lock["fit_settings"]["components"] != PIXELS
    ):
        raise ValueError("Checkpoint replay requires the original 784D OT-16 two-call midpoint fit.")
    actual_device = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    if lock["device"] != actual_device or lock["torch"] != torch.__version__ or lock["cpu_threads"] != args.threads:
        raise ValueError("Replay requires the first fit's evaluation device, PyTorch version, and CPU thread count.")
    if (args.seeds is not None and args.seeds != lock["seeds"]) or args.smoke and not lock["smoke"]:
        raise ValueError("Checkpoint replay uses the original seeds and evaluation extent.")
    args.seeds, args.smoke = lock["seeds"], lock["smoke"]
    lock["by_seed"] = {int(seed): values for seed, values in lock["by_seed"].items()}
    for seed in args.seeds:
        read_pixel_checkpoint(source, seed, lock)
    return lock, original, first_cnn


def copy_fit_lock(source, out, expected_hash):
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "fit_lock.json.tmp"
    temporary.write_bytes((source / "fit_lock.json").read_bytes())
    if archive_sha(temporary) != expected_hash:
        temporary.unlink()
        raise ValueError("The first fit lock changed during checkpoint replay.")
    temporary.replace(out / "fit_lock.json")


def verify_replay_clouds(original, ids, starts, archive_starts_sha, config):
    expected = (array_digest(ids), array_digest(starts), archive_starts_sha, len(ids), ids.shape[1],
                len(config.audit_exclusion), AUDIT_STREAM)
    recorded = tuple(original[key] for key in ("audit_cloud_indices_sha256", "direct_784d_starts_sha256",
                                               "official_32d_latent_starts_sha256", "audit_clouds", "images_per_cloud",
                                               "excluded_official_images", "direct_audit_stream"))
    if expected != recorded:
        raise ValueError("Checkpoint replay does not use the first summary's ordered audit image rows and starts.")


def verify_replayed_sample(original, seed, sample_sha, clipping, first_features, first_targets, images, shape):
    index = original["seeds"].index(seed)
    first_clipping = original["direct_clipping_by_seed_and_cloud"][str(seed)]
    for name, values in first_clipping.items():
        if not np.allclose(clipping[name], values, rtol=0, atol=1e-8):
            raise ValueError(f"Checkpoint replay differs on the first clipping record for seed {seed}/{name}.")
    if "direct_samples_sha256_by_seed" in original:
        if sample_sha != original["direct_samples_sha256_by_seed"][str(seed)]:
            raise ValueError(f"Checkpoint replay image bytes differ for seed {seed}.")
        return {"samples_sha256_match": True}

    # Older jobs saved cloud scores and clipping statistics without storing image bytes.
    model, metrics, directions, _ = first_features
    profile = image_profiles(model, images, shape, metrics, directions)
    errors = {}
    for name, target in first_targets.items():
        values = image_distances(profile, target)
        errors[name] = {}
        for key, score in values.items():
            saved = original["raw_by_seed_and_cloud"][name][key][index]
            error = float(np.max(np.abs(np.asarray(score) - saved)))
            tolerance = 1 / shape[1] + 1e-12 if key == "predicted_class_tv" else 2e-5
            if error > tolerance:
                raise ValueError(f"Replayed outputs differ on first CNN scores for {seed}/{name}/{key}.")
            errors[name][key] = error
    return {"first_cnn_max_abs_score_errors": errors}


def run(args, device):
    dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
    replay = replay_plan(args, device, dataset_sha) if args.replay_from is not None else None
    flow, folders, cluster, config, seeds, indices, cnn, reference, study = frozen_sources(args, dataset_sha)
    fit_root = args.replay_from or args.out
    model, feature_metrics, pixel_directions, pca = load_frozen_cnn(args, cnn, indices["anchors"])
    first_features = None
    if replay is None:
        data, mean, scale, normalization = prepare_pixels(args, indices, config)
        lock = lock_fits(args, config, dataset_sha, cnn, flow, pca, seeds, data, mean, scale, normalization, device)
        del data
    else:
        lock, original, first_cnn = replay
        compare_fields = ("flow_weight_sha256", "cluster_weight_sha256", "audit_exclusion_sha256",
                          "train_anchor_indices_sha256", "feature_directions_sha256", "pixel_directions_sha256")
        if (cnn["image_evaluator_sha256"] == first_cnn["image_evaluator_sha256"]
                or any(first_cnn[field] != cnn[field] for field in compare_fields)
                or lock["audit_exclusion_sha256"] != config.audit_exclusion_sha256
                or first_cnn["fit"]["training_indices_sha256"] != cnn["fit"]["training_indices_sha256"]):
            raise ValueError("Select an independently frozen CNN with the same image protocol as the first run.")
        if "direct_samples_sha256_by_seed" not in original:
            first_args = SimpleNamespace(**{**vars(args), "evaluator": args.first_evaluator})
            first_features = load_frozen_cnn(first_args, first_cnn, indices["anchors"])
    lock_hash = archive_sha(args.out / "fit_lock.json") if replay is None else original["fixed_fit_lock_sha256"]
    for seed in seeds:
        if archive_sha(fit_root / "weights" / f"group{GROUP}_seed{seed}.pt") != lock["by_seed"][seed]["checkpoint_sha256"]:
            raise ValueError(f"The archived direct pixel field changed before audit for seed {seed}.")
    canonical_ids, archive_starts_sha = verify_audit(args, flow, folders, cluster, config, cnn, reference, study)
    starts = digits.rng_for(config.split_seed, AUDIT_STREAM, config.generation_seed).standard_normal(
        (*canonical_ids.shape, PIXELS), dtype=np.float32)
    count = min(canonical_ids.shape[1], 32) if args.smoke else canonical_ids.shape[1]
    ids, starts = canonical_ids[:, :count], starts[:, :count]
    if replay is not None:
        verify_replay_clouds(original, ids, starts, archive_starts_sha, config)
        copy_fit_lock(fit_root, args.out, lock_hash)
    print("Direct pixel checkpoints verified. Opening official test images.", flush=True)
    pixels, labels = official.load_partition(args.dataset, args.dataset_kind, "test")
    if pixels.shape != (official._TEST_COUNT, 28, 28):
        raise ValueError("Unexpected official test image partition.")
    references = image_references(model, feature_metrics, pixel_directions, pca, pixels, ids)
    first_targets = image_references(*first_features, pixels, ids) if first_features is not None else None
    control = image_distances(references["pca_roundtrip"], references["raw"])
    if not args.smoke:
        for name, values in control.items():
            tolerance = 1 / count + 1e-12 if name == "predicted_class_tv" else 2e-5
            if not np.allclose(values, reference["pca_roundtrip_vs_same_raw_images_by_cloud"][name], atol=tolerance, rtol=0):
                raise ValueError(f"The frozen image reconstruction replay differs on {name}.")
    records, clipping, sample_hashes, verification = {name: {} for name in references}, {}, {}, {}
    for seed in seeds:
        images, clipping[seed] = audit_seed(fit_root, seed, lock, starts, ids.shape, device)
        sample_hashes[seed] = array_digest(images)
        if replay is not None:
            verification[seed] = verify_replayed_sample(original, seed, sample_hashes[seed], clipping[seed],
                                                        first_features, first_targets, images, ids.shape)
        profile = image_profiles(model, images, ids.shape, feature_metrics, pixel_directions)
        for name, target in references.items():
            for key, values in image_distances(profile, target).items():
                records[name].setdefault(key, []).append(values)
        print(f"Scored {args.dataset_kind} direct pixel midpoint, seed {seed}.", flush=True)
    write_json(args.out / "summary.json", {
        "dataset": args.dataset_kind, "dataset_sha256": dataset_sha, "smoke": args.smoke, "seeds": seeds,
        "audit_clouds": len(ids), "images_per_cloud": count, "audit_cloud_indices_sha256": array_digest(ids),
        "excluded_official_images": len(config.audit_exclusion), "official_32d_latent_starts_sha256": archive_starts_sha,
        "direct_784d_starts_sha256": array_digest(starts), "direct_audit_stream": AUDIT_STREAM,
        "direct_samples_sha256_by_seed": sample_hashes,
        "fixed_fit_lock_sha256": lock_hash,
        "frozen_evaluator_sha256": cnn["image_evaluator_sha256"], "frozen_reference_summary_sha256": archive_sha(
            args.evaluator / "summary.json"),
        "audit_accuracy_by_cloud": {name: np.mean(profile["labels"] == labels[ids - official._TRAIN_COUNT], axis=1).tolist()
                                    for name, profile in references.items()},
        "pca_roundtrip_vs_same_raw_images_by_cloud": control, "raw_by_seed_and_cloud": records,
        "direct_clipping_by_seed_and_cloud": clipping, "fit_and_inference_by_seed": lock["by_seed"],
        "bootstrap_draws": args.draws if len(seeds) > 1 and not args.smoke else 0,
        "bootstrap_seed": args.bootstrap_seed,
        "comparisons": paired_scores(records, reference, seeds, len(ids), args),
        **({"checkpoint_replay": {
            "source_run": str(fit_root), "source_summary_sha256": archive_sha(fit_root / "summary.json"),
            "source_fit_lock_sha256": lock_hash, "source_evaluator_sha256": original["frozen_evaluator_sha256"],
            "source_reference_summary_sha256": original["frozen_reference_summary_sha256"],
            "timing_origin": "Original locked fit and latency measurements copied without timing another run.",
            "sample_verification_by_seed": verification,
        }} if replay is not None else {}),
        "pairing": "Matched training seed and official held-out image cloud. The dimension changes the training RNG "
                   "draws and audit Gaussian starts. The 784D starts are shared across its checkpoint seeds. Image "
                   "scores use the same frozen CNN, raw train anchors, and pixel directions as the archived 32D runs.",
        "inference_accounting": "Interleaved warmed on-device midpoint and pixel decoding at equal batch sizes. "
                                "Decoding includes inverse standardization or inverse PCA and clipping. Linear MAC "
                                "counts omit scalar operations, feature scoring and Gaussian generation.",
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), required=True)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--evaluator", type=Path)
    parser.add_argument("--replay-from", type=Path, help="Replay an existing fit with the second frozen CNN.")
    parser.add_argument("--first-evaluator", type=Path, help="CNN archive referenced by the original fit report.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fit-objective", choices=("velocity", "global"), default="velocity")
    parser.add_argument("--cap-global-rollout", action="store_true",
                        help="Cap the global rollout gradient at 35%% of the velocity gradient norm during fitting.")
    projection = parser.add_mutually_exclusive_group()
    projection.add_argument("--pca-endpoint-loss", action="store_true",
                            help="Use frozen training PCA-32 coordinates only for the global endpoint loss.")
    projection.add_argument("--random-endpoint-subspace", type=int, metavar="SEED",
                            help="Use a seeded random 32D subspace only for the global endpoint loss.")
    parser.add_argument("--fit-updates", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--timing-batch", type=int, default=1024)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=510971)
    parser.add_argument("--smoke", action="store_true", help="Fit on 512 train rows and score a short prefix of each official cloud.")
    args = parser.parse_args(argv)
    if args.threads is None:
        args.threads = read_config(args.replay_from / "fit_lock.json")["cpu_threads"] if args.replay_from else 2
    if (min(args.threads, args.timing_batch) < 1 or args.draws < 2 or min(args.timing_repetitions, args.bootstrap_seed) < 0
            or args.fit_updates is not None and args.fit_updates < 1):
        parser.error("Use positive training/timing sizes, at least two draws and a nonnegative timing repeat count.")
    if args.seeds is not None and len(args.seeds) != len(set(args.seeds)):
        parser.error("Training seeds must be distinct.")
    if args.replay_from is not None and args.fit_updates is not None:
        parser.error("Checkpoint replay does not update weights.")
    if args.cap_global_rollout and (args.fit_objective != "global" or args.replay_from is not None):
        parser.error("--cap-global-rollout requires a new --fit-objective global fit.")
    projected_loss = args.pca_endpoint_loss or args.random_endpoint_subspace is not None
    if projected_loss and (args.fit_objective != "global" or args.cap_global_rollout or args.replay_from is not None):
        parser.error("An endpoint subspace requires a new, uncapped --fit-objective global fit.")
    if args.random_endpoint_subspace is not None and args.random_endpoint_subspace < 0:
        parser.error("Use a nonnegative random endpoint basis seed.")
    args.dataset = args.dataset or args.archive_root / "datasets" / (
        "mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist")
    default_evaluator = args.archive_root / f"{args.dataset_kind}_decoded_features"
    args.first_evaluator = args.first_evaluator or default_evaluator
    args.evaluator = args.evaluator or (default_evaluator.with_name(default_evaluator.name + "_second")
                                       if args.replay_from else default_evaluator)
    suffix = ("_capped" if args.cap_global_rollout else "") + ("_pca32" if args.pca_endpoint_loss else "")
    if args.random_endpoint_subspace is not None:
        suffix += f"_random32_seed{args.random_endpoint_subspace}"
    suffix += "_smoke" if args.smoke else ""
    if args.replay_from is not None:
        args.out = args.out or args.replay_from.with_name(args.replay_from.name + "_second")
    else:
        args.out = args.out or args.archive_root / f"{args.dataset_kind}_direct_pixel_{args.fit_objective}{suffix}"
    return args


if __name__ == "__main__":
    args = parse_args()
    device = configure_device(args.device)
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args, device)
