"""Audit a train-only nearest-anchor radius penalty in 32-dimensional MNIST flow matching."""

import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

import digit_transfer as digits
import mnist_decoded_features as decoded
import mnist_transfer as mnist
from flow import ROOT, assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from synthetic_endpoint_bridge import file_digest, frozen_json


ARCHIVE = ROOT / "reproduction/overnight"
GROUP = 16
UPDATES = 6500
RECIPE = {
    "width": 128, "depth": 3, "batch": 256, "jitter": 0.04,
    "warmup": 800, "ramp": 600, "budgets": [1, 2, 4], "endpoints": 128, "training_projections": 32,
}
DIMENSIONS = 32
EVAL_DIRECTIONS = 128
STRENGTHS = (0.0, 0.005, 0.02, 0.08)
DEV_SEEDS = (2111, 2113, 2129)
AUDIT_SEEDS = (2131, 2137, 2141, 2143, 2153)
ANCHOR_COUNT = 2048
CALIBRATION_COUNT = 2048
CALIBRATION_SEED = 2828721
SELECTION_SEED = 2828731
FIT_GENERATION_SEED = 763931
LATENT_DIRECTIONS_SEED = 2828743
BOOTSTRAP_SEED = 2828753
BOOTSTRAP_DRAWS = 10000
SELECTION_ALLOWANCE = 0.05
SOLVERS = {"midpoint_2": ("midpoint", 2), "euler_2": ("euler", 2), "euler_4": ("euler", 4)}


class RadiusProfile:
    def __init__(self, anchors):
        self.anchors = torch.from_numpy(np.ascontiguousarray(anchors))
        self.anchor_squared = self.anchors.square().sum(dim=1)

    def radii(self, points):
        with torch.no_grad():
            distance_squared = points.square().sum(dim=1, keepdim=True) + self.anchor_squared
            distance_squared.addmm_(points, self.anchors.T, alpha=-2)
            nearest = distance_squared.argmin(dim=1)
        return torch.linalg.vector_norm(points - self.anchors[nearest], dim=1)

    def batched_radii(self, features):
        points = torch.from_numpy(np.ascontiguousarray(features))
        with torch.no_grad():
            return torch.cat([self.radii(batch) for batch in points.split(512)]).numpy()


def prepare_training(args, *, dataset_kind="mnist"):
    pixels, labels = mnist.load_partition(args.dataset, dataset_kind, "train")
    if pixels.shape != (60000, 28, 28) or labels.shape != (60000,):
        raise ValueError("Expected the full official MNIST training partition.")
    with np.load(args.split_reference / "split_indices.npz", allow_pickle=False) as archive:
        original_train, selection, anchors = (archive[key] for key in ("train", "selection", "anchors"))
    if len(original_train) != 54000 or len(selection) != 6000 or len(anchors) != ANCHOR_COUNT:
        raise ValueError("Unexpected archived official training, selection or anchor count.")
    if not np.isin(anchors, original_train).all():
        raise ValueError("Anchor indices must belong to the official training pool.")
    without_anchors = original_train[~np.isin(original_train, anchors)]
    calibration = mnist.stratified_limit(without_anchors, labels, CALIBRATION_COUNT, CALIBRATION_SEED)
    fit_rows = without_anchors[~np.isin(without_anchors, calibration)]
    sets = {"fit": fit_rows, "anchors": anchors, "calibration": calibration, "selection": selection}
    if not np.array_equal(np.sort(np.concatenate(list(sets.values()))), np.arange(60000)):
        raise ValueError("Fitting, anchors, scale calibration and selection must partition the official training rows.")
    pca = PCA(n_components=DIMENSIONS, svd_solver="randomized", random_state=610714)
    train_pixels = mnist.flatten(pixels[fit_rows])
    pca.fit(train_pixels)
    latent = pca.transform(train_pixels)
    scale = float(np.sqrt(np.mean(latent**2)))
    train = np.ascontiguousarray(latent / scale)
    profile = RadiusProfile(pca.transform(mnist.flatten(pixels[anchors])) / scale)
    calibration_radii = profile.batched_radii(pca.transform(mnist.flatten(pixels[calibration])) / scale)
    radius_scale = float(np.sqrt(np.mean(calibration_radii**2)))
    coordinate_variance = float(np.mean((train - train.mean(axis=0))**2))
    if not np.isfinite([scale, radius_scale, coordinate_variance]).all() or min(scale, radius_scale, coordinate_variance) <= 0:
        raise ValueError("Expected finite positive PCA and radius scales.")
    train_radii = profile.batched_radii(train)
    selection_rng = np.random.default_rng(SELECTION_SEED)
    selection_rows = selection_rng.permutation(selection)[:3072].reshape(3, 1024)
    selection_starts = selection_rng.standard_normal((3072, DIMENSIONS), dtype=np.float32)
    split_receipt = {
        "split_indices": {name: {"count": len(rows), "sha256": decoded.array_digest(rows)}
                          for name, rows in sets.items()},
        "selection_cloud_indices_sha256": decoded.array_digest(selection_rows),
        "selection_starts_sha256": decoded.array_digest(selection_starts),
        "partition_verified": True,
        "pca_components_sha256": decoded.array_digest(pca.components_),
        "pca_mean_sha256": decoded.array_digest(pca.mean_),
        "pca_coordinate_scale": scale, "pca_fit_coordinate_variance": coordinate_variance,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "radius_calibration_rms": radius_scale,
        "training_radius_pool_sha256": decoded.array_digest(train_radii),
    }
    return pca, scale, train, train_radii, profile, split_receipt, (selection_rows, selection_starts), pixels, sets


def fit_field(train, truth_radii, profile, receipt, seed, strength, updates):
    """The unmodified digit velocity/projected objective plus an optional radius term."""
    device = torch.device("cpu")
    torch.manual_seed(seed)
    train_rng = digits.rng_for(seed, 0, FIT_GENERATION_SEED)
    projection_rng = digits.rng_for(seed, 5, FIT_GENERATION_SEED)
    field = digits.DigitVelocity(train.shape[1], RECIPE["width"], RECIPE["depth"])
    optimizer, ema = digits.optimizer_and_ema(field, device)
    variance, radius_scale = receipt["pca_fit_coordinate_variance"], receipt["radius_calibration_rms"]
    clock = perf_counter()
    pairing = hashlib.sha256()
    warmup_state = None
    calls = 0
    for iteration in range(updates):
        shape = (RECIPE["batch"], train.shape[1])
        source = train_rng.standard_normal(shape, dtype=np.float32)
        rows = train_rng.integers(len(train), size=RECIPE["batch"])
        data = train[rows]
        target = data + RECIPE["jitter"] * train_rng.standard_normal(shape, dtype=np.float32)
        times = train_rng.random((RECIPE["batch"], 1), dtype=np.float32)
        matches = assignment(source, target, GROUP)
        pairing.update(rows.astype("<i8", copy=False).tobytes())
        pairing.update(matches.astype("<i8", copy=False).tobytes())
        displacement = target[matches] - source
        points = torch.from_numpy(source + times * displacement)
        loss = (field(points, torch.from_numpy(times)) - torch.from_numpy(displacement)).square().mean()
        if iteration >= RECIPE["warmup"]:
            elapsed = iteration - RECIPE["warmup"]
            if elapsed == 0:
                digest = hashlib.sha256()
                for tensor in field.parameters():
                    digest.update(tensor.detach().numpy().tobytes())
                warmup_state = digest.hexdigest()
            count = RECIPE["endpoints"]
            nfe = RECIPE["budgets"][elapsed % len(RECIPE["budgets"])]
            weight = min(1.0, (elapsed + 1) / RECIPE["ramp"])
            axes = projection_rng.standard_normal((train.shape[1], RECIPE["training_projections"]), dtype=np.float32)
            axes /= np.linalg.norm(axes, axis=0, keepdims=True)
            generated = rollout(field, torch.from_numpy(source[:count]), nfe)
            endpoint = projected_error(generated, torch.from_numpy(data[:count]), torch.from_numpy(axes)) / variance
            if strength:
                target_radii = torch.from_numpy(truth_radii[rows[:count]])
                radius = (profile.radii(generated).sort().values - target_radii.sort().values).abs().mean() / radius_scale
                endpoint = endpoint + strength * radius
                calls += 1
            loss = loss + weight * endpoint
        digits.update(optimizer, ema, field, loss, iteration, updates)
    return ema.module.eval(), {
        "fit_seconds": perf_counter() - clock, "coupling_indices_sha256": pairing.hexdigest(),
        "warmup_parameters_sha256": warmup_state, "radius_calls": calls,
    }


def fit_cached(args, prepared, name, seed, strength, updates):
    _, _, train, radii, profile, preprocessing, *_ = prepared
    path = args.work / "weights" / name / f"seed{seed}.pt"
    meta = path.with_suffix(".json")
    identity = {
        "seed": seed, "strength": strength, "updates": updates, "recipe": RECIPE,
        "preprocessing": preprocessing, "torch": torch.__version__,
    }
    if meta.is_file():
        result = read_config(meta)
        if result["identity"] != identity or result["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached checkpoint differs from the fit receipt: {path}")
    else:
        field, stats = fit_field(train, radii, profile, preprocessing, seed, strength, updates)
        digits.atomic_torch_save(path, field.state_dict())
        result = {**stats, "identity": identity, "checkpoint_sha256": file_digest(path),
                  "checkpoint": str(path.relative_to(args.work))}
        write_json(meta, result)
    print(f"{name}, seed {seed}, strength {strength:g}, {updates} updates: {result['fit_seconds']:.2f}s", flush=True)
    return result


def latent_pack(prepared, flat_images, rows, starts):
    pca, scale, _, _, profile, *_ = prepared
    latent = pca.transform(flat_images) / scale
    axes = decoded.projection_directions(LATENT_DIRECTIONS_SEED, DIMENSIONS, EVAL_DIRECTIONS)
    return {
        "starts": torch.from_numpy(starts), "shape": rows.shape, "directions": axes,
        "projection": np.sort((latent @ axes).reshape(*rows.shape, -1), axis=1),
        "radius": np.sort(profile.batched_radii(latent).reshape(rows.shape), axis=1),
    }


def load_field(args, fit, *, fit_work=None):
    field = digits.DigitVelocity(DIMENSIONS, RECIPE["width"], RECIPE["depth"]).eval()
    work = args.work if fit_work is None else fit_work
    field.load_state_dict(torch.load(work / fit["checkpoint"], map_location="cpu", weights_only=True))
    return field


def latent_scores(samples, pack, profile):
    projected = np.sort((samples @ pack["directions"]).reshape(*pack["shape"], -1), axis=1)
    radius = np.sort(profile.batched_radii(samples).reshape(pack["shape"]), axis=1)
    return {
        "pca_sw2": np.sqrt(np.mean((projected - pack["projection"])**2, axis=(1, 2))),
        "pca_anchor_radius_w1": np.mean(np.abs(radius - pack["radius"]), axis=1),
    }


def choose_strength(args, prepared):
    _, _, _, _, profile, _, (rows, starts), pixels, _ = prepared
    pack = latent_pack(prepared, mnist.flatten(pixels[rows.ravel()]), rows, starts)
    scores = {}
    fits = {}
    for strength in STRENGTHS:
        receipts = [fit_cached(args, prepared, f"development/lambda_{strength:g}", seed, strength, UPDATES)
                    for seed in DEV_SEEDS]
        fits[strength] = receipts
        matrix = [latent_scores(digits.coarse(load_field(args, receipt), pack["starts"], "midpoint", 2).numpy(),
                                pack, profile) for receipt in receipts]
        raw = {metric: np.stack([row[metric] for row in matrix]) for metric in matrix[0]}
        scores[strength] = {"mean": {metric: float(value.mean()) for metric, value in raw.items()},
                            "by_seed_and_cloud": {metric: value.tolist() for metric, value in raw.items()},
                            "fits": receipts}
    check_pairing(fits)
    cap = scores[0.0]["mean"]["pca_sw2"] * (1 + SELECTION_ALLOWANCE)
    eligible = [value for value in STRENGTHS if scores[value]["mean"]["pca_sw2"] <= cap]
    chosen = min(eligible, key=lambda value: (scores[value]["mean"]["pca_anchor_radius_w1"], value))
    lock = {"eligible": eligible, "strength": chosen, "selection_sw2_limit": cap,
            "results": {f"{value:g}": scores[value] for value in STRENGTHS}}
    frozen_json(args.work / "strength_lock.json", lock)
    print(f"Width strength {chosen:g} locked using official training selection.", flush=True)
    return lock


def check_pairing(fits):
    for rows in zip(*fits.values(), strict=True):
        if len({r["coupling_indices_sha256"] for r in rows}) != 1:
            raise ValueError("The paired objective arms used different minibatch indices or OT assignments.")
        if len({r["warmup_parameters_sha256"] for r in rows}) != 1:
            raise ValueError("The paired objective arms diverged before endpoint penalties were enabled.")


def train_audit(args, prepared, strength, published_budget, *, seeds=AUDIT_SEEDS):
    fits = {"global": [], "radius": []}
    for index, seed in enumerate(seeds):
        arms = ("global", "radius") if index % 2 == 0 else ("radius", "global")
        for arm in arms:
            if strength == 0 and arm == "radius":
                continue
            fits[arm].append(fit_cached(args, prepared, f"audit/{arm}", seed,
                                        strength if arm == "radius" else 0.0, UPDATES))
    if strength == 0:
        fits["radius"] = fits["global"]
    check_pairing(fits)
    clocks = {arm: float(np.mean([r["fit_seconds"] for r in values])) for arm, values in fits.items()}
    match = int(round(UPDATES * clocks["radius"] / clocks["global"] / 100)) * 100
    if published_budget is not None:
        match = published_budget
    lock = {"global_updates": match, "short_fit_seconds": clocks, "test_scores_used": False,
            "rule": "Round equal-update count times radius/global mean fit time to nearest 100."}
    frozen_json(args.work / "timing_lock.json", lock)
    fits["global_time_matched"] = fits["global"] if match == UPDATES else [
        fit_cached(args, prepared, "audit/global_time_matched", seed, 0.0, match) for seed in seeds]
    return fits, lock


def frozen_audit_rows(args, dataset_sha):
    source = read_config(args.split_reference / "protocol.json")
    archive = read_config(args.split_reference / "cloud_provenance.json")
    with np.load(args.split_reference / "split_indices.npz", allow_pickle=False) as split:
        official = split["audit_cloud_indices"]
    test_rows = official - 60000
    if (source["dataset_sha256"] != dataset_sha or archive["dataset_sha256"] != dataset_sha
            or test_rows.shape != (3, 1024) or not ((0 <= test_rows) & (test_rows < 10000)).all()
            or len(np.unique(test_rows)) != test_rows.size):
        raise ValueError("Expected three disjoint audited official MNIST test clouds.")
    rng = digits.rng_for(source["split_seed"], 4, source["generation_seed"])
    rng.permutation(source["split_sizes"]["audit"])
    starts = rng.standard_normal((test_rows.size, DIMENSIONS), dtype=np.float32)
    if decoded.array_digest(starts) != archive["audit_starts_sha256"]:
        raise ValueError("Recomputed test starts differ from the frozen comparison.")
    return official, test_rows, starts


def image_evaluator(path, dataset_sha, raw_anchor_images, anchor_hash, official_hash):
    lock_path = path / "locked_protocol.json"
    lock = read_config(lock_path)
    summary = read_config(path / "summary.json")
    weights = path / "image_evaluator.pt"
    weight_hash = file_digest(weights)
    if (not lock["fit_and_metrics_locked_before_loading_official_test_images"] or lock["smoke"]
            or lock["dataset_sha256"] != dataset_sha or lock["image_evaluator_sha256"] != weight_hash
            or summary["frozen_lock_sha256"] != file_digest(lock_path)
            or lock["train_anchor_indices_sha256"] != anchor_hash
            or summary["audit_cloud_indices_sha256"] != official_hash):
        raise ValueError(f"Frozen evaluator or its official target cohort differs: {path}")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = decoded.ImageFeatures().eval()
    model.load_state_dict(checkpoint["cnn"])
    bank, _ = decoded.encode(model, raw_anchor_images)
    center, scale = checkpoint["feature_center"].numpy(), checkpoint["feature_scale"]
    if not np.allclose(center, bank.mean(axis=0), atol=1e-6, rtol=1e-6):
        raise ValueError("Frozen center does not match the raw training anchor bank.")
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit((bank - center) / scale)
    directions = decoded.projection_directions(decoded.CNN_SEED + 1, bank.shape[1], lock["feature_directions"])
    if decoded.array_digest(directions) != lock["feature_directions_sha256"]:
        raise ValueError("Feature projection bank differs from its frozen lock.")
    pixel_directions = decoded.projection_directions(decoded.CNN_SEED + 2, 784, EVAL_DIRECTIONS)
    if lock["pixel_directions_sha256"] not in (None, decoded.array_digest(pixel_directions)):
        raise ValueError("Pixel projection bank differs from the frozen lock.")
    return model, (center, scale, neighbors, directions), pixel_directions, {
        "seed": lock["fit"]["seed"], "cnn_checkpoint_sha256": weight_hash,
        "frozen_evaluation_lock_sha256": file_digest(lock_path),
        "old_reference_summary_sha256": file_digest(path / "summary.json"),
        "audit_cloud_indices_sha256": official_hash,
        "anchor_indices_sha256": anchor_hash,
    }


def evaluate_audit(args, prepared, fits, dataset_sha, *, dataset_kind="mnist"):
    official, _, starts = frozen_audit_rows(args, dataset_sha)
    return evaluate_rows(args, prepared, fits, dataset_sha, official, starts,
                         evaluator_cloud_hash=decoded.array_digest(official), dataset_kind=dataset_kind)


def evaluate_rows(args, prepared, fits, dataset_sha, official, starts, *,
                  evaluator_cloud_hash, dataset_kind="mnist", fit_work=None):
    pca, scale, _, _, profile, _, _, train_pixels, sets = prepared
    rows = official - 60000
    if (rows.ndim != 2 or starts.shape != (rows.size, DIMENSIONS) or not ((0 <= rows) & (rows < 10000)).all()
            or len(np.unique(rows)) != rows.size):
        raise ValueError("Expected disjoint official test IDs and a matching latent-start matrix.")
    pixels, labels = mnist.load_partition(args.dataset, dataset_kind, "test")
    images = mnist.flatten(pixels[rows.ravel()])
    pack = latent_pack(prepared, images, rows, starts)
    true_mass = np.stack([np.bincount(row, minlength=10) / len(row) for row in labels[rows]])
    write_arrays(args.work / "audit_clouds.npz", starts=starts, official_indices=official)
    evaluators, references, evaluator_records = {}, {}, {}
    raw_anchor_images = train_pixels[sets["anchors"]]
    for path in (args.evaluator, args.second_evaluator):
        model, metrics, pixel_directions, receipt = image_evaluator(
            path, dataset_sha, raw_anchor_images, decoded.array_digest(sets["anchors"]), evaluator_cloud_hash)
        key = str(receipt["seed"])
        if key in evaluators:
            raise ValueError("The two CNN panels must use distinct frozen evaluator seeds.")
        evaluators[key] = model, metrics, pixel_directions
        references[key] = decoded.image_profiles(model, images, rows.shape, metrics, pixel_directions)
        evaluator_records[key] = receipt
    records = {}
    for arm, receipts in fits.items():
        by_fit = []
        for fit in receipts:
            field = load_field(args, fit, fit_work=fit_work)
            by_solver = {}
            for solver, recipe in SOLVERS.items():
                samples = digits.coarse(field, pack["starts"], *recipe).numpy()
                values = latent_scores(samples, pack, profile)
                output = decoded.clipped_decode(pca, samples, scale)
                for key, (model, metrics, pixel_directions) in evaluators.items():
                    candidate = decoded.image_profiles(model, output, rows.shape, metrics, pixel_directions)
                    cnn_scores = decoded.image_distances(candidate, references[key])
                    cnn_scores["true_label_mass_tv"] = 0.5 * np.abs(candidate["class_mass"] - true_mass).sum(axis=1)
                    values.update({f"cnn_{key}_{name}": np.asarray(value) for name, value in cnn_scores.items()})
                by_solver[solver] = values
            by_fit.append(by_solver)
        records[arm] = {solver: {metric: np.stack([row[solver][metric] for row in by_fit])
                                 for metric in by_fit[0][solver]} for solver in SOLVERS}
        print(f"Scored {arm} on the fixed raw-image audit.", flush=True)
    weights = bootstrap_weights(len(fits["radius"]), len(rows), BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    scores = {
        arm: {solver: {metric: {**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                       for metric, matrix in metrics.items()} for solver, metrics in solvers.items()}
        for arm, solvers in records.items()
    }
    contrasts = {
        f"radius_minus_{arm}": {
            solver: {metric: summarize(matrix - records[arm][solver][metric], weights)
                     for metric, matrix in metrics.items()} for solver, metrics in records["radius"].items()
        }
        for arm in ("global", "global_time_matched")
    }
    clocks = {arm: np.array([fit["fit_seconds"] for fit in values]) for arm, values in fits.items()}
    time_scores = {}
    for arm, values in clocks.items():
        difference = clocks["radius"] - values
        time_scores[arm] = {
            "mean_seconds": float(values.mean()), "radius_minus_arm_seconds": float(difference.mean()),
            "radius_minus_arm_ci95": np.quantile(weights[0] @ difference, [.025, .975]).tolist(),
        }
    return {
        "fits": fits, "clocks": time_scores, "scores": scores, "paired_contrasts": contrasts,
        "evaluator_receipts": evaluator_records, "audit_starts_sha256": decoded.array_digest(starts),
        "official_test_indices_sha256": decoded.array_digest(official), "cloud_archive_sha256": file_digest(args.work / "audit_clouds.npz"),
        "raw_cnn_audit_accuracy": {key: float(np.mean(ref["labels"] == labels[rows])) for key, ref in references.items()},
    }


def run(args):
    torch.set_num_threads(args.threads)
    dataset_sha, _, _ = mnist.acquire_official(args.dataset, "mnist")
    prepared = prepare_training(args)
    protocol = {
        "dataset_sha256": dataset_sha, "group": GROUP, "recipe": RECIPE, "standard_updates": UPDATES,
        "preprocessing": prepared[5], "calibration_seed": CALIBRATION_SEED, "selection_seed": SELECTION_SEED,
        "training_generation_seed": FIT_GENERATION_SEED, "latent_directions_seed": LATENT_DIRECTIONS_SEED,
        "strengths": list(STRENGTHS), "development_fit_seeds": list(DEV_SEEDS), "audit_fit_seeds": list(AUDIT_SEEDS),
        "selection_rule": "Minimize midpoint2 PCA radius W1 among strengths with mean PCA SW2 within 5% of strength zero.",
        "primary": "Same-update radius minus global midpoint2 in frozen CNN features versus the raw official test images.",
        "same_update_endpoints": "Detached exact nearest-anchor indices; differentiable distances; sorted radius W1 divided by size-matched training-only RMS.",
        "split_pack_sha256": file_digest(args.split_reference / "split_indices.npz"),
        "solvers": {name: list(recipe) for name, recipe in SOLVERS.items()},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "scope": "Pointwise crossed paired seed/cloud."},
        "threads": args.threads,
    }
    frozen_json(args.work / "protocol.json", protocol)
    selected = choose_strength(args, prepared)
    published_budget = None
    if args.budget_receipt is not None:
        published = read_config(args.budget_receipt)
        if published["protocol"] != protocol or published["strength_lock"]["strength"] != selected["strength"]:
            raise ValueError("The replay must preserve the published preprocessing and selected radius weight.")
        published_budget = published["timing_lock"]["global_updates"]
        if published_budget <= 0:
            raise ValueError("The published longer global fit budget must be positive.")
    fits, timing = train_audit(args, prepared, selected["strength"], published_budget)
    print("Training strength, compute budgets, and weights frozen. Opening the official test rows.", flush=True)
    audit = evaluate_audit(args, prepared, fits, dataset_sha)
    write_json(args.output, {"protocol": protocol, "strength_lock": selected, "timing_lock": timing, "audit": audit,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ARCHIVE / "datasets/mnist.npz")
    parser.add_argument("--split-reference", type=Path, default=ARCHIVE / "mnist_confirm_cpu_global")
    parser.add_argument("--evaluator", type=Path, default=ARCHIVE / "mnist_decoded_features")
    parser.add_argument("--second-evaluator", type=Path, default=ARCHIVE / "mnist_decoded_features_second")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--work", type=Path, default=ARCHIVE / "mnist_radius_repair")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/mnist/radius_repair.json")
    parser.add_argument("--budget-receipt", type=Path, help="Replay the published longer global update budget.")
    run(parser.parse_args())
