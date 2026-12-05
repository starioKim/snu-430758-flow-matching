"""Tune Fashion-MNIST class mass and radius on official training rows."""

import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import digit_transfer as digits
import mnist_decoded_features as decoded
import mnist_radius_repair as repair
import mnist_transfer as official
from course_radius_transfer import archive_inputs
from flow import ROOT, assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from overnight_evaluation import bootstrap_weights, summarize
from synthetic_endpoint_bridge import file_digest, frozen_json


DEV_SEEDS = (3119, 3121, 3137)
AUDIT_SEEDS = (3163, 3167, 3169, 3181, 3187)
RADIUS_WEIGHTS = (0.04, 0.08)
MASS_WEIGHTS = (0.25, 1.0, 4.0)
TUNING = ((0.0, 0.0), *((radius, 0.0) for radius in RADIUS_WEIGHTS),
          *((radius, mass) for radius in RADIUS_WEIGHTS for mass in MASS_WEIGHTS))
CLASSIFIER_SEED = 3727313
RESERVE_START_SEED = 3727331
RESERVE_RECEIPT = ROOT / "results/overnight/direct_pixel/fashion_pca_endpoint_reserve.json"
FITTED_CNN = 381347
WIDTH_GAIN = 0.05
SELECTION_MASS_ALLOWANCE = 0.002
SELECTION_MASS_GAIN = 0.002
AUDIT_MASS_ALLOWANCE = 0.005
AUDIT_SOLVER = "midpoint_2"


def train_classifier(args, prepared, labels):
    """Fit the loss's classifier without selection or test images."""
    pca, scale, train, _, _, prep, _, pixels, sets = prepared
    device = torch.device("cpu")
    torch.manual_seed(CLASSIFIER_SEED)
    network = nn.Sequential(nn.Linear(repair.DIMENSIONS, 128), nn.SiLU(), nn.Linear(128, 10)).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=0.01)
    points = torch.from_numpy(train)
    targets = torch.from_numpy(labels[sets["fit"]].astype(np.int64))
    held_out = torch.from_numpy(pca.transform(official.flatten(pixels[sets["calibration"]])) / scale)
    held_labels = torch.from_numpy(labels[sets["calibration"]].astype(np.int64))
    path = args.work / "classifier.pt"
    identity = {"seed": CLASSIFIER_SEED, "epochs": 10, "batch_size": 256, "learning_rate": 0.002,
                "pca_sha256": prep["pca_components_sha256"], "torch": torch.__version__}
    receipt_path = path.with_suffix(".json")
    prior = torch.bincount(targets, minlength=10).float() / len(targets)
    if receipt_path.exists():
        receipt = read_config(receipt_path)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
            raise ValueError("Cached classifier differs from the locked training recipe.")
        network.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    else:
        rng = np.random.default_rng(CLASSIFIER_SEED)
        for _ in range(identity["epochs"]):
            for rows in torch.from_numpy(rng.permutation(len(points))).split(identity["batch_size"]):
                loss = nn.functional.cross_entropy(network(points[rows]), targets[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            logits = network(held_out)
            temperatures = (0.7, 1.0, 1.3, 1.6, 2.0)
            nll = {value: float(nn.functional.cross_entropy(logits / value, held_labels)) for value in temperatures}
            temperature = min(nll, key=nll.get)
            accuracy = float((logits.argmax(dim=1) == held_labels).float().mean())
        digits.atomic_torch_save(path, network.state_dict())
        receipt = {"identity": identity, "checkpoint_sha256": file_digest(path), "calibration_temperature": temperature,
                   "calibration_accuracy": accuracy, "calibration_nll_by_temperature": {str(k): v for k, v in nll.items()},
                   "target_prior": prior.tolist()}
        write_json(receipt_path, receipt)
    return network.eval().requires_grad_(False), prior, receipt


def fit_joint_field(prepared, classifier, prior, temperature, seed, radius_weight, mass_weight):
    """The published objective with an extra differentiable class-mass term."""
    _, _, train, truth_radii, profile, receipt, *_ = prepared
    settings = repair.RECIPE
    updates = repair.UPDATES
    torch.manual_seed(seed)
    train_rng = digits.rng_for(seed, 0, repair.FIT_GENERATION_SEED)
    projection_rng = digits.rng_for(seed, 5, repair.FIT_GENERATION_SEED)
    field = digits.DigitVelocity(train.shape[1], settings["width"], settings["depth"])
    optimizer, ema = digits.optimizer_and_ema(field, torch.device("cpu"))
    variance, radius_scale = receipt["pca_fit_coordinate_variance"], receipt["radius_calibration_rms"]
    pairing = hashlib.sha256()
    warmup_state = None
    clock = perf_counter()
    for iteration in range(updates):
        shape = (settings["batch"], train.shape[1])
        source = train_rng.standard_normal(shape, dtype=np.float32)
        rows = train_rng.integers(len(train), size=settings["batch"])
        data = train[rows]
        target = data + settings["jitter"] * train_rng.standard_normal(shape, dtype=np.float32)
        times = train_rng.random((settings["batch"], 1), dtype=np.float32)
        matches = assignment(source, target, repair.GROUP)
        pairing.update(rows.astype("<i8", copy=False).tobytes())
        pairing.update(matches.astype("<i8", copy=False).tobytes())
        displacement = target[matches] - source
        points = torch.from_numpy(source + times * displacement)
        loss = (field(points, torch.from_numpy(times)) - torch.from_numpy(displacement)).square().mean()
        if iteration >= settings["warmup"]:
            elapsed = iteration - settings["warmup"]
            if elapsed == 0:
                digest = hashlib.sha256()
                for tensor in field.parameters():
                    digest.update(tensor.detach().numpy().tobytes())
                warmup_state = digest.hexdigest()
            count = settings["endpoints"]
            nfe = settings["budgets"][elapsed % len(settings["budgets"])]
            weight = min(1.0, (elapsed + 1) / settings["ramp"])
            axes = projection_rng.standard_normal((train.shape[1], settings["training_projections"]), dtype=np.float32)
            axes /= np.linalg.norm(axes, axis=0, keepdims=True)
            generated = rollout(field, torch.from_numpy(source[:count]), nfe)
            endpoint = projected_error(generated, torch.from_numpy(data[:count]), torch.from_numpy(axes)) / variance
            target_radii = torch.from_numpy(truth_radii[rows[:count]])
            radius = (profile.radii(generated).sort().values - target_radii.sort().values).abs().mean() / radius_scale
            mass = (classifier(generated) / temperature).softmax(dim=1).mean(dim=0)
            mass_loss = 10 * (mass - prior).square().sum()
            loss = loss + weight * (endpoint + radius_weight * radius + mass_weight * mass_loss)
        digits.update(optimizer, ema, field, loss, iteration, updates)
    calls = updates - settings["warmup"]
    return ema.module.eval(), {
        "fit_seconds": perf_counter() - clock, "coupling_indices_sha256": pairing.hexdigest(),
        "warmup_parameters_sha256": warmup_state, "radius_calls": calls, "mass_calls": calls,
    }


def fit_cached(args, prepared, loss_classifier, arm, seed, radius, mass, updates=repair.UPDATES):
    if mass == 0:
        return repair.fit_cached(args, prepared, arm, seed, radius, updates)
    if updates != repair.UPDATES:
        raise ValueError("Joint training uses the frozen equal-update budget.")
    model, prior, classifier = loss_classifier
    path = args.work / "weights" / arm / f"seed{seed}.pt"
    meta = path.with_suffix(".json")
    identity = {"seed": seed, "radius": radius, "mass": mass, "updates": updates, "torch": torch.__version__,
                "classifier_sha256": classifier["checkpoint_sha256"], "preprocessing": prepared[5]}
    if meta.exists():
        stats = read_config(meta)
        if stats["identity"] != identity or stats["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached fit differs from its receipt: {path}")
    else:
        field, diagnostics = fit_joint_field(prepared, model, prior, classifier["calibration_temperature"], seed, radius, mass)
        digits.atomic_torch_save(path, field.state_dict())
        stats = {"identity": identity, **diagnostics, "checkpoint": str(path.relative_to(args.work)),
                 "checkpoint_sha256": file_digest(path)}
        write_json(meta, stats)
    print(f"{arm} seed {seed}: radius {radius:g}, mass {mass:g}, {stats['fit_seconds']:.2f}s", flush=True)
    return stats


def development_scores(args, prepared, raw_labels, fits, evaluator, metrics):
    pca, scale, _, _, profile, _, (rows, starts), pixels, _ = prepared
    real = official.flatten(pixels[rows.ravel()])
    pack = repair.latent_pack(prepared, real, rows, starts)
    target = decoded.image_profiles(evaluator, real, rows.shape, metrics)
    true_mass = np.stack([np.bincount(row, minlength=10) / len(row) for row in raw_labels[rows]])
    measurements = []
    for fit in fits:
        field = repair.load_field(args, fit)
        samples = digits.coarse(field, pack["starts"], "midpoint", 2).numpy()
        image = decoded.image_profiles(evaluator, decoded.clipped_decode(pca, samples, scale), rows.shape, metrics)
        by_metric = repair.latent_scores(samples, pack, profile)
        by_metric["cnn_sw2"] = np.array(decoded.image_distances(image, target)["feature_sw2"])
        by_metric["true_class_mass_tv"] = 0.5 * np.abs(image["class_mass"] - true_mass).sum(axis=1)
        measurements.append(by_metric)
    return {key: np.stack([row[key] for row in measurements]) for key in measurements[0]}


def choose(args, prepared, labels, classifier, dataset_sha):
    _, _, _, _, _, _, _, pixels, sets = prepared
    original_hash = read_config(args.evaluator / "summary.json")["audit_cloud_indices_sha256"]
    evaluator, metrics, _, cnn = repair.image_evaluator(
        args.evaluator, dataset_sha, pixels[sets["anchors"]], decoded.array_digest(sets["anchors"]), original_hash)
    if cnn["seed"] != FITTED_CNN:
        raise ValueError("Use the first frozen CNN for development scoring.")
    sweep = {}
    for radius, mass in TUNING:
        name = f"radius_{radius:g}_mass_{mass:g}"
        fits = [fit_cached(args, prepared, classifier, f"development/{name}", seed, radius, mass) for seed in DEV_SEEDS]
        raw = development_scores(args, prepared, labels, fits, evaluator, metrics)
        sweep[radius, mass] = {"fits": fits, "mean": {k: float(v.mean()) for k, v in raw.items()},
                               "by_seed_and_cloud": {k: v.tolist() for k, v in raw.items()}}
    repair.check_pairing({key: value["fits"] for key, value in sweep.items()})
    global_mean = sweep[0.0, 0.0]["mean"]
    positive = [(radius, mass) for radius, mass in TUNING if mass]
    for radius, mass in positive:
        row = sweep[radius, mass]
        width_only = sweep[radius, 0.0]["mean"]
        limits = {
            "radius": ((1 - WIDTH_GAIN) * global_mean["pca_anchor_radius_w1"], "pca_anchor_radius_w1", global_mean["pca_anchor_radius_w1"]),
            "feature": (global_mean["cnn_sw2"], "cnn_sw2", global_mean["cnn_sw2"]),
            "global_mass": (global_mean["true_class_mass_tv"] + SELECTION_MASS_ALLOWANCE, "true_class_mass_tv", .01),
            "radius_mass": (width_only["true_class_mass_tv"] - SELECTION_MASS_GAIN, "true_class_mass_tv", .01),
        }
        violation = {key: max(0.0, (row["mean"][metric] - limit) / unit)
                     for key, (limit, metric, unit) in limits.items()}
        row.update({"constraint_limits": {key: value[0] for key, value in limits.items()},
                    "normalized_violations": violation, "feasible": all(value == 0 for value in violation.values())})
    selected = min(positive, key=lambda key: (max(sweep[key]["normalized_violations"].values()),
                                               sum(sweep[key]["normalized_violations"].values()),
                                               sweep[key]["mean"]["true_class_mass_tv"], sweep[key]["mean"]["cnn_sw2"], key))
    lock = {"radius": selected[0], "mass": selected[1], "feasible": sweep[selected]["feasible"],
            "validation_evaluator": cnn, "official_test_used_in_selection": False,
            "grid": {f"{key[0]:g},{key[1]:g}": value for key, value in sweep.items()}}
    frozen_json(args.work / "selection_lock.json", lock)
    print(f"Locked radius {selected[0]:g}, mass {selected[1]:g}; feasible {lock['feasible']}.", flush=True)
    return lock


def fresh_fits(args, prepared, classifier, selection, protocol):
    r, m = selection["radius"], selection["mass"]
    settings = {"radius": (r, m), "radius_only": (r, 0.0), "global": (0.0, 0.0)}
    if r != .08:
        settings["published_radius"] = (0.08, 0.0)
    fits = {name: [] for name in settings}
    arms = list(settings)
    for i, seed in enumerate(AUDIT_SEEDS):
        for arm in arms[i % len(arms):] + arms[:i % len(arms)]:
            fits[arm].append(fit_cached(args, prepared, classifier, f"audit/{arm}", seed, *settings[arm]))
    repair.check_pairing(fits)
    clocks = {arm: float(np.mean([fit["fit_seconds"] for fit in rows])) for arm, rows in fits.items()}
    counts = {arm: round(repair.UPDATES * clocks["radius"] / clocks[arm] / 100) * 100 for arm in ("global", "radius_only")}
    if args.budget_receipt:
        published = read_config(args.budget_receipt)
        if (published["protocol"] != protocol or published["selection"]["radius"] != r
                or published["selection"]["mass"] != m or published["timing"]["official_test_used"]):
            raise ValueError("Replay protocol differs from the published Fashion mass study.")
        counts = published["timing"]["matched_updates"]
        if set(counts) != {"global", "radius_only"} or any(type(n) is not int or n < 1 for n in counts.values()):
            raise ValueError("Published fit budgets must be positive integer counts.")
    lock = {"matched_updates": counts, "equal_update_mean_fit_seconds": clocks, "official_test_used": False}
    frozen_json(args.work / "timing_lock.json", lock)
    for arm, count in counts.items():
        name = f"{arm}_time_matched"
        fits[name] = fits[arm] if count == repair.UPDATES else [
            fit_cached(args, prepared, classifier, f"audit/{name}", seed, *settings[arm], updates=count)
            for seed in AUDIT_SEEDS]
    return fits, lock


def prepare_reserve(args, original):
    published = read_config(args.reserve_receipt)
    excluded = np.load(args.split_reference / "excluded_test_indices.npy", allow_pickle=False)
    seen = np.union1d(original, 60000 + excluded)
    remainder = np.setdiff1d(np.arange(60000, 70000), seen, assume_unique=True)
    rng = np.random.default_rng(np.random.SeedSequence(published["draw_seed"]).spawn(2)[0])
    ids = rng.permutation(remainder).reshape(published["shape"])
    if (published["dataset"] != "fashion" or len(seen) != published["prior_seen_images"] or ids.shape != (4, 196)
            or decoded.array_digest(ids) != published["reserve_indices_sha256"]):
        raise ValueError("Official Fashion test reserve differs from the published index digest.")
    starts = np.random.default_rng(RESERVE_START_SEED).standard_normal((ids.size, repair.DIMENSIONS), dtype=np.float32)
    return ids, starts


def evaluate(args, prepared, fits, dataset_sha, original_hash, name, ids, starts):
    subdir = SimpleNamespace(**{**vars(args), "work": args.work / name})
    record = repair.evaluate_rows(subdir, prepared, fits, dataset_sha, ids, starts,
                                  evaluator_cloud_hash=original_hash, dataset_kind="fashion", fit_work=args.work)
    weights = bootstrap_weights(len(AUDIT_SEEDS), len(ids), repair.BOOTSTRAP_DRAWS, np.random.default_rng(repair.BOOTSTRAP_SEED))
    joint = record["scores"]["radius"]
    for arm in record["scores"]:
        key = f"radius_minus_{arm}"
        if arm == "radius" or key in record["paired_contrasts"]:
            continue
        comparison = record["scores"][arm]
        record["paired_contrasts"][key] = {}
        for solver, metrics in joint.items():
            deltas = {}
            for metric, values in metrics.items():
                dtype = np.float32 if metric == "pca_anchor_radius_w1" else np.float64
                delta = np.asarray(values["by_seed_and_cloud"], dtype=dtype) - np.asarray(
                    comparison[solver][metric]["by_seed_and_cloud"], dtype=dtype)
                deltas[metric] = summarize(delta, weights)
            record["paired_contrasts"][key][solver] = deltas
    return record


def audit_criteria(response):
    pairs = response["paired_contrasts"]
    global_fit = pairs["radius_minus_global_time_matched"][AUDIT_SOLVER]
    radius_fit = pairs["radius_minus_radius_only_time_matched"][AUDIT_SOLVER]
    scores = response["scores"]["global_time_matched"][AUDIT_SOLVER]
    radius_metric = "pca_anchor_radius_w1"
    actual = global_fit[radius_metric]
    checks = {"global_width": actual["mean"] <= -WIDTH_GAIN * scores[radius_metric]["mean"] and actual["ci95"][1] < 0}
    for seed in ("381347", "712117"):
        feature, mass = f"cnn_{seed}_feature_sw2", f"cnn_{seed}_true_label_mass_tv"
        checks[f"cnn_{seed}_global_sw2"] = global_fit[feature]["ci95"][1] < 0
        checks[f"cnn_{seed}_global_class_mass"] = global_fit[mass]["ci95"][1] <= AUDIT_MASS_ALLOWANCE
        checks[f"cnn_{seed}_radius_only_class_mass"] = radius_fit[mass]["ci95"][1] < 0
    return {"pass_all": all(checks.values()), "criterion_passes": checks}


def run(args):
    torch.set_num_threads(args.threads)
    dataset_sha = archive_inputs(args, "fashion")
    prepared = repair.prepare_training(args, dataset_kind="fashion")
    _, labels = official.load_partition(args.dataset, "fashion", "train")
    classifier = train_classifier(args, prepared, labels)
    protocol = {
        "dataset": "Fashion-MNIST", "dataset_sha256": dataset_sha, "preprocessing": prepared[5],
        "recipe": repair.RECIPE, "fit_group": repair.GROUP, "standard_updates": repair.UPDATES,
        "classifier": classifier[-1], "loss": "Projected endpoint + radius weight times normalized radius W1 + mass weight times 10 Σ(mean posterior − official fit class fraction)^2.",
        "candidates": [list(key) for key in TUNING], "development_seeds": list(DEV_SEEDS), "audit_seeds": list(AUDIT_SEEDS),
        "selection": {
            "solver": AUDIT_SOLVER, "cohort": "Official train validation only", "cnn_seed": FITTED_CNN,
            "minimum_radius_relative_gain_vs_global": WIDTH_GAIN, "feature_sw2_max_ratio_vs_global": 1.0,
            "maximum_class_mass_increase_vs_global": SELECTION_MASS_ALLOWANCE, "minimum_class_mass_gain_vs_radius_only": SELECTION_MASS_GAIN,
            "rule": "Choose lowest maximum normalized positive violation, then lowest total violation, then lowest class TV, feature SW2 and penalty weights. Zero violations is feasible.",
        },
        "primary_audit": {
            "solver": AUDIT_SOLVER, "cohort": "4x196 official test reserve",
            "minimum_radius_relative_gain_vs_time_matched_global_with_negative_upper_ci": WIDTH_GAIN,
            "require_negative_cnns_feature_sw2_upper_ci_vs_time_matched_global": True,
            "require_negative_cnns_true_class_tv_upper_ci_vs_time_matched_radius_only": True,
            "maximum_cnns_true_class_tv_upper_ci_vs_time_matched_global": AUDIT_MASS_ALLOWANCE,
            "model_arms": "radius denotes the selected joint radius and mass fit; radius_only retains just its selected radius coefficient.",
        },
        "secondary": "Original 3x1024 test cohort and Euler2/4; equal-update comparisons; raw-pixel SW2.",
        "reserve_start_seed": RESERVE_START_SEED, "reserve_receipt_sha256": file_digest(args.reserve_receipt),
        "split_receipt_sha256": file_digest(args.split_reference / "split_indices.npz"), "threads": args.threads,
        "bootstrap": {"seed": repair.BOOTSTRAP_SEED, "draws": repair.BOOTSTRAP_DRAWS, "scope": "Pointwise crossed paired seed/cloud."},
    }
    frozen_json(args.work / "protocol.json", protocol)
    selection = choose(args, prepared, labels, classifier, dataset_sha)
    fits, timing = fresh_fits(args, prepared, classifier, selection, protocol)
    print("Validation selection, training budgets and all audit weights frozen. Opening official test rows.", flush=True)
    original, _, starts = repair.frozen_audit_rows(args, dataset_sha)
    original_hash = decoded.array_digest(original)
    reserve, reserve_starts = prepare_reserve(args, original)
    primary = evaluate(args, prepared, fits, dataset_sha, original_hash, "reserve", reserve, reserve_starts)
    secondary = evaluate(args, prepared, fits, dataset_sha, original_hash, "original", original, starts)
    write_json(args.output, {"protocol": protocol, "selection": selection, "timing": timing,
                             "audit_criteria": audit_criteria(primary), "reserve": primary, "original": secondary,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=repair.ARCHIVE)
    parser.add_argument("--reserve-receipt", type=Path, default=RESERVE_RECEIPT)
    parser.add_argument("--work", type=Path, default=repair.ARCHIVE / "fashion_mass_radius")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/fashion/mass_radius.json")
    parser.add_argument("--budget-receipt", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    options = parser.parse_args()
    if options.budget_receipt and options.budget_receipt.resolve() == options.output.resolve():
        parser.error("Use a separate output when replaying a published result.")
    run(options)
