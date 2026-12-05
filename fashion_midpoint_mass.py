"""Validate a midpoint-trained Fashion-MNIST radius and calibrated hard-mass loss."""

import argparse
import hashlib
import platform
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot

import digit_transfer as digits
import fashion_mass_radius as base
import mnist_decoded_features as decoded
import mnist_radius_repair as repair
import mnist_transfer as official
from course_radius_transfer import archive_inputs
from flow import ROOT, assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from synthetic_endpoint_bridge import file_digest, frozen_json


DEVELOPMENT = (3313, 3319, 3323)
AUDIT = (3331, 3343, 3347, 3359, 3361)
RADIUS = 0.08
MASS = (0.0, 0.01, 0.05, 0.1)
SELECTION_SEED = 3901957
RESERVE_SEED = 3901969


def disjoint_validation(prepared):
    original = prepared[6][0]
    remaining = np.setdiff1d(prepared[-1]["selection"], original)
    rng = np.random.default_rng(SELECTION_SEED)
    rows = rng.permutation(remaining)[:2880].reshape(3, 960)
    starts = rng.standard_normal((rows.size, repair.DIMENSIONS), dtype=np.float32)
    receipt = {**prepared[5], "selection_cloud_indices_sha256": decoded.array_digest(rows),
               "selection_starts_sha256": decoded.array_digest(starts),
               "earlier_selection_cloud_indices_sha256": decoded.array_digest(original)}
    return (*prepared[:5], receipt, (rows, starts), *prepared[7:])


def get_classifier(args, prepared, labels):
    if not (args.classifier_work / "classifier.json").exists():
        raise ValueError("The initial train-only classifier must be frozen before the follow-up.")
    model, _, receipt = base.train_classifier(SimpleNamespace(work=args.classifier_work), prepared, labels)
    pca, scale, _, _, _, _, _, pixels, sets = prepared
    rows = sets["calibration"]
    points = torch.from_numpy(pca.transform(official.flatten(pixels[rows])) / scale)
    with torch.no_grad():
        target = one_hot(model(points).argmax(dim=1), 10).float().mean(dim=0)
    return model, target, {**receipt, "target_calibration_predicted_prior": target.tolist(),
                           "target_calibration_label_scope": "Hard predictions on reserved official training rows."}


def fit_field(prepared, classifier, seed, radius_weight, mass_weight, updates, solver):
    _, _, train, truth_radii, profile, prep, *_ = prepared
    model, target_mass, class_receipt = classifier
    settings = repair.RECIPE
    torch.manual_seed(seed)
    rng = digits.rng_for(seed, 0, repair.FIT_GENERATION_SEED)
    project_rng = digits.rng_for(seed, 5, repair.FIT_GENERATION_SEED)
    field = digits.DigitVelocity(train.shape[1], settings["width"], settings["depth"])
    optimizer, ema = digits.optimizer_and_ema(field, torch.device("cpu"))
    variance, radius_scale = prep["pca_fit_coordinate_variance"], prep["radius_calibration_rms"]
    pairing = hashlib.sha256()
    warmup_state = None
    clock = perf_counter()
    for iteration in range(updates):
        shape = (settings["batch"], train.shape[1])
        source = rng.standard_normal(shape, dtype=np.float32)
        rows = rng.integers(len(train), size=settings["batch"])
        data = train[rows]
        target = data + settings["jitter"] * rng.standard_normal(shape, dtype=np.float32)
        times = rng.random((settings["batch"], 1), dtype=np.float32)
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
                for parameter in field.parameters():
                    digest.update(parameter.detach().numpy().tobytes())
                warmup_state = digest.hexdigest()
            count = settings["endpoints"]
            latents = torch.from_numpy(source[:count])
            if solver == "midpoint":
                half = latents + 0.5 * field.at(0.0, latents)
                generated = latents + field.at(0.5, half)
            else:
                budget = settings["budgets"][elapsed % len(settings["budgets"])]
                generated = rollout(field, latents, budget)
            axes = project_rng.standard_normal((train.shape[1], settings["training_projections"]), dtype=np.float32)
            axes /= np.linalg.norm(axes, axis=0, keepdims=True)
            endpoint = projected_error(generated, torch.from_numpy(data[:count]), torch.from_numpy(axes)) / variance
            if radius_weight:
                reference = torch.from_numpy(truth_radii[rows[:count]])
                radius_error = (profile.radii(generated).sort().values - reference.sort().values).abs().mean() / radius_scale
                endpoint = endpoint + radius_weight * radius_error
            if mass_weight:
                posterior = (model(generated) / class_receipt["calibration_temperature"]).softmax(dim=1)
                hard = one_hot(posterior.argmax(dim=1), 10).to(posterior.dtype)
                mass = (hard + (posterior - posterior.detach())).mean(dim=0)
                endpoint = endpoint + mass_weight * 10 * (mass - target_mass).square().sum()
            loss = loss + min(1.0, (elapsed + 1) / settings["ramp"]) * endpoint
        digits.update(optimizer, ema, field, loss, iteration, updates)
    calls = max(0, updates - settings["warmup"])
    return ema.module.eval(), {"fit_seconds": perf_counter() - clock, "coupling_indices_sha256": pairing.hexdigest(),
                               "warmup_parameters_sha256": warmup_state, "radius_calls": calls if radius_weight else 0,
                               "mass_calls": calls if mass_weight else 0}


def fit(args, prepared, classifier, arm, seed, radius, mass, *, updates=repair.UPDATES, solver="midpoint"):
    path = args.work / "weights" / arm / f"seed{seed}.pt"
    meta = path.with_suffix(".json")
    identity = {"seed": seed, "radius": radius, "mass": mass, "updates": updates, "training_solver": solver,
                "preprocessing": prepared[5], "classifier_sha256": classifier[-1]["checkpoint_sha256"],
                "calibration_class_target": classifier[-1]["target_calibration_predicted_prior"], "torch": torch.__version__}
    if meta.exists():
        stats = read_config(meta)
        if stats["identity"] != identity or stats["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Invalid cached fit {path}")
    else:
        field, diagnostics = fit_field(prepared, classifier, seed, radius, mass, updates, solver)
        digits.atomic_torch_save(path, field.state_dict())
        stats = {**diagnostics, "identity": identity, "checkpoint": str(path.relative_to(args.work)),
                 "checkpoint_sha256": file_digest(path)}
        write_json(meta, stats)
    print(f"{arm} seed {seed}: {updates} updates of {solver}, {stats['fit_seconds']:.2f}s", flush=True)
    return stats


def choose(args, prepared, labels, classifier, sha):
    official_hash = read_config(args.evaluator / "summary.json")["audit_cloud_indices_sha256"]
    anchors = prepared[-1]["anchors"]
    network, metrics, _, receipt = repair.image_evaluator(args.evaluator, sha, prepared[-2][anchors],
                                                          decoded.array_digest(anchors), official_hash)
    configs = {"global": (0.0, 0.0), **{f"{weight:g}": (RADIUS, weight) for weight in MASS}}
    grid = {}
    for name, (radius, mass) in configs.items():
        fits = [fit(args, prepared, classifier, f"development/{name}", seed, radius, mass) for seed in DEVELOPMENT]
        raw = base.development_scores(args, prepared, labels, fits, network, metrics)
        grid[name] = {"fits": fits, "means": {k: float(m.mean()) for k, m in raw.items()},
                      "by_seed_and_cloud": {k: m.tolist() for k, m in raw.items()}}
    repair.check_pairing({name: row["fits"] for name, row in grid.items()})
    global_values, radius_only = grid["global"]["means"], grid["0"]["means"]
    radius_metric, class_metric = "pca_anchor_radius_w1", "true_class_mass_tv"
    gates = ((radius_metric, .95 * global_values[radius_metric], global_values[radius_metric]),
             ("cnn_sw2", global_values["cnn_sw2"], global_values["cnn_sw2"]),
             (class_metric, global_values[class_metric] + .002, .01),
             (class_metric, radius_only[class_metric] - .002, .01))
    for name in [f"{weight:g}" for weight in MASS if weight]:
        row = grid[name]
        violations = [max(0.0, (row["means"][metric] - limit) / unit) for metric, limit, unit in gates]
        row.update({"feasible": not any(violations), "normalized_violations": violations})
    chosen = min((weight for weight in MASS if weight), key=lambda w: (
        max(grid[f"{w:g}"]["normalized_violations"]), sum(grid[f"{w:g}"]["normalized_violations"]),
        grid[f"{w:g}"]["means"][class_metric], grid[f"{w:g}"]["means"]["cnn_sw2"], w))
    selected = {"mass": chosen, "radius": RADIUS, "feasible": grid[f"{chosen:g}"]["feasible"],
                "official_test_used": False, "first_cnn": receipt, "grid": grid}
    frozen_json(args.work / "selection_lock.json", selected)
    print(f"Locked midpoint radius {RADIUS:g}, mass {chosen:g}; feasible {selected['feasible']}.", flush=True)
    return selected


def fresh(args, prepared, classifier, selected, protocol):
    settings = {
        "radius": (RADIUS, selected["mass"], "midpoint"), "global": (0.0, 0.0, "midpoint"),
        "radius_only": (RADIUS, 0.0, "midpoint"), "mixed_euler": (RADIUS, selected["mass"], "mixed_euler"),
    }
    fits = {key: [] for key in settings}
    names = list(settings)
    for i, seed in enumerate(AUDIT):
        for arm in names[i % len(names):] + names[:i % len(names)]:
            radius, mass, solver = settings[arm]
            fits[arm].append(fit(args, prepared, classifier, f"audit/{arm}", seed, radius, mass, solver=solver))
    repair.check_pairing(fits)
    times = {arm: float(np.mean([row["fit_seconds"] for row in receipts])) for arm, receipts in fits.items()}
    budgets = {arm: round(repair.UPDATES * times["radius"] / times[arm] / 100) * 100 for arm in ("global", "radius_only")}
    if args.budget_receipt:
        published = read_config(args.budget_receipt)
        if published["protocol"] != protocol or published["selection"]["mass"] != selected["mass"]:
            raise ValueError("Published midpoint protocol or selection differs.")
        budgets = published["timing"]["matched_updates"]
        if set(budgets) != {"global", "radius_only"} or any(type(n) is not int or n < 1 for n in budgets.values()):
            raise ValueError("Published midpoint control budgets must be positive integers.")
    timing = {"matched_updates": budgets, "short_mean_seconds": times, "official_test_used": False}
    frozen_json(args.work / "timing_lock.json", timing)
    for arm, count in budgets.items():
        radius, mass, solver = settings[arm]
        name = f"{arm}_time_matched"
        fits[name] = fits[arm] if count == repair.UPDATES else [
            fit(args, prepared, classifier, f"audit/{name}", seed, radius, mass, updates=count, solver=solver) for seed in AUDIT]
    return fits, timing


def run(args):
    torch.set_num_threads(args.threads)
    sha = archive_inputs(args, "fashion")
    prepared = disjoint_validation(repair.prepare_training(args, dataset_kind="fashion"))
    _, labels = official.load_partition(args.dataset, "fashion", "train")
    classifier = get_classifier(args, prepared, labels)
    protocol = {
        "dataset_sha256": sha, "preprocessing": prepared[5], "classifier": classifier[-1],
        "recipe": repair.RECIPE, "training_solver": "Explicit midpoint one step at training, 2 evaluations",
        "loss": "Projected endpoint + .08 radius W1 + selected mass weight × 10 squared hard histogram discrepancy with straight-through soft classifier gradients.",
        "development_seeds": list(DEVELOPMENT), "audit_seeds": list(AUDIT), "mass_weights": list(MASS), "radius": RADIUS,
        "validation": "Three 960-image official train selection clouds disjoint from the initial experiment, first frozen CNN only.",
        "selection_rule": "Require ≥5% PCA radius reduction and non-increased CNN SW2 vs global, class TV ≤global+.002 and ≤radius-only−.002. Minimize max then summed normalized violation, then true-class TV and CNN SW2.",
        "reserve_scope": "Pre-existing 4x196 official reserve, protected from validation; original 3x1024 cohort secondary.",
        "reserve_receipt_sha256": file_digest(args.reserve_receipt), "reserve_start_seed": RESERVE_SEED,
        "confirmatory": "Midpoint2; ≥5% PCA radius reduction with CI upper<0 and both CNN SW2 upper<0 vs time-matched global. Each class-TV CI upper≤+.005 versus time-matched global and upper<0 versus time-matched radius-only.",
        "comparison_arms": "radius=joint midpoint fit; global and radius_only also midpoint; mixed_euler is equal updates with identical joint weights and hard-class objective.",
        "bootstrap": {"seed": repair.BOOTSTRAP_SEED, "draws": repair.BOOTSTRAP_DRAWS, "scope": "Pointwise crossed paired seed/cloud."},
        "threads": args.threads,
    }
    frozen_json(args.work / "protocol.json", protocol)
    selected = choose(args, prepared, labels, classifier, sha)
    fits, timing = fresh(args, prepared, classifier, selected, protocol)
    print("Protocol, validation selection, clocks and weights frozen. Opening official test.", flush=True)
    original, _, starts = repair.frozen_audit_rows(args, sha)
    reserve, _ = base.prepare_reserve(args, original)
    reserve_starts = np.random.default_rng(RESERVE_SEED).standard_normal((reserve.size, repair.DIMENSIONS), dtype=np.float32)
    original_hash = decoded.array_digest(original)
    first = base.evaluate(args, prepared, fits, sha, original_hash, "reserve", reserve, reserve_starts)
    second = base.evaluate(args, prepared, fits, sha, original_hash, "original", original, starts)
    write_json(args.output, {"protocol": protocol, "selection": selected, "timing": timing,
                             "audit_criteria": base.audit_criteria(first), "reserve": first, "original": second,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=repair.ARCHIVE)
    parser.add_argument("--classifier-work", type=Path, default=repair.ARCHIVE / "fashion_mass_radius")
    parser.add_argument("--reserve-receipt", type=Path, default=base.RESERVE_RECEIPT)
    parser.add_argument("--work", type=Path, default=repair.ARCHIVE / "fashion_midpoint_mass")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/fashion/midpoint_mass.json")
    parser.add_argument("--budget-receipt", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    opts = parser.parse_args()
    if opts.budget_receipt and opts.budget_receipt.resolve() == opts.output.resolve():
        parser.error("Use a separate output when replaying a published result.")
    run(opts)
