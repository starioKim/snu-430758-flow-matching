"""Test a training-only width penalty on the thin-moon rollout objective."""

import argparse
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_conditional import distributions
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from regimes import regime_configs, target_distance, target_sampler
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json, pairing_digest
from train import Velocity, solve


REGIME = "moons_002"
STRENGTHS = (0.0, 0.005, 0.02, 0.08)
DEV_SEEDS = (1061, 1063, 1069)
AUDIT_SEEDS = (1103, 1109, 1117, 1123, 1129)
SPLITS = {"validation": {"seed": 2041673, "clouds": 6, "points": 1024},
          "audit": {"seed": 2041679, "clouds": 12, "points": 2048}}
SOLVERS = {"midpoint_2": ("midpoint", 1), "euler_2": ("euler", 2), "euler_4": ("euler", 4)}
CALIBRATION_SEED = 2041669
CALIBRATION_POINTS = 8192
BOOTSTRAP_SEED = 2042663
BOOTSTRAP_DRAWS = 10000
SW2_ALLOWANCE = 0.05
SURROGATE_ROOT = ROOT / "results/overnight/surrogate_support"
COUPLING_AUDIT = ROOT / "results/overnight/course_surrogate_coupling.json"


class WidthProfile:
    def __init__(self, config, *, regime=REGIME, calibration_seed=CALIBRATION_SEED):
        lock_path = SURROGATE_ROOT / "fit_lock.json"
        lock = read_config(lock_path)
        receipt = lock["regimes"][regime]
        coupling = read_config(COUPLING_AUDIT)
        bank_path = SURROGATE_ROOT / "banks" / f"{regime}.npz"
        bank_sha = file_digest(bank_path)
        lock_sha = file_digest(lock_path)
        if (not lock["fit_locked_without_opening_endpoint_or_target_archives"]
                or receipt["training_config_hash"] != config_hash(config)
                or coupling["fit_lock_sha256"] != lock_sha
                or bank_sha != receipt["banks_sha256"]):
            raise ValueError("Support bank does not match the archived training-only coupling audit.")
        if regime in coupling["regimes"]:
            if bank_sha != coupling["regimes"][regime]["bank_sha256"]:
                raise ValueError(f"Unexpected support bank in the coupling audit for {regime}.")
            extra_receipt = {}
        else:
            discovery_path = SURROGATE_ROOT / "surrogate_discovery.json"
            discovery = read_config(discovery_path)
            if (discovery["fit_lock_sha256"] != lock_sha or not discovery["scored_without_oracle_support"]
                    or regime not in discovery["regimes"]):
                raise ValueError(f"Training-only discovery receipt absent for {regime}.")
            extra_receipt = {"surrogate_discovery_sha256": file_digest(discovery_path)}
        selected_k = receipt["selected_k"]
        with np.load(bank_path, allow_pickle=False) as data:
            self.nodes = torch.as_tensor(data[f"k{selected_k}"], dtype=torch.float32)
        self.tree = cKDTree(self.nodes.numpy())
        settings = config["experiment"]
        points = target_sampler(settings["target_kind"])(
            np.random.default_rng(calibration_seed), CALIBRATION_POINTS, settings["data_noise"])
        self.scale = float(np.sqrt(np.mean(self.distance(points)**2)))
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Training calibration requires a positive finite nearest-node scale.")
        self.calls = 0
        self.receipt = {
            "bank_sha256": bank_sha, "selected_k": selected_k,
            "fit_lock_sha256": lock_sha,
            "coupling_audit_sha256": file_digest(COUPLING_AUDIT),
            "training_calibration_seed": calibration_seed, "training_calibration_points": CALIBRATION_POINTS,
            "training_rms_nearest_bank_distance": self.scale,
            "bank_float_dtype": "float32", **extra_receipt,
        }

    def distance(self, points):
        return self.tree.query(points, k=1)[0]

    def loss(self, generated, truth):
        self.calls += 1
        nearest = self.tree.query(generated.detach().numpy(), k=1)[1]
        # The chosen node is fixed within each backward pass. Distances retain gradients.
        distances = torch.linalg.vector_norm(generated - self.nodes[nearest], dim=1)
        truth_profile = torch.as_tensor(np.sort(self.distance(truth.numpy())), dtype=generated.dtype)
        return (distances.sort().values - truth_profile).abs().mean() / self.scale


def fit_arm(work, phase, name, config, profile, seed, updates, objective, strength=0.0, *, group=GROUP):
    settings = config["experiment"]
    path = work / "weights" / phase / name / f"seed{seed}.pt"
    metadata = path.with_suffix(".json")
    identity = {
        "config_sha256": config_hash(config), "seed": seed, "updates": updates, "group": group,
        "objective": objective, "width_strength": strength, "endpoint": OBJECTIVE,
        "support": profile.receipt if strength else None, "torch": torch.__version__,
    }
    if metadata.exists():
        receipt = read_config(metadata)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached fit does not match its receipt: {path}")
    else:
        profile.calls = 0
        penalty = (lambda pred, truth: strength * profile.loss(pred, truth)) if strength else None
        field, stats = fit(settings, SimpleNamespace(**OBJECTIVE, updates=updates), group, seed, objective,
                           torch.device("cpu"), endpoint_penalty=penalty)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.pt")
        torch.save(field.state_dict(), temporary)
        temporary.replace(path)
        receipt = {
            "identity": identity, "checkpoint_sha256": file_digest(path), "width_penalty_calls": profile.calls,
            "fit_seconds": stats["fit_seconds"],
        }
        write_json(metadata, receipt)
    record = {**receipt, "checkpoint": str(path.relative_to(work))}
    print(f"{phase}, {name}, seed {seed}: {updates} updates, {receipt['fit_seconds']:.2f}s", flush=True)
    return record


def cloud_pack(work, profile, settings, split, *, design=None):
    design = SPLITS[split] if design is None else design
    sampler = target_sampler(settings["target_kind"])
    source, target = [], []
    for number in range(design["clouds"]):
        seeds = np.random.SeedSequence([design["seed"], number]).spawn(2)
        source.append(np.random.default_rng(seeds[0]).standard_normal((design["points"], 2), dtype=np.float32))
        target.append(sampler(np.random.default_rng(seeds[1]), design["points"], settings["data_noise"]))
    source, target = np.stack(source), np.stack(target)
    angles = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(angles), np.sin(angles)))
    path = work / "clouds" / f"{split}.npz"
    write_arrays(path, source=source, target=target, directions=directions)
    pack = {"starts": torch.from_numpy(source.reshape(-1, 2)), "shape": source.shape,
            "directions": directions, "sw2_target": np.sort(target @ directions, axis=1),
            "surrogate_target": np.sort(profile.distance(target), axis=1)}
    if split == "audit":
        sigma, kind = settings["data_noise"], settings["target_kind"]
        pack["oracle_target"] = np.sort(np.stack([target_distance(row, kind) for row in target]) / sigma, axis=1)
        pack["sector_target"] = sector_mass(target, settings)
    return pack, file_digest(path)


def sector_mass(points, settings):
    """Mass in four angular bins per moon arc or each ring mode. Audit only."""
    regime = {"target_kind": settings["target_kind"], "sigma": settings["data_noise"]}
    return np.stack([np.bincount(distributions(row, regime, 4)[0], minlength=8) / len(row) for row in points])


def score(work, receipts, pack, profile, settings, solvers):
    by_fit = []
    for receipt in receipts:
        field = Velocity(settings["width"], settings["depth"]).eval()
        field.load_state_dict(torch.load(work / receipt["checkpoint"], weights_only=True, map_location="cpu"))
        solver_scores = {}
        for label, (method, steps) in solvers.items():
            samples = solve(field, pack["starts"], method, steps).reshape(pack["shape"])
            if not np.isfinite(samples).all():
                raise ValueError(f"Nonfinite {label} endpoints for {receipt['checkpoint']}")
            projected = np.sort(samples @ pack["directions"], axis=1)
            width = np.sort(profile.distance(samples), axis=1)
            stats = {
                "sw2": np.sqrt(np.mean((projected - pack["sw2_target"])**2, axis=(1, 2))),
                "surrogate_width_w1": np.mean(np.abs(width - pack["surrogate_target"]), axis=1),
            }
            if "oracle_target" in pack:
                distances = np.stack([target_distance(row, settings["target_kind"]) for row in samples])
                radius = np.sort(distances / settings["data_noise"], axis=1)
                stats["true_width_w1_sigma"] = np.mean(np.abs(radius - pack["oracle_target"]), axis=1)
                stats["true_tail_excess"] = np.mean(radius > 2, axis=1) - np.mean(pack["oracle_target"] > 2, axis=1)
                stats["true_angular_bin_mass_tv"] = 0.5 * np.abs(sector_mass(samples, settings) - pack["sector_target"]).sum(axis=1)
            solver_scores[label] = stats
        by_fit.append(solver_scores)
    return {label: {metric: np.stack([row[label][metric] for row in by_fit])
                    for metric in by_fit[0][label]} for label in solvers}


def choose(work, config, profile):
    settings = config["experiment"]
    pack, pack_sha = cloud_pack(work, profile, settings, "validation")
    development = {}
    for strength in STRENGTHS:
        fits = [fit_arm(work, "development", f"lambda_{strength:g}", config, profile,
                        seed, settings["updates"], "global", strength) for seed in DEV_SEEDS]
        evaluations = score(work, fits, pack, profile, settings, {"midpoint_2": SOLVERS["midpoint_2"]})["midpoint_2"]
        development[strength] = {
            "fits": fits, "mean": {key: float(value.mean()) for key, value in evaluations.items()},
            "by_seed_and_cloud": {key: value.tolist() for key, value in evaluations.items()},
        }
    cap = development[0.0]["mean"]["sw2"] * (1 + SW2_ALLOWANCE)
    eligible = [strength for strength, record in development.items() if record["mean"]["sw2"] <= cap]
    selected = min(eligible, key=lambda strength: (development[strength]["mean"]["surrogate_width_w1"], strength))
    lock = {"validation_cloud_pack_sha256": pack_sha, "sw2_limit": cap, "selected_strength": selected,
            "eligible": eligible, "development": {f"{strength:g}": results for strength, results in development.items()}}
    frozen_json(work / "strength_lock.json", lock)
    print(f"Locked width strength {selected:g}; eligible settings {eligible}.", flush=True)
    return lock


def audit_fits(work, config, profile, strength, *, replayed_counts=None):
    updates = config["experiment"]["updates"]
    fitted = {"global": [], "width": [], "velocity": []}
    for index, seed in enumerate(AUDIT_SEEDS):
        arms = ("global", "width", "velocity") if index % 2 == 0 else ("width", "global", "velocity")
        for arm in arms:
            if arm == "width" and strength == 0:
                continue
            objective = "velocity" if arm == "velocity" else "global"
            receipt = fit_arm(work, "audit", arm, config, profile, seed, updates, objective,
                              strength if arm == "width" else 0.0)
            fitted[arm].append(receipt)
    if strength == 0:
        fitted["width"] = fitted["global"]
    means = {arm: float(np.mean([row["fit_seconds"] for row in values])) for arm, values in fitted.items()}
    matched = replayed_counts
    if matched is None:
        matched = {arm: round(updates * means["width"] / means[arm] / 100) * 100
                   for arm in ("global", "velocity")}
    clock_lock = {"update_counts": matched, "from_short_fit_mean_seconds": means, "audit_scores_used": False}
    if replayed_counts is not None:
        clock_lock["replayed"] = True
    frozen_json(work / "timing_lock.json", clock_lock)
    for arm, count in matched.items():
        name = f"{arm}_time_matched"
        fitted[name] = fitted[arm] if count == updates else [
            fit_arm(work, "audit", name, config, profile, seed, count, arm) for seed in AUDIT_SEEDS]
    return fitted, clock_lock


def audit(work, config, profile, fitted):
    settings = config["experiment"]
    pack, pack_sha = cloud_pack(work, profile, settings, "audit")
    weights = bootstrap_weights(len(AUDIT_SEEDS), SPLITS["audit"]["clouds"], BOOTSTRAP_DRAWS,
                                np.random.default_rng(BOOTSTRAP_SEED))
    raw = {arm: score(work, fits, pack, profile, settings, SOLVERS) for arm, fits in fitted.items()}
    results = {
        arm: {solver: {metric: {**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                       for metric, matrix in values.items()} for solver, values in solvers.items()}
        for arm, solvers in raw.items()
    }
    contrasts = {
        f"width_minus_{arm}": {
            solver: {metric: summarize(matrix - solvers[solver][metric], weights)
                     for metric, matrix in primary.items()}
            for solver, primary in raw["width"].items()
        } for arm, solvers in raw.items() if arm != "width"
    }
    times = {arm: np.array([row["fit_seconds"] for row in fits]) for arm, fits in fitted.items()}
    time_contrasts = {}
    for arm, value in times.items():
        difference = times["width"] - value
        time_contrasts[arm] = {
            "mean_seconds": float(value.mean()),
            "width_minus_comparison_seconds": float(difference.mean()),
            "width_minus_comparison_ci95": np.quantile(weights[0] @ difference, [.025, .975]).tolist(),
        }
    common = min(receipt["identity"]["updates"] for receipts in fitted.values() for receipt in receipts)
    return {"fits": fitted, "fit_clocks": time_contrasts, "cloud_pack_sha256": pack_sha,
            "paired_training_stream_replay": {
                "common_updates": common, "sha256_by_seed": {
                    str(seed): pairing_digest(settings, seed, common) for seed in AUDIT_SEEDS}
            },
            "scores": results, "paired_contrasts": contrasts}


def read_budget_receipt(path, expected):
    archive = read_config(path)
    for field, value in expected.items():
        if field not in ("threads", "reproduce") and archive["protocol"].get(field) != value:
            raise ValueError(f"Archived protocol differs at {field}: {path}")
    timing = archive["timing_lock"]
    counts = timing["update_counts"]
    if (timing["audit_scores_used"] or set(counts) != {"global", "velocity"}
            or any(type(count) is not int or count < 1 for count in counts.values())):
        raise ValueError(f"Invalid frozen training budgets: {path}")
    return counts, archive["strength_lock"]["selected_strength"]


def run(args):
    torch.set_num_threads(args.threads)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    profile = WidthProfile(config)
    protocol = {
        "regime": REGIME, "config_sha256": config_hash(config), "group": GROUP,
        "primary": "Selected width penalty minus global-only endpoint training after 6500 updates with one midpoint step.",
        "strengths": list(STRENGTHS), "development_fit_seeds": list(DEV_SEEDS), "audit_fit_seeds": list(AUDIT_SEEDS),
        "clouds": SPLITS, "endpoint_objective": OBJECTIVE, "support": profile.receipt,
        "penalty": "Sorted nearest-bank distances W1 divided by the training RMS bank distance. "
                   "Add to the same generated Euler endpoints and target minibatch as the projected loss.",
        "selection": "Minimize mean validation surrogate W1 at midpoint2 subject to mean validation SW2 no more than "
                     "5% above strength zero. Smaller strengths win ties. Training and selection use bank distances.",
        "clock_rule": "Round standard updates times mean width/standard short CPU fit time to the nearest 100. "
                      "Use the archived training setup and repeat the full cosine schedule at the new count.",
        "audit_solvers": {name: list(recipe) for name, recipe in SOLVERS.items()},
        "audit_oracle_metrics": "Analytic width W1/sigma, excess fraction beyond 2 sigma, and angular bin mass TV.",
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "scope": "Pointwise crossed paired seed/cloud"},
        "threads": args.threads, "reproduce": f"python synthetic_width_repair.py --threads {args.threads}",
    }
    replayed_counts = None
    if args.budget_receipt is not None:
        replayed_counts, archived_strength = read_budget_receipt(args.budget_receipt, protocol)
        protocol["archived_budgets"] = {
            "receipt_sha256": file_digest(args.budget_receipt),
            "update_counts": replayed_counts,
            "selected_strength": archived_strength,
        }
    frozen_json(args.work / "protocol.json", protocol)
    chosen = choose(args.work, config, profile)
    selected = chosen["selected_strength"]
    if replayed_counts is not None and selected != archived_strength:
        raise ValueError(f"Recomputed width strength {selected:g} differs from the archived {archived_strength:g}.")
    fitted, clock = audit_fits(args.work, config, profile, selected, replayed_counts=replayed_counts)
    result = audit(args.work, config, profile, fitted)
    write_json(args.output, {"protocol": protocol, "strength_lock": chosen, "timing_lock": clock, "audit": result,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_repair")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--budget-receipt", type=Path, help="Reuse published long fit counts and regenerate width selection.")
    options = parser.parse_args()
    if options.budget_receipt is not None and options.budget_receipt.resolve() == options.output.resolve():
        parser.error("Choose a separate --output when replaying an archived budget.")
    run(options)
