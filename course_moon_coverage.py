"""Tune width and branch-conditional coverage on validation clouds, then confirm on fresh moons."""

import argparse
import math
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import wasserstein_distance

from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_conditional import support_coordinates
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs, target_sampler
from synthetic_angular_transport import ordered_paths, Support
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json
from synthetic_width_repair import REGIME, SOLVERS, WidthProfile, cloud_pack
from synthetic_width_transfer import report_scores
from train import Velocity, configure_device, solve, synchronize


DEV = (3203, 3209, 3217)
TIMING = (3221, 3229, 3233)
AUDIT = (3251, 3253, 3257, 3259, 3271, 3299, 3301, 3307)
CLOUDS = {"validation": {"seed": 3100661, "clouds": 8, "points": 1024},
          "audit": {"seed": 3100663, "clouds": 16, "points": 2048}}
REFERENCE_SEED = 3100691
REFERENCE_POINTS = 16384
BOOTSTRAP_SEED = 3100693
DRAWS = 10000
MIDPOINT = {"midpoint_2": SOLVERS["midpoint_2"]}
WIDTH = "true_width_w1_sigma"
MASS = "true_angular_bin_mass_tv"
PROJECTION = "sw2"
GATES = {"relative_width_gain": .10, "mass_slack_vs_velocity": .005,
         "minimum_validation_mass_gain_vs_width": .003, "width_slack_vs_width": .10,
         "fit_wall_relative_difference": .05}
CONTROLS = {"velocity": (0., 0.), "width_reference": (.02, 0.)}
CANDIDATES = {f"width_{width:g}_mass_{mass:g}": (width, mass)
              for width in (.01, .02, .04) for mass in (.25, 1., 3.)}
OPTIONS = {**CONTROLS, **CANDIDATES}


class Coverage:
    def __init__(self, profile, settings, device):
        paths, self.graph = ordered_paths(profile)
        support = Support(paths)
        self.segments = [(int(lo), int(hi)) for lo, hi in zip(support.offsets[:-1], support.offsets[1:], strict=True)]
        self.starts = torch.as_tensor(support.start, dtype=torch.float32, device=device)
        self.axes = torch.as_tensor(support.unit, dtype=torch.float32, device=device)
        self.lengths = torch.as_tensor(support.length, dtype=torch.float32, device=device)
        self.offsets = torch.as_tensor(support.arc_start, dtype=torch.float32, device=device)
        self.total = [float(row[-1]) for row in support.bases]
        self.knots = torch.arange(1, 16, device=device) / 16
        self.temperature = 2 * profile.scale
        real = target_sampler(settings["target_kind"])(np.random.default_rng(REFERENCE_SEED), REFERENCE_POINTS,
                                                        settings["data_noise"])
        with torch.no_grad():
            self.reference = self.features(torch.as_tensor(real, dtype=torch.float32, device=device))

    def features(self, points):
        displacement = points[:, None] - self.starts
        along = ((displacement * self.axes).sum(dim=-1)).clamp_min(0).minimum(self.lengths)
        distances = (displacement - along[..., None] * self.axes).square().sum(dim=-1)
        nearest, progress = [], []
        for i, (lo, hi) in enumerate(self.segments):
            distance, index = distances[:, lo:hi].min(dim=1)
            nearest.append(distance)
            coordinate = along.gather(1, (lo + index)[:, None])[:, 0] + self.offsets[lo + index]
            progress.append(coordinate / self.total[i])
        membership = (-torch.stack(nearest, dim=1) / (2 * self.temperature**2)).softmax(dim=1)
        cdf = ((self.knots - torch.stack(progress, dim=1)[..., None]) / .035).sigmoid()
        mass = membership.mean(dim=0)
        conditionals = (cdf * membership[..., None]).mean(dim=0) / mass[:, None].clamp_min(1e-6)
        return mass, conditionals

    def loss(self, points):
        mass, cdf = self.features(points)
        reference_mass, reference_cdf = self.reference
        return (mass - reference_mass).abs().sum() / 2 + (cdf - reference_cdf).abs().mean()


def fit_model(work, stage, name, seed, updates, config, profile, coverage, device, environment):
    width, mass = OPTIONS[name]
    path = work / "weights" / stage / name / f"seed{seed}.pt"
    metadata = path.with_suffix(".json")
    identity = {"option": name, "seed": seed, "updates": updates, "config_sha256": config_hash(config),
                "environment": environment}
    if metadata.is_file():
        receipt = read_config(metadata)
        if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Fit receipt differs at {metadata}.")
        return receipt

    def penalty(generated, truth):
        # Preserve the exact bank distance used by the width-only control. Neighbor choice is detached.
        points = torch.cat((generated.detach(), truth)).cpu().numpy()
        distances, nearest = profile.tree.query(points, k=1)
        count = len(generated)
        nodes = torch.as_tensor(profile.nodes.numpy()[nearest[:count]], dtype=generated.dtype, device=device)
        radii = torch.linalg.vector_norm(generated - nodes, dim=1).sort().values
        target = torch.as_tensor(np.sort(distances[count:]), dtype=generated.dtype, device=device)
        width_loss = (radii - target).abs().mean() / profile.scale
        if mass:
            return width * width_loss + mass * coverage.loss(generated)
        return width * width_loss

    synchronize(device)
    model, stats = fit(config["experiment"], SimpleNamespace(**OBJECTIVE, updates=updates), GROUP, seed,
                       "global" if width else "velocity", device, endpoint_penalty=penalty if width else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save({key: tensor.cpu() for key, tensor in model.state_dict().items()}, temporary)
    temporary.replace(path)
    receipt = {"identity": identity, "fit_seconds": stats["fit_seconds"], "checkpoint": str(path.relative_to(work)),
               "checkpoint_sha256": file_digest(path)}
    write_json(metadata, receipt)
    print(f"{stage} {name} seed {seed}, {updates} updates in {stats['fit_seconds']:.2f}s", flush=True)
    return receipt


def evaluate(work, fits, settings, split, solvers):
    with np.load(work / "clouds" / f"{split}.npz", allow_pickle=False) as archive:
        source, real, directions = (archive[key] for key in ("source", "target", "directions"))
    coordinates = [support_coordinates(cloud, "moons", settings["data_noise"], 4)[:2] for cloud in real]
    target_projection = np.sort(real @ directions, axis=1)
    starts = torch.from_numpy(source.reshape(-1, 2))
    local_metrics = (WIDTH, MASS, "branch_mass_tv", "conditional_width_w1_sigma", "empty_sector_count")
    data = {label: {metric: [] for metric in (PROJECTION, *local_metrics)} for label in solvers}
    for receipt in fits:
        path = work / receipt["checkpoint"]
        if file_digest(path) != receipt["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint at {path}.")
        field = Velocity(settings["width"], settings["depth"]).eval()
        field.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        for label, (method, steps) in solvers.items():
            samples = solve(field, starts, method, steps).reshape(source.shape)
            projected = np.sort(samples @ directions, axis=1)
            data[label][PROJECTION].append(np.sqrt(np.mean((projected - target_projection)**2, axis=(1, 2))))
            by_cloud = []
            for cloud, (real_sector, real_radius) in zip(samples, coordinates, strict=True):
                sector, radius = support_coordinates(cloud, "moons", settings["data_noise"], 4)[:2]
                counts = np.bincount(sector, minlength=8) - np.bincount(real_sector, minlength=8)
                present = np.intersect1d(sector, real_sector)
                per_bin = [wasserstein_distance(radius[sector == k], real_radius[real_sector == k]) for k in present]
                if not per_bin:
                    raise ValueError("The two clouds have no sector in common.")
                by_cloud.append((wasserstein_distance(radius, real_radius), np.abs(counts).sum() / (2 * len(cloud)),
                                 np.abs(counts.reshape(2, 4).sum(axis=1)).sum() / (2 * len(cloud)),
                                 np.mean(per_bin), 8 - len(present)))
            for metric, values in zip(local_metrics, np.asarray(by_cloud).T, strict=True):
                data[label][metric].append(values)
    return {label: {metric: np.stack(values) for metric, values in metrics.items()} for label, metrics in data.items()}


def select(work, config, profile):
    settings = config["experiment"]
    _, digest = cloud_pack(work, profile, settings, "validation", design=CLOUDS["validation"])
    scores = {}
    for name in OPTIONS:
        fits = [read_config(work / "weights/development" / name / f"seed{seed}.json") for seed in DEV]
        values = evaluate(work, fits, settings, "validation", MIDPOINT)["midpoint_2"]
        scores[name] = {metric: float(matrix.mean()) for metric, matrix in values.items()}
    velocity, width = (scores[name] for name in CONTROLS)
    def violations(value):
        return [max(0., (value[WIDTH] - velocity[WIDTH] * (1 - GATES["relative_width_gain"])) / velocity[WIDTH]),
                max(0., (value[PROJECTION] - velocity[PROJECTION]) / velocity[PROJECTION]),
                max(0., (value[MASS] - velocity[MASS] - GATES["mass_slack_vs_velocity"]) / velocity[MASS]),
                max(0., (value[MASS] - width[MASS] + GATES["minimum_validation_mass_gain_vs_width"]) / width[MASS]),
                max(0., (value[WIDTH] - width[WIDTH] - GATES["width_slack_vs_width"]) / width[WIDTH])]
    candidates = {name: sum(violations(scores[name])) for name in CANDIDATES}
    eligible = [name for name, violation in candidates.items() if violation == 0.]
    chosen = min(candidates, key=lambda name: (candidates[name], scores[name][MASS], scores[name][WIDTH], name))
    lock = {"validation_sha256": digest, "selected": chosen, "eligible": eligible, "validation_scores": scores,
            "normalized_constraint_violations": candidates}
    frozen_json(work / "selection.json", lock)
    print(f"Selection fixed at {chosen}. {len(eligible)} candidates passed all validation gates.", flush=True)
    return lock


def fit_cohort(work, stage, arms, seeds, config, profile, coverage, device, environment):
    fits = {name: [] for name in arms}
    for i, seed in enumerate(seeds):
        order = tuple(arms)
        rotation = i % len(order)
        for name in (*order[rotation:], *order[:rotation]):
            fits[name].append(fit_model(work, stage, name, seed, arms[name], config, profile, coverage,
                                        device, environment))
    return fits


def mean_seconds(fits):
    return {name: float(np.mean([entry["fit_seconds"] for entry in rows])) for name, rows in fits.items()}


def confirm(work, config, profile, coverage, device, environment):
    choice = select(work, config, profile)
    chosen = choice["selected"]
    settings = config["experiment"]
    standard = settings["updates"]
    names = (chosen, *CONTROLS)
    calibration = fit_cohort(work, "timing", dict.fromkeys(names, standard), TIMING,
                             config, profile, coverage, device, environment)
    calibration_wall = mean_seconds(calibration)
    updates = {name: round(standard * calibration_wall[chosen] / calibration_wall[name] / 100) * 100
               for name in names}
    frozen_json(work / "timing.json", {"updates": updates, "fit_receipts": calibration, "seconds": calibration_wall})
    fits = fit_cohort(work, "audit", updates, AUDIT, config, profile, coverage, device, environment)
    seconds = mean_seconds(fits)
    relative_wall = {name: seconds[chosen] / seconds[name] - 1 for name in CONTROLS}
    _, digest = cloud_pack(work, profile, settings, "audit", design=CLOUDS["audit"])
    raw = {name: evaluate(work, fit_rows, settings, "audit", SOLVERS) for name, fit_rows in fits.items()}
    weights = bootstrap_weights(len(AUDIT), CLOUDS["audit"]["clouds"], DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    scores = report_scores(raw, [(chosen, name) for name in CONTROLS], weights)
    paired = scores["paired_contrasts"]
    vs_velocity, vs_width = [paired[f"{chosen}_minus_{name}"]["midpoint_2"] for name in CONTROLS]
    def upper(contrast, metric):
        return contrast[metric]["ci95"][1]

    velocity_width = float(raw["velocity"]["midpoint_2"][WIDTH].mean())
    gates = {
        "time_match": all(abs(value) <= GATES["fit_wall_relative_difference"] for value in relative_wall.values()),
        "width_gain_vs_velocity": upper(vs_velocity, WIDTH) < 0 and
            vs_velocity[WIDTH]["mean"] <= -GATES["relative_width_gain"] * velocity_width,
        "projection_no_harm_vs_velocity": upper(vs_velocity, PROJECTION) <= 0,
        "mass_noninferiority_vs_velocity": upper(vs_velocity, MASS) <= GATES["mass_slack_vs_velocity"],
        "mass_gain_vs_width": upper(vs_width, MASS) < 0,
        "width_noninferiority_vs_width": upper(vs_width, WIDTH) <= GATES["width_slack_vs_width"],
    }
    write_json(work / "result.json", {"protocol": read_config(work / "protocol.json"), "selection": choice,
                                     "timing": read_config(work / "timing.json"), "fits": fits, "audit_sha256": digest,
                                     "wall_seconds": seconds, "relative_wall": relative_wall, "criteria": gates, **scores})
    print(f"Test criteria: {gates}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "development", "confirm"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--seed-index", type=int, choices=range(len(DEV)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    profile = WidthProfile(config)
    settings = config["experiment"]
    protocol = {"regime": REGIME, "config_sha256": config_hash(config), "development_seeds": list(DEV),
                "timing_seeds": list(TIMING), "audit_seeds": list(AUDIT), "clouds": CLOUDS, "objective": OBJECTIVE,
                "options_width_and_coverage": {name: list(values) for name, values in OPTIONS.items()},
                "coverage": {"reference_seed": REFERENCE_SEED, "reference_points": REFERENCE_POINTS,
                             "cdf_knots": 15, "cdf_bandwidth": .035, "branch_temperature_in_bank_rms": 2},
                "support": profile.receipt, "gates": GATES, "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_draws": DRAWS, "primary_solver": "midpoint_2",
                "selection": "Minimize observed real angular-bin TV subject to all validation gates; if none pass, "
                "minimize normalized violations, then angular TV and width. Exact geometry is used to score only."}
    if args.phase == "freeze":
        frozen_json(args.work / "protocol.json", protocol)
        return
    recorded = read_config(args.work / "protocol.json")
    scale_key = "training_rms_nearest_bank_distance"
    frozen_scale = recorded["support"][scale_key]
    if not math.isclose(frozen_scale, profile.scale, rel_tol=1e-12):
        raise ValueError("Training support scale differs from the frozen value.")
    protocol["support"][scale_key] = profile.scale = frozen_scale
    if recorded != protocol:
        raise ValueError("Freeze this study protocol before fitting.")
    if args.phase == "development" and args.seed_index is None:
        parser.error("--seed-index is required for development.")
    device = configure_device("cuda")
    name = torch.cuda.get_device_name(device)
    if "RTX A6000" not in name or "cxl" in platform.node().lower():
        raise ValueError(f"This study requires RTX A6000. Found {name}.")
    environment = {"gpu": name, "node": platform.node(), "job": os.environ.get("SLURM_JOB_ID"),
                   "torch": str(torch.__version__), "driver_sha256": file_digest(Path(__file__))}
    coverage = Coverage(profile, settings, device)
    if args.phase == "development":
        fit_cohort(args.work, "development", dict.fromkeys(OPTIONS, settings["updates"]), (DEV[args.seed_index],),
                   config, profile, coverage, device, environment)
    else:
        confirm(args.work, config, profile, coverage, device, environment)


if __name__ == "__main__":
    main()
