"""Test width and coverage penalties trained on the evaluated one-step midpoint rollout."""

import argparse
import math
import os
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from course_moon_coverage import (
    GATES,
    MASS,
    MIDPOINT,
    PROJECTION,
    WIDTH,
    Coverage,
    evaluate,
    mean_seconds,
    report_scores,
)
from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs, target_sampler
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json
from synthetic_width_repair import REGIME, WidthProfile, cloud_pack
from train import configure_device, synchronize


DEV = (3323, 3329, 3331)
DEV_TIMING = (3343, 3347, 3359)
AUDIT_TIMING = (3371, 3373, 3389)
AUDIT = (3391, 3407, 3413, 3433, 3449, 3457, 3461, 3463)
CLOUDS = {"validation": {"seed": 3100873, "clouds": 8, "points": 1024},
          "audit": {"seed": 3100879, "clouds": 16, "points": 2048}}
REFERENCE_SEED = 3100883
REFERENCE_POINTS = 16384
BOOTSTRAP_SEED, DRAWS = 3100891, 10000

CONTROLS = {"velocity": (0., 0., "velocity"), "mixed_euler_width": (.02, 0., "mixed_euler")}
CANDIDATES = {
    f"midpoint_width_{width:g}_coverage_{coverage:g}": (width, coverage, "midpoint")
    for width in (.02, .04) for coverage in (0., .25, 1.)
}
OPTIONS = {**CONTROLS, **CANDIDATES}
REPRESENTATIVES = ("velocity", "mixed_euler_width", "midpoint_width_0.02_coverage_0",
                   "midpoint_width_0.02_coverage_0.25")


def midpoint_endpoint(model, start, _budget):
    middle = start + .5 * model.at(0., start)
    return start + model.at(.5, middle)


def zero_coverage(option):
    return f"midpoint_width_{OPTIONS[option][0]:g}_coverage_0"


def timing_recipe(option):
    width, coverage, integrator = OPTIONS[option]
    return integrator, bool(coverage)


def rotated(names, offset):
    values = tuple(names)
    i = offset % len(values)
    return (*values[i:], *values[:i])


class Study:
    def __init__(self, work, config, profile, device):
        self.work = work
        self.config = config
        self.settings = config["experiment"]
        self.profile = profile
        self.device = device
        gpu = torch.cuda.get_device_name(device)
        if ("RTX A6000" not in gpu or "cxl" in platform.node().lower()
                or os.environ.get("SLURM_JOB_PARTITION") != "a6000"):
            raise ValueError(f"Use the a6000 Slurm partition with an RTX A6000. Found {gpu}.")
        self.gpu = gpu
        self.code_sha256 = file_digest(Path(__file__))
        self.standard = self.settings["updates"]
        self.coverage = Coverage(profile, self.settings, device)
        sampler = target_sampler(self.settings["target_kind"])
        target = sampler(np.random.default_rng(REFERENCE_SEED), REFERENCE_POINTS, self.settings["data_noise"])
        with torch.no_grad():
            self.coverage.reference = self.coverage.features(torch.as_tensor(target, dtype=torch.float32, device=device))

    def fit(self, stage, option, seed, updates):
        width, coverage, integrator = OPTIONS[option]
        path = self.work / "weights" / stage / option / f"seed{seed}.pt"
        meta = path.with_suffix(".json")
        identity = {"option": option, "seed": seed, "updates": updates, "group": GROUP,
                    "config_sha256": config_hash(self.config), "protocol_sha256": file_digest(self.work / "protocol.json"),
                    "driver_sha256": self.code_sha256, "gpu": self.gpu, "torch": str(torch.__version__)}
        if meta.is_file() and path.is_file():
            receipt = read_config(meta)
            if receipt["identity"] != identity or receipt["checkpoint_sha256"] != file_digest(path):
                raise ValueError(f"Conflicting fit receipt for {path}.")
            return receipt

        def penalty(generated, truth):
            points = torch.cat((generated.detach(), truth)).cpu().numpy()
            distances, nearest = self.profile.tree.query(points, k=1)
            count = len(generated)
            nodes = torch.as_tensor(self.profile.nodes.numpy()[nearest[:count]], dtype=generated.dtype,
                                    device=self.device)
            radii = torch.linalg.vector_norm(generated - nodes, dim=1).sort().values
            target = torch.as_tensor(np.sort(distances[count:]), dtype=generated.dtype, device=self.device)
            width_loss = (radii - target).abs().mean() / self.profile.scale
            loss = width * width_loss
            return loss + coverage * self.coverage.loss(generated) if coverage else loss

        synchronize(self.device)
        model, stats = fit(self.settings, SimpleNamespace(**OBJECTIVE, updates=updates), GROUP, seed,
                           "global" if width else "velocity", self.device, endpoint_penalty=penalty if width else None,
                           endpoint_rollout=midpoint_endpoint if integrator == "midpoint" else None)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.pt")
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, temporary)
        temporary.replace(path)
        receipt = {"identity": identity, "fit_seconds": stats["fit_seconds"],
                   "checkpoint": str(path.relative_to(self.work)), "checkpoint_sha256": file_digest(path),
                   "node": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
        write_json(meta, receipt)
        print(f"{stage}: {option}, seed {seed}, {updates} updates in {receipt['fit_seconds']:.2f}s.", flush=True)
        return receipt

    def prepare_clouds(self, split):
        _, digest = cloud_pack(self.work, self.profile, self.settings, split, design=CLOUDS[split])
        return digest

    def development(self, index):
        seed, timing_seed = DEV[index], DEV_TIMING[index]
        self.fit("warmup", "velocity", timing_seed, 300)
        timing = {option: self.fit("development_timing", option, timing_seed, self.standard)
                  for option in rotated(REPRESENTATIVES, index)}
        seconds = {timing_recipe(option): receipt["fit_seconds"] for option, receipt in timing.items()}
        target = seconds[("midpoint", True)]
        counts = {option: scaled_updates(self.standard, target, seconds[timing_recipe(option)]) for option in OPTIONS}
        frozen_json(self.work / "development_clocks" / f"seed{seed}.json",
                    {"timing_receipts": timing, "target_seconds": target, "updates": counts})
        for option in rotated(OPTIONS, 3 * index):
            self.fit("development", option, seed, counts[option])

    def select(self):
        validation_sha256 = self.prepare_clouds("validation")
        fits = {option: [read_config(self.work / "weights/development" / option / f"seed{seed}.json") for seed in DEV]
                for option in OPTIONS}
        clocks = [read_config(self.work / "development_clocks" / f"seed{seed}.json") for seed in DEV]
        for option, rows in fits.items():
            if any(row["identity"]["updates"] != clock["updates"][option]
                   for row, clock in zip(rows, clocks, strict=True)):
                raise ValueError(f"Development fits disagree with the frozen budgets for {option}.")
        scores = {}
        for option, rows in fits.items():
            values = evaluate(self.work, rows, self.settings, "validation", MIDPOINT)["midpoint_2"]
            scores[option] = {metric: float(matrix.mean()) for metric, matrix in values.items()}
        violations = {option: violation_scores(scores[option], scores["velocity"], scores["mixed_euler_width"])
                      for option in CANDIDATES}
        totals = {option: sum(values.values()) for option, values in violations.items()}
        selected = min(CANDIDATES, key=lambda name: (totals[name], scores[name][MASS], scores[name][WIDTH], name))
        eligible = [name for name, violation in totals.items() if violation == 0.]
        lock = {"validation_sha256": validation_sha256, "validation_scores": scores, "eligible": eligible,
                "selected": selected, "fallback_used": not eligible, "normalized_violations": violations,
                "development_clocks": clocks, "validation_mean_fit_seconds": mean_seconds(fits),
                "validation_fits": fits}
        frozen_json(self.work / "selection.json", lock)
        print(f"Development locked {selected}; {len(eligible)} of {len(CANDIDATES)} cleared all gates.", flush=True)
        return lock

    def cohort(self, stage, counts, seeds):
        fits = {option: [] for option in counts}
        for index, seed in enumerate(seeds):
            for option in rotated(counts, index):
                fits[option].append(self.fit(stage, option, seed, counts[option]))
        return fits

    def confirm(self):
        selection = self.select()
        selected = selection["selected"]
        names = [selected, *CONTROLS]
        if OPTIONS[selected][1] > 0.:
            names.append(zero_coverage(selected))
        self.fit("warmup", "velocity", AUDIT_TIMING[0], 300)
        calibration = self.cohort("audit_timing", dict.fromkeys(names, self.standard), AUDIT_TIMING)
        cal_seconds = mean_seconds(calibration)
        counts = {name: scaled_updates(self.standard, cal_seconds[selected], cal_seconds[name]) for name in names}
        timing = {"updates": counts, "mean_seconds": cal_seconds, "fits": calibration}
        frozen_json(self.work / "timing.json", timing)

        fits = self.cohort("audit", counts, AUDIT)
        fit_seconds = mean_seconds(fits)
        match = {name: fit_seconds[name] / fit_seconds[selected] - 1 for name in names if name != selected}
        audit_sha256 = self.prepare_clouds("audit")
        raw = {name: evaluate(self.work, rows, self.settings, "audit", MIDPOINT) for name, rows in fits.items()}
        weights = bootstrap_weights(len(AUDIT), CLOUDS["audit"]["clouds"], DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
        scores = report_scores(raw, [(selected, name) for name in names if name != selected], weights)
        treatment = raw[selected]["midpoint_2"]
        velocity = raw["velocity"]["midpoint_2"]
        relative_width = summarize(treatment[WIDTH] - (1. - GATES["relative_width_gain"]) * velocity[WIDTH], weights)
        gates = audit_gates(scores["paired_contrasts"], selected, match, relative_width)
        write_json(self.work / "result.json", {"protocol": read_config(self.work / "protocol.json"),
                                               "selection": selection, "timing": timing, "fits": fits,
                                               "wall_seconds": fit_seconds, "relative_wall": match,
                                               "audit_sha256": audit_sha256, "criteria": gates,
                                               "width_above_minimum_relative_gain": relative_width, **scores})
        print(f"Held-out criteria: {gates}.", flush=True)


def scaled_updates(standard, target_seconds, observed_seconds):
    return max(100, round(standard * target_seconds / observed_seconds / 100) * 100)


def violation_scores(candidate, velocity, reference):
    limits = {
        "velocity_width_gain": (WIDTH, velocity[WIDTH] * (1. - GATES["relative_width_gain"]), velocity),
        "velocity_projection": (PROJECTION, velocity[PROJECTION], velocity),
        "velocity_angular": (MASS, velocity[MASS] + GATES["mass_slack_vs_velocity"], velocity),
        "mixed_euler_angular_gain": (MASS, reference[MASS] - GATES["minimum_validation_mass_gain_vs_width"], reference),
        "mixed_euler_width": (WIDTH, reference[WIDTH] + GATES["width_slack_vs_width"], reference),
    }
    return {name: max(0., (candidate[metric] - limit) / base[metric]) for name, (metric, limit, base) in limits.items()}


def audit_gates(contrasts, selected, relative_wall, relative_width):
    velocity, mixed = (contrasts[f"{selected}_minus_{name}"]["midpoint_2"] for name in CONTROLS)
    gates = {
        "time_match": all(abs(value) <= GATES["fit_wall_relative_difference"] for value in relative_wall.values()),
        "width_gain_vs_velocity": relative_width["ci95"][1] <= 0.,
        "projection_no_harm_vs_velocity": velocity[PROJECTION]["ci95"][1] <= 0.,
        "mass_noninferiority_vs_velocity": velocity[MASS]["ci95"][1] <= GATES["mass_slack_vs_velocity"],
        "mass_gain_vs_mixed_euler_width": mixed[MASS]["ci95"][1] < 0.,
        "width_noninferiority_vs_mixed_euler_width": mixed[WIDTH]["ci95"][1] <= GATES["width_slack_vs_width"],
    }
    midpoint_only = zero_coverage(selected)
    if selected != midpoint_only:
        midpoint = contrasts[f"{selected}_minus_{midpoint_only}"]["midpoint_2"]
        gates["mass_gain_vs_midpoint_width_only"] = midpoint[MASS]["ci95"][1] < 0.
        gates["width_noninferiority_vs_midpoint_width_only"] = midpoint[WIDTH]["ci95"][1] <= GATES["width_slack_vs_width"]
    return gates


def make_protocol(config, profile):
    return {"regime": REGIME, "config_sha256": config_hash(config), "group": GROUP, "objective": OBJECTIVE,
            "development_seeds": list(DEV), "development_timing_seeds": list(DEV_TIMING),
            "audit_seeds": list(AUDIT), "audit_timing_seeds": list(AUDIT_TIMING), "clouds": CLOUDS,
            "options_width_coverage_training_integrator": {name: list(values) for name, values in OPTIONS.items()},
            "coverage": {"reference_seed": REFERENCE_SEED, "reference_points": REFERENCE_POINTS,
                         "cdf_knots": 15, "cdf_bandwidth": .035, "branch_temperature_in_bank_rms": 2},
            "support": profile.receipt, "gates": GATES, "primary_solver": "midpoint_2",
            "selection": "Choose passing midpoint candidates by angular TV, then width, then name. If none pass, "
                         "minimize total normalized gate violations first and retain the fallback designation.",
            "training": "Project and penalize the actual one-step midpoint endpoints for midpoint arms. The mixed "
                        "Euler comparator preserves the existing 1/2/4-call training cycle. All arms share fit seeds, "
                        "batch streams, evaluation starts and target clouds within a phase.",
            "timing": "Each development worker independently calibrates its four representatives on a distinct seed. "
                      "Match to its midpoint coverage arm. Confirmation uses a separate three-seed calibration, "
                      "matched to the selected arm. Round update budgets to the nearest 100 and retrain from scratch.",
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": DRAWS,
            "driver_sha256": file_digest(Path(__file__)), "trainer_sha256": file_digest(ROOT / "joint_rollout.py"),
            "metric_and_coverage_sha256": file_digest(ROOT / "course_moon_coverage.py")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "development", "confirm"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--seed-index", type=int, choices=range(len(DEV)))
    args = parser.parse_args()
    if args.phase == "development" and args.seed_index is None:
        parser.error("development requires --seed-index")
    torch.set_num_threads(1)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    profile = WidthProfile(config)
    protocol = make_protocol(config, profile)
    path = args.work / "protocol.json"
    if args.phase == "freeze":
        frozen_json(path, protocol)
        return
    frozen = read_config(path)
    scale = "training_rms_nearest_bank_distance"
    if not math.isclose(profile.scale, frozen["support"][scale], rel_tol=1e-12):
        raise ValueError("The training support scale changed.")
    profile.scale = protocol["support"][scale] = frozen["support"][scale]
    if frozen != protocol:
        raise ValueError("Freeze the unchanged protocol before launching training.")
    device = configure_device("cuda")
    study = Study(args.work, config, profile, device)
    if args.phase == "development":
        study.development(args.seed_index)
    else:
        study.confirm()


if __name__ == "__main__":
    main()
