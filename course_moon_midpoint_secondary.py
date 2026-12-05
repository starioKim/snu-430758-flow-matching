"""Confirm the frozen width-retaining alternative to the primary midpoint recipe."""

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from course_moon_coverage import GATES, MASS, MIDPOINT, WIDTH, evaluate
from course_moon_midpoint import AUDIT, AUDIT_TIMING, BOOTSTRAP_SEED, CLOUDS, DRAWS, OPTIONS, Study
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import REGIME, WidthProfile
from train import configure_device


FIXED_WIDTH = .04
MINIMUM_ANGULAR_GAIN = .003
WIDTH_MARGIN = .10


def lock_secondary(primary, work):
    source = primary / "selection.json"
    validation = read_config(source)
    primary_protocol = read_config(primary / "protocol.json")
    selected_width_only = f"midpoint_width_{FIXED_WIDTH:g}_coverage_0"
    reference = validation["validation_scores"][selected_width_only]
    candidates = {}
    for option in validation["eligible"]:
        width, coverage, _ = OPTIONS[option]
        if width != FIXED_WIDTH or coverage == 0.:
            continue
        values = validation["validation_scores"][option]
        width_delta = values[WIDTH] - reference[WIDTH]
        angular_delta = values[MASS] - reference[MASS]
        candidates[option] = {
            "angular_tv": values[MASS], "angular_change": angular_delta, "width_change": width_delta,
            "passes": abs(width_delta) <= WIDTH_MARGIN and angular_delta <= -MINIMUM_ANGULAR_GAIN,
        }
    eligible = [name for name, row in candidates.items() if row["passes"]]
    if not eligible:
        raise ValueError("No candidate passed the frozen secondary retention rule.")
    selected = min(eligible, key=lambda name: (candidates[name]["angular_tv"], abs(candidates[name]["width_change"]), name))
    if (primary_protocol["audit_seeds"] != list(AUDIT) or primary_protocol["clouds"] != CLOUDS
            or primary_protocol["driver_sha256"] != file_digest(ROOT / "course_moon_midpoint.py")):
        raise ValueError("The primary frozen design does not match the same-cloud secondary comparison.")
    lock = {
        "source_validation_sha256": file_digest(source), "source_protocol_sha256": file_digest(primary / "protocol.json"),
        "secondary_driver_sha256": file_digest(Path(__file__)), "primary_selected": validation["selected"],
        "rule": "Among .04-width candidates that passed all primary validation gates, require absolute width change "
                "at most .10 and angular TV improvement at least .003 against same-width midpoint-only. "
                "Choose lowest angular TV, then smaller absolute width change, then option name.",
        "selected": selected, "same_width_reference": selected_width_only, "eligible": eligible, "candidates": candidates,
        "width_equivalence_margin": WIDTH_MARGIN, "minimum_angular_gain": MINIMUM_ANGULAR_GAIN,
        "training_updates": 6500, "audit_seeds": list(AUDIT), "clouds": CLOUDS,
        "fit_matching": "Secondary uses the same updates as the primary selected arm. Observed time compared with "
                        "controls on the other Slurm allocation.",
    }
    frozen_json(work / "protocol.json", lock)
    return lock


def analyze(primary, work, settings, lock):
    source = primary / "result.json"
    result = read_config(source)
    if (result["selection"]["selected"] != lock["primary_selected"]
            or result["timing"]["updates"][lock["primary_selected"]] != lock["training_updates"]
            or result["protocol"]["audit_seeds"] != list(AUDIT)
            or result["protocol"]["clouds"] != CLOUDS):
        raise ValueError("Main audit no longer matches the frozen replication design.")
    audit_cloud = primary / "clouds/audit.npz"
    if result["audit_sha256"] != file_digest(audit_cloud):
        raise ValueError("The primary audit cloud archive changed.")
    local_cloud = work / "clouds/audit.npz"
    local_cloud.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(audit_cloud, local_cloud)
    if file_digest(local_cloud) != result["audit_sha256"]:
        raise ValueError("The local audit cloud archive did not replay exactly.")

    selected = lock["selected"]
    fit_rows = [read_config(work / "weights/audit" / selected / f"seed{seed}.json") for seed in AUDIT]
    if any(row["identity"]["seed"] != seed or row["identity"]["updates"] != lock["training_updates"]
           for row, seed in zip(fit_rows, AUDIT, strict=True)):
        raise ValueError("The secondary fit archive does not match its seeds and update count.")
    scores = evaluate(work, fit_rows, settings, "audit", MIDPOINT)["midpoint_2"]
    weights = bootstrap_weights(len(AUDIT), CLOUDS["audit"]["clouds"], DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    comparator = result["scores"]
    contrasts = {
        name: {metric: summarize(values - np.asarray(rows["midpoint_2"][metric]["by_seed_and_cloud"]), weights)
               for metric, values in scores.items()}
        for name, rows in comparator.items()
    }
    own_time = float(np.mean([row["fit_seconds"] for row in fit_rows]))
    relative_time = {name: own_time / value - 1 for name, value in result["wall_seconds"].items()}
    reference = contrasts[lock["same_width_reference"]]
    low, high = reference[WIDTH]["ci95"]
    criteria = {"width_equivalent_to_same_width_reference": low > -WIDTH_MARGIN and high < WIDTH_MARGIN,
                "angular_improvement_vs_same_width_reference": reference[MASS]["ci95"][1] < 0.,
                "minimum_angular_improvement_vs_same_width_reference": reference[MASS]["ci95"][1] <= -MINIMUM_ANGULAR_GAIN,
                "observed_mean_wall_match_within_each_comparator": {
                    name: abs(value) <= GATES["fit_wall_relative_difference"] for name, value in relative_time.items()}}
    write_json(work / "result.json", {"protocol": lock, "source_primary_audit_sha256": file_digest(source),
                                     "audit_cloud_sha256": result["audit_sha256"], "fits": fit_rows,
                                     "scores": {metric: {**summarize(value, weights), "by_seed_and_cloud": value.tolist()}
                                                for metric, value in scores.items()},
                                     "paired_minus_comparator": contrasts, "mean_wall_seconds": own_time,
                                     "relative_wall_seconds": relative_time, "criteria": criteria})
    print(f"Secondary held-out criteria: {criteria}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "fit", "audit"))
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    lock = lock_secondary(args.primary, args.work)
    print(f"Secondary validation selection: {lock['selected']}.", flush=True)
    if args.phase == "freeze":
        return
    torch.set_num_threads(1)
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    if args.phase == "audit":
        analyze(args.primary, args.work, config["experiment"], lock)
        return
    profile = WidthProfile(config)
    scale = read_config(args.primary / "protocol.json")["support"]["training_rms_nearest_bank_distance"]
    if not math.isclose(profile.scale, scale, rel_tol=1e-12):
        raise ValueError("The common scale of the frozen support has changed.")
    profile.scale = scale
    study = Study(args.work, config, profile, configure_device("cuda"))
    study.fit("warmup", "velocity", AUDIT_TIMING[0], 300)
    study.cohort("audit", {lock["selected"]: lock["training_updates"]}, AUDIT)


if __name__ == "__main__":
    main()
