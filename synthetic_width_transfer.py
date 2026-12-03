"""Transfer a frozen width weight and compare its thin-moon fit to OT-64."""

import argparse
import platform
from pathlib import Path

import numpy as np
import torch

from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs
from synthetic_endpoint_bridge import GROUP, OBJECTIVE, file_digest, frozen_json, pairing_digest
from synthetic_width_repair import BOOTSTRAP_DRAWS, SOLVERS, WidthProfile, cloud_pack, fit_arm, score


TRANSFER = {
    "ring8_002": {"audit_seed": 2328947, "calibration_seed": 2328911},
    "moons_012": {"audit_seed": 2328959, "calibration_seed": 2328913},
}
SEEDS = (1301, 1303, 1307, 1319, 1321)
STRENGTH = 0.02
AUDIT_CLOUDS = 12
AUDIT_POINTS = 2048
BOOTSTRAP_SEED = 2328967
PRIMARY = ROOT / "results/overnight/synthetic_width_repair.json"


def report_scores(raw, pairs, weights):
    return {
        "scores": {
            arm: {
                solver: {metric: {**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                         for metric, matrix in metrics.items()}
                for solver, metrics in solvers.items()
            }
            for arm, solvers in raw.items()
        },
        "paired_contrasts": {
            f"{a}_minus_{b}": {
                solver: {metric: summarize(matrix - raw[b][solver][metric], weights)
                         for metric, matrix in values.items()}
                for solver, values in raw[a].items()
            }
            for a, b in pairs
        },
    }


def transfer(work, name, config, profile):
    settings = config["experiment"]
    updates = settings["updates"]
    fitted = {"global": [], "width": []}
    for index, seed in enumerate(SEEDS):
        arms = ("global", "width") if index % 2 == 0 else ("width", "global")
        for arm in arms:
            fitted[arm].append(fit_arm(work, "transfer", arm, config, profile, seed, updates, "global",
                                       STRENGTH if arm == "width" else 0.0))
    design = {"seed": TRANSFER[name]["audit_seed"], "clouds": AUDIT_CLOUDS, "points": AUDIT_POINTS}
    pack, pack_sha = cloud_pack(work, profile, settings, "audit", design=design)
    raw = {arm: score(work, fits, pack, profile, settings, SOLVERS) for arm, fits in fitted.items()}
    weights = bootstrap_weights(len(SEEDS), AUDIT_CLOUDS, BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    fit_clocks = {arm: float(np.mean([r["fit_seconds"] for r in fits])) for arm, fits in fitted.items()}
    return {
        "audit_cloud_pack_sha256": pack_sha, "fits": fitted, "mean_fit_seconds": fit_clocks,
        "paired_ot16_training_stream_replay_sha256": {str(seed): pairing_digest(settings, seed, updates) for seed in SEEDS},
        **report_scores(raw, (("width", "global"),), weights),
    }


def ot64_reference(work, archive, config, profile):
    old_protocol = archive["protocol"]
    settings = config["experiment"]
    updates = settings["updates"]
    if old_protocol["config_sha256"] != config_hash(config) or old_protocol["support"] != profile.receipt:
        raise ValueError("The OT-64 comparison must reuse the primary thin-moon protocol.")
    seeds = old_protocol["audit_fit_seeds"]
    design = old_protocol["clouds"]["audit"]
    fit_receipts = [fit_arm(work, "benchmark", "velocity_ot64", config, profile, seed, updates,
                            "velocity", group=64) for seed in seeds]
    pack, pack_sha = cloud_pack(work, profile, settings, "audit", design=design)
    old_audit = archive["audit"]
    if pack_sha != old_audit["cloud_pack_sha256"]:
        raise ValueError("The regenerated test pack does not match the archived thin-moon repair pack.")
    raw = {arm: {solver: {metric: np.array(values["by_seed_and_cloud"]) for metric, values in data.items()}
                 for solver, data in old_audit["scores"][arm].items()} for arm in ("global", "velocity", "width")}
    raw["velocity_ot64"] = score(work, fit_receipts, pack, profile, settings, SOLVERS)
    weights = bootstrap_weights(len(seeds), design["clouds"], old_protocol["bootstrap"]["draws"],
                                np.random.default_rng(old_protocol["bootstrap"]["seed"]))
    return {
        "audit_cloud_pack_sha256": pack_sha, "ot64_fits": fit_receipts,
        "fit_seconds": {
            **{arm: old_audit["fit_clocks"][arm]["mean_seconds"] for arm in ("global", "velocity", "width")},
            "velocity_ot64": float(np.mean([receipt["fit_seconds"] for receipt in fit_receipts])),
        },
        "ot64_training_stream_replay_sha256": {str(seed): pairing_digest(settings, seed, updates, group=64) for seed in seeds},
        "ot16_training_stream_replay_sha256": old_audit["paired_training_stream_replay"]["sha256_by_seed"],
        **report_scores(raw, (("width", "velocity_ot64"), ("velocity", "velocity_ot64"),
                              ("global", "velocity_ot64")), weights),
    }


def run(args):
    torch.set_num_threads(args.threads)
    archive = read_config(args.primary)
    if archive["strength_lock"]["selected_strength"] != STRENGTH:
        raise ValueError("Expected the locked .02 strength from thin-moon development.")
    configs = dict(regime_configs(ROOT / "regimes_config.json"))
    profiles = {
        name: WidthProfile(configs[name], regime=name, calibration_seed=design["calibration_seed"])
        for name, design in TRANSFER.items()
    }
    protocol = {
        "primary_transfer": "Width minus global endpoint at midpoint2, same updates, no retuning.",
        "frozen_thin_moon_selected_strength": STRENGTH,
        "primary_width_repair_sha256": file_digest(args.primary),
        "transfer_group": GROUP, "endpoint_training": OBJECTIVE, "transfer_seeds": list(SEEDS),
        "transfer_protocol_by_regime": {
            name: {**TRANSFER[name], "config_sha256": config_hash(configs[name]), "support": profile.receipt}
            for name, profile in profiles.items()
        },
        "transfer_audit_clouds": AUDIT_CLOUDS, "points_per_cloud": AUDIT_POINTS,
        "audit_solvers": {label: list(recipe) for label, recipe in SOLVERS.items()},
        "audit_only": "Analytic widths, tails and mass within the four bins per arc or eight ring modes.",
        "transfer_bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "scope": "Pointwise crossed paired seed/cloud"},
        "ot64_reference": "Velocity-only same updates, thin-moon primary fit seeds and exact audit pack. Coupling assignments vary by group.",
        "threads": args.threads,
    }
    frozen_json(args.work / "protocol.json", protocol)
    benchmark = ot64_reference(args.work / "ot64", archive, configs["moons_002"], WidthProfile(configs["moons_002"]))
    write_json(args.work / "ot64_summary.json", benchmark)
    results = {}
    for name, profile in profiles.items():
        results[name] = transfer(args.work / name, name, configs[name], profile)
        write_json(args.work / name / "summary.json", results[name])
        print(f"Audited width transfer on {name}.", flush=True)
    write_json(args.output, {"protocol": protocol, "ot64_reference": benchmark, "transfer": results,
                             "environment": {"node": platform.node(), "torch": torch.__version__, "numpy": np.__version__}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=PRIMARY)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1)
    parser.add_argument("--work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_transfer")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_width_transfer.json")
    run(parser.parse_args())
