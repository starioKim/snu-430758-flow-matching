"""Test the existing ordered conditional-quantile sampler on broad moons."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

import synthetic_angular_transport as angular
import synthetic_conditional_quantiles as quantiles
from flow import ROOT, config_hash, read_config, write_json
from overnight_conditional import support_coordinates
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from regimes import regime_configs, target_sampler
from synthetic_atlas_replay import original_order, profile_for, target_fit
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import SURROGATE_ROOT
from train import Velocity, solve


REGIME = "moons_012"
CALIBRATION_SEED, AUDIT_SEED, BOOTSTRAP_SEED, TIMING_SEED = 2200171, 2200193, 2200197, 2200201
SEEDS = (1301, 1303, 1307, 1319, 1321)
MIDPOINT = "width_midpoint_2"
ARMS = {quantiles.DIRECT: 0, MIDPOINT: 2, quantiles.EULER: 4}


def load_broad_fields(args, transfer, config, support_receipt):
    protocol = transfer["protocol"]
    fits = transfer["transfer"][REGIME]["fits"]["width"]
    if (tuple(protocol["transfer_seeds"]) != SEEDS or tuple(row["identity"]["seed"] for row in fits) != SEEDS
            or protocol["transfer_protocol_by_regime"][REGIME]["support"] != support_receipt):
        raise ValueError("The expected broad-moon width archive changed.")
    fields, hashes = {}, {}
    settings = config["experiment"]
    for row in fits:
        identity = row["identity"]
        seed = identity["seed"]
        path = args.width_work / REGIME / row["checkpoint"]
        if (identity["support"] != support_receipt or identity["config_sha256"] != config_hash(config)
                or identity["width_strength"] != protocol["frozen_thin_moon_selected_strength"]
                or identity["group"] != 16 or identity["objective"] != "global"
                or file_digest(path) != row["checkpoint_sha256"]):
            raise ValueError(f"Width checkpoint identity changed for seed {seed}.")
        field = Velocity(settings["width"], settings["depth"]).eval()
        field.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        fields[seed], hashes[seed] = field, row["checkpoint_sha256"]
    return fields, hashes


def audit(args, support, prior, target_mass, fields, settings):
    with patch.object(angular, "AUDIT_SEED", AUDIT_SEED):
        starts, real = angular.audit_clouds(settings)
    path = args.work / "heldout_inputs.npz"
    write_arrays(path, starts=starts, real=real)
    theta = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(theta), np.sin(theta)))
    reference = angular.reference_scores(real, settings, directions)
    shape = starts.shape[:2]

    def analytic_arc(points):
        return support_coordinates(points, "moons", settings["data_noise"], 1)[0]

    real_chain = support.encode(real.reshape(-1, 2))[0]
    real_arc = analytic_arc(real.reshape(-1, 2))
    counts = np.bincount(2 * real_chain + real_arc, minlength=4).reshape(2, 2)
    flip = int(counts.trace() < counts[0, 1] + counts[1, 0])
    real_mass = real_arc.reshape(shape).mean(axis=1)
    intended = (ndtr(starts.reshape(-1, 2)[:, 0].astype(np.float64)) >= target_mass[0]).astype(np.intp)
    rows = {arm: [] for arm in ARMS}
    clocks = {arm: [] for arm in ARMS}
    points = torch.from_numpy(starts)
    for seed, field in fields.items():
        def sample(name, batch):
            if name == quantiles.DIRECT:
                return prior(name, batch)
            return solve(field, batch, "midpoint", 1) if name == MIDPOINT else solve(field, batch, "euler", 4)

        # Same common-batch interleaved timer as the thin-moon check, restricted to these arms.
        with patch.multiple(quantiles, ARMS=ARMS, TIMING_SEED=TIMING_SEED):
            timing = quantiles.benchmark(sample, points, seed)
        for arm in ARMS:
            clocks[arm].append(timing[arm])
            values = sample(arm, points.reshape(-1, 2))
            row = angular.measures(values, reference, settings, directions)
            learned = support.encode(values)[0]
            analytic = analytic_arc(values)
            row.update(true_two_arc_mass_tv=np.abs(analytic.reshape(shape).mean(axis=1) - real_mass),
                       nearest_arc_disagreement=((learned ^ flip) != analytic).reshape(shape).mean(axis=1))
            if arm == quantiles.DIRECT:
                row["decoded_chain_switch_rate"] = (learned != intended).reshape(shape).mean(axis=1)
                row["intended_to_nearest_analytic_arc_rate"] = ((intended ^ flip) != analytic).reshape(shape).mean(axis=1)
            rows[arm].append(row)
    weights = bootstrap_weights(len(SEEDS), angular.CLOUDS, angular.DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    matrices = {arm: {metric: np.stack([row[metric] for row in values]) for metric in values[0]}
                for arm, values in rows.items()}
    base = np.asarray(clocks[quantiles.EULER])
    return {
        "audit_input_sha256": file_digest(path),
        "oracle_diagnostic_only": {
            "test_real_chain_by_analytic_arc_counts": counts.tolist(), "chain_to_analytic_arc_xor": flip,
            "real_learned_to_analytic_disagreement": float(np.mean((real_chain ^ flip) != real_arc)),
            "definition": "Uses closest noiseless arc, a geometric label rather than the mixture identity of the draw.",
        },
        "arms": {arm: {key: summarize(value, weights) for key, value in values.items()} for arm, values in matrices.items()},
        "direct_minus": {arm: {
            key: summarize(matrices[quantiles.DIRECT][key] - value, weights) for key, value in matrices[arm].items()
        } for arm in (MIDPOINT, quantiles.EULER)},
        "timing_ms_per_2048": {arm: {
            "median_seed_ms": float(np.median(np.median(values, axis=1))),
            "median_paired_ratio_to_euler4": float(np.median(np.median(np.asarray(values) / base, axis=1))),
        } for arm, values in clocks.items()},
    }


def run(args):
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    settings = config["experiment"]
    bank_path = SURROGATE_ROOT / "banks" / f"{REGIME}.npz"
    locked = read_config(SURROGATE_ROOT / "fit_lock.json")["regimes"][REGIME]
    transfer = read_config(args.width_receipt)
    support_receipt = transfer["protocol"]["transfer_protocol_by_regime"][REGIME]["support"]
    original = read_config(args.replay_receipt)["other_archived_bank_gate"][REGIME]
    bank_sha = file_digest(bank_path)
    if (locked["selected_k"] != 16 or original["status"] != "passed_training_gate"
            or any(entry != bank_sha for entry in (locked["banks_sha256"], original["bank_sha256"],
                                                   support_receipt["bank_sha256"]))):
        raise ValueError("The K16 bank that passed the earlier gate changed.")
    design = {
        "regime": REGIME, "sigma": settings["data_noise"], "selected_k": 16, "bank_sha256": bank_sha,
        "transfer_receipt_sha256": file_digest(args.width_receipt), "atlas_gate_replay_sha256": file_digest(args.replay_receipt),
        "script_sha256": file_digest(Path(__file__)), "fit_seeds": list(SEEDS), "arms_and_neural_calls": ARMS,
        "training_calibration_seed": CALIBRATION_SEED, "training_rows": angular.CALIBRATION_POINTS,
        "bins": quantiles.BINS, "geometric_gates": angular.GATES,
        "minimum_bin_rows": quantiles.MIN_BIN_COUNT, "maximum_bin_atom": quantiles.MAX_BIN_ATOM,
        "audit_seed": AUDIT_SEED, "audit_clouds": angular.CLOUDS, "audit_rows_per_cloud": angular.POINTS,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": angular.DRAWS,
        "timing": {"threads": 2, "warmups": quantiles.WARMUP_BLOCKS, "blocks": quantiles.TIMED_BLOCKS,
                   "block_seed": TIMING_SEED, "scope": "Common resident Gaussian draws through final samples."},
    }
    frozen_json(args.work / "design.json", design)
    try:
        with np.load(bank_path, allow_pickle=False) as pack:
            profile = profile_for(pack["k16"])
        paths, graph = original_order(profile, SURROGATE_ROOT, REGIME)
        train = target_sampler("moons")(np.random.default_rng(CALIBRATION_SEED), angular.CALIBRATION_POINTS,
                                       settings["data_noise"])
        model, evidence = target_fit(paths, graph, profile, train)
    except ValueError as failure:
        write_json(args.output, {"status": "rejected_before_audit", "design": design, "reason": str(failure),
                                 "observed": getattr(failure, "observed", {})})
        return
    fit_lock = args.work / "fit_lock.json"
    frozen_json(fit_lock, evidence)
    fields, hashes = load_broad_fields(args, transfer, config, support_receipt)
    counts = np.asarray(evidence["along_calibration"]["counts"])
    results = audit(args, angular.Support(paths), model, counts / sum(counts), fields, settings)
    write_json(args.output, {"status": "audited", "design": design, "fit_lock_sha256": file_digest(fit_lock),
                             "training_geometry": evidence, "width_checkpoint_sha256_by_seed": hashes, **results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--width-work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_transfer")
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_transfer.json")
    parser.add_argument("--replay-receipt", type=Path, default=ROOT / "results/overnight/synthetic_atlas_replay.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_atlas_broad_moons.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run(args)
