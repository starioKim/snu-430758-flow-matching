"""Recompute the matched-sampler and numerical controls in the course report."""

import argparse
from pathlib import Path

import numpy as np

from coupling_solver_audit import GROUPS, SOLVERS, load_group
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, confirm_index, select_regimes, summarize, targets_for
from overnight_fixed import compare


RESULTS = ROOT / "results/overnight"
THIN = ("moons_002", "ring8_002")
DRAWS = 10_000
BOOTSTRAP_SEED = 273901


def fresh_controls(root, coupling, selection):
    protocol = read_config(root / "index.json")
    confirm_index(selection["index"], protocol)
    archived = coupling["confirmation"]
    if archived["protocol"] != protocol:
        raise ValueError("Coupling metrics belong to a different confirmation audit.")

    reports = {}
    for regime in select_regimes(protocol, THIN):
        name = regime["name"]
        expected_shape = len(regime["training_seeds"]), protocol["cloud_counts"]["audit"]
        weights = bootstrap_weights(*expected_shape, DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
        limits = selection["regimes"][name]["limits"]
        scores = archived["regimes"][name]["scores"]
        pass_rates = {}
        paired_pass_differences = {}
        for solver in SOLVERS:
            pass_rates[solver] = {}
            joint_passes = {}
            for group in map(str, GROUPS):
                within = {}
                for metric, limit in limits.items():
                    values = np.asarray(scores[metric][solver]["per_seed_and_cloud"][group])
                    if values.shape != expected_shape or not np.isfinite(values).all():
                        raise ValueError(f"Invalid audit matrix for {name}/{solver}/OT-{group}/{metric}.")
                    within[metric] = values <= limit
                joint = within["sw2"] & within["support_w1_sigma"]
                joint_passes[group] = joint.astype(float)
                pass_rates[solver][group] = {
                    **{f"{metric}_passes": int(mask.sum()) for metric, mask in within.items()},
                    "joint_passes": int(joint.sum()),
                    "pairs": joint.size,
                    "joint_pass_rate": summarize(joint, weights),
                }
            paired_pass_differences[solver] = summarize(joint_passes["16"] - joint_passes["64"], weights)

        target = targets_for(root, regime, "audit")
        _, errors = load_group(root, regime, target, 16, ("euler_4", "midpoint_4", "rk4_512"))
        reports[name] = {
            "limits_from_original_selection": limits,
            "pass_counts": pass_rates,
            "joint_pass_rate_ot16_minus_ot64": paired_pass_differences,
            "ot16_endpoint_rmse_to_rk4": {
                **{solver: summarize(error, weights) for solver, error in errors.items()},
                "midpoint_4_minus_euler_4": summarize(errors["midpoint_4"] - errors["euler_4"], weights),
            },
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--confirm-root", type=Path, default=ROOT / "overnight/confirm")
    parser.add_argument("--coupling", type=Path, default=RESULTS / "fresh20/coupling.json")
    parser.add_argument("--selection", type=Path, default=RESULTS / "cluster/selection.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "course_report_controls.json")
    args = parser.parse_args()

    selection = read_config(args.selection)
    confirm_index(selection["index"], read_config(args.confirm_root / "index.json"))
    write_json(args.out, {
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "fresh20": fresh_controls(args.fresh_root, read_config(args.coupling), selection),
        "matched_two_call_midpoint": compare(args.confirm_root, "fm_64_midpoint_2", "cluster_ot64_midpoint_2",
                                             None, DRAWS, BOOTSTRAP_SEED),
    })


if __name__ == "__main__":
    main()
