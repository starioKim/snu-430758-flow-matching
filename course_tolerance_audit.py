"""Compare OT-16 and OT-64 under varied held-out quality cutoffs."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from flow import ROOT, read_config, write_json
from overnight_evaluation import (
    bootstrap_weights,
    confirm_index,
    read_setting,
    select_regimes,
    summarize,
    targets_for,
)


RESULTS = ROOT / "results/overnight"
THIN = ("moons_002", "ring8_002")
GROUPS = (16, 64)
METRICS = ("sw2", "support_w1_sigma")
ARCHIVED_SOLVERS = ("euler_2", "euler_4", "rk4_512")
SOLVERS = ("euler_2", "euler_4", "midpoint_4", "rk4_512")
SLACK_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
CUTOFF_FACTORS = (0.8, 1.0, 1.2, 1.5)
DRAWS = 10_000
SEED = 273901


def midpoint_metrics(root, regime, group, target):
    """Match the archived four-call Euler and midpoint checkpoint and starts."""
    name = regime["name"]
    for seed in regime["training_seeds"]:
        euler, midpoint = [
            read_config(root / "methods" / f"fm_{group}_{solver}" / name / f"seed{seed}.json")
            for solver in ("euler_4", "midpoint_4")
        ]
        identity_fields = ("teacher_sha256", "starts_sha256")
        if any(not euler.get(k) or euler[k] != midpoint.get(k) for k in identity_fields):
            raise ValueError(f"Euler and midpoint use different provenance for {name}/OT-{group}/seed{seed}.")
    record = read_setting(root, regime, f"fm_{group}_midpoint_4", "audit", target)
    if (record["method"], record["costs"]["teacher_group"], record["costs"]["nfe"]) != ("baseline", group, 4):
        raise ValueError(f"Unexpected midpoint sampler configuration for {name}/OT-{group}.")
    return record["metrics"]


def score_matrices(root, regime, protocol, archived):
    name = regime["name"]
    scores = archived["regimes"][name]["scores"]
    shape = (len(regime["training_seeds"]), protocol["cloud_counts"]["audit"])
    matrices = {
        solver: {
            group: {metric: np.asarray(scores[metric][solver]["per_seed_and_cloud"][str(group)]) for metric in METRICS}
            for group in GROUPS
        }
        for solver in ARCHIVED_SOLVERS
    }
    target = targets_for(root, regime, "audit")
    matrices["midpoint_4"] = {group: midpoint_metrics(root, regime, group, target) for group in GROUPS}
    for solver, by_group in matrices.items():
        for group, by_metric in by_group.items():
            for metric in METRICS:
                values = by_metric[metric]
                if values.shape != shape or not np.isfinite(values).all() or np.any(values < 0):
                    raise ValueError(f"Invalid score matrix for {name}/{solver}/OT-{group}/{metric}.")
    return matrices, shape


def anchor_specs(selection, real, name):
    setup = selection["regimes"][name]
    allowances = {
        "sw2": selection["sw2_spread_allowance"] * setup["selection_target_spread"],
        "support_w1_sigma": selection["support_allowance_sigma"],
    }
    original = {key: setup["limits"][key] for key in METRICS}
    selected_reference = {key: setup["selection_reference_metrics"][key] for key in METRICS}
    if any(not np.isclose(selected_reference[k] + allowances[k], original[k], rtol=0, atol=1e-12) for k in METRICS):
        raise ValueError(f"Selected reference and allowances do not reconstruct the frozen thresholds for {name}.")
    independent_limits = {key: real["regimes"][name]["limits"][key] for key in METRICS}
    independent_reference = {key: independent_limits[key] - allowances[key] for key in METRICS}
    if min(independent_reference.values()) < 0:
        raise ValueError(f"Independent real calibration and allowances are inconsistent for {name}.")
    return {
        "selected_rk4": {
            "reference_sampler": setup["selection_reference"],
            "reference": selected_reference,
            "allowances": allowances,
            "original_limits": original,
        },
        "independent_real": {
            "reference_sampler": "independent target draws on selection data",
            "reference": independent_reference,
            "allowances": allowances,
            "original_limits": independent_limits,
        },
    }


def sensitivity_limits(anchor):
    reference, allowances, frozen = (anchor[key] for key in ("reference", "allowances", "original_limits"))
    series = {}
    for label, changing_metrics in (
        ("joint_slack", METRICS),
        ("support_slack", ("support_w1_sigma",)),
        ("sw2_slack", ("sw2",)),
    ):
        series[label] = [
            (factor, {key: reference[key] + factor * allowances[key] if key in changing_metrics else frozen[key]
                      for key in METRICS})
            for factor in SLACK_FACTORS
        ]
    series["support_cutoff"] = [
        (factor, {"sw2": frozen["sw2"], "support_w1_sigma": factor * frozen["support_w1_sigma"]})
        for factor in CUTOFF_FACTORS
    ]
    return series


def joint_passes(matrices, limits):
    return {
        group: (row["sw2"] <= limits["sw2"]) & (row["support_w1_sigma"] <= limits["support_w1_sigma"])
        for group, row in matrices.items()
    }


def pass_difference(matrices, factor, limits, weights):
    joint = joint_passes(matrices, limits)
    a, b = (joint[group] for group in GROUPS)
    delta = summarize(a.astype(float) - b, weights)
    return {
        "factor": factor,
        "sw2_limit": limits["sw2"],
        "support_w1_sigma_limit": limits["support_w1_sigma"],
        "ot16_passes": int(a.sum()),
        "ot64_passes": int(b.sum()),
        "paired_pass_delta": delta["mean"],
        "paired_pass_delta_ci95": np.clip(delta["ci95"], -1, 1).tolist(),
    }


def audit_solver(matrices, anchors, weights):
    return {
        "continuous": {
            metric: {
                "ot16": summarize(matrices[16][metric], weights),
                "ot64": summarize(matrices[64][metric], weights),
                "ot16_minus_ot64": summarize(matrices[16][metric] - matrices[64][metric], weights),
            }
            for metric in METRICS
        },
        "thresholds": {
            label: {series: [pass_difference(matrices, factor, limits, weights) for factor, limits in grid]
                    for series, grid in sensitivity_limits(anchor).items()}
            for label, anchor in anchors.items()
        },
        "marginal_passes_at_original_limits": {
            label: {f"ot{group}": {metric: int((matrix[metric] <= anchor["original_limits"][metric]).sum())
                                  for metric in METRICS} for group, matrix in matrices.items()}
            for label, anchor in anchors.items()
        },
    }


def audit(root, coupling, selection, real):
    protocol = read_config(root / "index.json")
    confirm_index(selection["index"], protocol)
    confirm_index(real["protocol"], protocol)
    archived = coupling["confirmation"]
    if archived["protocol"] != protocol:
        raise ValueError("The archived metrics belong to a different confirmation cohort.")
    regimes = {}
    for regime in select_regimes(protocol, THIN):
        name = regime["name"]
        print(f"Auditing {name} from shared held-out clouds.", flush=True)
        matrices, shape = score_matrices(root, regime, protocol, archived)
        weights = bootstrap_weights(*shape, DRAWS, np.random.default_rng(SEED))
        anchors = anchor_specs(selection, real, name)
        regimes[name] = {
            "training_seeds": shape[0],
            "audit_clouds": shape[1],
            "paired_total": int(np.prod(shape)),
            "anchors": anchors,
            "solvers": {solver: audit_solver(matrices[solver], anchors, weights) for solver in SOLVERS},
        }
    return regimes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-root", type=Path, default=ROOT / "overnight/fresh20")
    parser.add_argument("--coupling", type=Path, default=RESULTS / "fresh20/coupling.json")
    parser.add_argument("--selection", type=Path, default=RESULTS / "cluster/selection.json")
    parser.add_argument("--real-reference", type=Path, default=RESULTS / "structural_prior/real_anchored_confirmation.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "course_tolerance_audit.json")
    args = parser.parse_args()
    sources = {name: getattr(args, name) for name in ("coupling", "selection", "real_reference")}
    coupling, selection, real = (read_config(path) for path in sources.values())
    write_json(args.out, {
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": SEED,
        "comparison": "OT-16 minus OT-64 at the same solver and network-evaluation budget",
        "fresh20_master_seed": coupling["confirmation"]["protocol"]["seed"],
        "sensitivity": {
            "joint_pass": "SW2 and support W1/sigma both at or below their respective cutoffs.",
            "slack_factors": SLACK_FACTORS,
            "support_cutoff_factors": CUTOFF_FACTORS,
            "uncertainty": "Pointwise 95% intervals from crossed resampling of the paired seed and cloud axes.",
            "independent_real": "Exploratory comparison using archived independent-target selection thresholds.",
            "independent_real_provenance": real["quality_anchor"],
        },
        "source_digests": {name: sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
        "regimes": audit(args.fresh_root, coupling, selection, real),
    })


if __name__ == "__main__":
    main()
