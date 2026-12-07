"""Pair the projection-only fits with the published width-penalty fits."""

import argparse
from pathlib import Path

import numpy as np

from course_moon_flow_reference import COARSE, QUALITY, REFERENCE, RMS
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from synthetic_endpoint_bridge import file_digest


RESULTS = ROOT / "results/overnight"
EVALS = (*COARSE, REFERENCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-reference", type=Path, required=True)
    parser.add_argument("--projection-fits", type=Path, required=True)
    parser.add_argument("--width-reference", type=Path, default=RESULTS / "moon_flow_reference.json")
    parser.add_argument("--out", type=Path, default=RESULTS / "moon_projection_control.json")
    args = parser.parse_args()
    projection = read_config(args.projection_reference)
    width = read_config(args.width_reference)
    fits = read_config(args.projection_fits)
    plan = projection["protocol"]
    for key in ("regime", "config_sha256", "fit_seed_shards", "audit_sha256", "audit_shape", "solver_and_steps",
                "bootstrap_draws", "bootstrap_seed"):
        if plan[key] != width["protocol"][key]:
            raise ValueError(f"The paired studies differ in {key}.")
    if (plan["source_receipt_sha256"] != file_digest(args.projection_fits)
            or fits["protocol"]["factorial_receipt_sha256"] != width["protocol"]["source_receipt_sha256"]):
        raise ValueError("The trained checkpoint manifests do not match the paired studies.")
    shape = (sum(map(len, plan["fit_seed_shards"])), plan["audit_shape"][0])
    weights = bootstrap_weights(*shape, plan["bootstrap_draws"], np.random.default_rng(plan["bootstrap_seed"]))

    def cell(report, arm, solver, metric):
        values = np.asarray(report["scores"][arm][solver][metric]["by_seed_and_cloud"])
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f"Unexpected seed/cloud matrix for {arm}/{solver}/{metric}.")
        return values

    def describe(values):
        return {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}

    def interaction(report, suffix, metric):
        euler, midpoint = (f"{solver}_{suffix}" for solver in ("euler", "midpoint"))
        return (cell(report, midpoint, "midpoint_2", metric) - cell(report, euler, "midpoint_2", metric)
                - cell(report, midpoint, "euler_2", metric) + cell(report, euler, "euler_2", metric))

    contrasts, reversal, interactions = {}, {}, {}
    for arm, aligned in (("euler", "euler_2"), ("midpoint", "midpoint_2")):
        contrasts[arm], reversal[arm] = {}, {}
        for solver in EVALS:
            contrasts[arm][solver] = {
                metric: describe(cell(width, f"{arm}_width", solver, metric)
                                 - cell(projection, f"{arm}_projection", solver, metric))
                for metric in QUALITY
            }
        for metric in QUALITY:
            reversal[arm][metric] = describe(
                cell(projection, f"{arm}_projection", aligned, metric)
                - cell(projection, f"{arm}_projection", REFERENCE, metric))
    for metric in QUALITY:
        before, after = interaction(projection, "projection", metric), interaction(width, "width", metric)
        interactions[metric] = {"projection_only": describe(before), "projection_plus_width": describe(after),
                                "change_on_adding_width": describe(after - before)}
    write_json(args.out, {
        "comparison": "Equal updates with the projected endpoint term, seeds, and training solver held fixed.",
        "fit_manifest": fits, "reference_protocol": plan,
        "projection_reference_sha256": file_digest(args.projection_reference),
        "width_reference_sha256": file_digest(args.width_reference),
        "projection_fit_seconds": {arm: float(np.mean([row["fit_seconds"] for row in rows]))
                                   for arm, rows in fits["fits"].items()},
        "projection_scores": {
            arm: {solver: {metric: metrics[metric] for metric in (*QUALITY, RMS)}
                  for solver, metrics in solvers.items()} for arm, solvers in projection["scores"].items()
        },
        "width_minus_projection_only": contrasts, "projection_two_calls_minus_own_rk4": reversal,
        "train_by_evaluation_interaction": interactions, "convergence": projection["convergence"],
        "endpoint_receipts": projection["endpoint_receipts"],
    })


if __name__ == "__main__":
    main()
