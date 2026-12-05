"""Interpolate the two-call solvers on paired, archived thin-moon endpoints."""

import argparse
from pathlib import Path

import numpy as np

from course_moon_flow_reference import CURVE_ARMS, DEFAULT_SOURCE, OUTPUT, REFERENCE, RMS
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from regimes import regime_configs, target_distance
from synthetic_endpoint_bridge import file_digest


ALPHAS = (0., .125, .25, .375, .5)
WIDTH = "true_width_w1_sigma"


def width_quantiles(samples, sigma):
    distances = np.stack([target_distance(cloud, "moons") for cloud in samples])
    return np.sort(distances / sigma, axis=1)


def curve_row(path, receipt, archive, alpha_grid, target, sigma):
    if (read_config(path.with_suffix(".json")) != receipt
            or file_digest(path) != receipt["archive_sha256"]):
        raise ValueError(f"Archived endpoints changed at {path}.")
    with np.load(path, allow_pickle=False) as pack:
        midpoint, euler, reference = (pack[key].astype(np.float64)
                                      for key in ("midpoint_2", "euler_2", REFERENCE))
    if midpoint.shape != archive or euler.shape != archive or reference.shape != archive:
        raise ValueError(f"Unexpected endpoint shapes at {path}.")
    # Both methods evaluate v(0, x) and v(1/2, x + v(0, x)/2). The
    # endpoint for initial-velocity weight alpha lies 2*alpha along this segment.
    delta = euler - midpoint
    width, rms = [], []
    for alpha in alpha_grid:
        samples = euler if alpha == .5 else midpoint + 2 * alpha * delta
        width.append(np.abs(width_quantiles(samples, sigma) - target).mean(axis=1))
        rms.append(np.sqrt(np.square(samples - reference).sum(axis=-1).mean(axis=1)))
    return {WIDTH: width, RMS: rms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-work", type=Path, required=True)
    parser.add_argument("--reference-receipt", type=Path, default=OUTPUT)
    parser.add_argument("--audit-pack", type=Path, default=DEFAULT_SOURCE / "clouds/audit.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/moon_solver_weights.json")
    args = parser.parse_args()
    receipt = read_config(args.reference_receipt)
    plan = receipt["protocol"]
    if plan["audit_sha256"] != file_digest(args.audit_pack):
        raise ValueError("The target clouds differ from the RK4 reference audit.")
    with np.load(args.audit_pack, allow_pickle=False) as pack:
        real = pack["target"]
    shape = tuple(plan["audit_shape"])
    if real.shape != shape or plan["regime"] != "moons_002":
        raise ValueError("Expected the frozen thin-moon target clouds.")
    sigma = dict(regime_configs(ROOT / "regimes_config.json"))[plan["regime"]]["experiment"]["data_noise"]
    target = width_quantiles(real, sigma)
    seeds = [seed for shard in plan["fit_seed_shards"] for seed in shard]
    weights = bootstrap_weights(len(seeds), len(real), plan["bootstrap_draws"],
                                np.random.default_rng(plan["bootstrap_seed"]))
    curves = {}
    for arm in CURVE_ARMS:
        rows = [curve_row(args.reference_work / "endpoints" / arm / f"seed{seed}.npz", entry,
                          shape, ALPHAS, target, sigma)
                for seed, entry in zip(seeds, receipt["endpoint_receipts"][arm], strict=True)]
        curves[arm] = {}
        for metric in (WIDTH, RMS):
            matrices = np.stack([row[metric] for row in rows], axis=1)
            for index, method in ((0, "midpoint_2"), (-1, "euler_2")):
                archived = receipt["scores"][arm][method][metric]["by_seed_and_cloud"]
                if not np.allclose(matrices[index], archived, rtol=0, atol=1e-12):
                    raise ValueError(f"Endpoint metric does not reproduce {arm}/{method}/{metric}.")
            curves[arm][metric] = [{**summarize(matrix, weights), "by_seed_and_cloud": matrix.tolist()}
                                   for matrix in matrices]
    write_json(args.out, {"reference_receipt_sha256": file_digest(args.reference_receipt),
                          "audit_sha256": plan["audit_sha256"], "initial_velocity_weights": ALPHAS,
                          "fit_seeds": seeds, "bootstrap_draws": plan["bootstrap_draws"],
                          "bootstrap_seed": plan["bootstrap_seed"], "curves": curves,
                          "purpose": "Descriptive interpolation with two fixed queries. No weight is selected."})


if __name__ == "__main__":
    main()
