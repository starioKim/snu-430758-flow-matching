"""Compare few-step solvers in a known population conditional flow field."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from flow import ROOT, read_config, write_json
from overnight_evaluation import cloud_metrics, targets_for
from regimes import ring8_centers, target_sampler


RHOS = (0.0, 1.0)
REGIMES = ("moons_002", "moons_012", "ring8_002", "ring8_012")
CONVERGENCE_PER_CLOUD = 96
CONVERGENCE_RMS_SIGMA = 0.02
CONVERGENCE_MAX_SIGMA = 0.20


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mixture_nodes(kind, panels):
    if kind == "ring8":
        return ring8_centers(), np.full(8, 1 / 8)
    if kind != "moons":
        raise ValueError(f"Unknown population distribution {kind!r}.")
    # Four-point Gauss–Legendre on equally spaced angular panels for each half-circle.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    angles = (np.arange(panels)[:, None] + (nodes + 1) / 2).ravel() * np.pi / panels
    first = np.column_stack((np.cos(angles), np.sin(angles)))
    second = np.array([1, 0.5]) - first
    return np.concatenate((first, second)), np.tile(weights / (4 * panels), 2 * panels)


class PopulationFlow:
    def __init__(self, centers, weights, sigma):
        self.centers = centers
        self.log_weights = np.log(weights)
        self.center_sq = np.sum(centers**2, axis=1)
        self.sigma = sigma

    def scaled_velocity(self, tau, y):
        logits = y @ self.centers.T
        logits *= tau
        logits += self.log_weights - (tau**2 / 2) * self.center_sq
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        return (logits @ self.centers) / logits.sum(axis=1, keepdims=True)

    def at(self, time, points, rho):
        sigma, remaining = self.sigma, 1 - time
        q = remaining**2 + (time * sigma)**2 + 2 * remaining * time * sigma * rho
        half_derivative = -remaining + time * sigma**2 + (1 - 2 * time) * sigma * rho
        rate = half_derivative / q
        std = np.sqrt(q)
        mean = self.scaled_velocity(time / std, points / std)
        return rate * points + (1 - rate * time) * mean


def integrate(field, points, edges, method):
    state = points.copy()
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        step = stop - start
        first = field(start, state)
        if method == "euler":
            vector = first
        else:
            middle = start + step / 2
            second = field(middle, state + step * first / 2)
            if method == "midpoint":
                vector = second
            else:
                third = field(middle, state + step * second / 2)
                fourth = field(stop, state + step * third)
                vector = (first + 2 * second + 2 * third + fourth) / 6
        state += step * vector
    return state


def scaled_rk4(field, starts, steps):
    edges = np.expm1(np.linspace(0, np.log1p(1 / field.sigma), steps + 1))
    return field.sigma * integrate(field.scaled_velocity, starts, edges, "rk4")


def native_rk4(field, starts, steps, rho):
    # Log spacing of (1−t)+sigma*t allocates steps near the narrow terminal distribution.
    edges = -np.expm1(np.linspace(0, np.log(field.sigma), steps + 1)) / (1 - field.sigma)
    return integrate(lambda time, x: field.at(time, x, rho), starts, edges, "rk4")


def population(regime, panels):
    centers, weights = mixture_nodes(regime["target_kind"], panels)
    return PopulationFlow(centers, weights, regime["sigma"])


def endpoint_delta(first, second, sigma):
    distances = np.linalg.norm(first - second, axis=-1) / sigma
    return {"rms_in_sigma": float(np.sqrt(np.mean(distances**2))), "max_in_sigma": float(distances.max())}


def passes(report):
    return report["rms_in_sigma"] <= CONVERGENCE_RMS_SIGMA and report["max_in_sigma"] <= CONVERGENCE_MAX_SIGMA


def verify_numerics(regime, starts, panels, steps):
    field = population(regime, panels)
    finest_time = scaled_rk4(field, starts, 2 * steps)
    metrics = {"scaled_rk4_step_doubling": endpoint_delta(scaled_rk4(field, starts, steps), finest_time, field.sigma)}
    if regime["target_kind"] == "moons":
        finer_field = population(regime, 2 * panels)
        finest_both = scaled_rk4(finer_field, starts, 2 * steps)
        metrics["arc_quadrature_doubling_rk4"] = endpoint_delta(finest_time, finest_both, field.sigma)
        for rho in RHOS:
            native = lambda time, x: field.at(time, x, rho)
            fine_native = lambda time, x: finer_field.at(time, x, rho)
            for method, steps_low in (("euler", 4), ("midpoint", 2)):
                time = np.linspace(0, 1, steps_low + 1)
                metrics[f"arc_quadrature_doubling_{method}4_rho{int(rho)}"] = endpoint_delta(
                    integrate(native, starts, time, method), integrate(fine_native, starts, time, method), field.sigma,
                )
    for rho in RHOS:
        native = native_rk4(field, starts, 4 * steps, rho)
        metrics[f"native_time_vs_scaled_rk4_rho{int(rho)}"] = endpoint_delta(native, finest_time, field.sigma)
    failed = {key: report for key, report in metrics.items() if not passes(report)}
    if failed:
        raise ValueError(f"No audit evaluated. Numerical validation failed for {regime['name']}: {failed}.")
    return field, metrics


def analytic_sanity():
    center = np.array([[0.8, -0.4]])
    sigma = 0.02
    fields = PopulationFlow(center, np.ones(1), sigma)
    initial = np.array([[1.1, 2], [-0.8, 0.2]])
    truth = sigma * initial + center
    np.testing.assert_allclose(scaled_rk4(fields, initial, 64), truth, atol=1e-13)
    for method, steps in (("euler", 4), ("midpoint", 2)):
        observed = integrate(lambda t, x: fields.at(t, x, 1), initial, np.linspace(0, 1, steps + 1), method)
        np.testing.assert_allclose(observed, truth, atol=1e-13)


def summarize_clouds(values, weights):
    draws = weights @ values
    return {"mean": float(values.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "by_cloud": values.tolist()}


def audit_regime(regime, field, starts, target, steps, draws, seed):
    sigma = regime["sigma"]
    clock = perf_counter()
    reference = np.stack([scaled_rk4(field, cloud, steps) for cloud in starts])
    elapsed = {"rk4_reference": perf_counter() - clock}
    arms = {"rk4_reference": reference}
    for rho in RHOS:
        native = lambda time, x: field.at(time, x, rho)
        for method, count in (("euler", 4), ("midpoint", 2)):
            name = f"{method}4_rho{int(rho)}"
            clock = perf_counter()
            time = np.linspace(0, 1, count + 1)
            arms[name] = np.stack([integrate(native, cloud, time, method) for cloud in starts])
            elapsed[name] = perf_counter() - clock
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    sampler = target_sampler(regime["target_kind"])
    arms["independent_real"] = np.stack([sampler(rng, len(cloud), sigma) for cloud in starts])
    cloud_weights = np.random.default_rng(np.random.SeedSequence([seed, 2])).multinomial(
        len(starts), np.full(len(starts), 1 / len(starts)), size=draws,
    ) / len(starts)
    metrics = {name: cloud_metrics(points, target, regime) for name, points in arms.items()}
    for name, points in arms.items():
        if name == "independent_real":
            continue
        distances = np.linalg.norm(points - reference, axis=-1) / sigma
        metrics[name]["paired_endpoint_rms_to_rk4_sigma"] = np.sqrt(np.mean(distances**2, axis=1))
    reports = {name: {key: summarize_clouds(values, cloud_weights) for key, values in scores.items()}
               for name, scores in metrics.items()}
    contrasts = {}
    for rho in RHOS:
        left, right = (metrics[f"{method}4_rho{int(rho)}"] for method in ("midpoint", "euler"))
        contrasts[f"midpoint4_minus_euler4_rho{int(rho)}"] = {
            key: summarize_clouds(values - right[key], cloud_weights) for key, values in left.items()
        }
    for method in ("euler", "midpoint"):
        left, right = (metrics[f"{method}4_rho{int(rho)}"] for rho in (1, 0))
        contrasts[f"{method}4_rho1_minus_rho0"] = {
            key: summarize_clouds(values - right[key], cloud_weights) for key, values in left.items()
        }
    return {"arms": reports, "paired_contrasts": contrasts, "integration_seconds_all_clouds": elapsed}


def run(args):
    analytic_sanity()
    index = read_config(args.root / "index.json")
    regimes = index["regimes"]
    if tuple(item["name"] for item in regimes) != REGIMES:
        raise ValueError(f"Expected all four canonical regimes at {args.root}.")
    calibrated = {}
    results = {}
    for regime in regimes:
        name = regime["name"]
        path = args.root / "data" / name / "starts.npz"
        with np.load(path, allow_pickle=False) as arrays:
            calibration = arrays["selection"][:, :CONVERGENCE_PER_CLOUD].astype(np.float64)
        panels, steps = (32, 64) if regime["sigma"] < 0.05 else (16, 48)
        flat = calibration.reshape(-1, 2)
        field, numerical = verify_numerics(regime, flat, panels, steps)
        calibrated[name] = (field, steps, path)
        results[name] = {"geometry": regime["target_kind"], "sigma": regime["sigma"],
                         "quadrature_centers": len(field.centers), "reference_steps": steps,
                         "reference_field_calls": 4 * steps, "preaudit_convergence": numerical,
                         "calibration_starts_sha256": hashlib.sha256(flat.tobytes()).hexdigest()}
        print(f"{name}: calibration passed on {len(flat)} selection starts.", flush=True)
    if not args.check_only:
        for n, regime in enumerate(regimes):
            name = regime["name"]
            field, steps, path = calibrated[name]
            with np.load(path, allow_pickle=False) as arrays:
                initial = arrays["audit"].astype(np.float64)
            if initial.shape != (index["cloud_counts"]["audit"], index["points_per_cloud"], 2):
                raise ValueError(f"The frozen audit start dimensions differ for {name}.")
            target = targets_for(args.root, regime, "audit")
            target_path = args.root / "evaluation_targets" / name / "targets.npz"
            results[name].update(audit_regime(regime, field, initial, target, steps, args.draws, args.seed + n),
                                 starts_archive_sha256=file_digest(path), target_archive_sha256=file_digest(target_path))
            print(f"{name}: scored {len(initial)} independent frozen audit clouds.", flush=True)
    write_json(args.output, {
        "protocol": {
            "source": str(args.root), "index_sha256": file_digest(args.root / "index.json"),
            "calibration_points_per_selection_cloud": CONVERGENCE_PER_CLOUD,
            "convergence_endpoint_tolerance_sigma": {"rms": CONVERGENCE_RMS_SIGMA, "max": CONVERGENCE_MAX_SIGMA},
            "check_only": args.check_only, "cloud_counts": index["cloud_counts"], "points_per_cloud": index["points_per_cloud"],
            "bootstrap_draws": args.draws, "bootstrap_seed": args.seed, "rho_values": RHOS, "cpu_threads": args.threads,
            "interpretation": "The component and e0,e1 are independent; X0=e0 and X1=m+sigma*(rho*e0+sqrt(1−rho²)*e1). "
                              "This population coupling differs from minibatch OT. Euler and explicit midpoint use four "
                              "field calls on uniform native time. RK4 uses log(1+tau) spacing in analytically transformed "
                              "coordinates y=x/sqrt(q), tau=t/sqrt(q). Its limit X1=sigma*y(1/sigma) is the same across rho.",
            "uncertainty": "Percentile intervals resample independent paired audit clouds. There are no model-fit seeds. "
                           "All contrasts use the same starts and independent target per cloud.",
        },
        "regimes": results,
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight")
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction/overnight/population_flow_audit.json")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=624131)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.draws < 2 or args.seed < 0 or args.threads < 1:
        parser.error("Use at least two draws, a nonnegative seed and positive threads.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    with threadpool_limits(limits=arguments.threads):
        run(arguments)
