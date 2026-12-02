"""Test whether local charts need two normal branches when nearby curves share a cell."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from quadratic_chart_audit import (
    AUDIT_ROOT, BOOTSTRAP_DRAWS, CHART_RIDGE, DENSITY_POINTS, EM_MAX_ITER, EM_RIDGE, EM_TOLERANCE, HARD_REGIME,
    KMEANS_RESTARTS, K_VALUES, LOG_2PI, TRAIN_DATA_SEED, TRAIN_POINTS, Chart, array_sha, audit_inputs, fit_em,
    fitted_charts, metrics, routed_tangent, software_receipt, training_draw,
)


OUTPUT = ROOT / "results/overnight/branch_chart"
CROSSING = "crossing_arcs_002"
CROSSING_CENTERS = np.array([[-0.55, 0], [0.55, 0]])
CROSSING_ANGLE = 0.85 * np.pi
BRANCH_STREAM = 2
METHODS = ("one", "two", "adaptive", "em")
BRANCH_MAX_ITER = 60
BRANCH_TOLERANCE = 1e-5
BRANCH_WEIGHT_FLOOR = 0.05
VARIANCE_FRACTIONS = (0.025, 4.0)
NUMERIC_MEAN_RIDGE = 1e-10
MIN_VALIDATION_CELL = 32
ADAPTIVE_MIN_GAIN = 0.01
ADAPTIVE_SE_FACTOR = 1.96
BOOTSTRAP_SEED = 885397


def crossing_arcs(rng, count, sigma):
    centers = CROSSING_CENTERS[rng.integers(2, size=count)]
    angle = rng.uniform(-CROSSING_ANGLE, CROSSING_ANGLE, size=count)
    return centers + np.column_stack((np.cos(angle), np.sin(angle))) + rng.normal(scale=sigma, size=(count, 2))


def crossing_distance(points):
    relative = points[..., None, :] - CROSSING_CENTERS
    angle = np.arctan2(relative[..., 1], relative[..., 0]).clip(-CROSSING_ANGLE, CROSSING_ANGLE)
    unit = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    return np.sqrt(np.min(np.sum((relative - unit)**2, axis=-1), axis=-1))


def draw(regime, seed, stage, count):
    if regime["name"] == CROSSING:
        rng = np.random.default_rng([TRAIN_DATA_SEED, seed, stage])
        return crossing_arcs(rng, count, regime["sigma"])
    return training_draw(regime, seed, stage, count)


def features(u):
    return np.stack((np.ones_like(u), u, u**2 - 1), axis=-1)


def normal_scores(design, normal, means, sigmas):
    standardized = (normal[:, None] - design @ means.T) / sigmas
    return -LOG_2PI / 2 - np.log(sigmas) - standardized**2 / 2


def fit_branch_cell(u, normal, one_beta, one_sigma):
    design = features(u)
    residual = normal - design @ one_beta
    sides = np.zeros((len(u), 2))
    rank = np.argsort(residual, kind="stable")
    sides[rank[:len(u) // 2], 0] = 1
    sides[rank[len(u) // 2:], 1] = 1
    lower, upper = np.array(VARIANCE_FRACTIONS) * one_sigma**2
    baseline = float(normal_scores(design, normal, one_beta[None, :], np.array([one_sigma])).mean())

    def maximize(responsibilities):
        mass = np.maximum(responsibilities.sum(axis=0), 1e-12)
        first = (mass[0] / mass.sum()).clip(BRANCH_WEIGHT_FLOOR, 1 - BRANCH_WEIGHT_FLOOR)
        weights = np.array([first, 1.0 - first])
        covariances, coefficients = [], []
        for member, count in zip(responsibilities.T, mass, strict=True):
            weighted = design.T * member
            gram = weighted @ design + NUMERIC_MEAN_RIDGE * max(1.0, count) * np.eye(design.shape[1])
            beta = np.linalg.solve(gram, weighted @ normal)
            error = normal - design @ beta
            variance = (member @ error**2 / count).clip(lower, upper)
            coefficients.append(beta)
            covariances.append(variance)
        return weights, np.stack(coefficients), np.sqrt(covariances)

    weights, means, sigmas = maximize(sides)
    previous = -np.inf
    decreases = 0
    converged = False
    for iteration in range(BRANCH_MAX_ITER + 1):
        scores = normal_scores(design, normal, means, sigmas) + np.log(weights)
        density = np.logaddexp(scores[:, 0], scores[:, 1])
        score = float(density.mean())
        decreases += score < previous - 1e-8
        if abs(score - previous) <= BRANCH_TOLERANCE:
            converged = True
            break
        if iteration == BRANCH_MAX_ITER:
            break
        weights, means, sigmas = maximize(np.exp(scores - density[:, None]))
        previous = score
    receipt = {
        "em_updates": iteration, "converged": converged, "loglik_decreases_over_1e-8": int(decreases),
        "weights": weights.tolist(), "branch_normal_scales": sigmas.tolist(),
        "any_variance_at_floor": bool(np.any(np.isclose(sigmas**2, lower, rtol=1e-7, atol=1e-12))),
        "any_variance_at_ceiling": bool(np.any(np.isclose(sigmas**2, upper, rtol=1e-7, atol=1e-12))),
        "train_conditional_gain_nats": score - baseline,
    }
    return weights, means, sigmas, receipt


@dataclass(frozen=True)
class BranchChart:
    single: Chart
    weights: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    use_two: np.ndarray

    def log_density(self, points):
        shape = points.shape[:-1]
        points = points.reshape(-1, 2)
        densities = []
        for cell, center in enumerate(self.single.centers):
            local = (points - center) @ self.single.axes[cell]
            sx = self.single.tangent_scale[cell]
            u, normal = local[:, 0] / sx, local[:, 1]
            design = features(u)
            if self.use_two[cell]:
                values = normal_scores(design, normal, self.means[cell], self.scales[cell]) + np.log(self.weights[cell])
                conditional = np.logaddexp(values[:, 0], values[:, 1])
            else:
                conditional = normal_scores(design, normal, self.single.curve[cell:cell + 1],
                                            self.single.normal_scale[cell:cell + 1])[:, 0]
            tangent = -LOG_2PI / 2 - np.log(sx) - u**2 / 2
            densities.append(np.log(self.single.probabilities[cell]) + tangent + conditional)
        return logsumexp(densities, axis=0).reshape(shape)

    def sample(self, starts, uniform):
        cells, u = routed_tangent(self.single.probabilities, uniform)
        design = features(u)
        beta = self.single.curve[cells]
        v = starts[..., 1].astype(np.float64)
        sigmas = self.single.normal_scale[cells]
        active = self.use_two[cells]
        if active.any():
            active_cells = cells[active]
            quantiles = ndtr(v[active])
            first = self.weights[active_cells, 0]
            branch = (quantiles >= first).astype(int)
            lower = np.where(branch == 0, 0, first)
            local = (quantiles - lower) / self.weights[active_cells, branch]
            eps = np.finfo(np.float64).eps
            v[active] = ndtri(local.clip(eps, 1 - eps))
            beta[active] = self.means[active_cells, branch]
            sigmas[active] = self.scales[active_cells, branch]
        normal = np.sum(beta * design, axis=-1) + sigmas * v
        plane = np.stack((self.single.tangent_scale[cells] * u, normal), axis=-1)
        return self.single.centers[cells] + np.einsum("...ij,...j->...i", self.single.axes[cells], plane)


def fit_branches(points, labels, validation, validation_labels, single):
    weights, betas, sigmas, choose, receipts = [], [], [], [], []
    for cell, center in enumerate(single.centers):
        axes, scale = single.axes[cell], single.tangent_scale[cell]
        training = (points[labels == cell] - center) @ axes
        u, y = training[:, 0] / scale, training[:, 1]
        w, beta, sigma, receipt = fit_branch_cell(u, y, single.curve[cell], single.normal_scale[cell])
        val = (validation[validation_labels == cell] - center) @ axes
        gain, se = None, None
        if len(val) >= MIN_VALIDATION_CELL:
            design = features(val[:, 0] / scale)
            one = normal_scores(design, val[:, 1], single.curve[cell:cell + 1], single.normal_scale[cell:cell + 1])[:, 0]
            both = normal_scores(design, val[:, 1], beta, sigma) + np.log(w)
            differences = np.logaddexp(both[:, 0], both[:, 1]) - one
            gain = float(differences.mean())
            se = float(differences.std(ddof=1) / np.sqrt(len(differences)))
        picked = gain is not None and gain > max(ADAPTIVE_MIN_GAIN, ADAPTIVE_SE_FACTOR * se)
        weights.append(w)
        betas.append(beta)
        sigmas.append(sigma)
        choose.append(picked)
        receipts.append({**receipt, "train_points": len(training), "validation_points": len(val),
                         "validation_gain_nats": gain, "validation_gain_se": se, "adaptive_picks_two": bool(picked)})
    parameters = tuple(np.stack(value) for value in (weights, betas, sigmas))
    return (BranchChart(single, *parameters, np.ones(len(choose), dtype=bool)),
            BranchChart(single, *parameters, np.asarray(choose)), receipts)


def fit_grid(regime):
    charts, reports = {}, {}
    for seed in regime["training_seeds"]:
        training, count_validation, branch_validation = (
            draw(regime, seed, stage, count)
            for stage, count in ((0, TRAIN_POINTS), (1, DENSITY_POINTS), (BRANCH_STREAM, DENSITY_POINTS))
        )
        grid = {name: {} for name in METHODS}
        scores = {name: {} for name in METHODS}
        rows = {}
        for k in K_VALUES:
            started = perf_counter()
            kmeans = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=seed).fit(training)
            validation_labels = kmeans.predict(branch_validation)
            base, counts, covariances = fitted_charts(training, kmeans.labels_, k)
            base_seconds = perf_counter() - started
            started = perf_counter()
            two, adaptive, cells = fit_branches(training, kmeans.labels_, branch_validation, validation_labels,
                                                base["quadratic"])
            branch_seconds = perf_counter() - started
            started = perf_counter()
            em, em_receipt = fit_em(training, base["affine"], covariances, seed)
            em_seconds = perf_counter() - started
            candidates = {"one": base["quadratic"], "two": two, "adaptive": adaptive, "em": em}
            for method, model in candidates.items():
                grid[method][k] = model
                scores[method][k] = float(model.log_density(count_validation).mean())
            rows[k] = {"counts": counts.tolist(), "train_assignment_sha256": array_sha(kmeans.labels_),
                       "fixed_partition_and_base_seconds": base_seconds, "conditional_em_seconds": branch_seconds,
                       "full_em_seconds": em_seconds, "full_em_fit": em_receipt, "cells": cells}
        charts[seed] = grid
        reports[seed] = {"grid": rows, "mean_validation_log_density": scores,
                         "selected_k": {method: max(K_VALUES, key=lambda k: (scores[method][k], -k)) for method in METHODS},
                         "training_sha256": array_sha(training), "branch_validation_sha256": array_sha(branch_validation),
                         "k_validation_sha256": array_sha(count_validation)}
    return charts, reports


def heldout_clouds(audit_root, manifest, regime):
    if regime["name"] != CROSSING:
        return audit_inputs(audit_root, manifest, regime)
    starts, samples = [], []
    for cloud in range(manifest["cloud_counts"]["audit"]):
        a, b = np.random.SeedSequence([manifest["seed"], 5, 1, cloud]).spawn(2)
        count = manifest["points_per_cloud"]
        starts.append(np.random.default_rng(a).standard_normal((count, 2), dtype=np.float32))
        samples.append(crossing_arcs(np.random.default_rng(b), count, regime["sigma"]))
    starts, points = np.stack(starts), np.stack(samples)
    angle = np.arange(regime["projections"]) * np.pi / regime["projections"]
    directions = np.stack((np.cos(angle), np.sin(angle)))
    support = np.sort(crossing_distance(points) / regime["sigma"], axis=1)
    target = {"targets": points, "directions": directions, "projections": np.sort(points @ directions, axis=1),
              "support": support, "outside_2sigma": np.mean(support > 2, axis=1)}
    return starts, target, {"audit_seed_sequence": [manifest["seed"], 5, 1, "cloud"]}


def measure(samples, target, regime):
    if regime["name"] != CROSSING:
        return metrics(samples, target, regime)
    projected = np.sort(samples @ target["directions"], axis=1)
    support = np.sort(crossing_distance(samples) / regime["sigma"], axis=1)
    return {"sw2": np.sqrt(np.mean((projected - target["projections"])**2, axis=(1, 2))),
            "support_w1_sigma": np.mean(np.abs(support - target["support"]), axis=1),
            "excess_outside_2sigma": np.mean(support > 2, axis=1) - target["outside_2sigma"]}


def model_size(seed_reports):
    counts = {str(k): [] for k in (*K_VALUES, "selected")}
    for seed, receipt in seed_reports.items():
        for setting in (*K_VALUES, "selected"):
            k = receipt["selected_k"]["adaptive"] if setting == "selected" else setting
            cells = receipt["grid"][k]["cells"]
            active = [row for row in cells if row["adaptive_picks_two"]]
            counts[str(setting)].append({
                "seed": seed, "k_tangent_cells": k, "normal_branches": k + len(active),
                "active_two_branch_cells": len(active),
                "sample_probability_using_two_branches": sum(row["train_points"] for row in active) / TRAIN_POINTS,
                "active_two_branch_fits_nonconverged_at_cap": sum(not row["converged"] for row in active),
            })
    return counts


def audit_regime(audit_root, manifest, regime):
    models, reports = fit_grid(regime)
    print(f"Locked train-only branch and K choices for {regime['name']}.", flush=True)
    starts, targets, provenance = heldout_clouds(audit_root, manifest, regime)
    uniform = ndtr(starts[..., 0].astype(np.float64))
    seeds = regime["training_seeds"]
    weights = bootstrap_weights(len(seeds), len(starts), BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    by_seed, matched_routes = {}, {}
    for seed in seeds:
        choices = reports[seed]["selected_k"]
        grid = {method: {} for method in METHODS}
        for k in K_VALUES:
            one = models[seed]["one"][k]
            one_samples = one.sample(starts, uniform)
            for method in METHODS:
                chart = models[seed][method][k]
                if method in ("two", "adaptive") and (
                    not np.array_equal(chart.single.probabilities, one.probabilities)
                    or not np.array_equal(chart.single.tangent_scale, one.tangent_scale)
                ):
                    raise ValueError("Fixed K branch models must keep the same component routes and tangent scales.")
                if method == "one":
                    values = one_samples
                elif method == "adaptive" and not chart.use_two.any():
                    grid[method][k] = grid["one"][k]
                    continue
                elif method == "adaptive" and chart.use_two.all():
                    grid[method][k] = grid["two"][k]
                    continue
                else:
                    values = chart.sample(starts, uniform)
                grid[method][k] = measure(values, targets, regime)
                grid[method][k]["negative_log_density"] = -chart.log_density(targets["targets"]).mean(axis=1)
        for method in METHODS:
            grid[method]["selected"] = grid[method][choices[method]]
        by_seed[seed] = grid
        matched_routes[seed] = {method: bool(choices[method] == choices["one"]) for method in ("adaptive", "two")}
    metric_names = tuple(by_seed[seeds[0]]["one"][8])
    matrices = {name: {k: {metric: np.stack([by_seed[seed][name][k][metric] for seed in seeds])
                           for metric in metric_names} for k in (*K_VALUES, "selected")} for name in METHODS}

    def aggregate(row, reference=None):
        return {metric: summarize(values if reference is None else values - reference[metric], weights)
                for metric, values in row.items()}

    pairs = (("adaptive", "one"), ("two", "one"), ("adaptive", "em"), ("two", "em"), ("adaptive", "two"))
    convergence = [cell for receipt in reports.values() for grid in receipt["grid"].values() for cell in grid["cells"]]
    full_convergence = [grid["full_em_fit"]["converged"] for receipt in reports.values() for grid in receipt["grid"].values()]
    reference = [measure(draw(regime, seed, 20, starts.shape[0] * starts.shape[1]).reshape(starts.shape), targets, regime)
                 for seed in seeds]
    return {
        "regime": regime, "audit_shape": list(starts.shape), "audit_starts_sha256": array_sha(starts),
        "audit_targets_sha256": array_sha(targets["targets"]), "audit_provenance": provenance,
        "fit_by_seed": reports, "adaptive_model_sizes_by_seed": model_size(reports),
        "common_initial_gaussian_cloud_verified": True, "same_fixed_k_tangent_routing_verified": True,
        "selected_k_retains_one_branch_tangent_route_by_seed": matched_routes,
        "conditional_em": {"cell_fits": len(convergence), "converged": sum(row["converged"] for row in convergence),
                           "at_iteration_cap": sum(row["em_updates"] == BRANCH_MAX_ITER for row in convergence),
                           "variance_floor_hits": sum(row["any_variance_at_floor"] for row in convergence),
                           "variance_ceiling_hits": sum(row["any_variance_at_ceiling"] for row in convergence),
                           "loglik_decreases_over_1e-8": sum(row["loglik_decreases_over_1e-8"] for row in convergence)},
        "full_em": {"fits": len(full_convergence), "converged": sum(full_convergence)},
        "metrics": {method: {k: aggregate(row) for k, row in grid.items()} for method, grid in matrices.items()},
        "paired": {f"{method}_minus_{reference}": {k: aggregate(matrices[method][k], matrices[reference][k])
                                                  for k in (*K_VALUES, "selected")} for method, reference in pairs},
        "paired_adaptive_k8_minus_one_k16": aggregate(matrices["adaptive"][8], matrices["one"][16]),
        "target_to_target": aggregate({key: np.stack([row[key] for row in reference]) for key in reference[0]}),
        "raw_by_seed_and_cloud": {method: {k: {metric: values.tolist() for metric, values in row.items()}
                                         for k, row in grid.items()} for method, grid in matrices.items()},
    }


def specification(manifest, regimes):
    return {
        "regimes": regimes, "k_grid": list(K_VALUES), "kmeans_restarts": KMEANS_RESTARTS,
        "train_points": TRAIN_POINTS, "branch_validation_points": DENSITY_POINTS,
        "k_validation_points": DENSITY_POINTS, "training_streams": [TRAIN_DATA_SEED, "seed", "0/2/1 respectively"],
        "seed_clustering": "Each fit seed also fixes K-means. Fitting and both validation draws are independent.",
        "canonical_audit_seed": manifest["seed"], "audit_shape": [manifest["cloud_counts"]["audit"],
                                                                    manifest["points_per_cloud"], 2],
        "crossing_arc": {"radius": 1.0, "centers": CROSSING_CENTERS.tolist(),
                         "angle_interval_radians": [-CROSSING_ANGLE, CROSSING_ANGLE], "noise_sigma": 0.02,
                         "support_distance": "Distance to the nearest of two exact bounded circle projections.",
                         "audit_seed_sequence": [manifest["seed"], 5, 1, "cloud"]},
        "single_chart_variance_ridge": CHART_RIDGE,
        "full_em": {"max_iter": EM_MAX_ITER, "tolerance": EM_TOLERANCE, "covariance_ridge": EM_RIDGE},
        "conditional_em": {"fixed_initialization": "Split exact single-chart train residuals at empirical median.",
                           "max_iter": BRANCH_MAX_ITER, "tolerance_in_nats": BRANCH_TOLERANCE,
                           "variance_relative_to_one_normal": list(VARIANCE_FRACTIONS),
                           "minimum_weight": BRANCH_WEIGHT_FLOOR, "weighted_regression_numerical_ridge": NUMERIC_MEAN_RIDGE,
                           "polynomial_basis_in_standardized_tangent": ["1", "u", "u^2 - 1"]},
        "adaptive_branch_rule": {"assign_validation_to": "nearest frozen K-means center",
                                 "minimum_validation_cell_count": MIN_VALIDATION_CELL,
                                 "pick_two_when_gain_exceeds_max_of": [ADAPTIVE_MIN_GAIN, f"{ADAPTIVE_SE_FACTOR} × SE"],
                                 "score": "mean paired validation log-density gain in the local normal coordinate"},
        "k_rule": "Largest mean exact mixture log density on a separate train-only draw. Ties go to smaller K.",
        "primary": "Nearby arcs at fixed K=8, adaptive minus one quadratic chart width W1/σ, with global SW2 alongside.",
        "secondary": "K=16, forced two branches, full EM, crossing arcs, full K grid and train-only K choices.",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS,
                      "unit": "crossed paired training seeds and independent audit cloud indices"},
    }


def figure(results, output):
    import matplotlib.pyplot as plt

    styles = {"one": ("#426678", "One quadratic normal"), "two": ("#b56642", "Forced two normals"),
              "adaptive": ("#408578", "Adaptive 1/2 normals"), "em": ("#665288", "Full GMM EM")}
    titles = ("Thin moons", "Broad moons", "Thin ring", "Broad ring", "Nearby arcs", "Crossing arcs")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, len(titles), figsize=(11, 4.4), layout="constrained")
    positions = np.arange(len(K_VALUES) + 1)
    for col, (regime, title) in enumerate(zip(results, titles, strict=True)):
        for r, (metric, label) in enumerate((("support_w1_sigma", r"Support-distance $W_1/\sigma$"),
                                             ("sw2", r"Global $\mathrm{SW}_2$"))):
            ax = axes[r, col]
            for i, (method, (color, name)) in enumerate(styles.items()):
                values = [regime["metrics"][method][k][metric] for k in (*K_VALUES, "selected")]
                means = np.array([value["mean"] for value in values])
                bounds = np.array([value["ci95"] for value in values]).T
                errors = np.maximum(np.stack((means - bounds[0], bounds[1] - means)), 0)
                x = positions + (i - 1.5) * 0.09
                ax.errorbar(x[:-1], means[:-1], yerr=errors[:, :-1], label=name, color=color,
                            marker="o", ms=2.5, lw=0.9, capsize=1)
                ax.errorbar(x[-1], means[-1], yerr=errors[:, -1:], color=color, marker="D", ms=3, lw=0.9, capsize=1)
            ax.axhline(regime["target_to_target"][metric]["mean"], lw=0.8, ls=":", color="#737b87")
            ax.axvline(positions[-1] - 0.5, lw=0.6, color="#a6a8ad")
            ax.set_xticks(positions, (*map(str, K_VALUES), "Val."))
            ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
            if r == 0:
                ax.set_title(title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Number of tangent cells or training-only selection (Val.). Dotted line is real versus real.")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def run(audit_root, output):
    manifest = read_config(audit_root / "index.json")
    regimes = manifest["regimes"]
    if [item["name"] for item in regimes] != ["moons_002", "moons_012", "ring8_002", "ring8_012"]:
        raise ValueError("Expected the four original confirmation regimes.")
    common = {"sigma": 0.02, "training_seeds": regimes[0]["training_seeds"], "projections": regimes[0]["projections"]}
    regimes = [*regimes, {"name": HARD_REGIME, "target_kind": "nearby_arcs", **common},
               {"name": CROSSING, "target_kind": "crossing_arcs", **common}]
    spec = specification(manifest, regimes)
    path = output / "protocol.json"
    if path.is_file() and read_config(path) != spec:
        raise ValueError("Use a separate output folder for a changed protocol.")
    write_json(path, spec)
    started = perf_counter()
    results = []
    for regime in regimes:
        results.append(audit_regime(audit_root, manifest, regime))
        print(f"Completed held-out comparison for {regime['name']}.", flush=True)
    write_json(output / "results.json", {
        "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "regimes": results,
        "elapsed_fit_and_audit_seconds": perf_counter() - started, "software": software_receipt(),
        "compute": "Zero neural evaluations for every model. A two-normal cell adds one Gaussian CDF and inverse CDF "
                   "to route the normal variate, and five free parameters relative to one quadratic normal. A shared "
                   "cell count K does not match the total number of conditional normal branches or parameters.",
        "exact_density": "Per cell, multiply the Gaussian tangent density by the selected one- or two-normal "
                         "conditional density. Sum cells with their K-means proportions. Both coordinates and "
                         "all location and scale changes are accounted for in the orthonormal PCA frame.",
        "scope": "The mixture weights within a two-normal cell are constant along its tangent coordinate. Each "
                 "branch has one quadratic normal mean and one constant normal variance. Analytic support "
                 "distances enter only the held-out measurements.",
    })
    figure(results, output / "comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive CPU thread count.")
    with threadpool_limits(limits=args.threads):
        run(args.audit, args.output)
