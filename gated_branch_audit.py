"""Test tangent-dependent normal branch prevalence on nearby arcs."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit, logsumexp, ndtr, ndtri
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from branch_chart_audit import (
    ADAPTIVE_MIN_GAIN, ADAPTIVE_SE_FACTOR, BRANCH_MAX_ITER, BRANCH_TOLERANCE, BRANCH_WEIGHT_FLOOR,
    MIN_VALIDATION_CELL, NUMERIC_MEAN_RIDGE, VARIANCE_FRACTIONS, features, fit_branch_cell, normal_scores,
)
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize
from quadratic_chart_audit import (
    BOOTSTRAP_DRAWS, KMEANS_RESTARTS, LOG_2PI, TRAIN_POINTS, Chart, array_sha, fit_em, fitted_charts,
    routed_tangent, software_receipt,
)


OUTPUT = ROOT / "results/overnight/gated_branch"
METHODS = ("one", "constant", "logistic", "forced_constant", "forced_logistic", "em")
LAWS = ("stationary", "varying", "rare_varying")
SEEDS = (811, 829, 853, 877, 907)
K_GRID = (8, 16)
RADII = np.array([0.93, 1.07])
ANGLE = 0.76 * np.pi
SIGMA = 0.018
VALIDATION_POINTS = 4096
AUDIT_CLOUDS = 16
POINTS_PER_CLOUD = 2048
PROJECTIONS = 128
ANGLE_BINS = 24
DATA_SEED = 967031
AUDIT_SEED = 314617
BOOTSTRAP_SEED = 498809
GATE_LIMIT = float(logit(1 - BRANCH_WEIGHT_FLOOR))
GATE_U_MAX = 3.0
GATE_SLOPE_RIDGE = 0.002
GATE_MAX_ITER = 12
GATE_TOLERANCE = 1e-8


def outer_probability(theta, law):
    if law == "stationary":
        return np.full_like(theta, 0.5)
    direction = np.sin(4 * theta)
    if law == "varying":
        return 0.5 + 0.4 * direction
    if law == "rare_varying":
        return expit(-3 + 1.8 * direction)
    raise ValueError(f"Unknown arc law {law!r}.")


def draw(rng, points, law):
    theta = rng.uniform(-ANGLE, ANGLE, size=points)
    outer = rng.random(points) < outer_probability(theta, law)
    anchors = RADII[outer.astype(int), None] * np.column_stack((np.cos(theta), np.sin(theta)))
    return anchors + rng.normal(scale=SIGMA, size=(points, 2)), outer


def location(points):
    phi = np.arctan2(points[..., 1], points[..., 0]).clip(-ANGLE, ANGLE)
    anchors = RADII[:, None] * np.stack((np.cos(phi), np.sin(phi)), axis=-1)[..., None, :]
    signed = points[..., None, :] - anchors
    squared = np.sum(signed**2, axis=-1)
    nearest = np.argmin(squared, axis=-1)
    scale = np.sqrt(np.min(squared, axis=-1))
    bins = np.minimum(((phi + ANGLE) * ANGLE_BINS / (2 * ANGLE)).astype(int), ANGLE_BINS - 1)
    return scale, bins, nearest


def gate_design(u):
    return np.stack((np.ones_like(u), u.clip(-GATE_U_MAX, GATE_U_MAX) / GATE_U_MAX), axis=-1)


def fit_gate(design, target, initial):
    """Maximize the fixed-ridge logistic kernel using IRLS and exact boundary solutions."""
    penalty = GATE_SLOPE_RIDGE * len(design)

    def objective(beta):
        eta = design @ beta
        return float(np.mean(target * eta - np.logaddexp(0, eta)) - 0.5 * GATE_SLOPE_RIDGE * beta[1]**2)

    def gradient(beta):
        probability = expit(design @ beta)
        return design.T @ (target - probability) - np.array([0, penalty * beta[1]])

    beta = initial.copy()
    for iteration in range(GATE_MAX_ITER):
        probability = expit(design @ beta)
        weighted = design.T * (probability * (1 - probability))
        fisher = weighted @ design + np.diag([1e-10, penalty])
        step = np.linalg.solve(fisher, gradient(beta))
        step /= max(1, np.max(np.abs(step)) / 4)
        before = objective(beta)
        for cut in range(10):
            candidate = beta + (2.0 ** -cut) * step
            if objective(candidate) >= before - 1e-12:
                break
        improvement = objective(candidate) - before
        if improvement < -1e-12:
            break
        beta = candidate
        if improvement <= GATE_TOLERANCE or np.sum(np.abs(beta)) > 4 * GATE_LIMIT:
            break

    if np.sum(np.abs(beta)) <= GATE_LIMIT:
        return beta, False, iteration + 1

    # The feasible domain is |intercept| + |slope| <= logit(.95). On any edge the objective is concave.
    edges = []
    for intercept_sign in (-1, 1):
        for slope_sign in (-1, 1):
            start = np.array([intercept_sign * GATE_LIMIT, 0.0])
            vector = np.array([-intercept_sign * GATE_LIMIT, slope_sign * GATE_LIMIT])

            def derivative(t):
                return float(gradient(start + t * vector) @ vector)

            position = 0 if derivative(0) <= 0 else 1 if derivative(1) >= 0 else brentq(derivative, 0, 1)
            edges.append(start + position * vector)
    return max(edges, key=objective), True, iteration + 1


def shaped_log_densities(u, normal, beta, scales, gate):
    favorable = expit(gate_design(u) @ gate)
    weights = np.column_stack((favorable, 1 - favorable))
    conditional = normal_scores(features(u), normal, beta, scales) + np.log(weights)
    return conditional, np.logaddexp(conditional[:, 0], conditional[:, 1])


def normal_maximize(design, normal, memberships, var_bounds):
    means, variances = [], []
    for member in memberships.T:
        mass = max(float(member.sum()), 1e-12)
        weighted = design.T * member
        system = weighted @ design + NUMERIC_MEAN_RIDGE * max(mass, 1.0) * np.eye(design.shape[1])
        beta = np.linalg.solve(system, weighted @ normal)
        error = normal - design @ beta
        means.append(beta)
        variances.append((member @ error**2 / mass).clip(*var_bounds))
    return np.stack(means), np.sqrt(variances)


def logistic_initial(u, normal, single_curve, single_scale):
    design = features(u)
    residual = normal - design @ single_curve
    order = np.argsort(residual, kind="stable")
    cutoff = len(u) // 2
    membership = np.zeros((len(u), 2))
    membership[order[:cutoff], 0] = 1
    membership[order[cutoff:], 1] = 1
    p = np.clip(cutoff / len(u), BRANCH_WEIGHT_FLOOR, 1 - BRANCH_WEIGHT_FLOOR)
    bounds = np.asarray(VARIANCE_FRACTIONS) * single_scale**2
    beta, scales = normal_maximize(design, normal, membership, bounds)
    return np.array([logit(p), 0.0]), beta, scales, bounds


def fit_logistic_branch(u, normal, single_curve, single_scale):
    gate, beta, scales, bounds = logistic_initial(u, normal, single_curve, single_scale)
    design, logits = features(u), gate_design(u)
    previous = -np.inf
    outside_tolerance, boundary_hits, irls_steps, drops = True, 0, 0, 0
    for index in range(BRANCH_MAX_ITER + 1):
        members, density = shaped_log_densities(u, normal, beta, scales, gate)
        loss = float(density.mean() - 0.5 * GATE_SLOPE_RIDGE * gate[1]**2)
        drops += loss < previous - 1e-8
        if abs(loss - previous) <= BRANCH_TOLERANCE:
            outside_tolerance = False
            break
        if index == BRANCH_MAX_ITER:
            break
        resp = np.exp(members - density[:, None])
        gate, boundary, steps = fit_gate(logits, resp[:, 0], gate)
        beta, scales = normal_maximize(design, normal, resp, bounds)
        boundary_hits += boundary
        irls_steps += steps
        previous = loss
    return gate, beta, scales, {"em_updates": index, "converged": not outside_tolerance,
                                "penalized_likelihood_decreases_over_1e-8": int(drops),
                                "irls_updates": irls_steps, "gate_boundary_updates": boundary_hits,
                                "fitted_clipped_tangent_gate_slope": float(gate[1]),
                                "any_variance_at_floor": bool(np.any(np.isclose(scales**2, bounds[0], rtol=1e-7, atol=1e-12))),
                                "any_variance_at_ceiling": bool(np.any(np.isclose(scales**2, bounds[1], rtol=1e-7, atol=1e-12)))}


@dataclass(frozen=True)
class GatedChart:
    single: Chart
    gates: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    use_two: np.ndarray

    def log_density(self, points):
        shape = points.shape[:-1]
        points = points.reshape(-1, 2)
        mixture = []
        for cell, center in enumerate(self.single.centers):
            local = (points - center) @ self.single.axes[cell]
            sx = self.single.tangent_scale[cell]
            u, normal = local[:, 0] / sx, local[:, 1]
            if self.use_two[cell]:
                _, conditional = shaped_log_densities(u, normal, self.means[cell], self.scales[cell], self.gates[cell])
            else:
                conditional = normal_scores(features(u), normal, self.single.curve[cell:cell + 1],
                                            self.single.normal_scale[cell:cell + 1])[:, 0]
            mixture.append(np.log(self.single.probabilities[cell]) - LOG_2PI / 2 - np.log(sx) - u**2 / 2 + conditional)
        return logsumexp(mixture, axis=0).reshape(shape)

    def sample(self, starts, uniform):
        cells, u = routed_tangent(self.single.probabilities, uniform)
        beta, sigma = self.single.curve[cells], self.single.normal_scale[cells]
        v = starts[..., 1].astype(np.float64)
        active = self.use_two[cells]
        if active.any():
            chosen = cells[active]
            first = expit(np.sum(gate_design(u[active]) * self.gates[chosen], axis=-1))
            r = ndtr(v[active])
            branch = (r >= first).astype(int)
            within = np.where(branch == 0, r / first, (r - first) / (1 - first))
            eps = np.finfo(np.float64).eps
            v[active] = ndtri(within.clip(eps, 1 - eps))
            beta[active] = self.means[chosen, branch]
            sigma[active] = self.scales[chosen, branch]
        normal = np.sum(features(u) * beta, axis=-1) + sigma * v
        local = np.stack((self.single.tangent_scale[cells] * u, normal), axis=-1)
        return self.single.centers[cells] + np.einsum("...ij,...j->...i", self.single.axes[cells], local)


def validate_branch(u, normal, single_beta, single_scale, gate, beta, scales):
    if len(u) < MIN_VALIDATION_CELL:
        return False, {"mean_conditional_gain": None, "conditional_gain_se": None}
    one = normal_scores(features(u), normal, single_beta[None, :], np.asarray([single_scale]))[:, 0]
    _, fitted = shaped_log_densities(u, normal, beta, scales, gate)
    gains = fitted - one
    mean, se = float(gains.mean()), float(gains.std(ddof=1) / np.sqrt(len(gains)))
    return mean > max(ADAPTIVE_MIN_GAIN, ADAPTIVE_SE_FACTOR * se), {"mean_conditional_gain": mean, "conditional_gain_se": se}


def fit_candidates(training, validation, kmeans, one):
    pack = {name: [] for name in ("constant", "logistic")}
    validation_ids = kmeans.predict(validation)
    for cell, center in enumerate(one.centers):
        axes, scale = one.axes[cell], one.tangent_scale[cell]
        train_uv = (training[kmeans.labels_ == cell] - center) @ axes
        valid_uv = (validation[validation_ids == cell] - center) @ axes
        u, y = train_uv[:, 0] / scale, train_uv[:, 1]
        base_beta, base_scale = one.curve[cell], one.normal_scale[cell]
        weights, constant_beta, constant_scales, constant_receipt = fit_branch_cell(u, y, base_beta, base_scale)
        logistic_gate, logistic_beta, logistic_scales, logistic_receipt = fit_logistic_branch(u, y, base_beta, base_scale)
        candidates = {"constant": (np.array([logit(weights[0]), 0.0]), constant_beta, constant_scales, constant_receipt),
                      "logistic": (logistic_gate, logistic_beta, logistic_scales, logistic_receipt)}
        for name, (gate, beta, scales, stats) in candidates.items():
            active, validation_receipt = validate_branch(valid_uv[:, 0] / scale, valid_uv[:, 1], base_beta,
                                                         base_scale, gate, beta, scales)
            details = {**stats, **validation_receipt, "validation_points": len(valid_uv), "train_points": len(train_uv),
                       "selected_two": bool(active), "fixed_gate": gate.tolist(), "branch_scales": scales.tolist()}
            pack[name].append((gate, beta, scales, active, details))
    models, receipts = {}, {}
    for name, rows in pack.items():
        gates, betas, scales, flags, detail = zip(*rows, strict=True)
        data = (one, np.stack(gates), np.stack(betas), np.stack(scales))
        models[name] = GatedChart(*data, np.asarray(flags))
        models[f"forced_{name}"] = GatedChart(*data, np.ones(len(flags), dtype=bool))
        receipts[name] = list(detail)
    return models, receipts


def fit_grid(law):
    models, reports = {}, {}
    for seed in SEEDS:
        train, _ = draw(np.random.default_rng([DATA_SEED, seed, 0]), TRAIN_POINTS, law)
        validation, _ = draw(np.random.default_rng([DATA_SEED, seed, 1]), VALIDATION_POINTS, law)
        grids, receipts = {}, {}
        for k in K_GRID:
            started = perf_counter()
            kmeans = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=seed).fit(train)
            charts, counts, covariance = fitted_charts(train, kmeans.labels_, k)
            partition_seconds = perf_counter() - started
            started = perf_counter()
            candidates, branch_receipts = fit_candidates(train, validation, kmeans, charts["quadratic"])
            branches_seconds = perf_counter() - started
            started = perf_counter()
            em, em_receipt = fit_em(train, charts["affine"], covariance, seed)
            em_seconds = perf_counter() - started
            grids[k] = {"one": charts["quadratic"], **candidates, "em": em}
            receipts[k] = {"counts": counts.tolist(), "train_assignments_sha256": array_sha(kmeans.labels_),
                           "cell_partition_seconds": partition_seconds, "fit_both_normal_candidates_seconds": branches_seconds,
                           "full_gmm_seconds": em_seconds, "full_gmm": em_receipt, "cell_branches": branch_receipts,
                           "train_validation_mean_log_density": {name: float(model.log_density(validation).mean())
                                                                 for name, model in grids[k].items()}}
        models[seed], reports[seed] = grids, {"by_k": receipts, "training_sha256": array_sha(train),
                                               "validation_sha256": array_sha(validation)}
    return models, reports


def occupy(bins, branch):
    index = np.arange(len(bins))[:, None] * (2 * ANGLE_BINS) + 2 * bins + branch
    return np.bincount(index.ravel(), minlength=len(bins) * 2 * ANGLE_BINS).reshape(-1, ANGLE_BINS, 2) / bins.shape[1]


def outer_rate(joint):
    mass = joint.sum(axis=2)
    return np.divide(joint[:, :, 1], mass, out=np.zeros_like(mass), where=mass > 0)


def evaluate(points, target):
    radius, bins, branch = location(points)
    joint = occupy(bins, branch)
    fit_angle, target_angle = joint.sum(axis=-1), target["joint"].sum(axis=-1)
    conditional = outer_rate(joint)
    bias = (joint[:, :, 1] - target["joint"][:, :, 1]).sum(axis=1)
    projection = np.sort(points @ target["directions"], axis=1)
    return {
        "conditional_outer_mae": np.sum(np.abs(conditional - target["conditional"]) * target_angle, axis=1),
        "outer_mass_abs_error": np.abs(bias), "outer_mass_signed_bias": bias,
        "branch_angle_joint_tv": 0.5 * np.abs(joint - target["joint"]).sum(axis=(1, 2)),
        "angle_marginal_tv": 0.5 * np.abs(fit_angle - target_angle).sum(axis=1),
        "sw2": np.sqrt(np.mean((projection - target["sorted_projections"])**2, axis=(1, 2))),
        "support_w1_sigma": np.mean(np.abs(np.sort(radius / SIGMA, axis=1) - target["sorted_radius"]), axis=1),
        "target_angle_mass_at_empty_generated_bins": np.sum(target_angle * (fit_angle == 0), axis=1),
    }, conditional


def audit_data(law):
    starts, targets, components = [], [], []
    for index in range(AUDIT_CLOUDS):
        starts.append(np.random.default_rng([AUDIT_SEED, index, 0]).standard_normal((POINTS_PER_CLOUD, 2)))
        points, outer = draw(np.random.default_rng([AUDIT_SEED, index, 1]), POINTS_PER_CLOUD, law)
        targets.append(points)
        components.append(outer)
    starts, targets, components = np.stack(starts), np.stack(targets), np.stack(components)
    angles = np.pi * np.arange(PROJECTIONS) / PROJECTIONS
    directions = np.stack((np.cos(angles), np.sin(angles)))
    radius, bins, branch = location(targets)
    joint = occupy(bins, branch)
    return starts, {"targets": targets, "directions": directions, "joint": joint, "conditional": outer_rate(joint),
                    "sorted_radius": np.sort(radius / SIGMA, axis=1),
                    "sorted_projections": np.sort(targets @ directions, axis=1),
                    "true_outer_fraction": float(components.mean()), "nearest_outer_fraction": float(branch.mean()),
                    "nearest_classification_error": float(np.mean(branch != components))}


def summarize_grid(law, models, fit_reports):
    starts, target = audit_data(law)
    uniform = ndtr(starts[..., 0])
    weights = bootstrap_weights(len(SEEDS), AUDIT_CLOUDS, BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    comparisons = (("logistic", "constant"), ("forced_logistic", "forced_constant"), ("logistic", "one"),
                   ("constant", "one"), ("logistic", "em"))
    reports = {}
    for k in K_GRID:
        by_seed, rates = {}, {name: [] for name in METHODS}
        for seed in SEEDS:
            grid, evaluated = models[seed][k], {}
            reuse = {}
            for method in ("one", "forced_constant", "forced_logistic", "constant", "logistic", "em"):
                model = grid[method]
                if method in ("constant", "logistic") and not model.use_two.any():
                    evaluated[method], profile = reuse["one"]
                elif method in ("constant", "logistic") and model.use_two.all():
                    evaluated[method], profile = reuse[f"forced_{method}"]
                else:
                    evaluated[method], profile = evaluate(model.sample(starts, uniform), target)
                reuse[method] = evaluated[method], profile
                rates[method].append(profile)
            by_seed[seed] = evaluated
        names = tuple(by_seed[SEEDS[0]]["one"])
        matrices = {method: {measure: np.stack([by_seed[seed][method][measure] for seed in SEEDS])
                             for measure in names} for method in METHODS}
        paired = {f"{left}_minus_{right}": {measure: summarize(matrices[left][measure] - matrices[right][measure], weights)
                                            for measure in names} for left, right in comparisons}
        windows = {method: np.mean(np.stack(curves), axis=(0, 1)).tolist() for method, curves in rates.items()}
        reports[k] = {"metrics": {method: {measure: summarize(v, weights) for measure, v in row.items()}
                                  for method, row in matrices.items()}, "paired": paired,
                      "mean_conditional_by_angle_bin": windows,
                      "raw_by_seed_and_cloud": {method: {metric: values.tolist() for metric, values in row.items()}
                                                for method, row in matrices.items()}}
    return {"law": law, "actual_target_outer_fraction": target["true_outer_fraction"],
            "nearest_target_outer_fraction": target["nearest_outer_fraction"],
            "target_nearest_label_error": target["nearest_classification_error"],
            "target_outer_fraction_by_angle_bin": target["conditional"].mean(axis=0).tolist(),
            "starts_sha256": array_sha(starts), "targets_sha256": array_sha(target["targets"]),
            "fit_by_seed": fit_reports, "by_k": reports}


def specification():
    return {
        "geometry": {"radii": RADII.tolist(), "angle_limit_radians": ANGLE, "noise_sigma": SIGMA},
        "laws": {"stationary": "P(outer|theta)=.5", "varying": "P(outer|theta)=.5+.4 sin(4 theta)",
                 "rare_varying": "P(outer|theta)=expit(-3+1.8 sin(4 theta))"},
        "seeds": list(SEEDS), "k_grid": list(K_GRID), "train_points": TRAIN_POINTS, "validation_points": VALIDATION_POINTS,
        "audit_shape": [AUDIT_CLOUDS, POINTS_PER_CLOUD, 2], "projection_count": PROJECTIONS,
        "data_seed": DATA_SEED, "audit_seed": AUDIT_SEED, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS, "kmeans_n_init": KMEANS_RESTARTS,
        "em_max_updates": BRANCH_MAX_ITER, "em_tolerance": BRANCH_TOLERANCE,
        "common_initialization": "Each candidate uses the identical deterministic split at the median train residual "
                                 "of the single quadratic chart, including the same initial means, variances and weight.",
        "variance_bounds_relative_to_single": list(VARIANCE_FRACTIONS), "minimum_branch_probability": BRANCH_WEIGHT_FLOOR,
        "gate": {"equation": "expit(intercept + slope * clip(u,-3,3)/3)", "ridge_on_slope_per_observation": GATE_SLOPE_RIDGE,
                 "max_irls_updates": GATE_MAX_ITER, "irls_mean_objective_tolerance": GATE_TOLERANCE,
                 "domain": "Constrained |intercept|+|slope| <= logit(.95), with exact concave boundary optimization."},
        "cell_selection": {"validate_after": "Fit both candidates on train records, then assign independent train-only "
                                            "validation to the frozen K-means centers.", "minimum_records": MIN_VALIDATION_CELL,
                           "branch_gain_threshold": [ADAPTIVE_MIN_GAIN, f"{ADAPTIVE_SE_FACTOR}×SE, take larger"]},
        "primary": "Rare-varying K8 adaptive logistic minus adaptive constant MAE of conditional outer branch prevalence.",
        "angle_bins": {"count": ANGLE_BINS, "edges": "fixed equal bins in bounded observed polar angle",
                       "conditional_mae": "weighted by target angular mass. Empty model bins are assigned zero and audited.",
                       "assignment": "Nearest of the two bounded exact arcs. The analytical law appears in evaluation only."},
        "secondary": "Stationary and varying laws, K16, forced variants, single quadratic and full GMM, outer mass, joint "
                     "branch-and-angle TV, angle TV, global SW2, and support distance W1/σ.",
    }


def figure(results, path):
    import matplotlib.pyplot as plt

    colors = {"one": ("#706c65", "Single"), "constant": ("#b65b3f", "Constant"),
              "logistic": ("#28766f", "Logistic"), "em": ("#4d5799", "Full EM")}
    titles = ("Stationary proportions", "Angle-varying proportions", "Rare angle-varying outer arc")
    edges = np.linspace(-ANGLE, ANGLE, ANGLE_BINS + 1)
    angles = (edges[:-1] + edges[1:]) / 2
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 4.6), sharex=True, sharey="col", layout="constrained")
    for col, result in enumerate(results):
        for row, k in enumerate(K_GRID):
            ax = axes[row, col]
            ax.plot(angles, result["target_outer_fraction_by_angle_bin"], ls="--", color="#1b2028", label="Real", lw=1.2)
            key = k if k in result["by_k"] else str(k)
            for method, (color, label) in colors.items():
                ax.plot(angles, result["by_k"][key]["mean_conditional_by_angle_bin"][method], label=label, color=color, lw=1)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(f"K={k}\nOuter-arc fraction")
            if row == 0:
                ax.set_title(titles[col])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5, frameon=False)
    fig.supxlabel("Observed polar angle, radians")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def run(output):
    settings = specification()
    path = output / "protocol.json"
    if path.is_file() and read_config(path) != settings:
        raise ValueError("Use a separate output directory for a different experiment.")
    write_json(path, settings)
    started = perf_counter()
    results = []
    for law in LAWS:
        models, receipts = fit_grid(law)
        print(f"Locked train-only branch choices for {law}.", flush=True)
        results.append(summarize_grid(law, models, receipts))
        print(f"Completed held-out {law} audit.", flush=True)
    write_json(output / "results.json", {
        "protocol_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "laws": results,
        "fit_and_audit_seconds": perf_counter() - started, "software": software_receipt(),
        "compute": "Zero neural calls. The logistic branch uses one extra coefficient per split cell and a sigmoid "
                   "in addition to the constant branch's normal quantile routing.",
        "scope": "Paired crossed seed and cloud intervals are pointwise. Nearest branch classification is used "
                 "only in evaluation. A linear gate is monotone within each cell's clipped standardized tangent. "
                 "Branch labels and probabilities can swap between neighboring cells.",
    })
    figure(results, output / "profiles.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive CPU thread count.")
    with threadpool_limits(limits=args.threads):
        run(args.output)
