"""Test zero-neural-evaluation local charts on thin surfaces in three dimensions."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from branch_chart_audit import (
    ADAPTIVE_MIN_GAIN, ADAPTIVE_SE_FACTOR, BRANCH_MAX_ITER, BRANCH_TOLERANCE, BRANCH_WEIGHT_FLOOR,
    MIN_VALIDATION_CELL, NUMERIC_MEAN_RIDGE, VARIANCE_FRACTIONS, normal_scores,
)
from flow import ROOT, write_json
from overnight_evaluation import bootstrap_weights, summarize
from quadratic_chart_audit import (
    CHART_RIDGE, EM_MAX_ITER, EM_RIDGE, EM_TOLERANCE, KMEANS_RESTARTS, array_sha, routed_tangent,
)


OUTPUT = ROOT / "results/overnight/surface_charts"
SIGMA = 0.02
SEEDS = (503, 521, 541, 587, 599)
K_VALUES = (8, 16)
STREAM = 923611
BOOTSTRAP_DRAWS = 10000
PROJECTIONS = 128
SURFACES = {
    "single_sphere": ([[0.0, 0.0, 0.0]], [1.0]),
    "nearby_shells": ([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [0.92, 1.08]),
    "crossing_spheres": ([[-0.55, 0.0, 0.0], [0.55, 0.0, 0.0]], [1.0, 1.0]),
}
METHODS = ("affine", "quadratic", "adaptive", "full_gmm")
PAIRS = (("quadratic", "affine"), ("adaptive", "quadratic"), ("adaptive", "full_gmm"), ("full_gmm", "affine"))


def unit_vectors(rng, shape):
    gaussian = rng.standard_normal((*shape, 3))
    return gaussian / np.linalg.norm(gaussian, axis=-1, keepdims=True)


def sphere_cloud(surface, rng, shape):
    centers, radii = (np.asarray(values) for values in SURFACES[surface])
    components = rng.integers(len(radii), size=shape)
    directions = unit_vectors(rng, shape)
    return centers[components] + radii[components, None] * directions + rng.normal(scale=SIGMA, size=directions.shape)


def polynomial(tangent):
    u, v = np.moveaxis(tangent, -1, 0)
    return np.stack((np.ones_like(u), u, v, u**2 - 1, u*v, v**2 - 1), axis=-1)


def estimate_branches(design, normal, beta, sigma):
    """Fit the planar branch protocol with a six-column tangent design."""
    residual = normal - design @ beta
    order = np.argsort(residual, kind="stable")
    membership = np.zeros((len(normal), 2))
    first = len(normal) // 2
    membership[order[:first], 0] = 1
    membership[order[first:], 1] = 1
    floor, ceiling = np.array(VARIANCE_FRACTIONS) * sigma**2
    ridge = NUMERIC_MEAN_RIDGE * np.eye(design.shape[1])
    previous = -np.inf
    decreases = 0
    converged = False
    for iteration in range(BRANCH_MAX_ITER + 1):
        mass = membership.sum(axis=0).clip(1e-12)
        first_weight = np.clip(mass[0] / mass.sum(), BRANCH_WEIGHT_FLOOR, 1 - BRANCH_WEIGHT_FLOOR)
        weights = np.array([first_weight, 1 - first_weight])
        gram = np.einsum("nb,ni,nj->bij", membership, design, design) + mass[:, None, None] * ridge
        rhs = (membership * normal[:, None]).T @ design
        means = np.linalg.solve(gram, rhs[..., None])[..., 0]
        deviations = normal[:, None] - design @ means.T
        variances = np.clip((membership * deviations**2).sum(axis=0) / mass, floor, ceiling)
        scales = np.sqrt(variances)
        totals = normal_scores(design, normal, means, scales) + np.log(weights)
        density = np.logaddexp(totals[:, 0], totals[:, 1])
        value = density.mean()
        decreases += int(value < previous - 1e-8)
        if abs(value - previous) <= BRANCH_TOLERANCE:
            converged = True
            break
        membership = np.exp(totals - density[:, None])
        previous = value
    return weights, means, scales, {
        "updates": iteration, "converged": converged, "loglik_decreases_over_1e-8": decreases,
        "variance_floor_hit": bool(np.isclose(variances, floor, rtol=1e-7, atol=1e-12).any()),
    }


@dataclass(frozen=True)
class Chart:
    probabilities: np.ndarray
    centers: np.ndarray
    basis: np.ndarray
    tangent_scales: np.ndarray
    normal_scales: np.ndarray
    quadratic: np.ndarray
    active: np.ndarray
    branch_weights: np.ndarray
    branch_means: np.ndarray
    branch_scales: np.ndarray

    def sample(self, starts, method):
        route, first = routed_tangent(self.probabilities, ndtr(starts[..., 0]))
        tangents = np.stack((first, starts[..., 1]), axis=-1)
        noise = starts[..., 2].copy()
        normals = self.normal_scales[route] * noise
        if method in ("adaptive", "quadratic"):
            design = polynomial(tangents)
            normals += np.sum(design * self.quadratic[route], axis=-1)
        if method == "adaptive":
            use = self.active[route]
            cells = route[use]
            components = self.branch_weights[cells]
            quantiles = ndtr(noise[use])
            branches = (quantiles >= components[:, 0]).astype(int)
            lower = branches * components[:, 0]
            masses = components[np.arange(len(cells)), branches]
            eps = np.finfo(np.float64).eps
            conditional = ndtri(np.clip((quantiles - lower) / masses, eps, 1 - eps))
            normals[use] = (np.sum(design[use] * self.branch_means[cells, branches], axis=-1)
                            + self.branch_scales[cells, branches] * conditional)
        local = np.concatenate((tangents * self.tangent_scales[route], normals[..., None]), axis=-1)
        return self.centers[route] + np.einsum("...ij,...j->...i", self.basis[route], local)


def spectral_frame(covariances):
    eigenvalues, vectors = np.linalg.eigh(covariances)
    axes = vectors[:, :, ::-1].copy()
    dominant = np.abs(axes).argmax(axis=1, keepdims=True)
    axes *= np.where(np.take_along_axis(axes, dominant, axis=1) < 0, -1.0, 1.0)
    return axes, np.sqrt(eigenvalues[:, ::-1])


def fit_chart(train, validation, kmeans):
    groups = [train[kmeans.labels_ == cell] for cell in range(kmeans.n_clusters)]
    counts = np.array([len(group) for group in groups])
    if counts.min() < 7:
        raise ValueError("A cluster has too few samples for a full-rank tangent fit.")
    masses = counts / len(train)
    centers = np.stack([group.mean(axis=0) for group in groups])
    offsets = [group - center for group, center in zip(groups, centers, strict=True)]
    covariances = np.stack([points.T @ points / (len(points) - 1) for points in offsets])
    ridge = np.maximum(CHART_RIDGE * np.trace(covariances, axis1=1, axis2=2) / 3, 1e-8)
    covariances += ridge[:, None, None] * np.eye(3)
    axes, scales = spectral_frame(covariances)
    val_labels = kmeans.predict(validation)
    quadratics, normal_scales, active, branch_weights, branch_means, branch_scales, receipts = [], [], [], [], [], [], []
    for cell, points in enumerate(offsets):
        local = points @ axes[cell]
        design = polynomial(local[:, :2] / scales[cell, :2])
        normal = local[:, 2]
        beta, _, rank, _ = np.linalg.lstsq(design, normal, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("Rank-deficient tangent polynomial.")
        residual = normal - design @ beta
        sigma = np.sqrt(residual @ residual / (len(points) - 1) + ridge[cell])
        weights, means, sigmas, stats = estimate_branches(design, normal, beta, sigma)
        val = (validation[val_labels == cell] - centers[cell]) @ axes[cell]
        gain = se = None
        if len(val) >= MIN_VALIDATION_CELL:
            val_design = polynomial(val[:, :2] / scales[cell, :2])
            one = normal_scores(val_design, val[:, 2], beta[None, :], np.array([sigma]))[:, 0]
            two = normal_scores(val_design, val[:, 2], means, sigmas) + np.log(weights)
            difference = np.logaddexp(two[:, 0], two[:, 1]) - one
            gain = float(difference.mean())
            se = float(difference.std(ddof=1) / np.sqrt(len(difference)))
        selected = gain is not None and gain > max(ADAPTIVE_MIN_GAIN, ADAPTIVE_SE_FACTOR * se)
        quadratics.append(beta)
        normal_scales.append(sigma)
        active.append(selected)
        branch_weights.append(weights)
        branch_means.append(means)
        branch_scales.append(sigmas)
        receipts.append({**stats, "train_count": len(points), "validation_count": len(val), "gain_nats": gain,
                         "gain_se": se, "use_two": selected})
    quadratic_values = np.stack(quadratics)
    arguments = (masses, centers, axes, scales[:, :2])
    parameters = (np.asarray(active), np.stack(branch_weights), np.stack(branch_means), np.stack(branch_scales))
    chart = Chart(*arguments, np.asarray(normal_scales), quadratic_values, *parameters)
    affine = Chart(*arguments, scales[:, 2], quadratic_values, *parameters)
    return affine, chart, covariances, receipts


def fit_models(train, validation, k, seed):
    start = perf_counter()
    kmeans = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=seed).fit(train)
    affine, chart, covariances, cell_receipts = fit_chart(train, validation, kmeans)
    chart_seconds = perf_counter() - start
    start = perf_counter()
    gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=1, max_iter=EM_MAX_ITER,
                          tol=EM_TOLERANCE, reg_covar=EM_RIDGE, random_state=seed, init_params="random",
                          weights_init=affine.probabilities, means_init=affine.centers,
                          precisions_init=np.linalg.inv(covariances))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        gmm.fit(train)
    axes, scales = spectral_frame(gmm.covariances_)
    full_gmm = Chart(gmm.weights_, gmm.means_, axes, scales[:, :2], scales[:, 2], affine.quadratic, affine.active,
                     affine.branch_weights, affine.branch_means, affine.branch_scales)
    models = {"affine": affine, "quadratic": chart, "adaptive": chart, "full_gmm": full_gmm}
    return models, {"kmeans_and_chart_seconds": chart_seconds, "full_gmm_seconds": perf_counter() - start,
                    "full_gmm_updates": gmm.n_iter_, "full_gmm_converged": gmm.converged_, "cells": cell_receipts,
                    "assignment_sha256": array_sha(kmeans.labels_), "active_branches": int(chart.active.sum())}


def geometry_profiles(points, surface):
    centers, radii = (np.asarray(values) for values in SURFACES[surface])
    radial = points[..., None, :] - centers
    lengths = np.linalg.norm(radial, axis=-1)
    candidates = np.abs(lengths - radii)
    sphere = np.argmin(candidates, axis=-1)
    width = np.take_along_axis(candidates, sphere[..., None], axis=-1)[..., 0] / SIGMA
    relative = np.take_along_axis(radial, sphere[..., None, None], axis=-2)[..., 0, :]
    length = np.take_along_axis(lengths, sphere[..., None], axis=-1)[..., 0]
    z = np.divide(relative[..., 2], length, out=np.zeros_like(length), where=length > 0)
    band = np.searchsorted([-1 / 3, 1 / 3], z)
    phi = np.mod(np.arctan2(relative[..., 1], relative[..., 0]), 2 * np.pi)
    azimuth = np.minimum(7, (4 * phi / np.pi).astype(np.int64))
    bins = 24 * sphere + 8 * band + azimuth
    frequencies = np.stack([np.bincount(row, minlength=24 * len(radii)) / len(row) for row in bins])
    return np.sort(width, axis=1), frequencies


def profiles(points, surface, directions):
    width, occupancy = geometry_profiles(points, surface)
    return np.sort(points @ directions, axis=1), width, occupancy


def distances(sample, target):
    projection, widths, coverage = sample
    target_projection, target_widths, target_coverage = target
    return {"sw2": np.sqrt(np.mean((projection - target_projection)**2, axis=(1, 2))),
            "support_w1_sigma": np.mean(np.abs(widths - target_widths), axis=1),
            "excess_outside_2sigma": (widths > 2).mean(axis=1) - (target_widths > 2).mean(axis=1),
            "surface_coverage_tv": np.abs(coverage - target_coverage).sum(axis=1) / 2}


def audit_surface(surface, index, seeds, count, cloud_shape, smoke):
    models, fits = {}, {}
    for seed in seeds:
        training = sphere_cloud(surface, np.random.default_rng([STREAM, index, seed, 0]), (count,))
        validation = sphere_cloud(surface, np.random.default_rng([STREAM, index, seed, 1]), (count // 2,))
        row, receipt = {}, {}
        for k in K_VALUES:
            row[k], receipt[k] = fit_models(training, validation, k, seed)
        models[seed] = row
        fits[seed] = {"training_sha256": array_sha(training), "validation_sha256": array_sha(validation), "k": receipt}
    print(f"{surface}: fitted all local and full-GMM models before creating the paired audit clouds.", flush=True)
    starts = np.random.default_rng([STREAM, index, 2]).standard_normal((*cloud_shape, 3))
    target = sphere_cloud(surface, np.random.default_rng([STREAM, index, 3]), cloud_shape)
    directions = unit_vectors(np.random.default_rng([STREAM, 4]), (PROJECTIONS,)).T
    target_profiles = profiles(target, surface, directions)
    weights = None if smoke else bootstrap_weights(len(seeds), cloud_shape[0], BOOTSTRAP_DRAWS,
                                                    np.random.default_rng([STREAM, 5]))

    def reduce_metrics(metrics):
        return {name: ({"mean": float(values.mean())} if weights is None else summarize(values, weights))
                for name, values in metrics.items()}

    floor = [distances(profiles(sphere_cloud(surface, np.random.default_rng([STREAM, index, seed, 6]), cloud_shape),
                                surface, directions), target_profiles) for seed in seeds]
    score_grid = {}
    for k in K_VALUES:
        raw = {}
        for name in METHODS:
            records = [distances(profiles(models[seed][k][name].sample(starts, name), surface, directions),
                                 target_profiles) for seed in seeds]
            raw[name] = {metric: np.stack([scores[metric] for scores in records]) for metric in records[0]}
        pairs = {f"{left}_minus_{right}": reduce_metrics({metric: values - raw[right][metric]
                                                         for metric, values in raw[left].items()})
                 for left, right in PAIRS}
        score_grid[k] = {"means_and_ci95": {name: reduce_metrics(metrics) for name, metrics in raw.items()},
                         "paired_differences": pairs,
                         "raw_by_seed_and_cloud": {name: {metric: values.tolist() for metric, values in scores.items()}
                                                   for name, scores in raw.items()}}
    return {"fit_by_seed": fits, "audit_starts_sha256": array_sha(starts), "target_sha256": array_sha(target),
            "real_real": reduce_metrics({metric: np.stack([row[metric] for row in floor]) for metric in floor[0]}),
            "k": score_grid}


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    count = 768 if args.smoke else 8192
    cloud_shape = (3, 128) if args.smoke else (16, 2048)
    protocol = {"smoke": args.smoke, "sigma": SIGMA, "fit_seeds": seeds, "k": K_VALUES,
                "surfaces_center_and_radii": SURFACES, "training_points": count, "validation_points": count // 2,
                "audit_cloud_shape": cloud_shape, "projections": PROJECTIONS, "root_stream": STREAM,
                "bootstrap_draws": 0 if args.smoke else BOOTSTRAP_DRAWS,
                "branch_choice": "Pick two where held-out conditional normal log-density gain exceeds both .01 "
                                 "and 1.96 standard errors in a cell with at least 32 validation points.",
                "tangent_design": "PCA tangent coordinates u and v, with basis (1, u, v, u²−1, uv, v²−1).",
                "full_gmm": "One EM fit initialized from the matched K-means full affine mixture.",
                "primary": "Adaptive minus quadratic support-distance W1/sigma at K=8 on nearby shells.",
                "secondary": "Other surfaces, K=16, SW2 and 24 equal-area angular bins per nearest sphere.",
                "pairing": "Fresh disjoint clouds shared by all methods, K and fit seeds. The three K-means arms "
                           "also share routes and both tangent samples. Intervals cross paired seeds and clouds.",
                "geometry": "Centers and radii define synthetic data and exact audit-only support distances. "
                            "They are withheld from fitting. Nearest-sphere assignment can be ambiguous at crossings.",
                "neural_evaluations": 0}
    write_json(args.output / "protocol.json", protocol)
    results = {name: audit_surface(name, index, seeds, count, cloud_shape, args.smoke)
               for index, name in enumerate(SURFACES)}
    write_json(args.output / "results.json", {"protocol": protocol, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output = args.output or (OUTPUT.with_name(OUTPUT.name + "_smoke") if args.smoke else OUTPUT)
    with threadpool_limits(limits=2):
        run(args)
