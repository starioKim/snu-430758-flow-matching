"""Audit curvature in a zero-neural-call mixture of local quadratic coordinate maps."""

import argparse
import hashlib
import platform
import warnings
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from scipy.special import logsumexp, ndtr, ndtri
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_info, threadpool_limits

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, cloud_metrics, summarize, targets_for
from regimes import target_sampler


K_VALUES = (2, 4, 8, 16, 32)
METHODS = ("affine", "linear", "quadratic", "em")
TRAIN_POINTS = 8192
DENSITY_POINTS = 4096
TRAIN_DATA_SEED = 704371
AUDIT_ROOT = ROOT / "overnight/confirm"
OUTPUT = ROOT / "results/overnight/quadratic_chart"
BOOTSTRAP_SEED = 640183
BOOTSTRAP_DRAWS = 10000
KMEANS_RESTARTS = 5
EM_MAX_ITER = 60
EM_TOLERANCE = 1e-4
EM_RIDGE = 1e-6
CHART_RIDGE = 0.003
ARC_RADII = np.array([0.92, 1.08])
ARC_ANGLE = 0.78 * np.pi
HARD_REGIME = "nearby_arcs_002"
LOG_2PI = np.log(2 * np.pi)


def array_sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def nearby_arcs(rng, count, sigma):
    radius = ARC_RADII[rng.integers(len(ARC_RADII), size=count)]
    angle = rng.uniform(-ARC_ANGLE, ARC_ANGLE, size=count)
    centerline = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return centerline + rng.normal(scale=sigma, size=centerline.shape)


def arcs_distance(points):
    angle = np.arctan2(points[..., 1], points[..., 0]).clip(-ARC_ANGLE, ARC_ANGLE)
    unit = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    offers = points[..., None, :] - ARC_RADII[:, None] * unit[..., None, :]
    return np.sqrt(np.min(np.sum(offers**2, axis=-1), axis=-1))


def training_draw(regime, seed, stage, count):
    sampler = nearby_arcs if regime["name"] == HARD_REGIME else target_sampler(regime["target_kind"])
    rng = np.random.default_rng([TRAIN_DATA_SEED, seed, stage])
    return sampler(rng, count, regime["sigma"])


def routed_tangent(probabilities, uniform):
    edges = np.concatenate(([0.0], probabilities.cumsum()))
    cells = np.searchsorted(edges[1:-1], uniform, side="right")
    local = (uniform - edges[cells]) / probabilities[cells]
    eps = np.finfo(np.float64).eps
    return cells, ndtri(local.clip(eps, 1 - eps))


@dataclass(frozen=True)
class Chart:
    probabilities: np.ndarray
    centers: np.ndarray
    axes: np.ndarray
    tangent_scale: np.ndarray
    normal_scale: np.ndarray
    curve: np.ndarray

    def log_density(self, points):
        original_shape = points.shape[:-1]
        points = points.reshape(-1, 2)
        parts = []
        for mass, center, axes, sx, sy, beta in zip(self.probabilities, self.centers, self.axes,
                                                   self.tangent_scale, self.normal_scale, self.curve, strict=True):
            entries = (points - center) @ axes
            u = entries[:, 0] / sx
            centerline = beta[0] + beta[1] * u + beta[2] * (u**2 - 1)
            v = (entries[:, 1] - centerline) / sy
            parts.append(np.log(mass) - LOG_2PI - np.log(sx * sy) - (u**2 + v**2) / 2)
        return logsumexp(parts, axis=0).reshape(original_shape)

    def sample(self, starts, uniform):
        cells, u = routed_tangent(self.probabilities, uniform)
        beta = self.curve[cells]
        normal = beta[..., 0] + beta[..., 1] * u + beta[..., 2] * (u**2 - 1) + self.normal_scale[cells] * starts[..., 1]
        plane = np.stack((self.tangent_scale[cells] * u, normal), axis=-1)
        return self.centers[cells] + np.einsum("...ij,...j->...i", self.axes[cells], plane)


def tangent_frame(covariances):
    eigenvalues, vectors = np.linalg.eigh(covariances)
    tangent = vectors[..., -1]
    coordinate = np.argmax(np.abs(tangent), axis=-1, keepdims=True)
    sign = np.take_along_axis(tangent, coordinate, axis=-1) < 0
    tangent = np.where(sign, -tangent, tangent)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    return eigenvalues[:, ::-1], np.stack((tangent, normal), axis=-1)


def gaussian_chart(probabilities, centers, covariances):
    eigenvalues, axes = tangent_frame(covariances)
    return Chart(probabilities, centers, axes, np.sqrt(eigenvalues[:, 0]), np.sqrt(eigenvalues[:, 1]),
                 np.zeros((len(centers), 3)))


def fitted_charts(points, labels, k):
    counts = np.bincount(labels, minlength=k)
    if np.min(counts) < 4:
        raise ValueError("The quadratic chart requires at least four training points in every component.")
    groups = [points[labels == cell] for cell in range(k)]
    centers = np.stack([group.mean(axis=0) for group in groups])
    centered = [group - mean for group, mean in zip(groups, centers, strict=True)]
    sample_covariances = np.stack([group.T @ group / (len(group) - 1) for group in centered])
    ridge = np.maximum(CHART_RIDGE * np.trace(sample_covariances, axis1=1, axis2=2) / 2, 1e-8)
    covariances = sample_covariances + ridge[:, None, None] * np.eye(2)
    probabilities = counts / len(points)
    affine = gaussian_chart(probabilities, centers, covariances)
    linear_beta, linear_scales, curved_beta, curved_scales = [], [], [], []
    for group, axes, sx, regularizer in zip(centered, affine.axes, affine.tangent_scale, ridge, strict=True):
        local = group @ axes
        u, normal = local[:, 0] / sx, local[:, 1]
        design = np.column_stack((np.ones(len(u)), u, u**2 - 1))
        for width, betas, scales in ((2, linear_beta, linear_scales), (3, curved_beta, curved_scales)):
            active = design[:, :width]
            beta, _, rank, _ = np.linalg.lstsq(active, normal, rcond=None)
            if rank != width:
                raise ValueError("Rank-deficient train-only polynomial normal regression.")
            residual = normal - active @ beta
            betas.append(np.pad(beta, (0, 3 - width)))
            scales.append(np.sqrt((residual @ residual) / (len(group) - 1) + regularizer))
    linear = Chart(probabilities, centers, affine.axes, affine.tangent_scale,
                   np.array(linear_scales), np.array(linear_beta))
    quadratic = Chart(probabilities, centers, affine.axes, affine.tangent_scale,
                      np.array(curved_scales), np.array(curved_beta))
    return {"affine": affine, "linear": linear, "quadratic": quadratic}, counts, covariances


def fit_em(points, affine, covariances, seed):
    gmm = GaussianMixture(n_components=len(affine.centers), covariance_type="full", n_init=1, max_iter=EM_MAX_ITER,
                          tol=EM_TOLERANCE, reg_covar=EM_RIDGE, random_state=seed, init_params="random",
                          weights_init=affine.probabilities, means_init=affine.centers,
                          precisions_init=np.linalg.inv(covariances))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        gmm.fit(points)
    chart = gaussian_chart(gmm.weights_, gmm.means_, gmm.covariances_)
    return chart, {"updates": int(gmm.n_iter_), "converged": bool(gmm.converged_),
                   "mean_log_density_last_iteration": float(gmm.lower_bound_)}


def fit_grid(regime):
    fits, receipts = {}, {}
    for seed in regime["training_seeds"]:
        points = training_draw(regime, seed, 0, TRAIN_POINTS)
        density = training_draw(regime, seed, 1, DENSITY_POINTS)
        grid, rows = {name: {} for name in METHODS}, {}
        scores = {name: {} for name in METHODS}
        for k in K_VALUES:
            start = perf_counter()
            labels = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=seed).fit_predict(points)
            cluster_time = perf_counter() - start
            start = perf_counter()
            charts, counts, covariances = fitted_charts(points, labels, k)
            chart_time = perf_counter() - start
            start = perf_counter()
            charts["em"], em = fit_em(points, charts["affine"], covariances, seed)
            em_time = perf_counter() - start
            for method, chart in charts.items():
                grid[method][k] = chart
                scores[method][k] = float(chart.log_density(density).mean())
            # The linear conditional regression in its PCA frame is a reparameterized full Gaussian.
            if not np.isclose(scores["linear"][k], scores["affine"][k], atol=1e-12, rtol=1e-12):
                raise ValueError("The c=0 control did not match the same-assignment full Gaussian density.")
            rows[k] = {"counts": counts.tolist(), "train_labels_sha256": array_sha(labels),
                       "kmeans_seconds": cluster_time, "common_chart_seconds": chart_time,
                       "em_update_seconds": em_time, "em": em,
                       "quadratic_c_mean_abs": float(np.abs(charts["quadratic"].curve[:, 2]).mean())}
        choices = {method: max(K_VALUES, key=lambda k: (scores[method][k], -k)) for method in METHODS}
        fits[seed], receipts[seed] = grid, {"grid": rows, "selected_k": choices, "mean_validation_log_density": scores,
                                            "fit_draw_sha256": array_sha(points), "validation_draw_sha256": array_sha(density)}
    return fits, receipts


def audit_inputs(root, manifest, regime):
    if regime["name"] != HARD_REGIME:
        name = regime["name"]
        start_path = root / "data" / name / "starts.npz"
        target_path = root / "evaluation_targets" / name / "targets.npz"
        with np.load(start_path, allow_pickle=False) as pack:
            starts = pack["audit"]
        targets = targets_for(root, regime, "audit")
        return starts, targets, {"canonical_start_archive_sha256": targets["starts_sha256"],
                                 "canonical_target_archive_sha256": hashlib.sha256(target_path.read_bytes()).hexdigest()}
    starts, targets = [], []
    for cloud in range(manifest["cloud_counts"]["audit"]):
        source_seed, target_seed = np.random.SeedSequence([manifest["seed"], 4, 1, cloud]).spawn(2)
        count = manifest["points_per_cloud"]
        starts.append(np.random.default_rng(source_seed).standard_normal((count, 2), dtype=np.float32))
        targets.append(nearby_arcs(np.random.default_rng(target_seed), count, regime["sigma"]))
    starts, targets = np.stack(starts), np.stack(targets)
    angle = np.arange(regime["projections"]) * np.pi / regime["projections"]
    directions = np.stack((np.cos(angle), np.sin(angle)))
    distance = np.sort(arcs_distance(targets) / regime["sigma"], axis=1)
    stats = {"targets": targets, "directions": directions, "projections": np.sort(targets @ directions, axis=1),
             "support": distance, "outside_2sigma": np.mean(distance > 2, axis=1)}
    return starts, stats, {"provenance": "Separate seed-sequence branch matching the canonical audit dimensions."}


def metrics(samples, target, regime):
    if regime["name"] != HARD_REGIME:
        return cloud_metrics(samples, target, regime)
    projections = np.sort(samples @ target["directions"], axis=1)
    distance = np.sort(arcs_distance(samples) / regime["sigma"], axis=1)
    return {
        "sw2": np.sqrt(np.mean((projections - target["projections"])**2, axis=(1, 2))),
        "support_w1_sigma": np.mean(np.abs(distance - target["support"]), axis=1),
        "excess_outside_2sigma": np.mean(distance > 2, axis=1) - target["outside_2sigma"],
    }


def noise_receipt(receipts, starts):
    uniform = ndtr(starts[..., 0].astype(np.float64))
    per_seed = {}
    for seed, receipt in receipts.items():
        grid = receipt["grid"]
        selected = receipt["selected_k"]
        choices = {"fixed_k8": (8, 8), "density_selected": (selected["affine"], selected["quadratic"])}
        per_seed[seed] = {}
        for setting, (affine_k, quadratic_k) in choices.items():
            fingerprints = []
            for k in (affine_k, quadratic_k):
                # Frozen-label arms share the probabilities derived from this K-means partition.
                row = grid[k] if k in grid else grid[str(k)]
                cells, tangent = routed_tangent(np.asarray(row["counts"]) / TRAIN_POINTS, uniform)
                fingerprints.append(array_sha(np.stack((cells, tangent, starts[..., 1]), axis=-1)))
            per_seed[seed][setting] = {
                "affine_k": affine_k, "quadratic_k": quadratic_k,
                "affine_routed_base_sha256": fingerprints[0], "quadratic_routed_base_sha256": fingerprints[1],
                "same_per_example_component_and_local_gaussian": fingerprints[0] == fingerprints[1],
            }
    return {"common_global_start_sha256": array_sha(starts), "affine_quadratic_by_seed": per_seed,
            "scope": "The c=0 control shares the affine route. EM may update mixture weights. Different K also "
                     "changes the partition. Both cases still use the same full Gaussian start cloud."}


def audit_regime(root, manifest, regime):
    fits, receipts = fit_grid(regime)
    print(f"Locked {regime['name']} K selections from independent train-only density.", flush=True)
    starts, target, hashes = audit_inputs(root, manifest, regime)
    hashes.update(audit_starts_sha256=array_sha(starts), audit_targets_sha256=array_sha(target["targets"]))
    seeds = regime["training_seeds"]
    uniform = ndtr(starts[..., 0].astype(np.float64))
    weights = bootstrap_weights(len(seeds), len(starts), BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    by_seed = {}
    max_linear_sample_error = 0.0
    for seed in seeds:
        choices = receipts[seed]["selected_k"]
        grid = {method: {} for method in METHODS}
        for k in K_VALUES:
            models = {method: fits[seed][method][k] for method in METHODS}
            for method in ("affine", "quadratic", "em"):
                model = models[method]
                points = model.sample(starts, uniform)
                grid[method][k] = metrics(points, target, regime)
                grid[method][k]["heldout_negative_log_density"] = -model.log_density(target["targets"]).mean(axis=1)
                if method == "affine":
                    linear = models["linear"].sample(starts, uniform)
                    error = np.max(np.abs(points - linear))
                    if error > 1e-10:
                        raise ValueError("The c=0 samples changed their same-assignment affine control.")
                    max_linear_sample_error = max(max_linear_sample_error, float(error))
                    grid["linear"][k] = grid[method][k]
        for method in METHODS:
            grid[method]["selected"] = grid[method][choices[method]]
        by_seed[seed] = grid
    names = tuple(by_seed[seeds[0]]["affine"][K_VALUES[0]])
    matrices = {
        method: {k: {metric: np.stack([by_seed[seed][method][k][metric] for seed in seeds]) for metric in names}
                 for k in (*K_VALUES, "selected")} for method in METHODS
    }

    def estimators(left, right=None):
        return {name: summarize(values if right is None else values - right[name], weights)
                for name, values in left.items()}

    references = [metrics(training_draw(regime, seed, 20, starts.shape[0] * starts.shape[1]).reshape(starts.shape),
                          target, regime) for seed in seeds]
    return {
        "regime": regime, "audit_clouds": len(starts), "audit_points_per_cloud": starts.shape[1],
        "audit_provenance": hashes, "base_noise_pairing": noise_receipt(receipts, starts),
        "train_receipts_by_seed": receipts,
        "metrics": {method: {k: estimators(values) for k, values in grid.items()} for method, grid in matrices.items()},
        "raw_by_seed_and_cloud": {method: {k: {name: values.tolist() for name, values in row.items()}
                                         for k, row in grid.items()} for method, grid in matrices.items()},
        "paired_quadratic_minus_affine": {k: estimators(matrices["quadratic"][k], matrices["affine"][k])
                                         for k in (*K_VALUES, "selected")},
        "paired_quadratic_minus_em": {k: estimators(matrices["quadratic"][k], matrices["em"][k])
                                     for k in (*K_VALUES, "selected")},
        "paired_quadratic_k8_minus_affine_k16": estimators(matrices["quadratic"][8], matrices["affine"][16]),
        "linear_c0_max_absolute_affine_sample_difference": max_linear_sample_error,
        "target_to_target": estimators({name: np.stack([row[name] for row in references]) for name in references[0]}),
    }


def protocol(manifest, regimes):
    return {
        "k_grid": list(K_VALUES), "train_points_per_seed": TRAIN_POINTS, "validation_points_per_seed": DENSITY_POINTS,
        "train_seed_sequence": [TRAIN_DATA_SEED, "fit seed", "stream: 0 train, 1 density, 20 real-to-real"],
        "regimes": regimes, "canonical_audit_seed": manifest["seed"], "audit_shape": [
            manifest["cloud_counts"]["audit"], manifest["points_per_cloud"], 2],
        "starts": "Held-out Gaussian arrays are common to every fit and method in a regime. All three frozen-label "
                  "arms use the same counts, CDF route, PCA frame and tangent coordinates.",
        "kmeans": {"n_init": KMEANS_RESTARTS, "seed": "fit seed"},
        "variance_ridge_times_mean_coordinate_variance": CHART_RIDGE,
        "em": {"start": "same-assignment affine mixture", "max_iter": EM_MAX_ITER,
               "tolerance": EM_TOLERANCE, "covariance_ridge": EM_RIDGE},
        "nearby_arcs": {"radii": ARC_RADII.tolist(), "angle_radians": [-ARC_ANGLE, ARC_ANGLE], "isotropic_sigma": 0.02,
                        "support_distance": "Nearest of two circular arcs. Clip the polar angle to the arc bounds "
                                            "and take Euclidean distance to each candidate endpoint or arc point.",
                        "audit_seed_sequence": [manifest["seed"], 4, 1, "cloud"]},
        "selection": "Maximize mean log density on an independent training-only draw for each fit seed and family. "
                     "Ties go to smaller K. No parameters change after K is selected.",
        "primary": "K=8 quadratic minus same-assignment affine normalized support-distance W1, with SW2 alongside.",
        "secondary": "Quadratic K=8 minus affine K=16, density-selected fits, full EM, and entire K sensitivity.",
        "uncertainty": "Crossed paired bootstrap on fit seeds and audit clouds. These are pointwise intervals.",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
    }


def figure(results, output):
    import matplotlib.pyplot as plt

    styles = {"affine": ("#31726f", "Full affine / c=0"), "quadratic": ("#b65032", "Quadratic chart"),
              "em": ("#495e9b", "Full GMM EM")}
    titles = ("Thin moons", "Broad moons", "Thin ring of modes", "Broad ring of modes", "Nearby thin arcs")
    ylabels = (r"Support-distance $W_1/\sigma$", r"Global $\mathrm{SW}_2$")
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, len(titles), figsize=(10, 4.5), layout="constrained")
    positions = np.arange(len(K_VALUES) + 1)
    for col, (regime, title) in enumerate(zip(results, titles, strict=True)):
        for row, metric in enumerate(("support_w1_sigma", "sw2")):
            ax = axes[row, col]
            for (family, (color, label)), offset in zip(styles.items(), (-0.12, 0, 0.12), strict=True):
                values = [regime["metrics"][family][k][metric] for k in (*K_VALUES, "selected")]
                means = np.array([value["mean"] for value in values])
                bounds = np.array([value["ci95"] for value in values]).T
                errors = np.maximum(np.stack((means - bounds[0], bounds[1] - means)), 0)
                ax.errorbar(positions[:-1] + offset, means[:-1], yerr=errors[:, :-1], color=color, marker="o",
                            ms=2.8, lw=1, capsize=1, label=label)
                ax.errorbar(positions[-1] + offset, means[-1], yerr=errors[:, -1:], color=color, marker="D",
                            ms=3.0, lw=1, capsize=1)
            ax.axhline(regime["target_to_target"][metric]["mean"], color="#737b87", ls=":", lw=0.9)
            ax.axvline(positions[-1] - 0.5, color="#a6a8ad", lw=0.6)
            ax.set_xticks(positions, (*map(str, K_VALUES), "Val."))
            ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(ylabels[row])
            if row == 0:
                ax.set_title(title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    fig.supxlabel("Number of mixture components or train-only density choice (Val.). Dotted line is real versus real.")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def run(audit_root, output):
    manifest = read_config(audit_root / "index.json")
    base = manifest["regimes"]
    if [item["name"] for item in base] != ["moons_002", "moons_012", "ring8_002", "ring8_012"]:
        raise ValueError("The canonical confirmation manifest must contain the four expected regimes in order.")
    hard = {"name": HARD_REGIME, "target_kind": "nearby_arcs", "sigma": 0.02,
            "training_seeds": base[0]["training_seeds"], "projections": base[0]["projections"]}
    regimes = [*base, hard]
    frozen = protocol(manifest, regimes)
    frozen_path = output / "protocol.json"
    if frozen_path.is_file() and read_config(frozen_path) != frozen:
        raise ValueError("Use a separate output directory for a different audit protocol.")
    write_json(frozen_path, frozen)
    started = perf_counter()
    results = []
    for regime in regimes:
        results.append(audit_regime(audit_root, manifest, regime))
        print(f"Completed {regime['name']} held-out comparison.", flush=True)
    write_json(output / "results.json", {
        "protocol_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(), "regimes": results,
        "total_fit_and_audit_seconds": perf_counter() - started,
        "software": software_receipt(),
        "sampling": "All arms use zero neural evaluations. Each routes by a Gaussian CDF, component search and "
                    "inverse CDF, then evaluates its coordinate map. The quadratic arm adds a squared tangent "
                    "term and one coefficient per component over the linear specification.",
        "exact_density": "For each chart the forward Jacobian from (u,v) to the plane is triangular in the PCA frame. "
                         "Its absolute determinant equals tangent scale times normal scale. The mixture density "
                         "sums the corresponding exact Gaussian-base component densities.",
        "scope": "A quadratic chart has a Gaussian tangent and one normal conditional mode with constant variance. "
                 "It extrapolates beyond the local data. A chart assigned points from two nearby branches may fill "
                 "the gap even if both individual branches are curved. The support distances and true generators "
                 "do not enter model fitting or component-count selection.",
    })
    figure(results, output / "comparison.pdf")


def software_receipt():
    import matplotlib

    names = ("internal_api", "prefix", "version", "architecture", "num_threads", "threading_layer")
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
            "native_threadpools": [{name: item.get(name) for name in names} for item in threadpool_info()]}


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
