"""Audit affine covariance and cluster-count controls with training-only selection."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri
from sklearn.cluster import KMeans

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, cloud_metrics, summarize, targets_for
from regimes import target_sampler


K_VALUES = (1, 2, 4, 8, 16, 32)
FAMILIES = ("full", "spherical")
TRAIN_POINTS = 16_384
DENSITY_POINTS = 4_096
# Same fitting stream as the K=8 structural prior. Stage 2 is isolated for K selection.
DATA_SEED = 394811
RIDGE = 0.003
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 805108


def training_draw(seed, stage, sampler, count, noise):
    rng = np.random.default_rng(np.random.SeedSequence([DATA_SEED, seed, stage]))
    return sampler(rng, count, noise)


def affine_controls(sample, labels, k):
    means, full, spherical = [], [], []
    counts = np.bincount(labels, minlength=k)
    dimensions = sample.shape[1]
    identity = np.eye(dimensions)
    for cluster in range(k):
        group = sample[labels == cluster]
        if len(group) < 2:
            raise ValueError(f"Too few points in a cluster for K={k}.")
        center = group.mean(axis=0)
        centered = group - center
        covariance = centered.T @ centered / (len(group) - 1)
        variance = np.trace(covariance) / dimensions
        ridge = max(RIDGE * variance, 1e-8)
        means.append(center)
        full.append(np.linalg.cholesky(covariance + ridge * identity))
        spherical.append(np.sqrt(variance + ridge) * identity)
    return {
        family: (counts / len(sample), np.stack(means), np.stack(factors))
        for family, factors in (("full", full), ("spherical", spherical))
    }


def mean_log_density(prior, sample):
    probabilities, means, factors = prior
    residuals = sample[None, :, :] - means[:, None, :]
    whitened = np.linalg.solve(factors, residuals.transpose(0, 2, 1))
    log_det = np.log(np.diagonal(factors, axis1=1, axis2=2)).sum(axis=-1)
    components = np.log(probabilities) - log_det - (sample.shape[1] / 2) * np.log(2 * np.pi)
    return float(logsumexp(components[:, None] - np.sum(whitened**2, axis=1) / 2, axis=0).mean())


def quantile_affine(prior, starts):
    probabilities, means, factors = prior
    edges = np.concatenate(([0.0], probabilities.cumsum()))
    uniform = ndtr(starts[..., 0].astype(np.float64))
    component = np.searchsorted(edges[1:-1], uniform, side="right")
    within = (uniform - edges[component]) / probabilities[component]
    output = starts.astype(np.float64, copy=True)
    eps = np.finfo(np.float64).eps
    output[..., 0] = ndtri(np.clip(within, eps, 1 - eps))
    return means[component] + np.einsum("...ij,...j->...i", factors[component], output)


def fit_grid(regime):
    sampler = target_sampler(regime["target_kind"])
    fits, selected, scores = {}, {}, {}
    for seed in regime["training_seeds"]:
        sample = training_draw(seed, 0, sampler, TRAIN_POINTS, regime["sigma"])
        density = training_draw(seed, 2, sampler, DENSITY_POINTS, regime["sigma"])
        fits[seed], selected[seed], scores[seed] = {}, {}, {family: {} for family in FAMILIES}
        for k in K_VALUES:
            labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(sample)
            for family, prior in affine_controls(sample, labels, k).items():
                fits[seed][family, k] = prior
                scores[seed][family][k] = mean_log_density(prior, density)
        for family in FAMILIES:
            selected[seed][family] = max(K_VALUES, key=lambda k: scores[seed][family][k])
    return fits, selected, scores


def summarize_grid(metrics, weights):
    return {
        label: {metric: summarize(matrix, weights) for metric, matrix in values.items()}
        for label, values in metrics.items()
    }


def audit_regime(input_root, regime):
    # All K choices are finalized by training-only density before loading audit data.
    fits, selected, density = fit_grid(regime)
    name = regime["name"]
    seeds = regime["training_seeds"]
    with np.load(input_root / "data" / name / "starts.npz") as pack:
        starts = pack["audit"]
    targets = targets_for(input_root, regime, "audit")
    weights = bootstrap_weights(len(seeds), len(starts), BOOTSTRAP_DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    grid = {family: {} for family in FAMILIES}
    for family in FAMILIES:
        by_seed = [{
            k: cloud_metrics(quantile_affine(fits[seed][family, k], starts), targets, regime)
            for k in K_VALUES
        } for seed in seeds]
        metric_names = by_seed[0][K_VALUES[0]]
        for k in K_VALUES:
            grid[family][k] = {metric: np.stack([result[k][metric] for result in by_seed])
                               for metric in metric_names}
        grid[family]["selected"] = {
            metric: np.stack([result[selected[seed][family]][metric]
                              for seed, result in zip(seeds, by_seed, strict=True)])
            for metric in metric_names
        }
    covariance_delta = {
        k: {metric: values - grid["spherical"][k][metric]
            for metric, values in grid["full"][k].items()}
        for k in (*K_VALUES, "selected")
    }
    selection_delta = {
        family: {metric: values - grid[family][8][metric]
                 for metric, values in grid[family]["selected"].items()}
        for family in FAMILIES
    }
    # Independent real-vs-real comparison to contextualize finite-cloud error.
    # This known-generator reference is never used in fitting or K selection.
    sampler = target_sampler(regime["target_kind"])
    independent_clouds = [
        training_draw(seed, 20, sampler, starts.shape[0] * starts.shape[1], regime["sigma"]).reshape(starts.shape)
        for seed in seeds
    ]
    target_to_target = [cloud_metrics(cloud, targets, regime) for cloud in independent_clouds]
    target_fp = hashlib.sha256((input_root / "evaluation_targets" / name / "targets.npz").read_bytes()).hexdigest()
    return {
        "regime": name,
        "training_seeds": seeds,
        "audit_start_archive_sha256": targets["starts_sha256"],
        "audit_target_archive_sha256": target_fp,
        "audit_clouds": len(starts),
        "points_per_cloud": starts.shape[1],
        "training_log_density": density,
        "chosen_k": selected,
        "metrics": {family: summarize_grid(grid[family], weights) for family in FAMILIES},
        "paired_full_minus_spherical": summarize_grid(covariance_delta, weights),
        "paired_selected_minus_k8": summarize_grid(selection_delta, weights),
        "independent_target_to_target": {
            name: summarize(np.stack([result[name] for result in target_to_target]), weights)
            for name in target_to_target[0]
        },
    }


def figure(regimes, output):
    import matplotlib.pyplot as plt

    style = {"full": ("#177c69", "Full covariance"), "spherical": ("#bb5b30", "Spherical")}
    names = ("Thin moons", "Thick moons", "Thin ring", "Thick ring")
    panels = (("sw2", r"Held-out $\mathrm{SW}_2$"), ("support_w1_sigma", r"Support-distance $W_1/\sigma$"))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 4, figsize=(8.1, 3.7), layout="constrained")
    positions = np.arange(len(K_VALUES) + 1)
    for column, (regime, display) in enumerate(zip(regimes, names, strict=True)):
        for row, (metric, ylabel) in enumerate(panels):
            ax = axes[row, column]
            for family, shift in zip(FAMILIES, (-0.10, 0.10), strict=True):
                color, label = style[family]
                values = regime["metrics"][family]
                stats = [values[str(k)][metric] for k in (*K_VALUES, "selected")]
                means = np.array([x["mean"] for x in stats])
                limits = np.array([x["ci95"] for x in stats]).T
                bound = np.maximum(np.vstack((means - limits[0], limits[1] - means)), 0)
                ax.errorbar(positions[:-1] + shift, means[:-1], yerr=bound[:, :-1], marker="o", ms=3,
                            lw=0.95, capsize=1.5, color=color, label=label)
                ax.errorbar(positions[-1] + shift, means[-1], yerr=bound[:, -1:], marker="D", ms=4,
                            color=color, capsize=1.5)
            ax.axvline(len(K_VALUES) - 0.5, color="#9ba5ac", lw=0.65)
            ax.set_xticks(positions, (*map(str, K_VALUES), "Val."))
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_yscale("log")
            if row == 0:
                ax.set_title(display)
            if column == 0:
                ax.set_ylabel(ylabel)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
    fig.supxlabel("Number of affine components, or training-only density choice (Val.)")
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "collect", "plot"))
    parser.add_argument("--input", type=Path, default=ROOT / "overnight" / "confirm")
    parser.add_argument("--partial", type=Path, default=ROOT / "overnight" / "structural_prior_audit")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "overnight" / "structural_prior")
    parser.add_argument("--regime")
    args = parser.parse_args()
    if args.action == "plot":
        saved = read_config(args.output / "sensitivity.json")
        figure(saved["regimes"], args.output / "affine_controls.pdf")
        return
    manifest = read_config(args.input / "index.json")
    if args.action == "run":
        selected = [r for r in manifest["regimes"] if args.regime is None or r["name"] == args.regime]
        if not selected:
            parser.error("The requested regime is missing from the input manifest.")
        for regime in selected:
            write_json(args.partial / f"{regime['name']}.json", audit_regime(args.input, regime))
            print(regime["name"], flush=True)
    else:
        regimes = [read_config(args.partial / f"{r['name']}.json") for r in manifest["regimes"]]
        for regime, settings in zip(regimes, manifest["regimes"], strict=True):
            if regime["training_seeds"] != settings["training_seeds"] or regime["regime"] != settings["name"]:
                raise ValueError("Inconsistent training seeds or target regime in partial output.")
        write_json(args.output / "sensitivity.json", {
            "k_grid": K_VALUES, "training_points": TRAIN_POINTS, "density_selection_points": DENSITY_POINTS,
            "selection_rule": "maximum mean log density on an independent training-only draw per seed and family",
            "inference_budget": "zero neural calls; uses Gaussian CDF, component routing, inverse CDF, affine map",
            "regimes": regimes, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        })
        figure(regimes, args.output / "affine_controls.pdf")


if __name__ == "__main__":
    main()
