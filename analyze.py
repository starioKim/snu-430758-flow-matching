"""Aggregate paired runs, calculate uncertainty, and regenerate paper figures."""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

from flow import GROUP_LABELS, ROOT, config_hash, moons, read_config, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

COLORS = {1: "#455266", 16: "#007780", 64: "#ad542b"}
MARKERS = {1: "o", 16: "s", 64: "^"}


def bootstrap_mean(values, resamples):
    values = np.asarray(values)
    sampling = values[resamples].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "ci": np.quantile(sampling, [0.025, 0.975]).tolist(),
    }


def sw2(points, sorted_target, directions):
    projected = np.sort(points @ directions, axis=0)
    return float(np.sqrt(np.mean((projected - sorted_target) ** 2)))


def coordinate_rmse(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def pairing_summary(config, output):
    if read_config(output / "benchmark_environment.json")["config_hash"] != config_hash(config):
        raise ValueError("Config mismatch in pairing benchmark.")
    with (output / "pairing.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    settings = config["benchmark"]
    groups = config["experiment"]["group_sizes"]
    rng = np.random.default_rng(config["experiment"]["bootstrap_seed"])
    bootstrap = rng.integers(0, settings["draws"], size=(config["experiment"]["bootstrap_draws"], settings["draws"]))
    report = {}
    for scale in settings["scales"]:
        report[str(scale)] = {}
        by_group = []
        for group in groups:
            samples = [
                (float(row["cost"]), float(row["near_meetings"]))
                for row in rows if float(row["target_scale"]) == scale and int(row["group"]) == group
            ]
            values = np.asarray(samples)
            if values.shape != (settings["draws"], 2):
                raise ValueError(f"Incorrect pairing sample count for {scale=} and {group=}")
            by_group.append(values)
            report[str(scale)][str(group)] = {
                "mean_cost": float(values[:, 0].mean()),
                "cost_sd": float(values[:, 0].std(ddof=1)),
                "mean_near": float(values[:, 1].mean()),
                "near_sd": float(values[:, 1].std(ddof=1)),
            }
        comparison = by_group[0][:, 0] - by_group[1][:, 0]
        full = by_group[0][:, 0] - by_group[2][:, 0]
        ratios = comparison[bootstrap].mean(axis=1) / full[bootstrap].mean(axis=1)
        report[str(scale)]["cost_gain_fraction"] = {
            "mean": float(comparison.mean() / full.mean()),
            "ci": np.quantile(ratios, [0.025, 0.975]).tolist(),
        }
    return report


def experiment_summary(config, output):
    settings = config["experiment"]
    groups = settings["group_sizes"]
    seeds = settings["seeds"]
    primary = settings["primary_nfe"]
    evaluation = dict(np.load(output / "evaluation.npz"))
    directions = evaluation["directions"]
    target = np.sort(evaluation["target"] @ directions, axis=0)
    fingerprint = config_hash(config)
    records = {}
    representative = {}
    for group in groups:
        records[group] = []
        for seed in seeds:
            stem = f"group{group}_seed{seed}"
            stats = read_config(output / "runs" / f"{stem}.json")
            if stats["config_hash"] != fingerprint:
                raise ValueError(f"Config mismatch in {stem}")
            with np.load(output / "runs" / f"{stem}.npz") as run:
                reference = run["reference"]
                trajectories = run["paths"]
                displacement = trajectories[-1] - trajectories[0]
                time_grid = np.linspace(0, 1, len(trajectories))[:, None, None]
                chord = trajectories[0] + time_grid * displacement
                metrics = {
                    "reference_sw2": sw2(reference, target, directions),
                    "reference_check_rmse": coordinate_rmse(run["rk4_coarse"] - reference),
                    "velocity_deviation": coordinate_rmse(run["velocities"] - displacement),
                    "chord_deviation": coordinate_rmse(trajectories - chord),
                    "training_seconds": stats["training_seconds"],
                    "assignment_seconds": stats["assignment_seconds"],
                    "evaluation_seconds": stats["evaluation_seconds"],
                }
                for method in ("euler", "midpoint"):
                    for nfe in settings[f"{method}_nfe"]:
                        key = f"{method}_{nfe}"
                        sample = run[key]
                        metrics[f"{key}_sw2"] = sw2(sample, target, directions)
                        metrics[f"{key}_rmse"] = coordinate_rmse(sample - reference)
                if seed == seeds[0]:
                    representative[group] = {
                        "euler": run[f"euler_{primary}"],
                        "reference": reference,
                        "paths": trajectories,
                    }
            records[group].append(metrics)
    rng = np.random.default_rng(settings["bootstrap_seed"])
    bootstrap = rng.integers(0, len(seeds), size=(settings["bootstrap_draws"], len(seeds)))
    values = {
        group: {key: np.array([record[key] for record in data]) for key in data[0]}
        for group, data in records.items()
    }
    deltas = {}
    for method in ("euler", "midpoint", "reference"):
        key = f"{method}_{primary}_sw2" if method != "reference" else "reference_sw2"
        full = values[1][key] - values[64][key]
        small = values[1][key] - values[16][key]
        extra = values[16][key] - values[64][key]
        deltas[method] = {
            "independent_minus_64": bootstrap_mean(full, bootstrap),
            "independent_minus_16": bootstrap_mean(small, bootstrap),
            "16_minus_64": bootstrap_mean(extra, bootstrap),
        }
        if method == "euler":
            denominator = full[bootstrap].mean(axis=1)
            ratios = small[bootstrap].mean(axis=1)[denominator > 0] / denominator[denominator > 0]
            deltas[method]["gain_fraction"] = {
                "estimate": float(small.mean() / full.mean()) if full.mean() > 0 else None,
                "ci": np.quantile(ratios, [0.025, 0.975]).tolist() if len(ratios) else None,
                "nonpositive_bootstrap_fraction": float(np.mean(denominator <= 0)),
            }
    details = {
        "training_environment": read_config(output / "training_environment.json"),
        "target_floor": sw2(evaluation["independent_target"], target, directions),
        "primary_nfe": primary,
        "reference_check_worst_rmse": max(max(group["reference_check_rmse"]) for group in values.values()),
        "gpu_seconds": float(sum(np.sum(group["training_seconds"] + group["evaluation_seconds"]) for group in values.values())),
        "groups": {group: {key: bootstrap_mean(data, bootstrap) for key, data in group_values.items()}
                   for group, group_values in values.items()},
        "contrasts": deltas,
        "per_seed": records,
    }
    return details, evaluation, representative


def target_sensitivity(config, output, directions):
    settings = config["experiment"]
    primary = settings["primary_nfe"]
    count = config["analysis"]["alternative_targets"]
    rng = np.random.default_rng(config["analysis"]["alternative_target_seed"])
    targets = [np.sort(moons(rng, settings["evaluation_points"], settings["data_noise"]) @ directions, axis=0)
               for _ in range(count)]
    estimate = np.empty((3, len(settings["group_sizes"]), len(settings["seeds"]), count))
    for group_index, group in enumerate(settings["group_sizes"]):
        for seed_index, seed in enumerate(settings["seeds"]):
            with np.load(output / "runs" / f"group{group}_seed{seed}.npz") as archive:
                for method_index, key in enumerate((f"euler_{primary}", f"midpoint_{primary}", "reference")):
                    sample = np.sort(archive[key] @ directions, axis=0)
                    estimate[method_index, group_index, seed_index] = [
                        np.sqrt(np.mean((sample - target) ** 2)) for target in targets
                    ]
    by_method = estimate.mean(axis=2)
    return {
        method: {
            "16_minus_64": (values[1] - values[2]).tolist(),
            "independent_minus_64": (values[0] - values[2]).tolist(),
        }
        for method, values in zip(("euler", "midpoint", "reference"), by_method, strict=True)
    }


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)


def plot_pairing(config, output, figures):
    fig, panels = plt.subplots(1, 3, figsize=(5.55, 1.68), layout="constrained", sharex=True, sharey=True)
    for group, ax in zip(config["experiment"]["group_sizes"], panels, strict=True):
        with np.load(output / f"pairing_{group}.npz") as points:
            source, target = points["source"], points["paired"]
        segments = np.stack((source, target), axis=1)
        ax.add_collection(LineCollection(segments, colors=COLORS[group], linewidths=0.45, alpha=0.39))
        ax.scatter(*source.T, s=7, facecolors="white", edgecolors="#555c63", linewidths=0.5, label="Gaussian")
        ax.scatter(*target.T, s=6, c="#17202a", marker="s", linewidths=0, label="Two moons")
        ax.set(title=GROUP_LABELS[group], aspect="equal", xticks=[], yticks=[])
        ax.set_xlim(-3.25, 3.25)
        ax.set_ylim(-2.75, 2.75)
        for spine in ax.spines.values():
            spine.set_color("#b0b8bd")
    panels[0].legend(loc="lower left", fontsize=6, frameon=False, handletextpad=0.2)
    save(fig, figures, "pairing")


def plot_curves(config, report, figures):
    settings = config["experiment"]
    group_values = report["groups"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.55, 2.03), layout="constrained")
    for group in settings["group_sizes"]:
        for ax, metric in ((left, "sw2"), (right, "rmse")):
            stats = [group_values[group][f"euler_{nfe}_{metric}"] for nfe in settings["euler_nfe"]]
            bounds = np.array([stat["ci"] for stat in stats])
            mean = [stat["mean"] for stat in stats]
            style = dict(color=COLORS[group], marker=MARKERS[group], markersize=3.4, linewidth=1.25)
            ax.plot(settings["euler_nfe"], mean, label=GROUP_LABELS[group], **style)
            ax.fill_between(settings["euler_nfe"], *bounds.T, color=COLORS[group], alpha=0.16, linewidth=0)
            if metric == "sw2":
                ax.hlines(group_values[group]["reference_sw2"]["mean"], 4, max(settings["euler_nfe"]),
                          colors=COLORS[group], linestyles=":", linewidths=0.95)
    left.set(ylabel="Sliced Wasserstein distance", title="(a) Distance to the target")
    right.set(ylabel="Endpoint RMSE", title="(b) Error against RK4")
    for ax in (left, right):
        ax.set(xscale="log", yscale="log", xlabel="Euler function evaluations")
        ax.set_xticks(settings["euler_nfe"], settings["euler_nfe"])
        ax.grid(axis="y", which="major", linewidth=0.4, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    left.legend(frameon=False, fontsize=7)
    save(fig, figures, "curves")


def plot_samples(config, evaluation, representative, figures):
    settings = config["experiment"]
    fig, panels = plt.subplots(2, 3, figsize=(5.55, 2.48), layout="constrained", sharex=True, sharey=True)
    for column, group in enumerate(settings["group_sizes"]):
        for row, key in enumerate(("euler", "reference")):
            ax = panels[row, column]
            ax.scatter(*evaluation["target"][:1200].T, color="#657487", s=2, alpha=0.12, linewidths=0)
            ax.scatter(*representative[group][key][:1200].T, color=COLORS[group], s=2, alpha=0.47, linewidths=0)
            ax.set(aspect="equal", xlim=(-1.7, 2.7), ylim=(-1.15, 1.47), xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#b0b8bd")
            if row == 0:
                ax.set_title(GROUP_LABELS[group])
            if column == 0:
                ax.set_ylabel(f"Euler-{settings['primary_nfe']}" if row == 0 else "RK4 reference")
    save(fig, figures, "samples")


def plot_mechanism(config, report, representative, figures):
    settings = config["experiment"]
    groups = settings["group_sizes"]
    primary = settings["primary_nfe"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.55, 1.92), layout="constrained")
    offsets = ((-0.12, "euler", "Euler", "o"), (0.12, "midpoint", "Midpoint", "D"))
    for shift, method, label, marker in offsets:
        for index, group in enumerate(groups):
            item = report["groups"][group][f"{method}_{primary}_rmse"]
            center = item["mean"]
            lower, upper = item["ci"]
            left.errorbar(index + shift, center, [[center - lower], [upper - center]], marker=marker,
                          markersize=4, color=COLORS[group], mfc=COLORS[group] if shift < 0 else "white",
                          markeredgewidth=0.9, capsize=2, linewidth=0.9,
                          label=label if index == 0 else None)
    left.set(xticks=range(len(groups)), xticklabels=[GROUP_LABELS[group] for group in groups],
             ylabel="Endpoint RMSE", title=f"(a) Same cost: {primary} evaluations")
    left.legend(frameon=False, fontsize=7)
    time = None
    for group in groups:
        paths = representative[group]["paths"]
        time = np.linspace(0, 1, len(paths))
        chord = paths[0] + time[:, None, None] * (paths[-1] - paths[0])
        deviation = np.sqrt(np.mean(np.sum((paths - chord)**2, axis=-1), axis=1))
        right.plot(time, deviation, color=COLORS[group], linewidth=1.4)
    right.set(xlabel="Flow time", ylabel="RMS distance from chord", title="(b) Departure from linear motion")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=0.4, alpha=0.4)
    save(fig, figures, "mechanism")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "paper" / "figures")
    parser.add_argument("--figure", choices=("pairing", "curves", "samples", "mechanism"))
    args = parser.parse_args()
    config = read_config(args.config)
    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})
    if args.figure in (None, "pairing"):
        pairing = pairing_summary(config, args.results)
        plot_pairing(config, args.results, args.figures)
    if args.figure != "pairing":
        report, evaluation, representative = experiment_summary(config, args.results)
        if args.figure in (None, "curves"):
            plot_curves(config, report, args.figures)
        if args.figure in (None, "samples"):
            plot_samples(config, evaluation, representative, args.figures)
        if args.figure in (None, "mechanism"):
            plot_mechanism(config, report, representative, args.figures)
        if args.figure is None:
            sensitivity = target_sensitivity(config, args.results, evaluation["directions"])
            threshold = config["analysis"]["illustrative_sw2_threshold"]
            nfe_at_threshold = {
                group: next((nfe for nfe in config["experiment"]["euler_nfe"]
                             if metrics[f"euler_{nfe}_sw2"]["mean"] <= threshold), None)
                for group, metrics in report["groups"].items()
            }
            write_json(args.results / "summary.json", {
                "pairing": pairing, "sensitivity": sensitivity, "nfe_at_threshold": nfe_at_threshold, **report
            })


if __name__ == "__main__":
    main()
