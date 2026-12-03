"""Draw the two main experimental figures from archived audit statistics."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flow import ROOT, read_config


RESULTS = ROOT / "results/overnight"
FIGURES = ROOT / "paper/figures"
METRICS = (("sw2", r"Sliced Wasserstein $\mathrm{SW}_2$"),
           ("support_w1_sigma", r"Support-distance $W_1/\sigma$"))
BLUE, ORANGE = "#175987", "#a14027"


def save(fig, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / filename, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def solver_figure():
    report = read_config(RESULTS / "fresh20/fixed_solver.json")["regimes"]
    regimes = (("moons_002", "Thin moons", BLUE, "o"), ("ring8_002", "Thin ring", ORANGE, "s"))
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 1.40), sharey=True, layout="constrained")
    for ax, (key, label) in zip(axes, METRICS, strict=True):
        ax.axvline(0, color="#777777", linewidth=.8, linestyle="--")
        for row, (name, _, color, marker) in enumerate(regimes):
            stat = report[name][key]["right_minus_left"]
            mean = stat["mean"]
            low, high = stat["ci95"]
            ax.errorbar(mean, row, xerr=[[mean - low], [high - mean]], color=color, marker=marker,
                        markersize=4, linewidth=1.1, capsize=2)
        ax.set_xlabel(rf"Change in {label}")
        ax.set_yticks(range(len(regimes)), labels=[label for _, label, _, _ in regimes])
        ax.set_ylim(1.45, -.45)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    save(fig, "course_solver_contrast.pdf")


def covariance_figure():
    report = read_config(RESULTS / "structural_prior/sensitivity.json")
    grid = report["k_grid"]
    thin_moons = next(row for row in report["regimes"] if row["regime"] == "moons_002")
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 1.83), layout="constrained")
    for ax, (metric, label) in zip(axes, METRICS, strict=True):
        for family, title, color, marker, line in (
            ("full", "Full covariance", BLUE, "o", "-"),
            ("spherical", "Trace-matched spherical", ORANGE, "s", "--"),
        ):
            stats = [thin_moons["metrics"][family][str(k)][metric] for k in grid]
            means = np.array([stat["mean"] for stat in stats])
            low, high = np.array([stat["ci95"] for stat in stats]).T
            ax.errorbar(grid, means, yerr=[means - low, high - means], color=color, marker=marker,
                        label=title, linestyle=line, linewidth=1.1, markersize=3, capsize=1.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(grid, labels=grid)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Number of clusters")
        ax.grid(axis="y", which="major", color="#d4d4d4", linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save(fig, "course_covariance_control.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("solver", "covariance"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    (solver_figure if args.figure == "solver" else covariance_figure)()
