"""Plot raw-image scores as the solver budget increases on frozen fields."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from flow import ROOT, read_config


def plot(directory, output):
    budgets = (2, 8, 128)
    solvers = ("midpoint_2", "midpoint_8", "rk4_128")
    metrics = (("feature_sw2", "CNN-feature sliced Wasserstein"),
               ("feature_nn_radius_w1", "CNN-feature radius error"))
    families = (("direct", "784D pixel flow", "#a04428"), ("pca", "32D PCA flow", "#235d78"))
    markers = ("o", "s")
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 4.7), sharex=True, layout="constrained")
    for row, domain in enumerate(("mnist", "fashion")):
        result = read_config(directory / f"{domain}_solver_audit.json")
        label = "MNIST" if domain == "mnist" else "Fashion-MNIST"
        for column, (metric, description) in enumerate(metrics):
            ax = axes[row, column]
            for panel, marker in zip(result["cnn_panels"].values(), markers, strict=True):
                for family, _, color in families:
                    values = [panel["scores"][f"{family}_{solver}"][metric] for solver in solvers]
                    mean = np.array([entry["mean"] for entry in values])
                    interval = np.array([entry["ci95"] for entry in values]).T
                    ax.errorbar(budgets, mean, yerr=[mean - interval[0], interval[1] - mean],
                                color=color, marker=marker, ms=4, lw=1.2, capsize=2, alpha=.9)
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, labels=("2\nMidpoint", "8\nMidpoint", "128\nRK4"))
            ax.grid(axis="y", color="#e5e8ea", lw=.6)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title(description)
            if column == 0:
                ax.set_ylabel(label)
    handles = [Line2D([0], [0], color=color, label=label) for _, label, color in families]
    handles += [Line2D([0], [0], color="#454950", marker=marker, lw=0, label=f"CNN {index}")
                for index, marker in enumerate(markers, 1)]
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Network evaluations per image")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/overnight/direct_pixel")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.input, args.output or args.input / "solver_comparison.pdf")
