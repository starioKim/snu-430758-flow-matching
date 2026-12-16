"""Draw the three pairings on the reconstructed Lecture 11 point clouds."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from flow import ROOT
from plot_course_results import configure_report_fonts


def draw(clouds, output):
    source = clouds["source_xy"]
    target = clouds["target_xy"]
    all_points = np.concatenate((source, target))
    lower = all_points.min(axis=0) - 0.13
    upper = all_points.max(axis=0) + 0.13
    fig, axes = plt.subplots(1, 3, figsize=(5.8, 1.65))
    for ax, key, title in zip(axes, ("independent", "minibatch", "full"),
                              ("Independent", "OT-16", "OT-64"), strict=True):
        paired = target[clouds[f"{key}_target_indices"]]
        ax.add_collection(LineCollection(np.stack((source, paired), axis=1),
                                         colors="#48769a", linewidths=0.48, alpha=0.52))
        ax.scatter(*source.T, s=8, facecolors="white", edgecolors="#34627c", linewidths=0.55,
                   label="Gaussian starts")
        ax.scatter(*target.T, s=6, color="#253547", marker="s", label="Two-moons endpoints")
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, fontsize=10.5, pad=2)
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False, ncol=2, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.035), handletextpad=0.25)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.135, wspace=0.06)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", type=Path,
                        default=ROOT / "results/overnight/lecture_count_seed/regenerated_clouds.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "paper/figures/lecture_recipe.pdf")
    args = parser.parse_args()
    configure_report_fonts()
    with np.load(args.clouds) as clouds:
        draw(clouds, args.out)
