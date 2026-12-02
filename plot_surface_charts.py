"""Plot the archived comparison on concentric shells and crossing spheres."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

from flow import ROOT, read_config


ARCHIVE = ROOT / "results/overnight/surface_charts"
SURFACES = (("nearby_shells", "Concentric shells"), ("crossing_spheres", "Crossing spheres"))
METRICS = (("support_w1_sigma", r"Support-distance $W_1/\sigma$"),
           ("sw2", r"Sliced Wasserstein $\mathrm{SW}_2$"), ("surface_coverage_tv", "Angular coverage TV"))
METHODS = (("affine", "Affine", "#566170", "o"), ("quadratic", "One quadratic", "#0072B2", "s"),
           ("adaptive", "Adaptive quadratic", "#BD4800", "D"), ("full_gmm", "Full Gaussian mixture", "#318362", "^"))
FLOOR_COLOR = "#727985"


def plot(results, output):
    sizes = (8, 16)
    offsets = (-.24, -.08, .08, .24)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "figure.facecolor": "white",
             "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 3, figsize=(8.5, 4.45), sharex=True, sharey="col")
        fig.subplots_adjust(left=.125, right=.985, bottom=.175, top=.90, wspace=.29, hspace=.32)
        for row, (surface, name) in enumerate(SURFACES):
            report = results[surface]
            for col, (metric, label) in enumerate(METRICS):
                ax = axes[row, col]
                for (method, _, color, mark), offset in zip(METHODS, offsets, strict=True):
                    stats = [report["k"][str(k)]["means_and_ci95"][method][metric] for k in sizes]
                    means = [item["mean"] for item in stats]
                    bottom = [mean - item["ci95"][0] for mean, item in zip(means, stats, strict=True)]
                    top = [item["ci95"][1] - mean for mean, item in zip(means, stats, strict=True)]
                    ax.errorbar([offset, 1 + offset], means, yerr=(bottom, top), fmt=mark, linewidth=1.0,
                                color=color, capsize=2, markersize=4.4)
                ax.grid(axis="y", color="#dfE3e6", linewidth=.55)
                ax.axvline(.5, color="#e7eaec", linewidth=.7, zorder=0)
                ax.set_xlim(-.43, 1.43)
                ax.set_xticks([0, 1], labels=["8", "16"])
                ax.tick_params(length=3, labelbottom=True, labelsize=8.3)
                if row == 0:
                    ax.set_title(label, fontsize=10, pad=9)
                if col == 0:
                    floor = report["real_real"][metric]["mean"]
                    ax.axhline(floor, linestyle=(0, (3, 2)), color=FLOOR_COLOR, linewidth=.9)
                    ax.set_yscale("log")
                    ax.yaxis.set_major_locator(FixedLocator([.02, .1, .5, 2, 8]))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
                    ax.yaxis.set_minor_formatter(NullFormatter())
                    ax.set_ylim(.016, 9)
                    ax.set_ylabel(name, fontsize=9.5, fontweight="medium", labelpad=7)
                else:
                    ax.yaxis.set_major_locator(MaxNLocator(5))
        fig.supxlabel("Number of cells or Gaussian components", y=.102, fontsize=9)
        legend = [Line2D([], [], color=color, marker=mark, linestyle="none", markersize=5, label=label)
                  for _, label, color, mark in METHODS]
        legend.append(Line2D([], [], color=FLOOR_COLOR, linestyle=(0, (3, 2)), label="Independent real draws"))
        fig.legend(handles=legend, loc="lower center", ncol=len(legend), bbox_to_anchor=(.55, .012), frameon=False,
                   columnspacing=1.45, handletextpad=.55, fontsize=8.5)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ARCHIVE / "results.json")
    parser.add_argument("--output", type=Path, default=ARCHIVE / "comparison.pdf")
    args = parser.parse_args()
    plot(read_config(args.results)["results"], args.output)
