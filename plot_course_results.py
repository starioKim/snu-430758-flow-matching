"""Draw the course figures from archived audit statistics."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from flow import ROOT, read_config


RESULTS = ROOT / "results/overnight"
FIGURES = ROOT / "paper/figures"
BLUE, ORANGE = "#175987", "#a14027"


def configure_report_fonts():
    """Match the report's serif text and Computer Modern equations."""
    # Matplotlib's cached font list can predate a system font installation.
    if not any(font.name == "Times New Roman" for font in font_manager.fontManager.ttflist):
        for path in font_manager.findSystemFonts():
            if Path(path).stem.lower().replace("_", " ") in {"times", "times new roman"}:
                font_manager.fontManager.addfont(path)
                break
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "STIXGeneral"],
        "font.size": 9,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
    })


def save(fig, filename):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / filename, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


@plt.rc_context({"font.size": 10})  # Scaled to 82% of the text width in the paper.
def ring_seed_figure():
    record = read_config(RESULTS / "course_report_checks.json")["ring_seed_robustness"]
    ot16 = np.asarray(record["ot16_seed_means"])
    ot64 = np.asarray(record["ot64_seed_means"])
    order = np.argsort(ot16, kind="stable")
    rows = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(5.55, 1.58), layout="constrained")
    ax.vlines(rows, ot64[order], ot16[order], color="#b4b4b4", linewidth=0.7, zorder=1)
    ax.scatter(rows, ot16[order], color=BLUE, s=13, label="OT-16", zorder=3)
    ax.scatter(rows, ot64[order], color=ORANGE, marker="s", s=13, label="OT-64", zorder=3)
    ax.set(xlim=(0.4, len(rows) + .6), ylim=(1, 10.9), xticks=(1, 5, 10, 15, 20), yticks=(2.5, 5, 7.5, 10),
           xlabel="Paired seeds, sorted by OT-16 width error", ylabel=r"Width error $W_1/\sigma$")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.spines[["right", "top"]].set_visible(False)
    save(fig, "course_ring_seeds.pdf")


def rollout_reference_figure():
    curve = read_config(RESULTS / "moon_solver_weights.json")
    reference = read_config(RESULTS / "moon_flow_reference.json")["scores"]
    alphas = curve["initial_velocity_weights"]
    width = "true_width_w1_sigma"
    metrics = ((width, r"Width error $W_1/\sigma$"),
               ("endpoint_rmse_to_rk4_1024", "Endpoint RMS to RK4"))
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 1.95), layout="constrained")
    handles = []
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        for arm, label, color, marker in (("euler_width", "Euler training", ORANGE, "s"),
                                          ("midpoint_width", "Midpoint training", BLUE, "o")):
            stats = curve["curves"][arm][metric]
            means = np.asarray([row["mean"] for row in stats])
            low, high = np.asarray([row["ci95"] for row in stats]).T
            line = ax.errorbar(alphas, means, yerr=[means - low, high - means], label=label,
                               color=color, marker=marker, markersize=3.5, linewidth=1.1, capsize=2)
            if metric == width:
                handles.append(line)
                ax.axhline(reference[arm]["rk4_1024"][width]["mean"], color=color,
                           linestyle=":", linewidth=.9)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks(alphas, labels=("0", ".125", ".25", ".375", ".5"))
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    fig.supxlabel(r"Weight $\alpha$ on initial velocity", fontsize=9)
    save(fig, "course_moon_solver_weights.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    figures = {"ring-seeds": ring_seed_figure, "rollout-reference": rollout_reference_figure}
    parser.add_argument("figure", choices=figures)
    args = parser.parse_args()
    configure_report_fonts()
    figures[args.figure]()
