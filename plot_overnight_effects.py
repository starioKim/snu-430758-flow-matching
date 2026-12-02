"""Draw paired changes in global and local scores at fixed neural budgets."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from flow import ROOT, read_config


REGIMES = {
    "moons_002": "Moons, thin",
    "moons_012": "Moons, thick",
    "ring8_002": "Ring, thin",
    "ring8_012": "Ring, thick",
}
COLORS = ("#175987", "#a14027")
MARKERS = ("o", "s")


def relative_effect(result, before, interval_key):
    return 100 * np.array([result["mean"], *result[interval_key]]) / before


def fixed_solver_rows(report):
    rows = []
    for name, label in REGIMES.items():
        changes = []
        for metric in ("sw2", "support_w1_sigma"):
            value = report["regimes"][name][metric]
            changes.append(relative_effect(value["right_minus_left"], value["left"]["mean"], "ci95"))
        rows.append((label, changes))
    return rows


def digit_rows(report):
    midpoint = report["groups"]["16"]["midpoint_2"]
    choices = [
        ("Add rollout loss", "velocity", "global_minus_velocity"),
        ("Add local MMD", "global", "local_minus_global"),
    ]
    rows = []
    for label, before, comparison in choices:
        changes = []
        for metric in ("sw2", "nn_radius_w1"):
            baseline = midpoint["methods"][before][metric]["mean"]
            changes.append(relative_effect(midpoint["differences"][comparison][metric], baseline, "ci"))
        rows.append((label, changes))
    return rows


def draw_panel(ax, title, rows, limit):
    ax.axvline(0, color="#6b6b6b", linewidth=0.8, zorder=1)
    for y, (_, changes) in enumerate(rows):
        for offset, color, marker, effect in zip((-0.12, 0.12), COLORS, MARKERS, changes, strict=True):
            mean, low, high = effect
            ax.errorbar(mean, y + offset, xerr=[[mean - low], [high - mean]],
                        color=color, marker=marker, markersize=4, linewidth=1, capsize=2, zorder=2)
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=7)
    ax.set_yticks(range(len(rows)), labels=[name for name, _ in rows])
    ax.set_ylim(len(rows) - 0.55, -0.45)
    ax.set_xlim(*limit)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", color="#e2e2e2", linewidth=0.55)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#a0a0a0")
    ax.tick_params(axis="y", length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=ROOT / "results/overnight/fixed_comparison.json")
    parser.add_argument("--digits", type=Path, default=ROOT / "results/overnight/digits/comparison.json")
    parser.add_argument("--out", type=Path, default=ROOT / "paper/figures/overnight_effects.pdf")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.15, 1.8), gridspec_kw={"width_ratios": [1.1, 1]})
    draw_panel(axes[0], "(a) Euler to midpoint, four calls", fixed_solver_rows(read_config(args.fixed)),
               (-35, 95))
    draw_panel(axes[1], "(b) Digits loss at two calls", digit_rows(read_config(args.digits)),
               (-85, 12))
    handles = [Line2D([], [], color=color, marker=marker, markersize=4, linewidth=1, label=label)
               for color, marker, label in zip(COLORS, MARKERS, ("Sliced Wasserstein", "Distance-profile error"),
                                                strict=True)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.03), ncol=2, frameon=False)
    fig.supxlabel("Paired change relative to the baseline mean", x=0.56, y=0.03, fontsize=8)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.26, top=0.72, wspace=0.66)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
