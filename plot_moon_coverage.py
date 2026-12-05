"""Plot the frozen thin-moon coverage tuning and its held-out scores."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

from flow import ROOT, read_config


INPUT = ROOT / "results/overnight/moon_coverage.json"
OUTPUT = ROOT / "paper/figures/course_moon_coverage.pdf"
WIDTH = "true_width_w1_sigma"
MASS = "true_angular_bin_mass_tv"
WIDTH_LABEL = r"Width error $W_1/\sigma$"
BLUE = "#175987"
INK = "#2b2b2b"
GRAY = "#777777"
PASS = {"marker": "o", "markerfacecolor": INK, "markeredgecolor": INK, "markersize": 4.5}
FAIL = {"marker": "o", "markerfacecolor": "white", "markeredgecolor": GRAY, "markersize": 4.5}
SELECTED = {"marker": "*", "markerfacecolor": BLUE, "markeredgecolor": BLUE, "markersize": 10}


def validation_axes(scatter, grid, options, controls, selection):
    scores = selection["validation_scores"]
    options = {name: weights[:2] for name, weights in options.items() if name not in controls}
    chosen = selection["selected"]
    eligible = set(selection["eligible"])
    widths = sorted({width for width, _ in options.values()})
    coverages = sorted({coverage for _, coverage in options.values()})
    for name, (width, coverage) in options.items():
        x, y = scores[name][WIDTH], scores[name][MASS]
        location = (coverages.index(coverage), widths.index(width))
        marker = PASS if name in eligible else FAIL
        scatter.plot(x, y, linestyle="none", **marker)
        grid.plot(*location, linestyle="none", **marker)
    for name, (_, marker, color) in controls.items():
        scatter.plot(scores[name][WIDTH], scores[name][MASS], marker=marker, color=color,
                     linestyle="none", markersize=5, zorder=3)
    width, coverage = options[chosen]
    grid.plot(coverages.index(coverage), widths.index(width), linestyle="none", zorder=5, **SELECTED)
    scatter.plot(scores[chosen][WIDTH], scores[chosen][MASS], linestyle="none", zorder=5, **SELECTED)

    scatter.set_title("Validation scores", loc="left")
    scatter.set_xscale("log")
    scatter.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5), numticks=9))
    scatter.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    scatter.xaxis.set_minor_formatter(NullFormatter())
    scatter.yaxis.set_major_locator(MaxNLocator(nbins=5))
    scatter.set_xlabel(f"{WIDTH_LABEL} (log scale)")
    scatter.set_ylabel("Angular-bin TV")
    scatter.spines[["top", "right"]].set_visible(False)
    scatter.grid(axis="y", color="#dddddd", linewidth=.55)
    scatter.set_axisbelow(True)

    status = f"{len(eligible)} of {len(options)} passed" if eligible else "No candidates passed"
    grid.set_title(status, loc="left")
    grid.set_xticks(range(len(coverages)), labels=[f"{value:g}" for value in coverages])
    grid.set_yticks(range(len(widths)), labels=[f"{value:g}" for value in widths])
    grid.set_xlim(-.5, len(coverages) - .5)
    grid.set_ylim(-.5, len(widths) - .5)
    grid.set_xticks([i - .5 for i in range(1, len(coverages))], minor=True)
    grid.set_yticks([i - .5 for i in range(1, len(widths))], minor=True)
    grid.grid(which="minor", color="#d2d2d2", linewidth=.6)
    for spine in grid.spines.values():
        spine.set_color("#d2d2d2")
    grid.tick_params(which="both", length=0)
    grid.set_xlabel("Coverage weight")
    grid.set_ylabel("Width weight")


def plot_audit(axes, scores, solver, chosen, controls):
    rows = [(name, *design) for name, design in controls.items()]
    for name in scores:
        if name not in controls and name != chosen:
            rows.append((name, "Midpoint width only", "^", GRAY))
    rows.append((chosen, "Selected", "*", BLUE))
    metrics = ((MASS, "Held-out angular-bin TV"), (WIDTH, r"Held-out width $W_1/\sigma$"))
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        for row, (name, _, marker, color) in enumerate(rows):
            item = scores[name][solver][metric]
            low, high = item["ci95"]
            ax.plot([low, high], [row, row], color=color, marker="|", markersize=4, linewidth=1.1)
            ax.plot(item["mean"], row, color=color, marker=marker, linestyle="none",
                    markersize=7 if name == chosen else 4.5)
        ax.set_title(title, loc="left")
        ax.margins(x=.12)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(len(rows)), labels=[label for _, label, _, _ in rows])
    axes[1].tick_params(axis="y", labelleft=False)


def plot(report, output):
    protocol = report["protocol"]
    selection = report["selection"]
    controls = {"velocity": ("Velocity", "s", INK)}
    if "options_width_and_coverage" in protocol:
        options = protocol["options_width_and_coverage"]
        controls["width_reference"] = ("Width only", "D", GRAY)
    else:
        options = protocol["options_width_coverage_training_integrator"]
        controls["mixed_euler_width"] = ("Mixed-Euler width", "D", GRAY)
    fig = plt.figure(figsize=(5.55, 3.85), layout="constrained")
    layout = fig.add_gridspec(3, 2, height_ratios=(1.6, .25, 1.05), width_ratios=(1.35, 1))
    validation_axes(fig.add_subplot(layout[0, 0]), fig.add_subplot(layout[0, 1]), options, controls, selection)

    legend = fig.add_subplot(layout[1, :])
    legend.axis("off")
    legend.legend(handles=[
        Line2D([], [], linestyle="none", label="Passed", **PASS),
        Line2D([], [], linestyle="none", label="Missed gate", **FAIL),
        Line2D([], [], linestyle="none", label="Selected", **SELECTED),
        *(Line2D([], [], linestyle="none", label=label, color=color, marker=marker, markersize=4.5)
          for label, marker, color in controls.values()),
    ], loc="center", ncol=5, frameon=False, handletextpad=.3, columnspacing=1., fontsize=7.5)

    audit_left = fig.add_subplot(layout[2, 0])
    audit_right = fig.add_subplot(layout[2, 1], sharey=audit_left)
    plot_audit((audit_left, audit_right), report["scores"], protocol["primary_solver"], selection["selected"], controls)
    tolerance = 100 * protocol["gates"]["fit_wall_relative_difference"]
    if report["criteria"]["time_match"]:
        match = f"Observed mean fit time matched within {tolerance:g}%."
    else:
        match = f"Fit time missed the {tolerance:g}% match gate."
    fig.supxlabel(f"Held-out means and 95% intervals. {match}", fontsize=8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    plot(read_config(args.input), args.output)


if __name__ == "__main__":
    main()
