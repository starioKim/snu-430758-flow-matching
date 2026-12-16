"""Draw the course figures from archived audit statistics."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np

from flow import ROOT, read_config


RESULTS = ROOT / "results/overnight"
FIGURES = ROOT / "paper/figures"
METRICS = (("sw2", r"Sliced Wasserstein $\mathrm{SW}_2$"),
           ("support_w1_sigma", r"Support-distance $W_1/\sigma$"))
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


def cost_matched_figure(*, include_a6000=False):
    regimes = (("moons_002", "Thin moons", BLUE, "o"), ("ring8_002", "Thin ring", ORANGE, "s"))
    cpu_pattern = "course_cost_{regime}.json"
    sources = (("CPU", cpu_pattern), ("A6000", "a6000/{regime}.json")) if include_a6000 else (("", cpu_pattern),)
    rows = []
    for name, label, color, marker in regimes:
        for backend, pattern in sources:
            receipt = read_config(RESULTS / pattern.format(regime=name))
            report = receipt["audit"]["ot16_minus_ot64"]["ot16_time_matched"]
            row_label = f"{label} · {backend}" if backend else label
            rows.append((row_label, color, marker, report))
    metrics = (("sw2", r"Sliced Wasserstein $\mathrm{SW}_2$"), ("support_w1_sigma", r"Width error $W_1/\sigma$"))
    fig, axes = plt.subplots(2, 2, figsize=(5.55, 3.25 if include_a6000 else 2.36),
                             sharey="row", layout="constrained")
    for ax, (_, title) in zip(axes[0], metrics, strict=True):
        ax.set_title(title, fontsize=9, loc="left")
    for calls, (left, right) in zip((2, 4), axes, strict=True):
        left.set_ylabel(f"{calls} calls", fontweight="semibold", labelpad=8)
        left.set_yticks(range(len(rows)), labels=[label for label, _, _, _ in rows])
        left.set_ylim(len(rows) - .5, -.5)
        for ax, (metric, _) in zip((left, right), metrics, strict=True):
            ax.axvline(0, color="#777777", linewidth=.8, linestyle="--", zorder=0)
            for index, (_, color, marker, report) in enumerate(rows):
                stat = report[f"euler_{calls}"][metric]
                mean = stat["mean"]
                low, high = stat["ci95"]
                ax.errorbar(mean, index, xerr=[[mean - low], [high - mean]], color=color,
                            marker=marker, markersize=4, linewidth=1.1, capsize=2)
            ax.margins(x=.13)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=(1, 2, 2.5, 5, 10)))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", length=3, pad=2)
    fig.supxlabel("Error difference (OT-16 minus OT-64)", fontsize=9)
    save(fig, "course_a6000_cost_matched.pdf" if include_a6000 else "course_cost_matched.pdf")


def rollout_factorial_figure():
    report = read_config(RESULTS / "moon_rollout_factorial.json")
    comparison = report["paired_contrasts"]["midpoint_width_minus_euler_width"]
    metrics = (("sw2", r"Projection $\mathrm{SW}_2$"),
               ("true_width_w1_sigma", r"Width $W_1/\sigma$"),
               ("true_angular_bin_mass_tv", "Angular TV"))
    evaluations = (("euler_2", "Euler", ORANGE, "s"), ("midpoint_2", "Midpoint", BLUE, "o"))
    fig, axes = plt.subplots(1, 3, figsize=(5.55, 1.66), sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        ax.set_title(title, loc="left", fontsize=9)
        ax.axvline(0, color="#777777", linewidth=.8, linestyle="--")
        for row, (solver, _, color, marker) in enumerate(evaluations):
            point = comparison[solver][metric]
            mean = point["mean"]
            low, high = point["ci95"]
            ax.errorbar(mean, row, xerr=[[mean - low], [high - mean]], color=color, marker=marker,
                        markersize=4, linewidth=1.1, capsize=2)
        ax.margins(x=.15)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(evaluations)), labels=[label for _, label, _, _ in evaluations])
    axes[0].set_ylim(1.5, -.5)
    axes[0].set_ylabel("Evaluation solver", fontsize=8)
    fig.suptitle("Width weight .04, coverage weight 0, and 6,500 updates", fontsize=8)
    fig.supxlabel("Error difference (midpoint training minus Euler training)", fontsize=9)
    save(fig, "course_moon_fixed_loss.pdf")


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


def tolerance_figure():
    report = read_config(RESULTS / "course_tolerance_audit.json")["regimes"]
    fig, axes = plt.subplots(1, 2, figsize=(5.55, 1.70), sharey=True, layout="constrained")
    for ax, (name, title) in zip(axes, (("moons_002", "Thin moons"), ("ring8_002", "Thin ring")), strict=True):
        data = report[name]
        rows = data["solvers"]["euler_4"]["thresholds"]["selected_rk4"]["support_cutoff"]
        factors = [row["factor"] for row in rows]
        ax.axvline(1, color="#858585", linewidth=.8, linestyle=":")
        for group, color, marker, line in ((16, BLUE, "o", "-"), (64, ORANGE, "s", "--")):
            passes = [row[f"ot{group}_passes"] for row in rows]
            ax.plot(factors, 100 * np.asarray(passes) / data["paired_total"], color=color, label=f"OT-{group}",
                    marker=marker, linestyle=line, linewidth=1.1, markersize=3.5)
        ax.set_title(title, loc="left")
        ax.set_xticks(factors, labels=[f"{factor:.1f}×" for factor in factors])
        ax.set_ylim(-5, 105)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.grid(axis="y", color="#d4d4d4", linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Joint passes (%)")
    axes[1].legend(loc="upper left", frameon=False)
    fig.supxlabel("Width cutoff relative to the frozen level", fontsize=9)
    save(fig, "course_tolerance.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    figures = {"ring-seeds": ring_seed_figure, "solver": solver_figure, "covariance": covariance_figure, "tolerance": tolerance_figure,
               "cost-matched": cost_matched_figure, "a6000": lambda: cost_matched_figure(include_a6000=True),
               "rollout-factorial": rollout_factorial_figure, "rollout-reference": rollout_reference_figure}
    parser.add_argument("figure", choices=figures)
    args = parser.parse_args()
    configure_report_fonts()
    figures[args.figure]()
