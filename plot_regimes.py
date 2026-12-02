"""Draw solver comparisons, a held-out decision map, and the four target geometries."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from flow import ROOT, read_config
from regimes import target_distance

CONDITIONS = ("moons_002", "moons_012", "ring8_002", "ring8_012")
LABELS = ("Moons, thin", "Moons, thick", "8 modes, thin", "8 modes, thick")
METHODS = (
    ("euler_4", "Euler, 4 evaluations", "#35587d", "o"),
    ("midpoint_4", "Midpoint, 4 evaluations", "#ad542b", "s"),
    ("reference", "RK4 reference", "#338473", "^"),
)


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)


def plot_contrasts(study, output):
    fig, ax = plt.subplots(figsize=(5.35, 1.95), layout="constrained")
    for offset, (setting, label, color, marker) in zip((-0.20, 0, 0.20), METHODS, strict=True):
        for index, condition in enumerate(CONDITIONS):
            regime = study["regimes"][condition]
            item = regime["contrasts"]["audit"][setting]["16_minus_64_sw2"]
            # Normalize for the target scale while preserving the paired seed intervals.
            scale = 100.0 / regime["rms"]
            mean = item["mean"] * scale
            low, high = np.asarray(item["ci"]) * scale
            ax.errorbar(mean, index + offset, xerr=[[max(0, mean - low)], [max(0, high - mean)]],
                        color=color, marker=marker, markersize=3, linewidth=0.95, capsize=1.8,
                        label=label if index == 0 else None)
    ax.axvline(0, color="#6f767b", linewidth=0.7, zorder=0)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set(xlabel=r"Held-out OT-16 minus OT-64 $\mathrm{SW}_2$ (% of target spread)",
           ylim=(len(LABELS) - 0.52, -0.52))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#d2d8dc", linewidth=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.53, 1.22), ncols=3, frameon=False,
              fontsize=6.8, handlelength=1.4, columnspacing=1.1)
    save(fig, output, "regime_contrasts")


def decision(cell):
    selected = cell["selected"]
    small, large = selected["16"], selected["64"]
    missed = [name for name, config in (("16", small), ("64", large)) if config["status"] == "failed"]
    missing = [name for name, config in (("16", small), ("64", large)) if config["status"] == "not_eligible"]
    if missing:
        if missed:
            return f"{missing[0]} inelig.\n{missed[0]} misses", None
        return ("neither\neligible" if len(missing) == 2 else f"{missing[0]}\nineligible"), None
    if missed:
        return ("both miss" if len(missed) == 2 else f"{missed[0]} misses"), None
    ratio = small["latency_proxy_ms"] / large["latency_proxy_ms"]
    return f"{ratio:.1f}×", np.log2(ratio)


def plot_decisions(study, output):
    fig, panels = plt.subplots(1, 2, figsize=(5.55, 1.93), layout="constrained")
    cmap = matplotlib.colormaps["RdBu_r"]
    norm = Normalize(vmin=-2, vmax=2, clip=True)
    for index, (ax, mode, title) in enumerate(zip(panels, ("euler", "either"),
                                                 ("(a) Euler only", "(b) Euler or midpoint"), strict=True)):
        for row, condition in enumerate(CONDITIONS):
            frontier = study["regimes"][condition]["frontier"][mode]
            for column, tolerance in enumerate(("0.01", "0.025", "0.05", "0.1")):
                label, score = decision(frontier[tolerance])
                color = cmap(norm(score)) if score is not None else "#e6e9ec"
                ax.add_patch(Rectangle((column, row), 1, 1, facecolor=color, edgecolor="white", linewidth=1.2))
                ax.text(column + 0.5, row + 0.5, label, ha="center", va="center", fontsize=7,
                        color="white" if score is not None and abs(score) > 1.4 else "#19222a")
        ax.add_patch(Rectangle((1, 0), 1, 4, fill=False, edgecolor="#677681", linewidth=0.75))
        ax.set(title=title, xlim=(0, 4), ylim=(4, 0))
        ax.set_xticks(np.arange(4) + 0.5, ("1%", "2.5%", "5%", "10%"))
        ax.set_yticks(np.arange(4) + 0.5, LABELS if index == 0 else [])
        ax.set_xlabel("Allowance above the reference")
        ax.tick_params(axis="both", length=0)
        ax.spines[:].set_visible(False)
    save(fig, output, "regime_decisions")


def plot_samples(results, output):
    fig, panels = plt.subplots(4, 4, figsize=(5.55, 4.25), layout="constrained")
    titles = ("Held-out target", "Independent Euler-4", "OT-16 midpoint-4", "OT-64 midpoint-4")
    colors = ("#555c63", "#455266", "#007780", "#ad542b")
    for row, condition in enumerate(CONDITIONS):
        dataset = results / condition
        settings = read_config(dataset / "config.json")["experiment"]
        seed = settings["seeds"][0]
        size = 1400
        with np.load(dataset / "audit_evaluation.npz") as cloud:
            target = cloud["target"][:size]
        scatter = [target]
        for group, key in ((1, "audit_euler_4"), (16, "audit_midpoint_4"), (64, "audit_midpoint_4")):
            path = dataset / "runs" / f"group{group}_seed{seed}.npz"
            with np.load(path) as outputs:
                scatter.append(outputs[key][:size])
        # Common plotting bounds within a regime from the clouds being compared.
        limits = np.vstack(scatter)
        low = limits.min(axis=0) - 0.06
        high = limits.max(axis=0) + 0.06
        for column, (ax, points, color) in enumerate(zip(panels[row], scatter, colors, strict=True)):
            ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal", xticks=[], yticks=[])
            ax.scatter(*points.T, s=1.5, c=color, alpha=0.49, linewidths=0)
            if column == 0:
                ax.set_ylabel(LABELS[row])
            if row == 0:
                ax.set_title(titles[column], fontsize=7)
            for spine in ax.spines.values():
                spine.set_color("#b0b8bd")
    save(fig, output, "regime_samples")


def plot_fidelity(results, output):
    """Compare complete distance tails, including the threshold used in the report."""
    fig, panels = plt.subplots(1, 2, figsize=(5.55, 1.75), layout="constrained", sharey=True)
    grid = np.linspace(0, 5, 101)
    for ax, condition, title in zip(panels, ("moons_002", "ring8_002"),
                                    ("(a) Thin moons", "(b) Thin ring modes"), strict=True):
        dataset = results / condition
        settings = read_config(dataset / "config.json")["experiment"]
        kind, sigma = settings["target_kind"], settings["data_noise"]

        def tail(points):
            distance = target_distance(points, kind) / sigma
            return 100 * np.mean(distance[:, None] > grid[None, :], axis=0)

        with np.load(dataset / "audit_evaluation.npz") as pack:
            ax.plot(grid, tail(pack["target"]), color="#414a53", linestyle=":", label="Held-out target")
        cases = (("audit_euler_4", "#35587d", "OT-16 Euler"),
                 ("audit_midpoint_4", "#ad542b", "OT-16 midpoint"))
        for key, color, label in cases:
            values = []
            for seed in settings["seeds"]:
                with np.load(dataset / "runs" / f"group16_seed{seed}.npz") as archive:
                    values.append(tail(archive[key]))
            ax.plot(grid, np.mean(values, axis=0), color=color, linewidth=1.25, label=label)
        ax.axvline(2, color="#90999f", linestyle="--", linewidth=0.65)
        ax.set(title=title, xlabel=r"Distance from noiseless support ($\sigma$)",
               xlim=(0, 5), ylim=(0, 100), yticks=(0, 25, 50, 75, 100))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d2d8dc", linewidth=0.4)
    panels[0].set_ylabel("Points beyond distance (%)")
    panels[0].legend(frameon=False, fontsize=6.5)
    save(fig, output, "regime_fidelity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "regimes_summary.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "regimes")
    parser.add_argument("--figures", type=Path, default=ROOT / "paper" / "figures")
    parser.add_argument("--figure", choices=("contrasts", "decisions", "fidelity", "samples"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})
    if args.figure in (None, "contrasts", "decisions"):
        summary = read_config(args.summary)
        if args.figure in (None, "contrasts"):
            plot_contrasts(summary, args.figures)
        if args.figure in (None, "decisions"):
            plot_decisions(summary, args.figures)
    if args.figure in (None, "fidelity"):
        plot_fidelity(args.results, args.figures)
    if args.figure in (None, "samples"):
        plot_samples(args.results, args.figures)
