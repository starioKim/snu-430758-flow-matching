"""Compare inference latency and training amortization at matched sample quality."""

import argparse
import math
from pathlib import Path

import matplotlib
import numpy as np

from flow import GROUP_LABELS, ROOT, config_hash, read_config, write_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {1: "#455266", 16: "#007780", 64: "#ad542b"}
SIZE_MARKERS = {1: "o", 64: "s", 4096: "^"}


def timed_choices(config, raw, quality):
    settings = config["experiment"]
    seeds = settings["seeds"]
    lats = {
        (row["group"], row["batch"], row["method"], row["nfe"], row["seed"]):
            float(np.median(row["seconds_per_batch_blocks"]))
        for row in raw["records"]
    }
    choices = {}
    for group in settings["group_sizes"]:
        for batch in config["latency"]["batch_sizes"]:
            for method in ("euler", "midpoint"):
                for nfe in settings[f"{method}_nfe"]:
                    latencies = [lats[(group, batch, method, nfe, seed)] for seed in seeds]
                    choices[(group, batch, method, nfe)] = {
                        "method": method,
                        "nfe": nfe,
                        "sw2": quality["groups"][str(group)][f"{method}_{nfe}_sw2"]["mean"],
                        "seconds": float(np.mean(latencies)),
                        "by_seed": latencies,
                    }
    return choices


def amortization(small, large, training_extra, batch, resamples):
    if small is None or large is None:
        return {"status": "unattainable"}
    if (small["method"], small["nfe"]) == (large["method"], large["nfe"]):
        return {"status": "same_workload"}
    seconds_saved = np.array(small["by_seed"]) - np.array(large["by_seed"])
    mean = seconds_saved.mean()
    interval = np.quantile(seconds_saved[resamples].mean(axis=1), [0.025, 0.975])
    result = {
        "status": "no_speedup" if interval[1] <= 0 else "unresolved",
        "seconds_saved_per_batch": float(mean),
        "seconds_saved_ci": interval.tolist(),
    }
    if interval[0] > 0:
        saving_by_seed = seconds_saved[resamples].mean(axis=1)
        extra_by_seed = training_extra[resamples].mean(axis=1)
        ratio = extra_by_seed[saving_by_seed > 0] / saving_by_seed[saving_by_seed > 0]
        result.update(
            status="crosses",
            samples=math.ceil(training_extra.mean() / mean) * batch,
            sample_ci=(np.ceil(np.quantile(ratio, [0.025, 0.975])) * batch).astype(int).tolist(),
        )
    return result


def summarize(config, raw, quality):
    if raw["experiment_hash"] != config_hash(config) or raw["settings"] != config["latency"]:
        raise ValueError("Recorded latency does not match the experiment configuration.")
    choices = timed_choices(config, raw, quality)
    seeds = config["experiment"]["seeds"]
    seconds = {(row["group"], row["seed"]): row["seconds"] for row in raw["training"]}
    training_extra = np.array([seconds[64, seed] - seconds[16, seed] for seed in seeds])
    rng = np.random.default_rng(config["experiment"]["bootstrap_seed"])
    resamples = rng.integers(0, len(seeds), size=(config["experiment"]["bootstrap_draws"], len(seeds)))
    result = {}
    for mode in ("euler", "either"):
        rows = []
        for batch in config["latency"]["batch_sizes"]:
            for threshold in config["latency"]["thresholds"]:
                selected = {}
                for group in config["experiment"]["group_sizes"]:
                    feasible = [choice for (g, size, method, _), choice in choices.items()
                                if g == group and size == batch and choice["sw2"] <= threshold
                                and (mode == "either" or method == mode)]
                    if mode == "euler":
                        # This is the smallest acceptable step count.
                        selected[group] = min(feasible, key=lambda row: row["nfe"], default=None)
                    else:
                        selected[group] = min(feasible, key=lambda row: row["seconds"], default=None)
                rows.append({
                    "batch": batch, "threshold": threshold, "selected": selected,
                    "break_even": amortization(selected[16], selected[64], training_extra, batch, resamples),
                })
        result[mode] = rows
    return {"gpu": raw["gpu"], "slurm_job": raw["slurm_job"],
            "extra_training_seconds": float(training_extra.mean()), "modes": result}


def plot_timing(config, summary, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    modes = summary["modes"]
    thresholds = config["latency"]["thresholds"]
    sizes = config["latency"]["batch_sizes"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.55, 1.95), layout="constrained")
    largest = sizes[-1]
    for group, color in COLORS.items():
        for mode, style in (("euler", "-"), ("either", ":")):
            points = [row["selected"][group] for row in modes[mode] if row["batch"] == largest]
            left.plot(thresholds, [p["seconds"] * 1000 if p else np.nan for p in points],
                      style, marker="o", markersize=2.6, lw=1.1, color=color,
                      label=GROUP_LABELS[group] if mode == "euler" else None)
    left.set(title=f"(a) Latency, batch {largest:,}", ylabel="Milliseconds per batch", yscale="log")
    left.legend(frameon=False, fontsize=6)
    for size, color in zip(sizes, COLORS.values(), strict=True):
        points = [row["break_even"] for row in modes["euler"] if row["batch"] == size]
        estimates = np.array([p.get("samples", np.nan) for p in points])
        bounds = np.array([p.get("sample_ci", (np.nan, np.nan)) for p in points])
        right.plot(thresholds, estimates, marker=SIZE_MARKERS[size], markersize=3.3, lw=1.05,
                   color=color)
        right.fill_between(thresholds, bounds[:, 0], bounds[:, 1], color=color, alpha=0.13)
        last = np.flatnonzero(np.isfinite(estimates))
        if last.size:
            index = last[-1]
            right.annotate(f"Batch {size:,}", (thresholds[index], estimates[index]),
                           xytext=(4, 0), textcoords="offset points", va="center",
                           fontsize=6, color=color)
    right.set(title="(b) OT-64 break-even with Euler", ylabel="Samples generated", yscale="log")
    right.set_xlim(thresholds[0] - 0.003, thresholds[-1] + 0.025)
    for axis in (left, right):
        axis.set(xlabel=r"Maximum acceptable $\mathrm{SW}_2$")
        axis.set_xticks([0.04, 0.055, 0.08, 0.10])
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", linewidth=0.4, alpha=0.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figure", type=Path, default=ROOT / "paper" / "figures" / "latency.pdf")
    args = parser.parse_args()
    cfg = read_config(args.config)
    summary = summarize(cfg, read_config(args.results / "latency.json"),
                        read_config(args.results / "summary.json"))
    plot_timing(cfg, summary, args.figure)
    write_json(args.results / "latency_summary.json", summary)
