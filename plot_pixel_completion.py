"""Show fixed decoded image samples before and after adding pixel residuals."""

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flow import ROOT, read_config
from mnist_transfer import _TRAIN_COUNT, acquire_official, load_partition


DATASETS = (("mnist", "MNIST", 233), ("fashion", "Fashion-MNIST", 349))
METHODS = (("pca", "PCA only"), ("global_residual", "Global residual"),
           ("local_mean", "Local mean"), ("local_gaussian", "Local Gaussian"))


def collect(root, examples):
    arrays = {}
    for kind, _, seed in DATASETS:
        archive = root / f"{kind}_pixel_completion"
        lock = read_config(archive / "fit_lock.json")
        summary = read_config(archive / "summary.json")
        source = archive / "audit" / f"seed{seed}.npz"
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != summary["files"]["audit"]["by_seed"][str(seed)]["samples_sha256"]:
            raise ValueError(f"The sample archive changed for {kind}.")
        path = root / "datasets" / ("mnist.npz" if kind == "mnist" else "fashion_mnist")
        if acquire_official(path, kind)[0] != lock["dataset_sha256"]:
            raise ValueError(f"The official test dataset changed for {kind}.")
        real, _ = load_partition(path, kind, "test")
        with np.load(source, allow_pickle=False) as samples:
            if samples["image_indices"].shape[1] < examples:
                raise ValueError("Request no more examples than one archived cloud contains.")
            ids = samples["image_indices"][0, :examples]
            arrays[f"{kind}_test_indices"] = ids
            arrays[f"{kind}_reference"] = real[ids - _TRAIN_COUNT].astype(np.float32) / 255
            arrays[f"{kind}_latents"] = samples["latents"][0, :examples]
            for key, _ in METHODS:
                arrays[f"{kind}_{key}"] = samples[key][0, :examples].reshape(examples, 28, 28)
    return arrays


def plot(arrays, output):
    rows = (("reference", "Official test"), *METHODS)
    examples = len(arrays["mnist_reference"])
    figure = plt.figure(figsize=(6.4, 2.65))
    layout = figure.add_gridspec(1, 2, left=.175, right=.985, top=.86, bottom=.16, wspace=.10)
    for column, (kind, name, _) in enumerate(DATASETS):
        cells = layout[0, column].subgridspec(len(rows), examples, wspace=.05, hspace=.08)
        for row, (key, label) in enumerate(rows):
            for index, pixels in enumerate(arrays[f"{kind}_{key}"]):
                ax = figure.add_subplot(cells[row, index])
                ax.imshow(pixels, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                ax.set_axis_off()
                if index == 0 and column == 0:
                    ax.text(-.19, .50, label, transform=ax.transAxes, ha="right", va="center", fontsize=7.2)
        midpoint = (layout[0, column].get_position(figure).x0 + layout[0, column].get_position(figure).x1) / 2
        figure.text(midpoint, .91, name, ha="center", va="bottom", fontsize=9, fontweight="bold")
    figure.text(.57, .055, "Generated rows share latent starts. Real images are independent references.",
                ha="center", va="center", fontsize=7.2)
    figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT / "reproduction/overnight")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/pixel_completion")
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--replot", type=Path, help="Use the compact, archived sample arrays.")
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replot is None:
        selected = collect(args.archive_root, args.examples)
        np.savez_compressed(args.output / "fixed_examples.npz", **selected)
        plot(selected, args.output / "fixed_examples.pdf")
    else:
        with np.load(args.replot, allow_pickle=False) as selected:
            plot(selected, args.output / "fixed_examples.pdf")
