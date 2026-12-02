"""Render fixed held-out digits and shared-start PCA decoder examples."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from digit_transfer import DigitVelocity, coarse, prepare, rng_for
from flow import ROOT, read_config


OBJECTIVES = ("velocity", "global", "local")
ROWS = (
    ("audit_pixels", "Audit images"),
    ("audit_pca", "Same images, PCA"),
    ("velocity_pixels", "Velocity only"),
    ("global_pixels", "Global rollout"),
    ("local_pixels", "Local rollout"),
)
PROTOCOL_MATCH = (
    "split_seed", "generation_seed", "pca_global_scale", "explained_variance_ratio",
    "components", "width", "depth", "groups", "seeds", "fit_updates", "batch", "jitter",
)


def generate_examples(directories, group, seed, count):
    protocols = {name: read_config(folder / "protocol.json") for name, folder in directories.items()}
    base = protocols["velocity"]
    for name, protocol in protocols.items():
        if protocol["fit_objective"] != name or any(protocol[field] != base[field] for field in PROTOCOL_MATCH):
            raise ValueError(f"The objective or matched protocol differs for {name}.")
    if group not in base["groups"] or seed not in base["seeds"]:
        raise ValueError("The fixed OT group and training seed must exist in each run.")
    dataset = prepare(base["components"], base["split_seed"])
    for name, folder in directories.items():
        with np.load(folder / "split_indices.npz") as split:
            if any(not np.array_equal(split[key], indices) for key, indices in dataset["indices"].items()):
                raise ValueError(f"The recreated train/audit split differs from {name}.")
    if not np.isclose(dataset["pca_scale"], base["pca_global_scale"], rtol=1e-12, atol=0):
        raise ValueError("Recreated PCA differs from the fitted protocol.")
    indices = dataset["indices"]["audit"]
    if count > len(indices):
        raise ValueError("The example count must fit in the fixed audit data order.")
    indices = indices[:count]
    raw = dataset["raw_pixels"][indices]
    pca = dataset["pca"]
    reconstruction = pca.inverse_transform(pca.transform(raw))
    rng = rng_for(base["split_seed"], 4, base["generation_seed"])
    starts = rng.standard_normal((count, base["components"]), dtype=np.float32)
    data = {
        "audit_indices": indices,
        "audit_labels": dataset["labels"][indices],
        "audit_pixels": raw.astype(np.float32).reshape(count, 8, 8),
        "audit_pca": reconstruction.astype(np.float32).reshape(count, 8, 8),
        "audit_gaussian_starts": starts,
    }
    checkpoints = {}
    for name, folder in directories.items():
        path = folder / "weights" / f"group{group}_seed{seed}.pt"
        checkpoints[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = DigitVelocity(base["components"], base["width"], base["depth"]).eval()
        model.load_state_dict(state["teacher"])
        generated = coarse(model, torch.from_numpy(starts), "midpoint", 2).numpy()
        decoded = pca.inverse_transform(generated * dataset["pca_scale"])
        data[f"{name}_pixels"] = decoded.astype(np.float32).reshape(count, 8, 8)
    data["metadata"] = np.asarray(json.dumps({
        "group": group,
        "model_seed": seed,
        "split_seed": base["split_seed"],
        "generation_seed": base["generation_seed"],
        "components": base["components"],
        "solver": "midpoint",
        "nfe": 2,
        "checkpoint_sha256": checkpoints,
        "row_order": [key for key, _ in ROWS],
        "sample_selection": "First audit images and first starts in the first audit Gaussian cloud.",
        "display_range": [0, 16],
    }, sort_keys=True))
    return data


def draw_figure(data, path):
    meta = json.loads(data["metadata"].item())
    columns = len(data["audit_indices"])
    row_slots = (0, 1, 3, 4, 5)
    figure = plt.figure(figsize=(6.4, 2.8))
    grid = figure.add_gridspec(
        6, columns, height_ratios=(1, 1, 0.22, 1, 1, 1),
        left=0.235, right=0.988, top=0.88, bottom=0.225, hspace=0.085, wspace=0.09,
    )
    for slot, (key, label) in zip(row_slots, ROWS, strict=True):
        for column, image in enumerate(data[key]):
            axis = figure.add_subplot(grid[slot, column])
            axis.imshow(image, cmap="gray_r", vmin=0, vmax=16, interpolation="nearest")
            axis.set_axis_off()
            if column == 0:
                bounds = axis.get_position()
                figure.text(0.22, (bounds.y0 + bounds.y1) / 2, label, ha="right", va="center", fontsize=7.3)
    figure.text(
        0.235, 0.94, f"OT-{meta['group']} with midpoint · {meta['nfe']} evaluations · seed {meta['model_seed']}",
        fontsize=8.4, weight="semibold",
    )
    figure.text(
        0.235, 0.146, "Generated rows share Gaussian starts by column. Audit images are separate examples.",
        fontsize=6.8,
    )
    figure.text(
        0.235, 0.089,
        f"All rows except the first are decoded through train-only {meta['components']}D PCA.",
        fontsize=6.8,
    )
    figure.text(
        0.235, 0.034, "Display clips intensities to [0, 16]. Images and starts use fixed audit order.",
        fontsize=6.8,
    )
    figure.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in OBJECTIVES:
        parser.add_argument(f"--{name}", type=Path, default=ROOT / "reproduction" / "overnight" / f"digits_split2_{name}")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "overnight" / "digits")
    parser.add_argument("--replot", type=Path, help="Regenerate the figure from an archived example array.")
    parser.add_argument("--group", type=int, choices=(16, 64), default=16)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args(argv)
    if args.examples < 1:
        parser.error("--examples must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replot:
        with np.load(args.replot) as archive:
            data = {key: archive[key] for key in archive.files}
    else:
        torch.set_num_threads(1)
        data = generate_examples({name: getattr(args, name) for name in OBJECTIVES},
                                 args.group, args.seed, args.examples)
        path = args.output / "midpoint_examples.npz"
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **data)
        temp.replace(path)
    draw_figure(data, args.output / "midpoint_examples.pdf")


if __name__ == "__main__":
    main()
