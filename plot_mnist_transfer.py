"""Replay fixed official-MNIST examples from the three archived objectives."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from digit_transfer import DigitVelocity, coarse, measure, rng_for
from flow import ROOT, read_config
from mnist_transfer import (
    _TRAIN_COUNT, MNIST_SHA256, acquire, flatten, load_audit, prepare_clouds,
    prepare_training, sha256, starts_digest,
)


OBJECTIVES = ("velocity", "global", "local")
SOLVERS = (
    ("velocity_euler", "velocity", "euler", "Velocity · Euler"),
    ("velocity_midpoint", "velocity", "midpoint", "Velocity · midpoint"),
    ("global_midpoint", "global", "midpoint", "Global rollout · midpoint"),
    ("local_midpoint", "local", "midpoint", "Local rollout · midpoint"),
)
PROTOCOL_FIELDS = (
    "dataset_sha256", "split_seed", "generation_seed", "components", "width", "depth",
    "groups", "seeds", "fit_updates", "batch", "jitter", "pca_global_scale",
    "train_limit", "selection_limit", "audit_limit", "anchor_points", "eval_points",
    "selection_repeats", "audit_repeats", "directions", "sklearn_version",
)
REPLAY_METRICS = ("sw2", "nn_radius_w1")


def archive_protocols(folders, group, seed):
    protocols = {name: read_config(folder / "protocol.json") for name, folder in folders.items()}
    base = protocols["velocity"]
    if base["dataset_sha256"] != MNIST_SHA256 or not base["official_test_separate"]:
        raise ValueError("This gallery requires the archived official MNIST split.")
    if group not in base["groups"] or seed not in base["seeds"]:
        raise ValueError("The fixed group and training seed must be present in the archived study.")
    for name, protocol in protocols.items():
        if protocol["fit_objective"] != name or not protocol["official_test_separate"] or any(
            protocol[field] != base[field] for field in PROTOCOL_FIELDS
        ):
            raise ValueError(f"The frozen data or training protocol differs for {name}.")
        if not read_config(folders[name] / "locked_policy.json")["selection_only"]:
            raise ValueError(f"The held-out evaluation was not frozen for {name}.")
    return base


def check_splits(folders, expected, digest):
    checks = {}
    for name, folder in folders.items():
        with np.load(folder / "split_indices.npz") as saved:
            for key, indices in expected.items():
                if not np.array_equal(saved[key], indices):
                    raise ValueError(f"Replayed {key} indices differ from the {name} archive.")
        provenance = folder / "cloud_provenance.json"
        checks[name] = provenance.is_file()
        if checks[name] and read_config(provenance)["audit_starts_sha256"] != digest:
            raise ValueError(f"The shared Gaussian audit cloud differs from {name}.")
    return checks


@torch.inference_mode()
def generate(folders, dataset, group, seed, count):
    source_hash = acquire(dataset)
    frozen = archive_protocols(folders, group, seed)
    config = SimpleNamespace(**{**frozen, "dataset": dataset})
    pca, scale, _, metrics, _, indices = prepare_training(config)
    if not np.isclose(scale, frozen["pca_global_scale"], rtol=1e-6, atol=0.0):
        raise ValueError("The train-only PCA scale does not reproduce the fit protocol.")
    directions = rng_for(config.split_seed, 2, config.generation_seed).normal(
        size=(config.components, config.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    radius_limits = read_config(folders["velocity"] / "summary.json")["anchor_limits_from_selection"]
    audit_pool = load_audit(config, pca, scale)
    audit = prepare_clouds(audit_pool, metrics, directions, "audit", config, radius_limits)
    contexts, starts, audit_rows, _ = audit
    start_hash = starts_digest(audit)
    provenance = check_splits(folders, {**indices, "audit": audit_pool[2] + _TRAIN_COUNT,
                                        "audit_cloud_indices": audit_rows + _TRAIN_COUNT}, start_hash)
    if count > contexts[0]["size"]:
        raise ValueError("The requested gallery does not fit the first audit cloud.")
    chosen = audit_rows[0, :count]
    with np.load(dataset, allow_pickle=False) as inputs:
        real, labels = inputs["x_test"][chosen], inputs["y_test"][chosen]
    images = flatten(real)
    real_latent = (pca.transform(images) / scale).astype(np.float32)
    arrays = {
        "audit_indices": chosen, "audit_labels": labels, "audit_pixels": real,
        "audit_pca_latent": real_latent,
        "audit_pca": pca.inverse_transform(real_latent * scale).reshape(count, 28, 28),
        "audit_gaussian_starts": starts[:count],
        "pca_components": pca.components_, "pca_mean": pca.mean_,
    }
    checkpoints, models, receipt = {}, {}, {}
    stem = f"group{group}_seed{seed}"
    for name, folder in folders.items():
        path = folder / "weights" / f"{stem}.pt"
        checkpoints[name] = sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = DigitVelocity(config.components, config.width, config.depth).eval()
        model.load_state_dict(state["teacher"])
        models[name] = model
    starts_tensor = torch.from_numpy(starts)
    for key, objective, solver, _ in SOLVERS:
        generated = coarse(models[objective], starts_tensor, solver, 2).numpy()
        archived = read_config(folders[objective] / "audit" / f"{stem}.json")[f"{solver}_2"]
        clouds = generated.reshape(len(contexts), contexts[0]["size"], config.components)
        scores = [measure(samples, context, metrics, directions)
                  for samples, context in zip(clouds, contexts, strict=True)]
        receipt[key] = {}
        for metric in REPLAY_METRICS:
            cpu = float(np.mean([row[metric] for row in scores]))
            gpu = float(archived[metric])
            if not np.isclose(cpu, gpu, rtol=1e-4, atol=2e-5):
                raise ValueError(f"CPU replay differs from archived audit for {key}/{metric}: {cpu} vs {gpu}.")
            receipt[key][metric] = {"cpu_replay": cpu, "archived_gpu": gpu, "delta": cpu - gpu}
        arrays[f"{key}_latent"] = generated[:count]
        arrays[f"{key}_pixels"] = pca.inverse_transform(generated[:count] * scale).reshape(count, 28, 28)
    arrays["metadata"] = np.asarray(json.dumps({
        "group": group, "model_seed": seed, "count": count, "nfe": 2, "components": config.components,
        "dataset_sha256": source_hash, "audit_starts_sha256": start_hash, "pca_scale": scale,
        "split_seed": config.split_seed, "generation_seed": config.generation_seed, "audit_cloud": 0,
        "checkpoint_sha256": checkpoints, "cpu_replay_receipts": receipt,
        "archived_start_digest_verified": provenance,
        "rule": "First official test indices and first shared Gaussian starts in frozen audit cloud 0.",
        "display_range": [0, 1], "decoded_arrays": "Raw PCA inverse transforms, without clipping.",
    }, sort_keys=True))
    return arrays


def draw(arrays, path):
    metadata = json.loads(arrays["metadata"].item())
    rows = [("audit_pixels", "Official test", 255), ("audit_pca", "Same images, PCA", 1)]
    rows.extend((f"{key}_pixels", label, 1) for key, _, _, label in SOLVERS)
    count = len(arrays["audit_indices"])
    figure = plt.figure(figsize=(6.3, 2.48))
    grid = figure.add_gridspec(7, count, height_ratios=(1, 1, 0.17, 1, 1, 1, 1),
                              left=0.229, right=0.994, top=0.965, bottom=0.065, hspace=0.05, wspace=0.03)
    for slot, (key, label, divisor) in zip((0, 1, 3, 4, 5, 6), rows, strict=True):
        for column, image in enumerate(arrays[key]):
            axis = figure.add_subplot(grid[slot, column])
            axis.imshow(image / divisor, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            axis.set_axis_off()
            if column == 0:
                bounds = axis.get_position()
                figure.text(0.219, (bounds.y0 + bounds.y1) / 2, label,
                            ha="right", va="center", fontsize=7.3)
    figure.text(0.229, 0.018,
                f"OT-{metadata['group']} · seed {metadata['model_seed']} · "
                f"{metadata['nfe']} evaluations · {metadata['components']}D PCA",
                fontsize=7)
    temporary = path.with_suffix(".tmp.pdf")
    figure.savefig(temporary, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = ROOT / "reproduction/overnight"
    for name in OBJECTIVES:
        parser.add_argument(f"--{name}", type=Path, default=sources / f"mnist_{name}")
    parser.add_argument("--dataset", type=Path, default=sources / "datasets/mnist.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/mnist")
    parser.add_argument("--group", type=int, default=16)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--examples", type=int, default=12)
    parser.add_argument("--replot", type=Path, help="Draw the gallery from the exact archived arrays.")
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.replot:
        with np.load(args.replot, allow_pickle=False) as archive:
            arrays = dict(archive)
    else:
        torch.set_num_threads(3)
        arrays = generate({name: getattr(args, name) for name in OBJECTIVES},
                          args.dataset, args.group, args.seed, args.examples)
        archive = args.output / "mnist_fixed_examples.npz"
        temporary = archive.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(archive)
    draw(arrays, args.output / "mnist_fixed_examples.pdf")


if __name__ == "__main__":
    main()
