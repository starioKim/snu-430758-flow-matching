"""Test the two-call width mechanism on held-out Fashion-MNIST PCA endpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch

from course_fashion_controls import CONTROLS, MIDPOINT_ARMS, FashionVelocity
from course_moon_flow_reference import SUBJECT
from fashion_mnist_data import (
    DATASET, DIMENSIONS, SOURCE, SPLIT, RadiusProfile, array_digest, flatten, load_split, prepare_training,
)
from flow import ROOT, read_config, write_json
from overnight_baselines import integrate
from overnight_evaluation import bootstrap_weights, summarize
from synthetic_endpoint_bridge import file_digest

METHODS = ("euler_2", "midpoint_2", "rk4_512", "rk4_1024")
METRICS = ("pca_sw2", "pca_anchor_radius_w1", "pixel_sw2")
RESERVE_DRAW_SEED = 1796549
LATENT_DIRECTION_SEED = 2828743
PIXEL_DIRECTION_SEED = 13542217


def projection_directions(seed, dimensions):
    values = np.random.default_rng(seed).standard_normal((dimensions, 128))
    return values / np.linalg.norm(values, axis=0, keepdims=True)


def prepare(root, output, receipt):
    pca, scale, training = prepare_training(root, receipt["protocol"])
    profile = RadiusProfile(training["anchors"])

    # The bundled audit pool excludes previously used images. Remove the three
    # original test clouds to recover the 784 official IDs held back for this check.
    with np.load(root / SPLIT, allow_pickle=False) as split:
        remaining = np.setdiff1d(split["audit"], split["audit_cloud_indices"])
    draw_rng = np.random.default_rng(np.random.SeedSequence(RESERVE_DRAW_SEED).spawn(2)[0])
    ids = draw_rng.permutation(remaining).reshape(4, 196)
    start_rng = np.random.default_rng(receipt["protocol"]["reserve_start_seed"])
    starts = start_rng.standard_normal((ids.size, DIMENSIONS), dtype=np.float32)
    reserve = receipt["reserve"]
    if (array_digest(ids) != reserve["official_test_indices_sha256"]
            or array_digest(starts) != reserve["audit_starts_sha256"]):
        raise ValueError("Held-out starts or official reserve changed.")

    images, _ = load_split(root / DATASET, "t10k", 10000)
    pixels = flatten(images[ids.ravel() - 60000])
    latent = pca.transform(pixels) / scale
    directions = projection_directions(LATENT_DIRECTION_SEED, DIMENSIONS)
    axes = projection_directions(PIXEL_DIRECTION_SEED, pixels.shape[-1])
    np.savez_compressed(output, starts=starts, anchors=training["anchors"], shape=ids.shape,
                        directions=directions, projection=np.sort((latent @ directions).reshape(*ids.shape, -1), axis=1),
                        radius=np.sort(profile.batched_radii(latent).reshape(ids.shape), axis=1),
                        pixel_components=pca.components_ * scale, pixel_mean=pca.mean_, pixel_axes=axes,
                        pixel_quantiles=np.sort((pixels @ axes).reshape(*ids.shape, -1), axis=1))


def scores(samples, pack, profile):
    projected = np.sort((samples @ pack["directions"]).reshape(*pack["shape"], -1), axis=1)
    radius = np.sort(profile.batched_radii(samples).reshape(pack["shape"]), axis=1)
    pixels = np.clip(samples @ pack["pixel_components"] + pack["pixel_mean"], 0., 1.)
    quantiles = np.sort((pixels @ pack["pixel_axes"]).reshape(*pack["shape"], -1), axis=1)
    return {
        "pca_sw2": np.sqrt(np.mean((projected - pack["projection"])**2, axis=(1, 2))),
        "pca_anchor_radius_w1": np.mean(np.abs(radius - pack["radius"]), axis=1),
        "pixel_sw2": np.sqrt(np.mean((quantiles - pack["pixel_quantiles"])**2, axis=(1, 2))),
    }


def load_fits(work, receipt):
    """Only the bundled midpoint checkpoints store their metadata in the archived receipt."""
    seeds = receipt["protocol"]["audit_seeds"]
    published = receipt["reserve"]["fits"]
    directory = work / "weights/audit"
    refit = any((directory / arm / f"seed{seed}.json").exists() for arm in MIDPOINT_ARMS for seed in seeds)
    fits = {}
    for arm in (*MIDPOINT_ARMS, *CONTROLS):
        if arm in MIDPOINT_ARMS and not refit:
            fits[arm] = published[arm]
        else:
            fits[arm] = [read_config(directory / arm / f"seed{seed}.json") for seed in seeds]
        for fit, original in zip(fits[arm], published["global"], strict=True):
            for key in ("seed", "updates"):
                if fit["identity"][key] != original["identity"][key]:
                    raise ValueError(f"The {arm} fit differs in {key}.")
            for key in ("coupling_indices_sha256", "warmup_parameters_sha256"):
                if fit[key] != original[key]:
                    raise ValueError(f"The {arm} training stream differs in {key}.")
    return fits, refit


@torch.inference_mode()
def audit(work, pack_path, receipt, out):
    with np.load(pack_path, allow_pickle=False) as archive:
        pack = {key: archive[key] for key in archive.files}
    profile = RadiusProfile(pack["anchors"])
    starts = torch.from_numpy(pack["starts"])
    reserve = receipt["reserve"]
    config = receipt["protocol"]
    fits, refit = load_fits(work, receipt)
    raw = {}
    for arm in fits:
        rows = {method: [] for method in METHODS}
        for fit in fits[arm]:
            path = work / fit["checkpoint"]
            if file_digest(path) != fit["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {path}.")
            model = FashionVelocity(starts.shape[-1], config["recipe"]["width"], config["recipe"]["depth"]).eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            for method in METHODS:
                solver, steps = SUBJECT[method]
                endpoints = integrate(model, starts, (solver,) * steps,
                                      np.linspace(0, 1, steps + 1).tolist()).numpy()
                rows[method].append(scores(endpoints, pack, profile))
        raw[arm] = {method: {key: np.stack([row[key] for row in by_seed]) for key in METRICS}
                    for method, by_seed in rows.items()}
        if not refit and arm in MIDPOINT_ARMS:
            for key in ("pca_sw2", "pca_anchor_radius_w1"):
                old = reserve["scores"][arm]["midpoint_2"][key]["by_seed_and_cloud"]
                if not np.allclose(raw[arm]["midpoint_2"][key], old, atol=2e-4, rtol=0):
                    raise ValueError(f"The coarse replay differs for {arm}/{key}.")
    weights = bootstrap_weights(len(config["audit_seeds"]), int(pack["shape"][0]), config["bootstrap"]["draws"],
                                np.random.default_rng(config["bootstrap"]["seed"]))

    def record(values):
        return {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}

    comparisons = (("euler_radius", "euler_projection"), ("radius_only", "global"),
                   ("euler_radius", "velocity"), ("radius_only", "velocity"))
    write_json(out, {"scope": "Equal updates; fixed PCA and official Fashion-MNIST test reserve; five paired seeds.",
                     "source_sha256": file_digest(SOURCE), "eval_pack_sha256": file_digest(pack_path),
                     "projection_setup": {"pixel_direction_seed": PIXEL_DIRECTION_SEED, "directions": 128,
                                          "decode": "inverse PCA and clip to [0, 1], reference real pixels"},
                     "protocol": {name: config[name] for name in ("audit_seeds", "recipe", "bootstrap", "reserve_scope")},
                     "fits": fits,
                     "scores": {arm: {method: {metric: record(array) for metric, array in group.items()}
                                      for method, group in kinds.items()} for arm, kinds in raw.items()},
                     "paired_contrasts": {
                         f"{left}_minus_{right}": {
                             method: {metric: record(raw[left][method][metric] - raw[right][method][metric])
                                      for metric in METRICS} for method in METHODS} for left, right in comparisons},
                     "rk4_refinement_max_score_shift": max(
                         float(np.abs(raw[arm]["rk4_512"][metric] - raw[arm]["rk4_1024"][metric]).max())
                         for arm in fits for metric in METRICS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True, help="Evaluation pack to read or regenerate.")
    parser.add_argument("--prepare-from", type=Path, help="Rebuild the pack from the extracted Fashion-MNIST split.")
    parser.add_argument("--crossed", action="store_true", help="Score all five training arms with four solvers.")
    parser.add_argument("--work", type=Path, help="Directory with the 25 trained checkpoints.")
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_fashion_crossed.json")
    args = parser.parse_args()
    if args.prepare_from is None and not args.crossed:
        parser.error("Use --prepare-from to regenerate inputs or --crossed to score the checkpoints.")
    if args.crossed and args.work is None:
        parser.error("Scoring requires --work.")
    torch.set_num_threads(1)
    receipt = read_config(SOURCE)
    if args.prepare_from is not None:
        prepare(args.prepare_from, args.pack, receipt)
    if args.crossed:
        audit(args.work, args.pack, receipt, args.out)


if __name__ == "__main__":
    main()
