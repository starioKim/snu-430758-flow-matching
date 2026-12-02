"""Fit a short conditional flow on train-only standardized pixel residuals."""

import argparse
import math
import shutil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits
from torch import nn

import mnist_transfer as official
from cluster_flow import ClusterPrior
from cluster_image_transfer import BASE, archive_sha, read_baselines, save_arrays, verify_indices
from digit_transfer import atomic_torch_save, dense, optimizer_and_ema, update
from flow import read_config, write_json
from pixel_completion import METHODS, PixelCompletion, array_sha, load_cloud, make_samples, map_components


FLOW_CALLS = {"residual_euler_1": 1, "residual_midpoint_2": 2}
ALL_METHODS = METHODS + tuple(FLOW_CALLS)


class ConditionalResidualVelocity(nn.Module):
    def __init__(self, rank, dims, cells, width, depth, embedding):
        super().__init__()
        self.embedding = nn.Embedding(cells, embedding)
        self.network = dense(rank + dims + embedding + 1, rank, width, depth, zero_terminal=True)

    def context(self, latents, components):
        return torch.cat((latents, self.embedding(components)), dim=1)

    def forward(self, points, times, context):
        return self.network(torch.cat((points, times, context), dim=1))


def standardized_targets(raw, latents, decoder):
    labels = map_components(latents, decoder.prior_probabilities, decoder.prior_means, decoder.prior_factors)
    coefficients = np.empty((len(raw), decoder.rank), dtype=np.float32)
    for start in range(0, len(raw), 2048):
        batch = slice(start, start + 2048)
        reconstruction = decoder.decode(latents[batch], method="pca", clip=False)
        coefficients[batch] = (raw[batch] - reconstruction) @ decoder.residual_basis.T
    targets = np.empty_like(coefficients)
    for component in np.unique(labels):
        members = labels == component
        centered = latents[members] - decoder.latent_centers[component]
        means = decoder.local_means[component] + centered @ decoder.slopes[component]
        targets[members] = solve_triangular(decoder.local_factors[component], (coefficients[members] - means).T,
                                            lower=True, check_finite=False).T
    if not np.isfinite(targets).all():
        raise ValueError("The frozen Gaussian decoder produced non-finite standardized targets.")
    return targets, labels


def fit_velocity(raw, latents, decoder, seed, args):
    started = perf_counter()
    targets, labels = standardized_targets(raw, latents, decoder)
    target_seconds = perf_counter() - started
    architecture = {"rank": decoder.rank, "dims": latents.shape[1], "cells": len(decoder.local_means),
                    "width": args.width, "depth": args.depth, "embedding": args.embedding}
    torch.manual_seed(seed + args.train_seed)
    model = ConditionalResidualVelocity(**architecture)
    optimizer, ema = optimizer_and_ema(model, torch.device("cpu"))
    rng = np.random.default_rng([args.train_seed, seed])
    loss_history = []
    started = perf_counter()
    for step in range(args.updates):
        rows = rng.integers(len(raw), size=args.batch)
        source = rng.standard_normal((args.batch, decoder.rank), dtype=np.float32)
        terminal = targets[rows]
        t = rng.random((args.batch, 1), dtype=np.float32)
        a, b = np.cos(t * (math.pi / 2)), np.sin(t * (math.pi / 2))
        points = torch.from_numpy(a * source + b * terminal)
        velocities = torch.from_numpy((math.pi / 2) * (-b * source + a * terminal))
        context = model.context(torch.from_numpy(latents[rows]), torch.from_numpy(labels[rows]))
        loss = (model(points, torch.from_numpy(t), context) - velocities).square().mean()
        update(optimizer, ema, model, loss, step, args.updates)
        if (step + 1) % 250 == 0 or step + 1 == args.updates:
            loss_history.append({"update": step + 1, "mean_square": float(loss.detach())})
    macs = ((decoder.rank + latents.shape[1] + args.embedding + 1) * args.width
            + (args.depth - 1) * args.width**2 + args.width * decoder.rank)
    return ema.module.eval(), {
        "architecture": architecture,
        "standardization_seconds": target_seconds,
        "neural_fit_seconds": perf_counter() - started,
        "training_seed": [args.train_seed, seed], "updates": args.updates, "batch": args.batch,
        "parameters": sum(value.numel() for value in model.parameters()),
        "network_macs_per_call": macs, "loss_history": loss_history,
        "standardized_train_mean": float(targets.mean()), "standardized_train_rms": float(np.sqrt(np.mean(targets**2))),
        "train_rows_by_cell": np.bincount(labels, minlength=architecture["cells"]).tolist(),
    }


@torch.inference_mode()
def transport(model, latents, components, noise, method):
    points = torch.from_numpy(noise)
    context = model.context(torch.from_numpy(latents), torch.from_numpy(components))
    first = model(points, points.new_zeros((len(points), 1)), context)
    if method == "residual_euler_1":
        return (points + first).numpy()
    if method == "residual_midpoint_2":
        middle = model(points + first / 2, points.new_full((len(points), 1), 0.5), context)
        return (points + middle).numpy()
    raise ValueError(f"Unknown residual sampler {method!r}.")


def decode_method(decoder, model, latents, components, noise, method, *, clip=False):
    if method in FLOW_CALLS:
        noise = transport(model, latents, components, noise, method)
        method = "local_gaussian"
    return decoder.decode(latents, noise, method, components=components, clip=clip)


def load_velocity(path, receipt):
    if archive_sha(path) != receipt["checkpoint_sha256"]:
        raise ValueError("An archived residual velocity checkpoint changed.")
    model = ConditionalResidualVelocity(**receipt["architecture"]).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def export_cloud(decoder, prior, model, ids, starts, noise_seed, args):
    saved, diagnostics = make_samples(decoder, prior, starts, ids, noise_seed)
    latents = saved["latents"].reshape(ids.size, -1)
    components = saved["components"].ravel()
    noise = np.random.default_rng(noise_seed).standard_normal((ids.size, decoder.rank), dtype=np.float32)
    if array_sha(noise) != saved["residual_noise_sha256"]:
        raise ValueError("Expected the Gaussian controls and the flow to share the same residual draws.")
    for method in FLOW_CALLS:
        pixels = decode_method(decoder, model, latents, components, noise, method)
        scores = (pixels - decoder.pixel_mean) @ decoder.retained.T / decoder.scale
        if not np.allclose(scores, latents, rtol=2e-5, atol=2e-5):
            raise ValueError(f"The residual flow changed retained PCA scores before clipping: {method}.")
        clipping = (pixels < 0) | (pixels > 1)
        np.clip(pixels, 0, 1, out=pixels)
        clipped_scores = (pixels - decoder.pixel_mean) @ decoder.retained.T / decoder.scale
        diagnostics[method] = {"preclip_max_abs_retained_score_error": float(np.abs(scores - latents).max()),
                               "fraction_of_pixels_clipped": float(clipping.mean()),
                               "postclip_retained_score_rmse": float(np.sqrt(np.mean((clipped_scores - latents)**2)))}
        saved[method] = pixels.reshape(*ids.shape, -1)
    keep = min(len(latents), args.timing_batch)
    measurements = {method: [] for method in ALL_METHODS}
    rng = np.random.default_rng([args.train_seed, 9])
    for step in range(args.timing_repetitions + 2):
        for method in rng.permutation(ALL_METHODS):
            before = perf_counter()
            decode_method(decoder, model, latents[:keep], components[:keep], noise[:keep], method, clip=True)
            if step >= 2:
                measurements[method].append((perf_counter() - before) * 1000)
    return saved, diagnostics, {"batch": keep, "repetitions": args.timing_repetitions,
                                "median_decode_ms": {name: float(np.median(times)) for name, times in measurements.items()}}


def run(args):
    common_args = SimpleNamespace(**vars(args), mnist_complement=args.dataset == "mnist", group=16)
    folders, protocol, seeds = read_baselines(common_args)
    protected = {args.cluster.resolve(), args.completion.resolve(), *(path.resolve() for path in folders.values())}
    if args.output.resolve() in protected:
        raise ValueError("Use a separate path for the residual flow output.")
    digest, _, _ = official.acquire_official(args.data, args.dataset)
    cluster_lock = args.cluster / "locked_protocol.json"
    cluster_selection = args.cluster / "selection_inputs.npz"
    cluster_audit = args.cluster / "audit_inputs.npz"
    source_fit = args.completion / "fit_lock.json"
    source = read_config(source_fit)
    archived = read_config(args.completion / "summary.json")
    lock, report = read_config(cluster_lock), read_config(args.cluster / "summary.json")
    if (not source["fit_before_opening_audit_inputs"] or not lock["selection_only"] or not source["seeds"]
            or not set(seeds).issubset(source["seeds"]) or source["dataset"] != args.dataset
            or source["dataset_sha256"] != digest or protocol.dataset_sha256 != digest
            or source["audit_exclusion_sha256"] != protocol.audit_exclusion_sha256
            or lock["audit_exclusion_sha256"] != protocol.audit_exclusion_sha256
            or report["frozen_lock_sha256"] != archive_sha(cluster_lock)
            or source["cluster_lock_sha256"] != report["frozen_lock_sha256"]
            or lock["selection_inputs_sha256"] != archive_sha(cluster_selection)
            or archived["fit_lock_sha256"] != archive_sha(source_fit) or tuple(archived["methods"]) != METHODS):
        raise ValueError("The original completion and cluster fit receipts do not match the official split.")
    with np.load(cluster_selection, allow_pickle=False) as checked:
        indices = {key: checked[key] for key in ("train", "selection", "anchors", "selection_cloud_indices")}
        if not np.array_equal(checked["excluded_test_indices"], protocol.audit_exclusion):
            raise ValueError("Cluster and base velocity archives exclude different official images.")
    verify_indices(folders, indices)
    train_rows = indices["train"]
    if (source["fit_train_image_ids_sha256"] != array_sha(train_rows)
            or source["shared_basis"]["train_images"] != len(train_rows)):
        raise ValueError("The original Gaussian completion must be fitted on the complete official training pool.")
    train_pixels, _ = official.load_partition(args.data, args.dataset, "train")
    raw = official.flatten(train_pixels[train_rows])
    del train_pixels
    fit_rows = np.arange(len(raw))
    if args.fit_limit and args.fit_limit < len(fit_rows):
        fit_rows = np.sort(np.random.default_rng([args.train_seed, 0]).choice(fit_rows, args.fit_limit, replace=False))
    fit_receipts, flow_models, decoders, priors = {}, {}, {}, {}
    for seed in seeds:
        key = str(seed)
        receipt = source["by_seed"][key]
        checkpoint = args.cluster / "weights" / f"seed{seed}.pt"
        gaussian = args.completion / "decoders" / f"seed{seed}.npz"
        if (archive_sha(checkpoint) != receipt["cluster_weights_sha256"]
                or archive_sha(gaussian) != receipt["decoder_sha256"]):
            raise ValueError(f"Original mixture or Gaussian decoder changed for seed {seed}.")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["winner"] != receipt["family"] or lock["choices_by_seed"][key]["winner"] != state["winner"]:
            raise ValueError("Expected the frozen density-selected mixture family.")
        prior = ClusterPrior(**state["priors"][state["winner"]])
        with np.load(gaussian, allow_pickle=False) as arrays:
            fields = dict(arrays)
        fields["scale"] = float(fields["scale"])
        decoder = PixelCompletion(**fields)
        # PCA's randomized SVD yields column-contiguous axes before archive serialization.
        # Use the same BLAS contraction order as the archived training projection.
        axes = np.asfortranarray(decoder.retained)
        latents = raw @ axes.T
        latents -= decoder.pixel_mean[None, :] @ axes.T
        latents /= float(decoder.scale)
        if array_sha(latents) != receipt["archive_train_latents_sha256"]:
            raise ValueError("Recreated training scores do not match the frozen PCA frame.")
        fit_images, fit_latents = (raw, latents) if len(fit_rows) == len(raw) else (raw[fit_rows], latents[fit_rows])
        model, details = fit_velocity(fit_images, fit_latents, decoder, seed, args)
        flow_path = args.output / "residual_velocities" / f"seed{seed}.pt"
        atomic_torch_save(flow_path, model.state_dict())
        copy = args.output / "decoders" / gaussian.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        temporary = copy.with_suffix(".partial.npz")
        shutil.copyfile(gaussian, temporary)
        temporary.replace(copy)
        fit_receipts[key] = {**receipt, "residual_flow": {**details, "checkpoint_sha256": archive_sha(flow_path)}}
        flow_models[seed], decoders[seed], priors[seed] = model, decoder, prior
        print(f"Frozen {args.dataset} residual velocity for seed {seed}.", flush=True)
    fit_lock = args.output / "fit_lock.json"
    write_json(fit_lock, {
        **source, "seeds": seeds, "by_seed": fit_receipts, "source_gaussian_fit_lock_sha256": archive_sha(source_fit),
        "residual_flow": {"training_images": len(fit_rows), "training_image_ids_sha256": array_sha(train_rows[fit_rows]),
                          "standardization": "Frozen local Gaussian innovation (cholesky triangular solve)",
                          "path": "cos(pi t/2) times independent standard Gaussian plus sin(pi t/2) times target",
                          "time_sampling": "uniform [0,1)", "velocity_loss": "conditional squared error",
                          "optimizer": "Adam with cosine schedule and parameter EMA", "network_calls": FLOW_CALLS,
                          "cpu_threads": args.threads},
    })

    if archive_sha(cluster_audit) != report["audit_inputs_sha256"]:
        raise ValueError("Canonical audit cloud archive changed.")
    files = {}
    for stream, split in enumerate(("selection", "audit"), start=1):
        ids, starts, sha = load_cloud(args, protocol, folders, split, args.samples_per_cloud)
        if sha != archived["files"][split]["canonical_starts_sha256"]:
            raise ValueError(f"Canonical {split} starts differ from the original Gaussian completion.")
        files[split] = {"canonical_starts_sha256": sha, "image_ids_sha256": array_sha(ids), "by_seed": {}}
        for seed in seeds:
            noise_seed = [source["shared_basis"]["residual_basis_seed"], stream, seed]
            arrays, diagnostics, timing = export_cloud(decoders[seed], priors[seed], flow_models[seed],
                                                        ids, starts, noise_seed, args)
            path = args.output / split / f"seed{seed}.npz"
            save_arrays(path, **arrays)
            files[split]["by_seed"][seed] = {"samples_sha256": archive_sha(path), "controls": diagnostics, "timing": timing}
    write_json(args.output / "summary.json", {
        **archived, "seeds": seeds, "methods": ALL_METHODS, "fit_lock_sha256": archive_sha(fit_lock), "files": files,
        "method_pairing": "Same retained affine sample, mixture component and independent shared residual Gaussian "
                          "start across controls and flows. The flow updates only standardized residual coordinates.",
        "timing_scope": "CPU median time for decoding already-generated latents, including the residual network, "
                        "pixel reconstruction and clipping. Random draws and frozen latent sampling are shared.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--completion", type=Path)
    parser.add_argument("--cluster", type=Path)
    parser.add_argument("--velocity-baseline", type=Path)
    parser.add_argument("--global-baseline", type=Path)
    parser.add_argument("--old-mnist-split", type=Path, default=BASE / "mnist_velocity/split_indices.npz")
    parser.add_argument("--old-fashion-split", type=Path, default=BASE / "fashion_velocity/split_indices.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--train-seed", type=int, default=813171)
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--embedding", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timing-batch", type=int, default=1024)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--fit-limit", type=int, default=0)
    parser.add_argument("--samples-per-cloud", type=int, default=0)
    args = parser.parse_args()
    if (min(args.updates, args.batch, args.width, args.depth, args.embedding, args.threads,
            args.timing_batch, args.timing_repetitions) <= 0
            or min(args.fit_limit, args.samples_per_cloud, args.train_seed) < 0):
        parser.error("Use positive fit, model and timing sizes and nonnegative sample limits and seed.")
    args.data = args.data or BASE / "datasets" / ("mnist.npz" if args.dataset == "mnist" else "fashion_mnist")
    args.cluster = args.cluster or BASE / f"{args.dataset}_confirm_cluster"
    args.completion = args.completion or BASE / f"{args.dataset}_pixel_completion"
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
