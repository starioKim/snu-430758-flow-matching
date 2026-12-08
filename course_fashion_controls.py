"""Train the Fashion-MNIST solver controls on the same frozen PCA training split."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

import digit_transfer as digits
import mnist_radius_repair as repair
import mnist_transfer as official
from flow import assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from synthetic_endpoint_bridge import file_digest
from course_fashion_solver_check import SOURCE

ARMS = ("euler_projection", "euler_radius", "velocity")


def prepare(root, output, receipt):
    args = SimpleNamespace(dataset=root / "datasets/fashion_mnist",
                           split_reference=root / "fashion_confirm_cpu_global")
    checksum, _, _ = official.acquire_official(args.dataset, "fashion")
    expected = receipt["protocol"]
    if checksum != expected["dataset_sha256"]:
        raise ValueError("Unexpected Fashion-MNIST source files.")
    _, _, train, radii, profile, prep, *_ = repair.prepare_training(args, dataset_kind="fashion")
    for key in ("pca_components_sha256", "pca_mean_sha256", "training_radius_pool_sha256"):
        if prep[key] != expected["preprocessing"][key]:
            raise ValueError(f"Prepared training data differ in {key}.")
    np.savez_compressed(output, train=train, radii=radii, anchors=profile.anchors.numpy(),
                        variance=prep["pca_fit_coordinate_variance"],
                        radius_scale=prep["radius_calibration_rms"])


def fit(pack, radius_weight, solver, settings, updates, seed):
    torch.manual_seed(seed)
    rng = digits.rng_for(seed, 0, repair.FIT_GENERATION_SEED)
    projection_rng = digits.rng_for(seed, 5, repair.FIT_GENERATION_SEED)
    train = pack["train"]
    width = train.shape[1]
    model = digits.DigitVelocity(width, settings["width"], settings["depth"])
    optimizer, ema = digits.optimizer_and_ema(model, torch.device("cpu"))
    profile = repair.RadiusProfile(pack["anchors"])
    variance, radius_scale = float(pack["variance"]), float(pack["radius_scale"])
    pairing = hashlib.sha256()
    warmup_state = None
    started = perf_counter()
    count = settings["endpoints"]
    for iteration in range(updates):
        shape = (settings["batch"], width)
        source = rng.standard_normal(shape, dtype=np.float32)
        rows = rng.integers(len(train), size=settings["batch"])
        data = train[rows]
        target = data + settings["jitter"] * rng.standard_normal(shape, dtype=np.float32)
        times = rng.random((settings["batch"], 1), dtype=np.float32)
        matches = assignment(source, target, repair.GROUP)
        pairing.update(rows.astype("<i8", copy=False).tobytes())
        pairing.update(matches.astype("<i8", copy=False).tobytes())
        displacement = target[matches] - source
        points = torch.from_numpy(source + times * displacement)
        loss = (model(points, torch.from_numpy(times)) - torch.from_numpy(displacement)).square().mean()
        elapsed = iteration - settings["warmup"]
        if elapsed == 0:
            digest = hashlib.sha256()
            for parameter in model.parameters():
                digest.update(parameter.detach().numpy().tobytes())
            warmup_state = digest.hexdigest()
        if elapsed >= 0 and solver != "velocity":
            latents = torch.from_numpy(source[:count])
            if solver == "midpoint":
                generated = latents + model.at(.5, latents + .5 * model.at(0., latents))
            else:
                generated = rollout(model, latents, 2)
            axes = projection_rng.standard_normal((width, settings["training_projections"]), dtype=np.float32)
            axes /= np.linalg.norm(axes, axis=0, keepdims=True)
            penalty = projected_error(generated, torch.from_numpy(data[:count]), torch.from_numpy(axes)) / variance
            if radius_weight:
                target_radii = torch.from_numpy(pack["radii"][rows[:count]])
                radius_error = (profile.radii(generated).sort().values - target_radii.sort().values).abs().mean()
                penalty = penalty + radius_weight * radius_error / radius_scale
            loss = loss + min(1.0, (elapsed + 1) / settings["ramp"]) * penalty
        digits.update(optimizer, ema, model, loss, iteration, updates)
    return ema.module.eval(), {
        "fit_seconds": perf_counter() - started, "coupling_indices_sha256": pairing.hexdigest(),
        "warmup_parameters_sha256": warmup_state,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-pack", required=True, type=Path)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=(*ARMS, "global", "radius_only"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = read_config(SOURCE)
    if args.prepare_from is not None:
        prepare(args.prepare_from, args.training_pack, receipt)
        return
    if args.work is None or args.arm is None or args.seed not in receipt["protocol"]["audit_seeds"]:
        parser.error("Fit requires --work, --arm and an archived audit seed.")
    archived = next(row for row in receipt["reserve"]["fits"]["global"] if row["identity"]["seed"] == args.seed)
    updates = archived["identity"]["updates"]
    solver = ("velocity" if args.arm == "velocity" else
              "euler" if args.arm.startswith("euler") else "midpoint")
    radius = receipt["protocol"]["radius"] if args.arm in ("euler_radius", "radius_only") else 0.
    path = args.work / "weights" / "audit" / args.arm / f"seed{args.seed}.pt"
    meta = path.with_suffix(".json")
    identity = {"seed": args.seed, "updates": updates, "training_solver": solver, "radius": radius,
                "training_pack_sha256": file_digest(args.training_pack)}
    if meta.exists():
        old = read_config(meta)
        if old["identity"] != identity or old["checkpoint_sha256"] != file_digest(path):
            raise ValueError(f"Cached fit differs from its receipt: {path}.")
        return
    with np.load(args.training_pack, allow_pickle=False) as pack:
        field, stats = fit(dict(pack), radius, solver, receipt["protocol"]["recipe"], updates, args.seed)
    for key in ("coupling_indices_sha256", "warmup_parameters_sha256"):
        if stats[key] != archived[key]:
            raise ValueError(f"Paired training differs in {key}.")
    digits.atomic_torch_save(path, field.state_dict())
    write_json(meta, {**stats, "identity": identity, "checkpoint": str(path.relative_to(args.work)),
                      "checkpoint_sha256": file_digest(path)})
    print(args.arm, args.seed, round(stats["fit_seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
