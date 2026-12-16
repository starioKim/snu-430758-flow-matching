"""Train the Fashion-MNIST solver controls on the same frozen PCA training split."""

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from fashion_mnist_data import SOURCE, RadiusProfile, prepare_training
from flow import assignment, read_config, write_json
from joint_rollout import projected_error, rollout
from synthetic_endpoint_bridge import file_digest

MIDPOINT_ARMS = ("global", "radius_only")
CONTROLS = ("euler_projection", "euler_radius", "velocity")
FIT_GENERATION_SEED = 763931
GROUP = 16


class FashionVelocity(nn.Module):
    """Time-conditioned velocity field in PCA coordinates."""

    def __init__(self, dims, width, depth):
        super().__init__()
        inputs = dims + 1
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(inputs, width), nn.SiLU()))
            inputs = width
        self.network = nn.Sequential(*layers, nn.Linear(inputs, dims))

    def forward(self, points, times):
        return self.network(torch.cat((points, times), dim=1))

    def at(self, time, points):
        return self(points, points.new_full((len(points), 1), time))


def fit(pack, radius_weight, solver, settings, updates, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng([FIT_GENERATION_SEED, seed, 0])
    projection_rng = np.random.default_rng([FIT_GENERATION_SEED, seed, 5])
    train = pack["train"]
    width = train.shape[1]
    model = FashionVelocity(width, settings["width"], settings["depth"])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002, fused=False)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99))
    profile = RadiusProfile(pack["anchors"])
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
        matches = assignment(source, target, GROUP)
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
                # Preserve the two original training scripts' float32 operation order.
                if solver == "midpoint":
                    penalty = penalty + radius_weight * (radius_error / radius_scale)
                else:
                    penalty = penalty + radius_weight * radius_error / radius_scale
            loss = loss + min(1.0, (elapsed + 1) / settings["ramp"]) * penalty

        fraction = iteration / max(updates - 1, 1)
        optimizer.param_groups[0]["lr"] = 0.0001 + 0.0019 * (1 + math.cos(math.pi * fraction)) / 2
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ema.update_parameters(model)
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
    parser.add_argument("--arm", choices=(*MIDPOINT_ARMS, *CONTROLS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = read_config(SOURCE)
    if args.prepare_from is not None:
        _, _, pack = prepare_training(args.prepare_from, receipt["protocol"])
        np.savez_compressed(args.training_pack, **pack)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.pt")
    torch.save(field.state_dict(), temporary)
    temporary.replace(path)
    write_json(meta, {**stats, "identity": identity, "checkpoint": str(path.relative_to(args.work)),
                      "checkpoint_sha256": file_digest(path)})
    print(args.arm, args.seed, round(stats["fit_seconds"], 2), flush=True)


if __name__ == "__main__":
    main()
