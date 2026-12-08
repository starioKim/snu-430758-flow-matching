"""Refit a published thin-moon training recipe on CPU at the archived update count."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from course_moon_rollout_factorial import ARMS, ENDPOINTS, LONG, REFERENCE_SEED, REFERENCE_POINTS, WIDTH
from course_moon_coverage import Coverage
from course_moon_flow_reference import SUBJECT, endpoint
from flow import ROOT, config_hash, read_config, write_json
from joint_rollout import fit
from overnight_evaluation import cloud_metrics
from regimes import regime_configs, target_distance, target_sampler
from synthetic_endpoint_bridge import file_digest
from synthetic_width_repair import WidthProfile

RESULTS = ROOT / "results/overnight"


def choose(arm, seed):
    factorial = read_config(RESULTS / "moon_rollout_factorial.json")
    if arm in (*ARMS, *LONG):
        manifest = factorial
        integrator, coverage = ARMS[LONG.get(arm, arm)]
        width = WIDTH
    elif arm in ("euler_projection", "midpoint_projection"):
        manifest = read_config(RESULTS / "moon_projection_control.json")["fit_manifest"]
        integrator, coverage, width = manifest["protocol"]["arms"][arm], 0., 0.
    else:
        manifest = read_config(RESULTS / "moon_flow_reference_velocity.json")["fit_manifest"]
        integrator, coverage, width = None, 0., 0.
    row = next((value for value in manifest["fits"][arm] if value["identity"]["seed"] == seed), None)
    if row is None:
        raise ValueError("Use one of the archived fit seeds.")
    return factorial, row["identity"]["updates"], integrator, width, coverage


def penalties(settings, config, width, mass):
    if not width and not mass:
        return None
    profile = WidthProfile(config)
    coverage = Coverage(profile, settings, torch.device("cpu")) if mass else None
    if coverage:
        target = target_sampler(settings["target_kind"])(np.random.default_rng(REFERENCE_SEED), REFERENCE_POINTS,
                                                          settings["data_noise"])
        with torch.no_grad():
            coverage.reference = coverage.features(torch.as_tensor(target, dtype=torch.float32))

    def penalty(samples, truth):
        points = torch.cat((samples.detach(), truth)).numpy()
        distances, nearest = profile.tree.query(points, k=1)
        count = len(samples)
        nodes = profile.nodes[nearest[:count]]
        real = torch.as_tensor(np.sort(distances[count:]), dtype=samples.dtype)
        radius = torch.linalg.vector_norm(samples - nodes, dim=1).sort().values
        cost = width * (radius - real).abs().mean() / profile.scale
        return cost + mass * coverage.loss(samples) if coverage else cost

    return penalty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=(*ARMS, *LONG, "euler_projection", "midpoint_projection",
                                          "velocity", "velocity_time_matched"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--audit-pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    factorial, updates, solver, width, mass = choose(args.arm, args.seed)
    plan = factorial["protocol"]
    config = dict(regime_configs(ROOT / "regimes_config.json"))[plan["regime"]]
    if config_hash(config) != plan["config_sha256"] or file_digest(args.audit_pack) != factorial["audit_sha256"]:
        raise ValueError("The refit expects the published configuration and audit pack.")
    settings = config["experiment"]
    objective = SimpleNamespace(**plan["objective"], updates=updates)
    model, _ = fit(settings, objective, plan["group"], args.seed, "global" if solver else "velocity",
                   torch.device("cpu"), endpoint_penalty=penalties(settings, config, width, mass),
                   endpoint_rollout=ENDPOINTS[solver] if solver else None)
    with np.load(args.audit_pack, allow_pickle=False) as pack:
        starts = torch.from_numpy(pack["source"])
        real, directions = pack["target"], pack["directions"]
    sigma = settings["data_noise"]
    radii = np.stack([np.sort(target_distance(points, "moons") / sigma) for points in real])
    target = {"targets": real, "directions": directions, "projections": np.sort(real @ directions, axis=1),
              "support": radii, "outside_2sigma": np.mean(radii > 2, axis=1)}
    scores = {}
    with torch.inference_mode():
        for method, schedule in SUBJECT.items():
            samples = torch.cat([endpoint(model, part, schedule) for part in starts.split(4)]).numpy()
            metrics = cloud_metrics(samples, target, {"target_kind": "moons", "sigma": sigma})
            scores[method] = {key: values.tolist() for key, values in metrics.items()}
    write_json(args.out, {"arm": args.arm, "seed": args.seed, "updates": updates, "device": "cpu",
                          "training_solver": solver, "width_weight": width, "coverage_weight": mass,
                          "audit_sha256": factorial["audit_sha256"], "by_cloud": scores})


if __name__ == "__main__":
    main()
