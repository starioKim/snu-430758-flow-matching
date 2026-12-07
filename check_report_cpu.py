"""Recompute the report's solver comparisons from archived checkpoints on CPU."""

import argparse
from pathlib import Path

import numpy as np
import torch

from course_moon_flow_reference import SUBJECT, endpoint
from flow import ROOT, read_config
from overnight_evaluation import cloud_metrics
from regimes import regime_configs, target_distance
from synthetic_endpoint_bridge import file_digest
from train import Velocity


RESULTS = ROOT / "results/overnight"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Directory containing the extracted report checkpoints.")
    parser.add_argument("--full", action="store_true", help="Check every fit and cloud.")
    parser.add_argument("--arm", help="Limit verification to a named fit arm.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    width = read_config(RESULTS / "moon_flow_reference.json")
    velocity = read_config(RESULTS / "moon_flow_reference_velocity.json")
    bare_projection = read_config(RESULTS / "moon_projection_control.json")
    projection = {"protocol": bare_projection["reference_protocol"],
                  "scores": bare_projection["projection_scores"]}
    audit = args.inputs / "factorial/clouds/audit.npz"
    digest = file_digest(audit)
    if any(digest != report["protocol"]["audit_sha256"] for report in (width, velocity, projection)):
        raise ValueError("Audit inputs differ from the published experiment.")
    with np.load(audit, allow_pickle=False) as pack:
        count = len(pack["source"]) if args.full else 1
        start = torch.from_numpy(pack["source"][:count])
        real, directions = pack["target"][:count], pack["directions"]
    settings = dict(regime_configs(ROOT / "regimes_config.json"))["moons_002"]["experiment"]
    sigma = settings["data_noise"]
    regime = {"target_kind": "moons", "sigma": sigma}
    distances = np.stack([np.sort(target_distance(points, "moons") / sigma) for points in real])
    targets = {"targets": real, "directions": directions, "projections": np.sort(real @ directions, axis=1),
               "support": distances, "outside_2sigma": np.mean(distances > 2, axis=1)}
    jobs = (("projection", projection, "euler_projection"), ("projection", projection, "midpoint_projection"),
            ("factorial", width, "euler_width"), ("factorial", width, "midpoint_width"),
            ("velocity", velocity, "velocity_time_matched"))
    if args.full:
        jobs = [(folder, report, arm)
                for folder, report in (("projection", projection), ("factorial", width), ("velocity", velocity))
                for arm in report["protocol"]["source_checkpoints"]]
    if args.arm:
        jobs = [job for job in jobs if job[2] == args.arm]
        if not jobs:
            parser.error(f"Unknown arm for this mode: {args.arm}")
    print("Fit, seed, number of audit clouds, solver, mean SW2, mean width W1/sigma", flush=True)
    for folder, report, arm in jobs:
        fit_seeds = sum(report["protocol"]["fit_seed_shards"], [])
        for index, seed in enumerate(fit_seeds if args.full else fit_seeds[:1]):
            record = report["protocol"]["source_checkpoints"][arm][str(seed)]
            checkpoint = args.inputs / folder / record["path"]
            if file_digest(checkpoint) != record["sha256"]:
                raise ValueError(f"Checkpoint differs from the report: {checkpoint}.")
            model = Velocity(settings["width"], settings["depth"]).eval()
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            for solver in ("euler_2", "midpoint_2", "rk4_1024"):
                sample = torch.cat([endpoint(model, chunk, SUBJECT[solver]) for chunk in start.split(4)]).numpy()
                actual = cloud_metrics(sample, targets, regime)
                archived = report["scores"][arm][solver]
                for metric, archived_metric, tolerance in (
                    ("sw2", "sw2", 2e-5), ("support_w1_sigma", "true_width_w1_sigma", 1e-4)
                ):
                    expected = archived[archived_metric]["by_seed_and_cloud"][index][:count]
                    if not np.allclose(actual[metric], expected, rtol=0, atol=tolerance):
                        raise ValueError(f"CPU replay mismatch for {arm}/{seed}/{solver}/{metric}.")
                print(f"{arm}, {seed}, {count}, {solver}, {actual['sw2'].mean():.6f}, "
                      f"{actual['support_w1_sigma'].mean():.6f}", flush=True)


if __name__ == "__main__":
    main()
