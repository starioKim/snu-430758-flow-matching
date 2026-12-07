"""Test the two-call width mechanism on held-out Fashion-MNIST PCA endpoints."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from course_moon_flow_reference import SUBJECT
from flow import ROOT, read_config, write_json
from overnight_baselines import integrate
from overnight_evaluation import bootstrap_weights, summarize
from synthetic_endpoint_bridge import file_digest

SOURCE = ROOT / "results/overnight/fashion/midpoint_mass.json"
ARMS = ("global", "radius_only")
METHODS = ("midpoint_2", "rk4_512", "rk4_1024")


def prepare(archive, work, output, receipt):
    import mnist_radius_repair as repair
    import mnist_transfer as official

    args = SimpleNamespace(dataset=archive / "datasets/fashion_mnist",
                           split_reference=archive / "fashion_confirm_cpu_global")
    checksum, _, _ = official.acquire_official(args.dataset, "fashion")
    if checksum != receipt["protocol"]["dataset_sha256"]:
        raise ValueError("Fashion-MNIST files differ from the archived study.")
    prepared = repair.prepare_training(args, dataset_kind="fashion")
    prior = receipt["protocol"]["preprocessing"]
    for key in ("pca_components_sha256", "pca_mean_sha256", "training_radius_pool_sha256"):
        if prepared[5][key] != prior[key]:
            raise ValueError(f"Prepared evaluation data differ in {key}.")
    with np.load(work / "reserve/audit_clouds.npz", allow_pickle=False) as archive:
        ids, starts = archive["official_indices"], archive["starts"]
    import mnist_decoded_features as decoded

    reserve = receipt["reserve"]
    if (decoded.array_digest(ids) != reserve["official_test_indices_sha256"]
            or decoded.array_digest(starts) != reserve["audit_starts_sha256"]):
        raise ValueError("Held-out starts or official reserve changed.")
    images, _ = official.load_partition(args.dataset, "fashion", "test")
    pack = repair.latent_pack(prepared, official.flatten(images[ids.ravel() - 60000]), ids, starts)
    np.savez_compressed(output, starts=starts, anchors=prepared[4].anchors.numpy(), shape=ids.shape,
                        directions=pack["directions"], projection=pack["projection"], radius=pack["radius"])


@torch.inference_mode()
def audit(work, pack_path, receipt, out):
    from digit_transfer import DigitVelocity
    from mnist_radius_repair import RadiusProfile, latent_scores

    with np.load(pack_path, allow_pickle=False) as archive:
        pack = {key: archive[key] for key in archive.files}
    profile = RadiusProfile(pack["anchors"])
    starts = torch.from_numpy(pack["starts"])
    reserve = receipt["reserve"]
    config = receipt["protocol"]
    metrics = ("pca_sw2", "pca_anchor_radius_w1")
    raw = {}
    for arm in ARMS:
        rows = {method: [] for method in METHODS}
        for fit in reserve["fits"][arm]:
            path = work / fit["checkpoint"]
            if file_digest(path) != fit["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed: {path}.")
            model = DigitVelocity(starts.shape[-1], config["recipe"]["width"], config["recipe"]["depth"]).eval()
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            for method in METHODS:
                solver, steps = SUBJECT[method]
                endpoints = integrate(model, starts, (solver,) * steps,
                                      np.linspace(0, 1, steps + 1).tolist()).numpy()
                rows[method].append(latent_scores(endpoints, pack, profile))
        raw[arm] = {method: {key: np.stack([row[key] for row in by_seed]) for key in metrics}
                    for method, by_seed in rows.items()}
        for key in metrics:
            old = reserve["scores"][arm]["midpoint_2"][key]["by_seed_and_cloud"]
            if not np.allclose(raw[arm]["midpoint_2"][key], old, atol=2e-4, rtol=0):
                raise ValueError(f"The coarse replay differs for {arm}/{key}.")
    weights = bootstrap_weights(len(config["audit_seeds"]), int(pack["shape"][0]), config["bootstrap"]["draws"],
                                np.random.default_rng(config["bootstrap"]["seed"]))

    def record(values):
        return {**summarize(values, weights), "by_seed_and_cloud": values.tolist()}

    write_json(out, {"scope": "Frozen Fashion-MNIST reserve. Equal-update midpoint-trained fields with and without "
                              "the radius penalty, evaluated at midpoint and fine RK4 in 32 PCA dimensions.",
                     "source_sha256": file_digest(SOURCE), "eval_pack_sha256": file_digest(pack_path),
                     "protocol": {name: config[name] for name in ("audit_seeds", "recipe", "bootstrap", "reserve_scope")},
                     "scores": {arm: {method: {metric: record(array) for metric, array in group.items()}
                                      for method, group in kinds.items()} for arm, kinds in raw.items()},
                     "radius_minus_projection_only": {
                         method: {metric: record(raw["radius_only"][method][metric] - raw["global"][method][metric])
                                  for metric in metrics} for method in METHODS},
                     "rk4_refinement_max_score_shift": max(
                         float(np.abs(raw[arm]["rk4_512"][metric] - raw[arm]["rk4_1024"][metric]).max())
                         for arm in ARMS for metric in metrics)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prepare-from", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/overnight/course_fashion_solver_check.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = read_config(SOURCE)
    if args.prepare_from is not None:
        prepare(args.prepare_from, args.work, args.pack, receipt)
    audit(args.work, args.pack, receipt, args.out)


if __name__ == "__main__":
    main()
