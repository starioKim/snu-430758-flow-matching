"""Change only the integrator on frozen pixel-space and PCA-space image flows."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import digit_transfer as digits
import direct_pixel_transfer as direct
import mnist_transfer as official
from cluster_image_transfer import BASE, archive_sha
from evaluate_pixel_completion import load_frozen_cnn
from flow import write_json
from mnist_decoded_features import array_digest, image_distances, image_profiles
from mnist_postsolve import load_network
from overnight_evaluation import bootstrap_weights, summarize
from train import solve


SETTINGS = {"midpoint_2": ("midpoint", 1), "midpoint_8": ("midpoint", 4), "rk4_128": ("rk4", 32)}
COMPARE = (
    ("direct_midpoint_2", "pca_midpoint_2"),
    ("direct_midpoint_8", "direct_midpoint_2"),
    ("direct_rk4_128", "direct_midpoint_2"),
    ("pca_rk4_128", "pca_midpoint_2"),
    ("direct_rk4_128", "pca_rk4_128"),
)


def evaluate_field(field, starts, decode, shape):
    outputs = {name: decode(solve(field, starts, method, steps, device_output=True)).numpy()
               for name, (method, steps) in SETTINGS.items()}
    count = min(shape[1], 64)
    subset = starts.reshape(*shape, -1)[:, :count].reshape(-1, starts.shape[1])
    finer = decode(solve(field, subset, "rk4", 64, device_output=True)).numpy()
    fine = outputs["rk4_128"].reshape(*shape, -1)[:, :count].reshape(finer.shape)
    discrepancies = {name: np.sqrt(((values - outputs["rk4_128"])**2).reshape(*shape, -1).mean((1, 2))).tolist()
                     for name, values in outputs.items() if name != "rk4_128"}
    if not all(np.isfinite(a).all() for a in (*outputs.values(), finer)):
        raise ValueError("The frozen field produced non-finite endpoints.")
    discrepancies["rk4_128_vs_256_subset"] = np.sqrt(((fine - finer)**2).reshape(shape[0], count, -1).mean((1, 2))).tolist()
    return {name: np.clip(values, 0, 1) for name, values in outputs.items()}, discrepancies


def score_panel(cnn, targets, outputs, shape):
    model, metrics, directions, _ = cnn
    return {name: image_distances(image_profiles(model, images, shape, metrics, directions), targets["raw"])
            for name, images in outputs.items()}


def fold_scores(rows, draws, seed):
    arms = {name: {metric: np.asarray([row[name][metric] for row in rows]) for metric in values}
            for name, values in rows[0].items()}
    nclouds = next(iter(arms["direct_midpoint_2"].values())).shape[1]
    weights = bootstrap_weights(len(rows), nclouds, draws, np.random.default_rng(seed))
    return {
        "scores": {name: {key: summarize(vals, weights) for key, vals in metrics.items()} for name, metrics in arms.items()},
        "paired_changes": {f"{a}_minus_{b}": {key: summarize(vals - arms[b][key], weights)
                                                for key, vals in arms[a].items()} for a, b in COMPARE},
        "per_fit_and_cloud": rows,
    }


@torch.inference_mode()
def run(args):
    device = torch.device("cpu")
    dataset_sha, _, _ = official.acquire_official(args.dataset, args.dataset_kind)
    lock, original, first_lock = direct.replay_plan(args, device, dataset_sha)
    if lock["smoke"]:
        raise ValueError("The integral audit requires completed full-dataset fits.")
    flow, folders, cluster, config, seeds, indices, _, first_summary, study = direct.frozen_sources(args, dataset_sha)
    second_args = SimpleNamespace(**{**vars(args), "evaluator": args.second_evaluator})
    _, _, _, _, _, _, second_lock, second_summary, _ = direct.frozen_sources(second_args, dataset_sha)
    provenance_keys = ("train_anchor_indices_sha256", "pixel_directions_sha256", "feature_directions_sha256")
    if (first_lock["image_evaluator_sha256"] == second_lock["image_evaluator_sha256"]
            or any(first_lock[key] != second_lock[key] for key in provenance_keys)
            or first_summary["audit_cloud_indices_sha256"] != second_summary["audit_cloud_indices_sha256"]):
        raise ValueError("The CNNs must have independent weights and the same evaluation draws.")
    cnns = [load_frozen_cnn(n, manifest, indices["anchors"])
            for n, manifest in ((args, first_lock), (second_args, second_lock))]
    ids, pca_sha = direct.verify_audit(args, flow, folders, cluster, config, first_lock, first_summary, study)
    starts = digits.rng_for(config.split_seed, direct.AUDIT_STREAM, config.generation_seed).standard_normal(
        (*ids.shape, direct.PIXELS), dtype=np.float32)
    direct.verify_replay_clouds(original, ids, starts, pca_sha, config)
    with np.load(cluster / "audit_inputs.npz", allow_pickle=False) as pack:
        latent_starts = torch.from_numpy(pack["audit_starts"].reshape(-1, config.components))
    pixel_starts = torch.from_numpy(starts.reshape(-1, direct.PIXELS))
    objective = lock["fit_settings"]["fit_objective"]
    pca_folder = flow[objective]
    pixels, _ = official.load_partition(args.dataset, args.dataset_kind, "test")
    targets = [direct.image_references(*cnn, pixels, ids) for cnn in cnns]
    axes, center = map(torch.from_numpy, cnns[0][-1])
    measured, replay_max, errors = ([], []), {}, {}
    for index, seed in enumerate(seeds):
        state = direct.read_pixel_checkpoint(args.replay_from, seed, lock)
        settings = lock["fit_settings"]
        field = digits.DigitVelocity(direct.PIXELS, settings["width"], settings["depth"]).eval()
        field.load_state_dict(state["teacher"])
        pca_path = pca_folder / "weights" / f"group{direct.GROUP}_seed{seed}.pt"
        if archive_sha(pca_path) != lock["by_seed"][seed]["matched_pca_control"]["checkpoint_sha256"]:
            raise ValueError(f"The PCA counterpart changed for seed {seed}.")
        pca_field = load_network(pca_path, config, device)
        raw_outputs, raw_err = evaluate_field(field, pixel_starts,
            lambda x: x * state["pixel_scale"] + state["pixel_mean"], ids.shape)
        pca_outputs, pca_err = evaluate_field(pca_field, latent_starts,
            lambda x: (x * config.pca_global_scale) @ axes + center, ids.shape)
        if original.get("direct_samples_sha256_by_seed") and array_digest(raw_outputs["midpoint_2"]) != (
            original["direct_samples_sha256_by_seed"][str(seed)]
        ):
            raise ValueError(f"The direct midpoint-2 sample bytes differ for seed {seed}.")
        outputs = {f"{family}_{key}": values for family, data in (("direct", raw_outputs), ("pca", pca_outputs))
                   for key, values in data.items()}
        errors[seed] = {"direct": raw_err, "pca": pca_err}
        replay_max[seed] = {}
        for panel, (cnn, target, summary) in enumerate(zip(cnns, targets, (first_summary, second_summary), strict=True)):
            recorded = score_panel(cnn, target, outputs, ids.shape)
            expected = {"pca_midpoint_2": summary["raw_by_seed_and_cloud"]["raw"][objective]}
            if panel == 0:
                expected["direct_midpoint_2"] = original["raw_by_seed_and_cloud"]["raw"]
            for arm, values in expected.items():
                for key, by_seed in values.items():
                    difference = float(np.max(np.abs(np.asarray(recorded[arm][key]) - by_seed[index])))
                    tolerance = 1 / ids.shape[1] + 1e-12 if key == "predicted_class_tv" else 2e-5
                    if difference > tolerance:
                        raise ValueError(f"Frozen {arm} does not replay {key} for seed {seed}, CNN {panel+1}.")
                    replay_max[seed][f"cnn{panel+1}/{arm}/{key}"] = difference
            measured[panel].append(recorded)
        print(f"{args.dataset_kind} {objective}, completed frozen solver audit for seed {seed}.", flush=True)
    write_json(args.output, {
        "dataset": args.dataset_kind, "objective": objective, "seeds": seeds,
        "audit_images_sha256": array_digest(ids), "audit_starts": {"direct": array_digest(starts), "pca": pca_sha},
        "audit_shape": list(ids.shape), "fit_lock_sha256": original["fixed_fit_lock_sha256"],
        "frozen_direct_summary_sha256": archive_sha(args.replay_from / "summary.json"),
        "cpu_threads": args.threads, "torch": torch.__version__, "settings": SETTINGS,
        "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed,
        "endpoint_rmse_before_clipping": errors, "midpoint2_replay_max_score_errors": replay_max,
        "cnn_panels": {str(item["fit"]["seed"]): {
            "checkpoint_sha256": item["image_evaluator_sha256"], **fold_scores(rows, args.draws, args.bootstrap_seed),
        } for item, rows in zip((first_lock, second_lock), measured, strict=True)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", required=True, choices=("mnist", "fashion"))
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--replay-from", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=510971)
    args = parser.parse_args()
    args.dataset = args.dataset or args.archive_root / "datasets" / ("mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist")
    args.replay_from = args.replay_from or args.archive_root / f"{args.dataset_kind}_direct_pixel_velocity"
    args.output = args.output or args.replay_from.with_name(args.replay_from.name + "_solver_audit.json")
    args.evaluator = args.first_evaluator = args.archive_root / f"{args.dataset_kind}_decoded_features"
    args.second_evaluator = args.archive_root / f"{args.dataset_kind}_decoded_features_second"
    args.out, args.seeds, args.smoke = args.output, None, False
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=args.threads):
        run(args)
