"""Compare raw and PCA endpoint objectives inside the same native image flow."""

import argparse
from pathlib import Path

import numpy as np

from cluster_image_transfer import BASE, archive_sha
from compare_decoded_generators import METRICS, direct_scores, matrix_rows
from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize


FOLDERS = {"velocity": "velocity", "pixel_loss": "global", "pca_loss": "global_pca32"}
PANELS = {"first_cnn": "", "second_cnn": "_second"}
RANDOM_BASIS_SEEDS = (248981, 591647)
FIT_KEYS = ("components", "width", "depth", "batch", "fit_updates", "jitter", "split_seed", "generation_seed")
NORMALIZATION_KEYS = ("fit_train_count", "fit_train_ids_sha256", "pixel_mean_sha256", "global_pixel_scale")
LOCK_KEYS = ("device", "cpu_threads", "torch", "group", "dataset_sha256", "cnn_checkpoint_sha256")
COUPLING_KEYS = ("coupling_indices_sha256", "independent_squared_pair_cost", "assigned_squared_pair_cost")


def load_panel(root, dataset, suffix, folders=FOLDERS):
    frozen_path = root / f"{dataset}_decoded_features{suffix}" / "summary.json"
    frozen, cnn = read_config(frozen_path), read_config(frozen_path.with_name("locked_protocol.json"))
    paths, summaries, locks = {}, {}, {}
    for arm, folder in folders.items():
        initial = root / f"{dataset}_direct_pixel_{folder}" / "summary.json"
        path = initial.parent.with_name(initial.parent.name + suffix) / initial.name
        summaries[arm], locks[arm] = direct_scores(
            path, frozen_path, frozen, cnn, first_direct=initial if suffix else None,
            objective="velocity" if arm == "velocity" else "global",
        )
        paths[arm] = {"summary_sha256": archive_sha(path), "fit_lock_sha256": archive_sha(path.with_name("fit_lock.json"))}
    return summaries, locks, paths, cnn


def verify_controls(summaries, locks):
    raw_settings = locks["pixel_loss"]["fit_settings"]
    pca_settings = dict(locks["pca_loss"]["fit_settings"])
    projection = pca_settings.pop("endpoint_projection")
    velocity = locks["velocity"]
    if (pca_settings != raw_settings or raw_settings.get("cap_global_rollout") or raw_settings["fit_updates"] != 6500
            or projection["coordinates"] != "official_train_pca32"
            or projection["evaluator_checkpoint_sha256"] != velocity["cnn_checkpoint_sha256"]
            or projection["training_rows_sha256"] != velocity["normalization"]["fit_train_ids_sha256"]):
        raise ValueError("The two endpoint fits must differ only in the loss coordinates at 6,500 updates.")
    starts = summaries["velocity"]["direct_784d_starts_sha256"]
    reference = velocity["by_seed"]
    for arm, lock in locks.items():
        if (summaries[arm]["direct_784d_starts_sha256"] != starts
                or any(lock[key] != velocity[key] for key in LOCK_KEYS)
                or any(lock["fit_settings"][key] != velocity["fit_settings"][key] for key in FIT_KEYS)
                or any(lock["normalization"][key] != velocity["normalization"][key] for key in NORMALIZATION_KEYS)):
            raise ValueError(f"The native training or audit protocol changed for {arm}.")
        for seed, row in lock["by_seed"].items():
            fit, control = row["fit"], reference[seed]["fit"]
            if row["network"] != reference[seed]["network"] or any(fit[key] != control[key] for key in COUPLING_KEYS):
                raise ValueError(f"The native field architecture or minibatch pairing changed for {arm}, seed {seed}.")
    return projection


def verify_random(locks):
    pca_settings = dict(locks["pca_loss"]["fit_settings"])
    pca = pca_settings.pop("endpoint_projection")
    bases = {}
    for seed in RANDOM_BASIS_SEEDS:
        settings = dict(locks[f"random_{seed}"]["fit_settings"])
        projection = settings.pop("endpoint_projection")
        if (settings != pca_settings or projection["coordinates"] != "random_orthonormal_32"
                or projection["basis_seed"] != seed
                or any(projection[key] != pca[key] for key in ("training_rows_sha256", "evaluator_checkpoint_sha256",
                                                             "pca_global_scale", "native_to_pca_linear_scale",
                                                             "normalization", "directions"))):
            raise ValueError(f"Random basis {seed} does not match the fixed rank and training protocol.")
        bases[str(seed)] = projection
    if len({basis["components_sha256"] for basis in (pca, *bases.values())}) != 1 + len(bases):
        raise ValueError("Random rank controls must use distinct bases.")
    return bases


def gradient_probe(root, locks):
    initial = locks["pca_loss"]
    seed = initial["seeds"][0]
    label = str(seed)
    folder = root / "mnist_direct_pixel_global_pca32_gradient"
    receipt_path = folder / "fit_lock.json"
    receipt = read_config(receipt_path)
    pca = receipt["by_seed"][label]
    if (receipt["seeds"] != [seed] or receipt["fit_settings"] != initial["fit_settings"]
            or any(receipt[key] != initial[key] for key in LOCK_KEYS)
            or archive_sha(folder / "weights" / f"group{initial['group']}_seed{seed}.pt") != pca["checkpoint_sha256"]
            or pca["checkpoint_sha256"] != initial["by_seed"][label]["checkpoint_sha256"]):
        raise ValueError("The train-only gradient probe must reproduce the original PCA checkpoint.")
    probe_arms = {"pca_loss": pca["fit"]["first_projected_rollout"]}
    probe_arms.update({f"random_{seed}": locks[f"random_{seed}"]["by_seed"][label]["fit"]["first_projected_rollout"]
                       for seed in RANDOM_BASIS_SEEDS})
    shared = ("update", "budget", "warmup_parameter_sha256", "coupling_prefix_sha256", "velocity_gradient_norm")
    if any(any(row[key] != probe_arms["pca_loss"][key] for key in shared) for row in probe_arms.values()):
        raise ValueError("The first rollout gradient probes do not share the warm-up state, coupling and budget.")
    return {"training_seed": seed, "pca_fit_lock_sha256": archive_sha(receipt_path), "arms": probe_arms}


def compare(root, dataset, draws, bootstrap_seed, rank_control=False):
    folders = dict(FOLDERS)
    comparisons = [("pca_loss", "velocity"), ("pca_loss", "pixel_loss"), ("pixel_loss", "velocity")]
    if rank_control:
        folders.update({f"random_{seed}": f"global_random32_seed{seed}" for seed in RANDOM_BASIS_SEEDS})
        comparisons.extend((f"random_{seed}", arm) for seed in RANDOM_BASIS_SEEDS
                           for arm in ("velocity", "pixel_loss", "pca_loss"))
    panels = {}
    for panel, suffix in PANELS.items():
        reports, locks, receipts, cnn = load_panel(root, dataset, suffix, folders)
        projection = verify_controls(reports, locks)
        velocity = reports["velocity"]
        weights = bootstrap_weights(len(velocity["seeds"]), velocity["audit_clouds"], draws,
                                    np.random.default_rng(bootstrap_seed))
        scores = {arm: matrix_rows(value["raw_by_seed_and_cloud"]["raw"], velocity) for arm, value in reports.items()}
        panels[panel] = {
            "raw_image_scores": {arm: {m: summarize(row, weights) for m, row in metrics.items()}
                                 for arm, metrics in scores.items()},
            "paired_differences": {
                f"{left}_minus_{right}": {m: summarize(scores[left][m] - scores[right][m], weights) for m in METRICS}
                for left, right in comparisons
            },
            "by_fit_and_cloud": {arm: {m: row.tolist() for m, row in metrics.items()} for arm, metrics in scores.items()},
            "cnn_checkpoint_sha256": cnn["image_evaluator_sha256"], "receipts": receipts,
        }
    return {
        "dataset": dataset, "dataset_sha256": velocity["dataset_sha256"], "training_seeds": velocity["seeds"],
        "shared_native_fit_settings": locks["velocity"]["fit_settings"], "endpoint_projection": projection,
        "audit_clouds": velocity["audit_clouds"], "images_per_cloud": velocity["images_per_cloud"],
        "audit_cloud_indices_sha256": velocity["audit_cloud_indices_sha256"],
        "native_gaussian_starts_sha256": velocity["direct_784d_starts_sha256"],
        "coupling_indices_sha256_by_seed": {seed: row["fit"]["coupling_indices_sha256"]
                                            for seed, row in locks["velocity"]["by_seed"].items()},
        "mean_train_wall_seconds": {
            arm: float(np.mean([row["fit"]["train_seconds"] for row in lock["by_seed"].values()]))
            for arm, lock in locks.items()
        },
        "rollout_coordinate_variance_by_seed": {
            arm: {seed: row["fit"]["rollout_coordinate_variance"] for seed, row in locks[arm]["by_seed"].items()}
            for arm in folders if arm != "velocity"
        },
        "bootstrap_draws": draws, "bootstrap_seed": bootstrap_seed, "panels": panels,
        **({"random_subspaces": verify_random(locks), "first_projected_rollout_probe": gradient_probe(root, locks)}
           if rank_control else {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rank-control", action="store_true", help="Include the two fixed random MNIST rank-32 bases.")
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=896083)
    args = parser.parse_args()
    if args.draws < 2 or args.bootstrap_seed < 0:
        parser.error("Use at least two draws and a nonnegative seed.")
    if args.rank_control and args.dataset_kind != "mnist":
        parser.error("The frozen rank control uses MNIST.")
    suffix = "endpoint_rank_control" if args.rank_control else "pca_endpoint_comparison"
    output = args.out or ROOT / "results/overnight/direct_pixel" / f"{args.dataset_kind}_{suffix}.json"
    write_json(output, compare(args.archive_root, args.dataset_kind, args.draws, args.bootstrap_seed, args.rank_control))
