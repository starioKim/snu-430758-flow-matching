"""Refine the archived full-covariance MNIST mixture by train-only EM."""

import argparse
import hashlib
import warnings
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import digit_transfer as digits
import mnist_transfer as mnist
from cluster_flow import ClusterPrior
from cluster_image_transfer import (
    BASE, archive_sha, baseline_samplers, log_density, measures, read_baselines, sample,
    save_arrays, verify_cloud_starts, verify_indices,
)
from flow import write_json, read_config
from overnight_evaluation import bootstrap_weights, summarize


GROUP = 16
METRICS = ("sw2", "nn_radius_w1", "class_tv_from_classifier_on_real", "sample_above_selection_p95")
PAIRS = (("gmm_em", "affine_full"), ("affine_full", "global_midpoint_2"), ("gmm_em", "global_midpoint_2"))


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def assert_arrays(path, arrays):
    with np.load(path, allow_pickle=False) as saved:
        if any(not np.array_equal(saved[key], values) for key, values in arrays.items()):
            raise ValueError(f"Array identities or values differ from {path}.")


def parameters(prior):
    return tuple(getattr(prior, key).numpy().astype(np.float64)
                 for key in ("probabilities", "means", "factors"))


def load_affine(cluster, seed, lock, train_sha, dimensions):
    path = cluster / "weights" / f"seed{seed}.pt"
    metadata = read_config(path.with_suffix(".json"))
    receipt = lock["choices_by_seed"][str(seed)]
    checksum = archive_sha(path)
    if (receipt["weights_sha256"] != checksum or metadata["weights_sha256"] != checksum
            or metadata["fingerprint"]["train_sha256"] != train_sha):
        raise ValueError(f"Full-covariance initializer or training PCA values differ for seed {seed}.")
    saved = torch.load(path, map_location="cpu", weights_only=True)["priors"]["full"]
    prior = ClusterPrior(**saved)
    k = receipt["families"]["full"]["k"]
    if tuple(prior.means.shape) != (k, dimensions):
        raise ValueError(f"Archived full-covariance prior shape differs for seed {seed}.")
    return prior, checksum


def fit_em(train, prior, seed, max_iter, reg_covar, tol):
    before = perf_counter()
    weights, means, factors = parameters(prior)
    covariances = factors @ factors.transpose(0, 2, 1)
    fit = GaussianMixture(
        n_components=len(weights), covariance_type="full", n_init=1, max_iter=max_iter,
        reg_covar=reg_covar, tol=tol, init_params="random", random_state=seed,
        weights_init=weights / weights.sum(), means_init=means, precisions_init=np.linalg.inv(covariances),
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        fit.fit(train)
    refined = ClusterPrior(fit.weights_, fit.means_, np.linalg.cholesky(fit.covariances_))
    return refined, {
        "em_seconds": perf_counter() - before, "iterations": fit.n_iter_, "converged": bool(fit.converged_),
        "fit_training_lower_bound": float(fit.lower_bound_), "k": fit.n_components,
    }


@torch.inference_mode()
def cpu_timings(samplers, starts, repeats, seed):
    rng = np.random.default_rng(seed)
    names = tuple(samplers)
    readings = {name: [] for name in names}
    for sampler in samplers.values():
        for _ in range(3):
            sampler(starts)
    for _ in range(repeats):
        for name in rng.permutation(names):
            before = perf_counter()
            samplers[name](starts)
            readings[name].append((perf_counter() - before) * 1000)
    return {name: float(np.median(values)) for name, values in readings.items()}


def check_replay(actual, archived, shape, name):
    shared = [metric for metric in METRICS if metric in archived]
    deltas = {
        metric: float(np.mean(actual[metric]) - np.mean(archived[metric]))
        for metric in shared
    }
    for metric in shared:
        if not mnist.audit_metric_close(metric, np.mean(actual[metric]), np.mean(archived[metric]), np.prod(shape)):
            raise ValueError(f"CPU replay differs for {name}/{metric}: {deltas[metric]}.")
    return deltas


@torch.inference_mode()
def audit_seed(args, folders, protocol, seed, pack, metrics, directions, targets, priors, archived):
    starts = torch.from_numpy(pack[1])
    affine, refined = priors
    global_midpoint = baseline_samplers(folders["global"], args, protocol, seed, torch.device("cpu"))["midpoint_2"]
    samplers = {"affine_full": lambda point: sample(affine, None, point),
                "gmm_em": lambda point: sample(refined, None, point), "global_midpoint_2": global_midpoint}
    settings = {name: measures(sampler, starts, pack, metrics, directions) for name, sampler in samplers.items()}
    shape = pack[2].shape
    base = read_config(folders["global"] / "audit" / f"group{GROUP}_seed{seed}.json")["midpoint_2"]
    replay = {name: check_replay(settings[name], archived[name], shape, name)
              for name in ("affine_full", "global_midpoint_2")}
    replay["global_source_archive"] = check_replay(settings["global_midpoint_2"], base, shape, "global_source")
    for name, prior in zip(("affine_full", "gmm_em"), priors, strict=True):
        reference = parameters(prior)
        settings[name]["heldout_nll_nats_per_image"] = [-log_density(reference, target) for target in targets]
    raw = {name: {metric: values for metric, values in row.items()
                  if metric in METRICS or metric == "heldout_nll_nats_per_image"}
           for name, row in settings.items()}
    return raw, replay, cpu_timings(samplers, starts[:args.timing_batch], args.timing_repetitions, seed)


def run(args):
    baseline_args = SimpleNamespace(**vars(args), dataset="mnist", mnist_complement=True, group=GROUP)
    folders, protocol, seeds = read_baselines(baseline_args)
    if args.smoke:
        seeds = seeds[:2]
    if len(seeds) < 2:
        raise ValueError("Paired uncertainty requires at least two archived training seeds.")
    if args.output.resolve() in {args.cluster.resolve(), *(path.resolve() for path in folders.values())}:
        raise ValueError("Use an output directory separate from the source archives.")
    if mnist.acquire(args.mnist_data) != protocol.dataset_sha256:
        raise ValueError("Official MNIST source differs from the archives.")
    protocol.dataset = args.mnist_data
    cluster_lock_path = args.cluster / "locked_protocol.json"
    cluster_lock = read_config(cluster_lock_path)
    selection_path = args.cluster / "selection_inputs.npz"
    if (not cluster_lock["selection_only"] or not cluster_lock["prior_choice_uses_inner_train_density_only"]
            or cluster_lock["audit_exclusion_sha256"] != protocol.audit_exclusion_sha256
            or cluster_lock["selection_inputs_sha256"] != archive_sha(selection_path)
            or not set(seeds).issubset(cluster_lock["seeds"])):
        raise ValueError("The cluster archive does not match the frozen MNIST complement.")

    pca, scale, train, metrics, selection_pool, train_indices = mnist.prepare_training(protocol)
    if len(train) != 54000 or not np.isclose(scale, protocol.pca_global_scale, rtol=1e-6):
        raise ValueError("Training PCA data do not match the original 54,000-image pool.")
    directions = digits.rng_for(protocol.split_seed, 2, protocol.generation_seed).normal(
        size=(protocol.components, protocol.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    selection = mnist.prepare_clouds(selection_pool, metrics, directions, "selection", protocol)
    train_indices["selection_cloud_indices"] = selection[2]
    assert_arrays(selection_path, dict(train_indices, selection_starts=selection[1], directions=directions,
                                       excluded_test_indices=protocol.audit_exclusion))
    verify_indices(folders, train_indices)
    selection_sha = verify_cloud_starts(folders, protocol, "selection", selection[1])

    train_sha = digest(train)
    fit_rows = (np.random.default_rng(protocol.split_seed).choice(len(train), 4096, replace=False)
                if args.smoke else np.arange(len(train)))
    training = train[fit_rows].astype(np.float64)
    max_iter = 1 if args.smoke else args.max_iter
    fitted, priors = {}, {}
    for seed in seeds:
        prior, initializer_sha = load_affine(args.cluster, seed, cluster_lock, train_sha, protocol.components)
        refined, detail = fit_em(training, prior, seed, max_iter, args.reg_covar, args.tol)
        weights = args.output / "weights" / f"seed{seed}.npz"
        probabilities, means, factors = parameters(refined)
        save_arrays(weights, probabilities=probabilities, means=means, factors=factors)
        fitted[str(seed)] = {**detail, "initializer_sha256": initializer_sha, "refined_sha256": archive_sha(weights)}
        priors[seed] = prior, refined
        print(f"Frozen seed {seed} EM ({detail['k']} components, {detail['iterations']} iterations).", flush=True)
    lock = args.output / "locked_protocol.json"
    write_json(lock, {
        "fit_before_loading_official_test_images": True, "smoke": args.smoke, "seeds": seeds,
        "dataset_sha256": protocol.dataset_sha256, "audit_exclusion_sha256": protocol.audit_exclusion_sha256,
        "cluster_lock_sha256": archive_sha(cluster_lock_path), "selection_starts_sha256": selection_sha,
        "train_latent_sha256": train_sha, "fit_train_count": len(training),
        "fit_train_indices_sha256": digest(train_indices["train"][fit_rows]),
        "settings": {"covariance_type": "full", "max_iter": max_iter, "tol": args.tol, "reg_covar": args.reg_covar,
                     "device": "CPU", "threads": args.threads, "torch": torch.__version__, "sklearn": sklearn.__version__},
        "fit_by_seed": fitted,
    })

    print("All EM parameters locked. Opening the held-out MNIST complement.", flush=True)
    pool = mnist.load_audit(protocol, pca, scale)
    expected = np.setdiff1d(np.arange(mnist._TEST_COUNT), protocol.audit_exclusion, assume_unique=True)
    if not np.array_equal(np.sort(pool[2]), expected):
        raise ValueError("The official audit pool is not the archived complement.")
    pack = mnist.prepare_clouds(pool, metrics, directions, "audit", protocol, selection[-1])
    audit_cloud_ids = pack[2] + mnist._TRAIN_COUNT
    audit_sha = verify_cloud_starts(folders, protocol, "audit", pack[1])
    audit_indices = {"audit": pool[2] + mnist._TRAIN_COUNT, "audit_cloud_indices": audit_cloud_ids}
    verify_indices(folders, audit_indices)
    audit_path = args.cluster / "audit_inputs.npz"
    assert_arrays(audit_path, dict(audit_indices, audit_starts=pack[1], audit_clouds=audit_cloud_ids,
                                   directions=directions))
    cluster_summary = read_config(args.cluster / "summary.json")
    if (cluster_summary["audit_inputs_sha256"] != archive_sha(audit_path)
            or cluster_summary["frozen_lock_sha256"] != archive_sha(cluster_lock_path)
            or cluster_summary["starts_sha256"]["audit"] != audit_sha):
        raise ValueError("Cluster audit files differ from the recorded digests.")
    positions = {int(identifier): position for position, identifier in enumerate(pool[2])}
    targets = [pool[0][[positions[int(identifier)] for identifier in cloud]] for cloud in pack[2]]
    cluster_audit = read_config(args.cluster / "audit_by_seed.json")
    archive_fit = cluster_summary["fit_by_seed"]
    records, replay, timings, costs = {}, {}, {}, {}
    for seed in seeds:
        key = str(seed)
        records[key], replay[key], timings[key] = audit_seed(
            baseline_args, folders, protocol, seed, pack, metrics, directions, targets, priors[seed],
            cluster_audit[key]["metrics"])
        saved = archive_fit[key]
        affine_time = saved["affine_end_to_end_seconds"]["full"]
        costs[key] = {
            "affine_full": {"fit_seconds": affine_time, "device": cluster_summary["training_device"]},
            "gmm_em": {"fit_seconds_including_initializer": affine_time + fitted[key]["em_seconds"], "device": "CPU"},
            "global_midpoint_2": saved["baselines"]["global"],
        }
    weights = bootstrap_weights(len(seeds), len(pack[0]), args.draws, np.random.default_rng(args.bootstrap_seed))
    scores = {name: {metric: np.array([records[str(seed)][name][metric] for seed in seeds])
                     for metric in row} for name, row in records[str(seeds[0])].items()}
    write_json(args.output / "summary.json", {
        "smoke": args.smoke, "seeds": seeds, "group": GROUP, "components": protocol.components,
        "frozen_lock_sha256": archive_sha(lock), "audit_exclusion_sha256": protocol.audit_exclusion_sha256,
        "audit_starts_sha256": audit_sha, "audit_cloud_indices_sha256": digest(audit_cloud_ids),
        "audit_clouds": len(pack[0]), "audit_images_per_cloud": pack[0][0]["size"],
        "bootstrap_draws": args.draws, "bootstrap_seed": args.bootstrap_seed,
        "bootstrap": "Crossed paired resampling of fit seeds and disjoint official-test clouds.",
        "fit_by_seed": fitted, "fit_costs_by_seed": costs,
        "nfe": {"affine_full": 0, "gmm_em": 0, "global_midpoint_2": 2},
        "fit_cost_scope": "Affine search and refit are archived CPU times. EM cost adds current CPU fit time. "
                          "Global fitting used its recorded platform.",
        "inference_timing": {
            "device": "CPU", "threads": args.threads, "batch_size": min(len(pack[1]), args.timing_batch),
            "repetitions": args.timing_repetitions, "median_ms_by_seed": timings,
        },
        "archive_cpu_replay_deltas": replay,
        "raw_by_seed_and_cloud": records,
        "means": {name: {metric: summarize(matrix, weights) for metric, matrix in items.items()}
                  for name, items in scores.items()},
        "paired_differences": {
            f"{left}_minus_{right}": {metric: summarize(matrix - scores[right][metric], weights)
                                      for metric, matrix in scores[left].items() if metric in scores[right]}
            for left, right in PAIRS
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster", type=Path, default=BASE / "mnist_confirm_cluster")
    parser.add_argument("--mnist-data", type=Path, default=BASE / "datasets/mnist.npz")
    parser.add_argument("--old-mnist-split", type=Path, default=BASE / "mnist_velocity/split_indices.npz")
    parser.add_argument("--velocity-baseline", type=Path)
    parser.add_argument("--global-baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--reg-covar", type=float, default=0.002)
    parser.add_argument("--tol", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timing-batch", type=int, default=1024)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=520137)
    parser.add_argument("--smoke", action="store_true", help="Use two seeds and one EM update on 4,096 train images.")
    args = parser.parse_args()
    if (not 1 <= args.max_iter <= 100 or min(args.reg_covar, args.tol) <= 0
            or not np.isfinite([args.reg_covar, args.tol]).all()
            or min(args.threads, args.timing_batch, args.timing_repetitions) < 1
            or args.draws < 2 or args.bootstrap_seed < 0 or (args.smoke and args.output is None)):
        parser.error("Use positive fit/timing settings, 1–100 iterations, and an explicit --output for smoke runs.")
    args.output = args.output or BASE / "mnist_confirm_gmm"
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        run(args)
