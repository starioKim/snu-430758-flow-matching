"""Time five frozen MNIST/Fashion pipelines from CPU-resident noise to clipped pixels."""

import argparse
import os
import platform
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

import digit_transfer as digits
import mnist_transfer as official
from cluster_flow import ClusterPrior
from cluster_image_transfer import BASE, archive_sha
from direct_pixel_transfer import AUDIT_STREAM, NFE, PIXELS, audit_seed, pixels_from_field, read_pixel_checkpoint
from flow import ROOT, read_config, write_json
from mnist_decoded_features import GROUP, array_digest, source_plan
from mnist_postsolve import load_network
from pixel_completion import PixelCompletion


METHODS = ("direct_velocity", "decoded_velocity", "decoded_global", "affine_pca", "affine_local_mean")
CPU = torch.device("cpu")


def max_error(actual, expected, label, tolerance=2e-6):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError(f"{label}: invalid output shape or non-finite values.")
    error = float(np.max(np.abs(actual - expected)))
    if error > tolerance:
        raise ValueError(f"{label}: replay error {error} exceeds {tolerance}.")
    return error


def load_frozen(base, domain):
    dataset = base / "datasets" / ("mnist.npz" if domain == "mnist" else "fashion_mnist")
    plan = SimpleNamespace(archive_root=base, dataset_kind=domain, dataset=dataset, smoke=False)
    flow, cluster, _, _, config, seeds, flow_hashes, cluster_hashes = source_plan(plan)
    completion = base / f"{domain}_pixel_completion"
    direct = base / f"{domain}_direct_pixel_velocity"
    cnn_root = base / f"{domain}_decoded_features"
    cnn_lock = read_config(cnn_root / "locked_protocol.json")
    cnn_weights = cnn_root / "image_evaluator.pt"
    cluster_lock = cluster / "locked_protocol.json"
    cluster_summary = read_config(cluster / "summary.json")
    prior_audit = cluster / "audit_inputs.npz"
    completion_fit = read_config(completion / "fit_lock.json")
    completion_summary = read_config(completion / "summary.json")
    direct_lock = read_config(direct / "fit_lock.json")
    direct_summary = read_config(direct / "summary.json")
    if (cnn_lock["flow_weight_sha256"] != flow_hashes or cnn_lock["cluster_weight_sha256"] != cluster_hashes
            or archive_sha(cnn_weights) != cnn_lock["image_evaluator_sha256"]
            or archive_sha(prior_audit) != cluster_summary["audit_inputs_sha256"]
            or archive_sha(cluster_lock) != completion_fit["cluster_lock_sha256"]
            or archive_sha(completion / "fit_lock.json") != completion_summary["fit_lock_sha256"]
            or archive_sha(direct / "fit_lock.json") != direct_summary["fixed_fit_lock_sha256"]
            or any(values["dataset"] != domain or values["seeds"] != seeds
                   for values in (cnn_lock, completion_fit, direct_lock, direct_summary))
            or direct_lock["nfe"] != 2 or direct_lock["solver"] != "midpoint"):
        raise ValueError("The frozen fit, routing, or official audit receipts are inconsistent.")
    with np.load(prior_audit, allow_pickle=False) as saved:
        ids, starts, directions = (saved[k] for k in ("audit_cloud_indices", "audit_starts", "directions"))
    if starts.shape != (ids.size, 32) or array_digest(ids) != direct_summary["audit_cloud_indices_sha256"]:
        raise ValueError("The archived latent starts and image cohort do not agree.")
    native = digits.rng_for(config.split_seed, AUDIT_STREAM, config.generation_seed).standard_normal(
        (*ids.shape, PIXELS), dtype=np.float32)
    if array_digest(native) != direct_summary["direct_784d_starts_sha256"]:
        raise ValueError("The archived direct Gaussian input bank could not be regenerated.")
    direct_lock["by_seed"] = {int(seed): record for seed, record in direct_lock["by_seed"].items()}

    state = torch.load(cnn_weights, map_location=CPU, weights_only=True)
    axes, mean = state["pca_components"].numpy(), state["pca_mean"].numpy()
    pixels, _ = official.load_partition(dataset, domain, "test")
    raw = official.flatten(pixels[(ids - official._TRAIN_COUNT).ravel()])
    target = (raw @ axes.T - mean @ axes.T) / config.pca_global_scale
    projected_target = np.sort(target.reshape(*ids.shape, -1) @ directions, axis=1)
    return SimpleNamespace(
        flow=flow, cluster=cluster, completion=completion, direct=direct, config=config,
        seeds=seeds, flow_hashes=flow_hashes, cluster_hashes=cluster_hashes,
        completion_fit=completion_fit, completion_summary=completion_summary, direct_lock=direct_lock,
        direct_summary=direct_summary, starts=torch.from_numpy(starts),
        native=torch.from_numpy(native.reshape(ids.size, PIXELS)), axes=axes, mean=mean,
        ids=ids, directions=directions, projected_target=projected_target, dataset=domain,
    )


def build_paths(study, seed):
    key = str(seed)
    decoder_path = study.completion / "decoders" / f"seed{seed}.npz"
    cluster_path = study.cluster / "weights" / f"seed{seed}.pt"
    receipt = study.completion_fit["by_seed"][key]
    if (archive_sha(decoder_path) != receipt["decoder_sha256"]
            or archive_sha(cluster_path) != receipt["cluster_weights_sha256"]
            or receipt["cluster_weights_sha256"] != study.cluster_hashes[key]):
        raise ValueError(f"The frozen decoder or prior changed for seed {seed}.")
    with np.load(decoder_path, allow_pickle=False) as saved:
        values = dict(saved)
    values["scale"] = float(values["scale"])
    decoder = PixelCompletion(**values)
    max_error(decoder.retained, study.axes, "Frozen PCA axes")
    max_error(decoder.pixel_mean, study.mean, "Frozen PCA mean")
    states = torch.load(cluster_path, weights_only=True, map_location=CPU)
    if states["winner"] != receipt["family"]:
        raise ValueError(f"The local decoder uses a different prior family for seed {seed}.")
    prior = ClusterPrior(**states["priors"][states["winner"]]).eval()

    direct_state = read_pixel_checkpoint(study.direct, seed, study.direct_lock)
    settings = study.direct_lock["fit_settings"]
    direct_field = digits.DigitVelocity(PIXELS, settings["width"], settings["depth"]).eval()
    direct_field.load_state_dict(direct_state["teacher"])
    pca_fields = {
        name: load_network(study.flow[name] / "weights" / f"group{GROUP}_seed{seed}.pt", study.config, CPU)
        for name in ("velocity", "global")
    }

    def direct_pixels(points):
        return pixels_from_field(direct_field, points, direct_state["pixel_mean"], direct_state["pixel_scale"]).clamp_(
            0, 1).numpy()

    def flow_pixels(name, points):
        latent = digits.coarse(pca_fields[name], points, "midpoint", NFE).numpy()
        output = (latent * study.config.pca_global_scale) @ study.axes + study.mean
        return np.clip(output, 0, 1, out=output)

    def affine_pixels(method, points):
        standard, routed = prior.route(points)
        latent = prior.decode(standard, routed).numpy()
        return decoder.decode(latent, method=method, components=routed.numpy())

    return {
        "direct_velocity": direct_pixels,
        "decoded_velocity": lambda points: flow_pixels("velocity", points),
        "decoded_global": lambda points: flow_pixels("global", points),
        "affine_pca": lambda points: affine_pixels("pca", points),
        "affine_local_mean": lambda points: affine_pixels("local_mean", points),
    }, pca_fields


def verify_paths(study, seed, samplers, pca_fields):
    key = str(seed)
    expected, clipping = audit_seed(study.direct, seed, study.direct_lock, study.native.numpy(), study.ids.shape, CPU)
    for name, value in clipping.items():
        if not np.allclose(value, study.direct_summary["direct_clipping_by_seed_and_cloud"][key][name], atol=1e-8, rtol=0):
            raise ValueError(f"Frozen direct audit clipping record differs for {seed}/{name}.")
    saved_hash = study.direct_summary.get("direct_samples_sha256_by_seed", {}).get(key)
    if saved_hash is not None and array_digest(expected) != saved_hash:
        raise ValueError(f"Frozen direct audit image bytes differ for seed {seed}.")
    verified = {"direct_velocity": {
        "all_pixels_checked": study.ids.size * PIXELS,
        "max_abs_error_vs_audit_replay": max_error(samplers["direct_velocity"](study.native), expected, "Direct pixels"),
        "archived_audit_clipping_verified": True,
        "archived_output_hash_available_and_matched": bool(saved_hash),
    }}
    path = study.completion / "audit" / f"seed{seed}.npz"
    if archive_sha(path) != study.completion_summary["files"]["audit"]["by_seed"][key]["samples_sha256"]:
        raise ValueError("Frozen conditional pixel arrays changed.")
    with np.load(path, allow_pickle=False) as saved:
        if not np.array_equal(saved["image_indices"], study.ids):
            raise ValueError("Residual generation uses a different frozen cohort.")
        for name, label in (("affine_pca", "pca"), ("affine_local_mean", "local_mean")):
            verified[name] = {
                "all_pixels_checked": study.ids.size * PIXELS,
                "max_abs_error_vs_archived_pixels": max_error(
                    samplers[name](study.starts), saved[label].reshape(study.ids.size, PIXELS), name),
            }

    # The 32D receipts store scores, rather than all generated pixels. Recheck the
    # full latent score on the archived clouds and independently decode every pixel.
    axes = torch.from_numpy(study.axes)
    mean = torch.from_numpy(study.mean)
    for name, field in pca_fields.items():
        guarded = study.flow[name] / "audit_clouds" / f"group{GROUP}_seed{seed}.json"
        audit = read_config(guarded)
        if audit["checkpoint_sha256"] != study.flow_hashes[name][key]:
            raise ValueError("The PCA archive did not score the same frozen field.")
        latent = digits.coarse(field, study.starts, "midpoint", NFE)
        control = ((latent * study.config.pca_global_scale) @ axes + mean).clamp_(0, 1).numpy()
        sorted_projections = np.sort(latent.numpy().reshape(*study.ids.shape, 32) @ study.directions, axis=1)
        scores = np.sqrt(np.mean((sorted_projections - study.projected_target)**2, axis=(1, 2)))
        method = f"decoded_{name}"
        verified[method] = {
            "all_pixels_checked": study.ids.size * PIXELS,
            "max_abs_error_vs_independent_torch_decode": max_error(samplers[method](study.starts), control, method),
            "max_abs_sw2_error_vs_archived_latent_scores": max_error(
                scores, np.asarray(audit["metrics"]["midpoint_2"]["sw2"]), f"{method} latent SW2", tolerance=2e-5),
        }
    return verified


def measure(study, seed, samplers, args):
    inputs = {method: study.native if method == "direct_velocity" else study.starts for method in METHODS}
    items = [(method, batch, inputs[method][:batch]) for method in METHODS for batch in args.batch_sizes]
    rng = np.random.default_rng([args.order_seed, seed])
    timings = {(method, batch): [] for method, batch, _ in items}
    for iteration in range(args.warmups + args.repetitions):
        for index in rng.permutation(len(items)):
            method, batch, points = items[index]
            start = perf_counter_ns()
            samplers[method](points)
            elapsed = perf_counter_ns() - start
            if iteration >= args.warmups:
                timings[method, batch].append(elapsed)
    result = {method: {} for method in METHODS}
    for (method, batch), readings in timings.items():
        result[method][str(batch)] = {"median_ms": float(np.median(readings) / 1e6), "wall_ns": readings}
    return result


def cpu_name():
    info = Path("/proc/cpuinfo")
    for line in info.read_text().splitlines() if info.is_file() else []:
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


@torch.inference_mode()
def run(args):
    result = {}
    for domain in args.datasets:
        study = load_frozen(args.archive_root, domain)
        if max(args.batch_sizes) > len(study.starts):
            raise ValueError("A timing batch is larger than the fixed audit input bank.")
        rows = {}
        for seed in study.seeds:
            samplers, fields = build_paths(study, seed)
            rows[str(seed)] = {
                "verification": verify_paths(study, seed, samplers, fields),
                "latency": measure(study, seed, samplers, args),
            }
            print(f"{domain} / seed {seed}: full-cohort replay and CPU timings verified.", flush=True)
        summary = {}
        for batch in map(str, args.batch_sizes):
            speeds = {method: np.array([row["latency"][method][batch]["median_ms"] for row in rows.values()])
                      for method in METHODS}
            summary[batch] = {
                method: {"median_of_seed_medians_ms": float(np.median(values)),
                         "min_max_seed_medians_ms": [float(values.min()), float(values.max())],
                         "median_paired_direct_over_method": float(np.median(speeds["direct_velocity"] / values))}
                for method, values in speeds.items()
            }
        result[domain] = {"training_seeds": study.seeds, "index_sha256": array_digest(study.ids),
                          "direct_start_sha256": array_digest(study.native.numpy()),
                          "latent_start_sha256": array_digest(study.starts.numpy()),
                          "by_seed": rows, "summary": summary}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/decoded_end_to_end_timing/timing.json")
    parser.add_argument("--datasets", nargs="+", choices=("mnist", "fashion"), default=("mnist", "fashion"))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(1, 32, 1024))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warmups", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=24)
    parser.add_argument("--order-seed", type=int, default=730152)
    args = parser.parse_args()
    if min(args.threads, args.repetitions, *args.batch_sizes) < 1 or args.warmups < 1:
        parser.error("Use positive timing sizes and warmup count.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=args.threads):
        records = run(args)
        write_json(args.output, {
            "scope": (
                "CPU wall time from resident, pre-generated Gaussian inputs to clipped float32 pixels, "
                "including flow integration, PCA or inverse normalization, CDF routing, and any enabled "
                "local conditional mean. Excludes fitting, model loading, initial noise generation, and scoring. "
                "The 784D method uses its own Gaussian draws. All retained-coordinate methods share the same starts."
            ),
            "cpu": cpu_name(), "affinity": sorted(os.sched_getaffinity(0)), "torch": torch.__version__,
            "numpy": np.__version__, "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "threadpools": [{key: pool.get(key) for key in ("user_api", "internal_api", "num_threads")}
                            for pool in threadpool_info()],
            "warmups": args.warmups, "repetitions": args.repetitions, "order_seed": args.order_seed,
            "neural_calls": {method: NFE if method.startswith(("direct", "decoded")) else 0 for method in METHODS},
            "datasets": records,
        })


if __name__ == "__main__":
    main()
