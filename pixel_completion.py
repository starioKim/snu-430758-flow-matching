"""Train-only residual pixel decoding for frozen PCA image mixtures."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import solve_triangular
from sklearn.decomposition import PCA

import mnist_transfer as official
from cluster_flow import ClusterPrior
from cluster_image_transfer import BASE, FAMILIES, archive_sha, read_baselines, save_arrays, verify_cloud_starts, verify_indices
from flow import read_config, write_json


METHODS = ("pca", "global_residual", "local_mean", "local_gaussian")


def map_components(latents, probabilities, means, factors):
    labels = np.zeros(len(latents), dtype=np.intp)
    best = np.full(len(latents), -np.inf)
    for component, (mass, center, factor) in enumerate(zip(probabilities, means, factors, strict=True)):
        whitened = solve_triangular(factor, (latents - center).T, lower=True, check_finite=False)
        score = np.log(mass) - np.log(factor.diagonal()).sum() - 0.5 * (whitened**2).sum(axis=0)
        improves = score > best
        labels[improves] = component
        best[improves] = score[improves]
    return labels


@dataclass(frozen=True)
class PixelCompletion:
    retained: np.ndarray
    pixel_mean: np.ndarray
    scale: float
    residual_basis: np.ndarray
    global_mean: np.ndarray
    global_factor: np.ndarray
    latent_centers: np.ndarray
    local_means: np.ndarray
    slopes: np.ndarray
    local_factors: np.ndarray
    prior_probabilities: np.ndarray
    prior_means: np.ndarray
    prior_factors: np.ndarray

    @property
    def rank(self):
        return len(self.residual_basis)

    def decode(self, latents, residual_noise=None, method="pca", *, components=None, clip=True):
        """Decode scaled PCA scores using optional independent standard Gaussian residual draws."""
        latents = np.asarray(latents, dtype=np.float32)
        if (latents.ndim != 2 or latents.shape[1] != len(self.retained) or not np.isfinite(latents).all()
                or method not in METHODS):
            raise ValueError("Use finite scaled PCA scores and a supported completion method.")
        pixels = (latents * self.scale) @ self.retained + self.pixel_mean
        if method in ("global_residual", "local_gaussian"):
            noise = np.asarray(residual_noise, dtype=np.float32)
            if noise.shape != (len(latents), self.rank) or not np.isfinite(noise).all():
                raise ValueError("Stochastic completion requires a finite standard-normal residual draw per sample.")
        if method == "global_residual":
            coefficients = self.global_mean + noise @ self.global_factor.T
        elif method in ("local_mean", "local_gaussian"):
            if components is None:
                components = map_components(latents, self.prior_probabilities, self.prior_means, self.prior_factors)
            else:
                components = np.asarray(components)
                if (components.shape != (len(latents),) or not np.issubdtype(components.dtype, np.integer)
                        or np.any(components < 0) or np.any(components >= len(self.local_means))):
                    raise ValueError("Use one valid component ID per latent sample.")
            coefficients = np.empty((len(latents), self.rank), dtype=np.float32)
            for component in np.unique(components):
                members = components == component
                centered = latents[members] - self.latent_centers[component]
                local = self.local_means[component] + centered @ self.slopes[component]
                if method == "local_gaussian":
                    local += noise[members] @ self.local_factors[component].T
                coefficients[members] = local
        if method != "pca":
            pixels += coefficients @ self.residual_basis
        return np.clip(pixels, 0, 1, out=pixels) if clip else pixels

    def work(self):
        dims, pixels = self.retained.shape
        rank = self.rank
        return {
            "retained_pca_decoder_macs_per_image": dims * pixels,
            "added_macs_per_image": {"pca": 0, "global_residual": rank * pixels + rank**2,
                                     "local_mean": rank * pixels + dims * rank,
                                     "local_gaussian": rank * pixels + dims * rank + rank**2},
            "accounting": "Dense multiply-accumulates with reused component IDs. Random draws, scalar additions, "
                          "clipping and optional fallback MAP routing are excluded.",
        }


def prepare_residual_basis(raw_train, train_latents, pca, scale, rank, seed):
    before = perf_counter()
    raw = np.asarray(raw_train, dtype=np.float32)
    latents = np.asarray(train_latents, dtype=np.float32)
    retained = np.asarray(pca.components_, dtype=np.float32)
    pixel_mean = np.asarray(pca.mean_, dtype=np.float32)
    dims, pixels = retained.shape
    if (raw.ndim != 2 or raw.shape[1] != pixels or latents.shape != (len(raw), dims)
            or not 1 <= rank <= min(pixels - dims, len(raw) - 1) or not np.isfinite(scale) or scale <= 0
            or getattr(pca, "whiten", False) or not np.isfinite(raw).all() or not np.isfinite(latents).all()
            or np.any(raw < 0) or np.any(raw > 1)):
        raise ValueError("Use matching finite [0,1] train images, unwhitened PCA scores and a feasible residual rank.")
    check = np.linspace(0, len(raw) - 1, min(len(raw), 256), dtype=int)
    if not np.allclose(pca.transform(raw[check]) / scale, latents[check], rtol=2e-5, atol=2e-5):
        raise ValueError("Training image rows do not match the frozen PCA latent scores.")

    residuals = np.empty_like(raw)
    for start in range(0, len(raw), 2048):
        batch = slice(start, start + 2048)
        residuals[batch] = raw[batch] - ((latents[batch] * scale) @ retained + pixel_mean)
    residual_variance = float(np.var(residuals, axis=0).sum())
    if residual_variance <= 0:
        raise ValueError("The training images have no residual variance outside the retained PCA.")
    residual_pca = PCA(n_components=rank, svd_solver="randomized", random_state=seed).fit(residuals)
    retained_span, _ = np.linalg.qr(retained.astype(np.float64).T, mode="reduced")
    axes = residual_pca.components_.astype(np.float64).T
    orthogonal_axes = axes - retained_span @ (retained_span.T @ axes)
    basis, expansion = np.linalg.qr(orthogonal_axes, mode="reduced")
    if np.min(np.abs(np.diag(expansion))) <= 1e-8:
        raise ValueError("The requested residual axes are rank deficient after PCA orthogonalization.")
    basis = basis.T.astype(np.float32)
    coefficients = residuals @ basis.T
    return basis, coefficients, {
        "residual_basis_fit_seconds": perf_counter() - before,
        "residual_basis_seed": seed,
        "residual_rank": rank,
        "train_images": len(raw),
        "retained_residual_max_abs_overlap": float(np.max(np.abs(retained @ basis.T))),
        "raw_residual_variance_explained_by_basis": float(np.var(coefficients, axis=0).sum() / residual_variance),
    }


def covariance_factor(covariance, shrinkage, floor):
    width = len(covariance)
    diagonal = np.eye(width)
    covariance = (covariance + covariance.T) / 2
    trace_scale = max(float(np.trace(covariance) / width), 0.0)
    return np.linalg.cholesky((1 - shrinkage) * covariance + (shrinkage * trace_scale + floor) * diagonal)


def fit_conditional(latents, pca, scale, prior, basis, coefficients, ridge, shrinkage):
    before = perf_counter()
    if not np.isfinite(ridge) or ridge <= 0 or not np.isfinite(shrinkage) or not 0 <= shrinkage <= 1:
        raise ValueError("Use a positive latent regression ridge and covariance shrinkage in [0,1].")
    latents = np.asarray(latents, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64)
    probabilities, means, factors = (getattr(prior, key).detach().cpu().numpy().astype(np.float64)
                                     for key in ("probabilities", "means", "factors"))
    cells, dims = means.shape
    if (latents.shape[1] != dims or probabilities.shape != (cells,) or factors.shape != (cells, dims, dims)
            or not np.isfinite(probabilities).all() or np.any(probabilities <= 0)
            or not np.isclose(probabilities.sum(), 1) or not np.isfinite(means).all()
            or not np.isfinite(factors).all()):
        raise ValueError("Prior must be a finite Gaussian mixture in the frozen latent space.")
    factors = np.linalg.cholesky(factors @ factors.transpose(0, 2, 1))
    labels = map_components(latents, probabilities, means, factors)
    counts = np.bincount(labels, minlength=cells)
    global_mean = coefficients.mean(axis=0)
    residuals = coefficients - global_mean
    global_covariance = residuals.T @ residuals / (len(residuals) - 1)
    floor = max(1e-8 * float(np.trace(global_covariance) / len(basis)), 1e-12)
    global_factor = covariance_factor(global_covariance, shrinkage, floor)
    variance_scale = float(np.var(latents, axis=0).mean())
    centers, intercepts, slopes, innovations = [], [], [], []
    for component, count in enumerate(counts):
        if count < 2:
            centers.append(means[component])
            intercepts.append(global_mean)
            slopes.append(np.zeros((dims, len(basis))))
            innovations.append(global_factor)
            continue
        local_z, local_r = latents[labels == component], coefficients[labels == component]
        mean_z, mean_r = local_z.mean(axis=0), local_r.mean(axis=0)
        z, r = local_z - mean_z, local_r - mean_r
        czz, czr, crr = z.T @ z / (count - 1), z.T @ r / (count - 1), r.T @ r / (count - 1)
        penalty = ridge * max(float(np.trace(czz) / dims), 1e-6 * variance_scale, 1e-12)
        beta = np.linalg.solve(czz + penalty * np.eye(dims), czr)
        # This is Cov(r - z @ beta) for the ridge prediction, including its bias.
        innovation = crr - czr.T @ beta - beta.T @ czr + beta.T @ czz @ beta
        centers.append(mean_z)
        intercepts.append(mean_r)
        slopes.append(beta)
        innovations.append(covariance_factor(innovation, shrinkage, floor))
    model = PixelCompletion(
        np.asarray(pca.components_, dtype=np.float32), np.asarray(pca.mean_, dtype=np.float32), float(scale), basis,
        global_mean.astype(np.float32), global_factor.astype(np.float32), np.array(centers, dtype=np.float32),
        np.array(intercepts, dtype=np.float32), np.array(slopes, dtype=np.float32),
        np.array(innovations, dtype=np.float32), probabilities, means, factors,
    )
    return model, {
        "conditional_moment_fit_seconds": perf_counter() - before,
        "train_cell_counts": counts.tolist(),
        "fallback_cells_with_fewer_than_two_points": np.flatnonzero(counts < 2).tolist(),
        "train_cell_rule": "Hard highest-posterior component under the frozen latent Gaussian mixture.",
        "conditional_mean": "Local ridge regression of residual scores on scaled PCA scores.",
        "covariance": "Empirical covariance of centered regression innovations via joint moments, "
                      "shrunk toward a sphere of equal trace.",
        "slope_ridge_times_cell_mean_latent_variance": ridge,
        "covariance_shrinkage_to_trace_sphere": shrinkage,
        "covariance_eigenvalue_floor": floor,
    }


def fit_pixel_completion(raw_train, train_latents, pca, scale, prior, *, rank=32, seed=53231,
                         ridge=0.01, shrinkage=0.05):
    """Fit all decoder controls on matching training-only images and latent coordinates."""
    basis, coefficients, basis_stats = prepare_residual_basis(raw_train, train_latents, pca, scale, rank, seed)
    model, conditional_stats = fit_conditional(train_latents, pca, scale, prior, basis, coefficients, ridge, shrinkage)
    return model, {**basis_stats, **conditional_stats, "compute": model.work()}


def array_sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def load_cloud(args, protocol, folders, split, limit):
    with np.load(args.cluster / f"{split}_inputs.npz", allow_pickle=False) as source:
        ids = source[f"{split}_cloud_indices"]
        starts = source[f"{split}_starts"]
        if split == "audit":
            expected = np.setdiff1d(np.arange(official._TEST_COUNT), protocol.audit_exclusion) + official._TRAIN_COUNT
            audit_pool = source["audit"]
            if (not np.isin(audit_pool, expected).all() or not np.isin(ids, audit_pool).all()
                    or (not protocol.audit_limit and not np.array_equal(np.sort(audit_pool), expected))):
                raise ValueError("Archived image IDs do not match the frozen test complement.")
            verify_indices(folders, {"audit": audit_pool, "audit_cloud_indices": ids})
        if ids.ndim != 2 or len(np.unique(ids)) != ids.size or starts.shape != (ids.size, protocol.components):
            raise ValueError(f"Invalid archived {split} image IDs or latent starts.")
        start_hash = verify_cloud_starts(folders, protocol, split, starts)
        starts = starts.reshape(*ids.shape, protocol.components)
        keep = min(limit, ids.shape[1]) if limit else ids.shape[1]
        return ids[:, :keep].copy(), starts[:, :keep, :].copy(), start_hash


@torch.inference_mode()
def make_samples(model, prior, starts, ids, noise_seed):
    flat = torch.from_numpy(starts.reshape(-1, starts.shape[-1]))
    whitened, labels = prior.route(flat)
    latents = prior.decode(whitened, labels).numpy()
    components = labels.numpy()
    noise = np.random.default_rng(noise_seed).standard_normal((len(latents), model.rank), dtype=np.float32)
    saved = {"image_indices": ids, "latents": latents.reshape(*ids.shape, -1),
             "components": components.reshape(ids.shape), "residual_noise_sha256": array_sha(noise)}
    stats = {}
    for method in METHODS:
        decoder = model.decode(latents, noise, method, components=components, clip=False)
        retained = (decoder - model.pixel_mean) @ model.retained.T / model.scale
        error = float(np.max(np.abs(retained - latents)))
        if not np.allclose(retained, latents, rtol=2e-5, atol=2e-5):
            raise ValueError(f"Pre-clipping decoding changed the retained latent projection for {method}.")
        stats[method] = {"preclip_max_abs_retained_score_error": error,
                         "fraction_of_pixels_clipped": float(np.mean((decoder < 0) | (decoder > 1)))}
        np.clip(decoder, 0, 1, out=decoder)
        after_clip = (decoder - model.pixel_mean) @ model.retained.T / model.scale
        stats[method]["postclip_retained_score_rmse"] = float(np.sqrt(np.mean((after_clip - latents)**2)))
        saved[method] = decoder.reshape(*ids.shape, -1)
    return saved, stats


def run(args):
    baseline_args = SimpleNamespace(**vars(args), mnist_complement=args.dataset == "mnist", group=16)
    folders, protocol, seeds = read_baselines(baseline_args)
    if args.output.resolve() in {args.cluster.resolve(), *(path.resolve() for path in folders.values())}:
        raise ValueError("Use an output directory separate from the source archives.")
    digest, _, _ = official.acquire_official(args.data, args.dataset)
    if digest != protocol.dataset_sha256:
        raise ValueError("Official data differ from the archived cluster dataset.")
    source_lock = args.cluster / "locked_protocol.json"
    source_selection = args.cluster / "selection_inputs.npz"
    source_audit = args.cluster / "audit_inputs.npz"
    lock = read_config(source_lock)
    report = read_config(args.cluster / "summary.json")
    if (not lock["selection_only"] or not lock["prior_choice_uses_inner_train_density_only"]
            or not lock["all_budgets_fixed_before_official_audit"] or report["dataset"] != args.dataset
            or report["components"] != protocol.components or report["group"] != baseline_args.group
            or lock["audit_exclusion_sha256"] != protocol.audit_exclusion_sha256
            or report["frozen_lock_sha256"] != archive_sha(source_lock)
            or lock["selection_inputs_sha256"] != archive_sha(source_selection)
            or not set(seeds).issubset(lock["seeds"])):
        raise ValueError("The frozen cluster archive does not match the official complement and requested seeds.")
    with np.load(source_selection, allow_pickle=False) as source:
        indices = {key: source[key] for key in ("train", "selection", "anchors", "selection_cloud_indices")}
        if not np.array_equal(source["excluded_test_indices"], protocol.audit_exclusion):
            raise ValueError("The cluster archive uses different frozen test exclusions.")
    verify_indices(folders, indices)
    # The ordered training rows and PCA seed match official.prepare_training.
    before = perf_counter()
    raw_pixels, _ = official.load_partition(args.data, args.dataset, "train")
    raw = official.flatten(raw_pixels[indices["train"]])
    del raw_pixels
    pca = PCA(n_components=protocol.components, svd_solver="randomized", random_state=protocol.split_seed).fit(raw)
    scores = pca.transform(raw)
    scale = float(np.sqrt(np.mean(scores**2)))
    latents = scores / scale
    if not np.isclose(scale, protocol.pca_global_scale, rtol=1e-6, atol=0):
        raise ValueError("Reconstructed retained PCA scale differs from the archived scale.")
    pca_seconds = perf_counter() - before
    latent_hash = array_sha(latents)

    fit_count = min(args.fit_limit, len(raw)) if args.fit_limit else len(raw)
    if fit_count < len(raw):
        fit_rows = np.sort(np.random.default_rng([args.residual_seed, 0]).choice(len(raw), fit_count, replace=False))
        fit_latents, fit_images = latents[fit_rows], raw[fit_rows]
    else:
        fit_rows = np.arange(len(raw))
        fit_latents, fit_images = latents, raw
    basis, coeffs, basis_receipt = prepare_residual_basis(fit_images, fit_latents, pca, scale,
                                                          args.rank, args.residual_seed)
    models, priors, fit_receipts = {}, {}, {}
    for seed in seeds:
        weights = args.cluster / "weights" / f"seed{seed}.pt"
        metadata = read_config(weights.with_suffix(".json"))
        fingerprint = archive_sha(weights)
        receipt = lock["choices_by_seed"][str(seed)]
        if fingerprint != receipt["weights_sha256"] or fingerprint != metadata["weights_sha256"]:
            raise ValueError(f"Mixture weight archive mismatch for seed {seed}.")
        original_hash = metadata["fingerprint"]["train_sha256"]
        if original_hash != latent_hash:
            raise ValueError(f"Reconstructed PCA latents differ from the mixture's frozen coordinates for seed {seed}.")
        state = torch.load(weights, weights_only=True, map_location="cpu")
        if state["winner"] != receipt["winner"]:
            raise ValueError(f"Frozen mixture selection differs for seed {seed}.")
        family = state["winner"] if args.family == "selected" else args.family
        prior = ClusterPrior(**state["priors"][family])
        if len(prior.probabilities) != receipt["families"][family]["k"]:
            raise ValueError(f"Frozen component count differs for seed {seed}.")
        completion, details = fit_conditional(fit_latents, pca, scale, prior, basis, coeffs,
                                              args.ridge, args.shrinkage)
        model_path = args.output / "decoders" / f"seed{seed}.npz"
        save_arrays(model_path, **vars(completion))
        models[seed], priors[seed] = completion, prior
        fit_receipts[seed] = {
            **details, "family": family, "components": len(prior.probabilities),
            "cluster_weights_sha256": fingerprint, "decoder_sha256": archive_sha(model_path),
            "archive_train_latents_sha256": original_hash, "reconstructed_train_latents_sha256": latent_hash,
            "train_latents_bitwise_match": True,
            "compute": completion.work(),
        }
    fit_lock = args.output / "fit_lock.json"
    write_json(fit_lock, {
        "dataset": args.dataset, "dataset_sha256": digest, "cluster_lock_sha256": report["frozen_lock_sha256"],
        "audit_exclusion_sha256": protocol.audit_exclusion_sha256, "seeds": seeds,
        "fit_train_image_ids_sha256": array_sha(indices["train"][fit_rows]),
        "retained_scale": scale, "retained_pca_reconstruction_seconds": pca_seconds,
        "shared_basis": basis_receipt, "by_seed": fit_receipts,
        "fit_before_opening_audit_inputs": True,
    })

    if archive_sha(source_audit) != report["audit_inputs_sha256"]:
        raise ValueError("Cluster audit inputs failed the archived checksum.")
    files = {}
    for stream, split in enumerate(("selection", "audit"), start=1):
        ids, starts, checksum = load_cloud(args, protocol, folders, split, args.samples_per_cloud)
        if checksum != report["starts_sha256"][split]:
            raise ValueError(f"Frozen {split} starts do not match the cluster report.")
        files[split] = {"canonical_starts_sha256": checksum, "image_ids_sha256": array_sha(ids), "by_seed": {}}
        for seed in seeds:
            output, stats = make_samples(models[seed], priors[seed], starts, ids, [args.residual_seed, stream, seed])
            path = args.output / split / f"seed{seed}.npz"
            save_arrays(path, **output)
            files[split]["by_seed"][seed] = {"samples_sha256": archive_sha(path), "controls": stats}
    write_json(args.output / "summary.json", {
        "dataset": args.dataset, "seeds": seeds, "methods": METHODS, "fit_lock_sha256": archive_sha(fit_lock),
        "method_pairing": "Identical archived latent starts and routed mixture samples across all decoders. "
                          "The two stochastic arms share independent residual noise from a distinct stream.",
        "images": "Float32 arrays indexed by cloud, sample and flattened pixel. Image indices use archived offsets.",
        "notes": "Each method keeps the retained PCA projection to numerical precision before pixel clipping. "
                 "The reported post-clipping RMSE measures how much clipping shifts those scores.",
        "files": files,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--data", type=Path, help="Path to the corresponding official dataset cache.")
    parser.add_argument("--cluster", type=Path, help="Completed cluster confirmation archive.")
    parser.add_argument("--velocity-baseline", type=Path)
    parser.add_argument("--global-baseline", type=Path)
    parser.add_argument("--old-mnist-split", type=Path, default=BASE / "mnist_velocity/split_indices.npz")
    parser.add_argument("--old-fashion-split", type=Path, default=BASE / "fashion_velocity/split_indices.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--family", choices=("selected", *FAMILIES), default="selected")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--residual-seed", type=int, default=53231)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--shrinkage", type=float, default=0.05)
    parser.add_argument("--fit-limit", type=int, default=0, help="Cap decoder fitting rows for a smoke check.")
    parser.add_argument("--samples-per-cloud", type=int, default=0, help="Cap archived samples per cloud for a smoke check.")
    arguments = parser.parse_args()
    if arguments.rank < 1 or min(arguments.residual_seed, arguments.fit_limit, arguments.samples_per_cloud) < 0:
        parser.error("Use positive rank and nonnegative seed and smoke limits.")
    if arguments.data is None:
        arguments.data = BASE / "datasets" / ("mnist.npz" if arguments.dataset == "mnist" else "fashion_mnist")
    if arguments.cluster is None:
        arguments.cluster = BASE / f"{arguments.dataset}_confirm_cluster"
    run(arguments)
