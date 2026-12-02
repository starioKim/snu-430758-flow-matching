"""Low-rank residual approximations of local Bures transport matrices."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from train import synchronize


RANKS = (4, 8, 16)


def specifications(dimension):
    ranks = sorted({min(rank, dimension) for rank in RANKS})
    return {f"local_rank_{method}_r{rank:02d}": (method, rank)
            for method in ("eig", "weighted") for rank in ranks}


class LowRankCorrection(nn.Module):
    def __init__(self, bures, left, right):
        super().__init__()
        for name in ("source_mean", "target_mean", "centers", "center_norms"):
            self.register_buffer(name, getattr(bures, name))
        self.register_buffer("left", torch.as_tensor(left, dtype=torch.float32))
        self.register_buffer("right", torch.as_tensor(right, dtype=torch.float32))

    def forward(self, endpoints):
        route = (2 * (endpoints @ self.centers.T) - self.center_norms).argmax(dim=1)
        centered = endpoints - self.source_mean[route]
        projected = torch.bmm(self.right[route], centered.unsqueeze(2))
        update = torch.bmm(self.left[route], projected).squeeze(2)
        return centered + update + self.target_mean[route]


def spectral_factors(residual):
    eigenvalues, eigenvectors = np.linalg.eigh(residual)
    order = np.argsort(-np.abs(eigenvalues), axis=-1, kind="stable")
    directions = np.take_along_axis(eigenvectors, order[:, None, :], axis=-1)
    scale = np.take_along_axis(eigenvalues, order, axis=-1)
    return directions * scale[:, None, :], directions.transpose(0, 2, 1)


def weighted_factors(covariance_weighted_residual, source_root):
    left, singular_values, right = np.linalg.svd(covariance_weighted_residual, full_matrices=False)
    # C = LLᵀ; right multiplication by L⁻¹ reverses the covariance weighting.
    right = np.linalg.solve(source_root.transpose(0, 2, 1), right.transpose(0, 2, 1)).transpose(0, 2, 1)
    return left * singular_values[:, None, :], right


def fit_low_rank(bures, source_covariances, diagnostics, specs, device):
    before = perf_counter()
    matrices = bures.mapping.cpu().numpy().astype(np.float64)
    residual = matrices - np.eye(matrices.shape[-1])
    source_root = np.linalg.cholesky(np.stack(source_covariances))
    covariance_weighted_residual = residual @ source_root
    residual_energy = np.sum(covariance_weighted_residual**2, axis=(1, 2))
    counts = np.asarray([cell["generated_count"] for cell in diagnostics])
    total_residual_energy = float(counts @ residual_energy)
    shared_seconds = perf_counter() - before

    decompositions, variants, models = {}, {}, {}
    for method, build in (("eig", lambda: spectral_factors(residual)),
                          ("weighted", lambda: weighted_factors(covariance_weighted_residual, source_root))):
        before = perf_counter()
        left, right = build()
        decompositions[method] = perf_counter() - before
        for name, (family_method, rank) in specs.items():
            if family_method != method:
                continue
            before = perf_counter()
            # Make contiguous rank-specific factors so no full matrix is needed at inference.
            reduced_left = np.ascontiguousarray(left[:, :, :rank])
            reduced_right = np.ascontiguousarray(right[:, :rank, :])
            models[name] = LowRankCorrection(bures, reduced_left, reduced_right).to(device)
            synchronize(device)
            assembly_seconds = perf_counter() - before
            error = (residual - reduced_left @ reduced_right) @ source_root
            error_energy = np.sum(error**2, axis=(1, 2))
            variants[name] = {
                "method": method, "rank": rank,
                "fit_seconds": shared_seconds + decompositions[method] + assembly_seconds,
                "assembly_seconds": assembly_seconds,
                "regularized_endpoint_mse": float(np.average(error_energy, weights=counts)),
                "regularized_mse_relative_to_zero_residual": (
                    float(counts @ error_energy) / total_residual_energy if total_residual_energy > 0 else 0.0
                ),
            }
    return models, {
        "shared_setup_seconds": shared_seconds, "decomposition_seconds": decompositions,
        "variants": variants,
        "covariance": "Same regularized generated-endpoint covariance and sparse-cell fallback as Bures.",
        "eig": "Keep eigenvectors of A−I with largest absolute eigenvalues; I plus the residual remains SPD.",
        "weighted": "Truncate the SVD of (A−I)L, where C_g=LLᵀ, then right-multiply by L⁻¹.",
        "mse": "Squared Euclidean residual error under the regularized per-cell source covariance, weighted by calibration occupancy.",
    }
