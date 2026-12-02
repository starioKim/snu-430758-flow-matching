"""Bounded coordinatewise quantile refinement after an existing local Bures map."""

from time import perf_counter

import numpy as np
import torch
from torch import nn

from train import synchronize


QUANTILE_LEVELS = (0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95)
KNOTS = len(QUANTILE_LEVELS) + 2
MAX_AXIS_SHIFT = 0.5


def axis_maps(source, target):
    """Fit monotone piecewise-linear maps, represented as bounded displacements."""
    source_quantiles, target_quantiles = (np.quantile(points, QUANTILE_LEVELS, axis=0).T
                                         for points in (source, target))
    anchors = np.column_stack((source_quantiles[:, 0] - MAX_AXIS_SHIFT, source_quantiles,
                               source_quantiles[:, -1] + MAX_AXIS_SHIFT))
    displacement = np.column_stack((
        np.zeros(len(anchors)),
        np.clip(target_quantiles - source_quantiles, -MAX_AXIS_SHIFT, MAX_AXIS_SHIFT),
        np.zeros(len(anchors)),
    ))
    # Degenerate axes retain the Bures output through an exact zero shift.
    valid = np.isfinite(anchors).all(axis=1) & np.isfinite(displacement).all(axis=1)
    valid &= (np.diff(anchors, axis=1) >= 1e-5).all(axis=1)
    anchors[~valid] = np.linspace(-2, 2, KNOTS)
    displacement[~valid] = 0
    return anchors, displacement, int((~valid).sum())


class QuantileCorrection(nn.Module):
    def __init__(self, bures, axes, scales, anchors, shifts):
        super().__init__()
        self.bures = bures
        for name, array in (("axes", axes), ("scales", scales), ("anchors", anchors), ("shifts", shifts)):
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float32))

    def forward(self, endpoints):
        route = self.bures.route(endpoints)
        base = self.bures.apply_local(endpoints, route)
        axes = self.axes[route]
        scales = self.scales[route]
        centered = base - self.bures.target_mean[route]
        normalized = torch.bmm(centered.unsqueeze(1), axes).squeeze(1) / scales
        anchors = self.anchors[route]
        shifts = self.shifts[route]
        query = normalized.unsqueeze(-1).contiguous()
        lower = (torch.searchsorted(anchors, query, right=True) - 1).clamp(0, KNOTS - 2)
        upper = lower + 1
        left, right = anchors.gather(2, lower), anchors.gather(2, upper)
        fraction = ((query - left) / (right - left).clamp_min(1e-6)).clamp(0.0, 1.0)
        shift = torch.lerp(shifts.gather(2, lower), shifts.gather(2, upper), fraction).squeeze(-1)
        delta = torch.bmm((shift * scales).unsqueeze(1), axes.transpose(1, 2)).squeeze(1)
        return base + delta


@torch.inference_mode()
def calibration_clouds(bures, generated, device):
    endpoints = torch.as_tensor(generated, dtype=torch.float32, device=device)
    aligned, routes = [], []
    for points in endpoints.split(4096):
        cell = bures.route(points)
        aligned.append(bures.apply_local(points, cell).cpu().numpy())
        routes.append(cell.cpu().numpy())
    return np.concatenate(aligned), np.concatenate(routes)


def fit_quantile(train, generated, target_routes, bures, diagnostics, shrinkage, covariance, device):
    synchronize(device)
    before = perf_counter()
    aligned, generated_routes = calibration_clouds(bures, generated, device)
    target_centers = bures.target_mean.cpu().numpy()
    cells, dimension = target_centers.shape
    minimum = max(128, 4 * dimension)
    axes = np.tile(np.eye(dimension), (cells, 1, 1))
    scales = np.ones((cells, dimension))
    anchors = np.tile(np.linspace(-2, 2, KNOTS), (cells, dimension, 1))
    shifts = np.zeros_like(anchors)
    fallbacks, degenerate_axes = [], []
    for cell in range(cells):
        source = aligned[generated_routes == cell]
        target = train[target_routes == cell]
        fallback = diagnostics[cell]["used_global_fallback"] or min(len(source), len(target)) < minimum
        fallbacks.append(bool(fallback))
        if fallback:
            degenerate_axes.append(0)
            continue
        _, target_cov = covariance(target, shrinkage)
        eigenvalues, basis = np.linalg.eigh(target_cov)
        axis_scales = np.sqrt(eigenvalues.clip(min=1e-10))
        center = target_centers[cell]
        source_z, target_z = ((points - center) @ basis / axis_scales for points in (source, target))
        cell_anchors, cell_shifts, degenerate = axis_maps(source_z, target_z)
        axes[cell], scales[cell] = basis, axis_scales
        anchors[cell], shifts[cell] = cell_anchors, cell_shifts
        degenerate_axes.append(degenerate)
    correction = QuantileCorrection(bures, axes, scales, anchors, shifts).to(device)
    synchronize(device)
    return correction, {
        "fit_seconds": perf_counter() - before,
        "quantile_levels": QUANTILE_LEVELS,
        "knots_per_axis_with_tails": KNOTS,
        "max_translation_in_target_axis_sd": MAX_AXIS_SHIFT,
        "minimum_train_and_generated_records": minimum,
        "cell_fallback_to_bures": fallbacks,
        "degenerate_axes_using_bures": degenerate_axes,
        "routing": "Same endpoint prototype route as local Bures, before any correction.",
        "frame": "PCA axes of regularized training-target covariance.",
        "tails": "Zero shift outside knots anchored half a target-axis SD beyond the outer quantiles.",
    }
