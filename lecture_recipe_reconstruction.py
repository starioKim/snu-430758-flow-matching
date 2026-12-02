"""Verify the recovered Lecture 11 sample recipe against all three drawn panels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from flow import ROOT, assignment, moons, write_json
from lecture_count_seed_diagnostic import (
    DEFAULT_COORDS, GRID_STEPS, bounds_for_counts, distances_at, path_geometry,
    sampled_distances, standardized,
)
from lecture_figure_audit import PANEL_OFFSETS, PRINTED_COSTS, PRINTED_COUNTS


def recipe(seed=11):
    rng = np.random.default_rng(seed)
    source = rng.standard_normal((64, 2))
    target = moons(rng, 64, 0.025)
    return source, 1.6 * (target - target.mean(axis=0))


def pixel_coordinates(points):
    """Convert generated (x, y) axes to raster (row, column), before scaling."""
    return points[:, [1, 0]] * [-1, 1]


def rms_pixel_error(error):
    return {"rms_per_coordinate": float(np.sqrt(np.mean(error**2))),
            "max_per_point": float(np.linalg.norm(error, axis=1).max())}


def model_parameter_estimate(target_points, target_index):
    """Fit geometric scale and noise amplitude to verify the rounded recipe."""
    rng = np.random.default_rng(11)
    rng.standard_normal((64, 2))
    angles = rng.uniform(0, np.pi, size=64)
    lower = rng.integers(0, 2, size=64)
    x, y = np.cos(angles), np.sin(angles)
    position = np.column_stack((np.where(lower, 1 - x, x), np.where(lower, 0.5 - y, y)))
    jitter = rng.standard_normal((64, 2))
    design = np.column_stack([((a - a.mean(axis=0))[target_index]).ravel() for a in (position, jitter)])
    normalized_target = (target_points - target_points.mean(axis=0)).ravel()
    radius, noise_coef = np.linalg.lstsq(design, normalized_target, rcond=None)[0]
    return {"geometric_scale": float(radius), "native_noise_sd": float(noise_coef / radius),
            "upper_and_lower_point_counts": np.bincount(lower, minlength=2).tolist()}


def reconstruct(archive):
    source, target = recipe()
    ordered_pairs = np.stack([assignment(source, target, k) for k in (1, 16, 64)])
    with np.load(archive) as data:
        sources, targets = data["source_yx_px"], data["target_yx_px"]
        drawn_matches = np.stack([data[f"{panel}_target_indices"] for panel in PANEL_OFFSETS])

    oriented_source = pixel_coordinates(source)
    _, source_index = linear_sum_assignment(cdist(standardized(sources), standardized(oriented_source)))
    source_plot = oriented_source[source_index]
    centered_plot = source_plot - source_plot.mean(axis=0)
    centered_raster = sources - sources.mean(axis=0)
    pixels_per_unit = float(np.sum(centered_plot * centered_raster) / np.sum(centered_plot**2))
    intercept = sources.mean(axis=0) - pixels_per_unit * source_plot.mean(axis=0)
    source_error = sources - (intercept + source_plot * pixels_per_unit)
    expected_target = intercept + pixel_coordinates(target) * pixels_per_unit
    _, target_index = linear_sum_assignment(cdist(targets, expected_target, metric="sqeuclidean"))
    target_error = targets - expected_target[target_index]
    target_observed = ((targets - intercept) / pixels_per_unit)[:, ::-1] * [1, -1]
    raster_matches = target_index[drawn_matches[:, np.argsort(source_index)]]
    agreements = np.sum(ordered_pairs == raster_matches, axis=1)
    costs = np.mean(np.sum((source - target[ordered_pairs])**2, axis=-1), axis=1)

    geometry = path_geometry(source, target, ordered_pairs, aspect=1)
    continuous_distance = distances_at(*geometry[:2], np.clip(geometry[2], 0, 1))
    interior_distance = sampled_distances(geometry, GRID_STEPS, interior=True)
    counts = np.sum(interior_distance < 0.03, axis=-1)
    matching_grids = np.where(np.all(counts == PRINTED_COUNTS, axis=-1))[0]
    declared_grid = sampled_distances(geometry, [49], interior=True)[0]
    if (not np.array_equal(np.round(costs, decimals=2), PRINTED_COSTS)
            or not np.array_equal(np.sum(declared_grid < 0.03, axis=-1), PRINTED_COUNTS)
            or agreements[2] != len(source)):
        raise ValueError("The regenerated recipe did not match the rounded costs, near counts, and full-OT strokes.")
    return {
        "coordinate_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "seed": 11, "generator": "NumPy PCG64 default_rng", "normal_stream_offset": 0,
        "target_recipe": "flow.moons(rng, 64, 0.025) after source; center by target sample mean and scale by 1.6",
        "parameters_estimated_from_raster": model_parameter_estimate(target_observed, target_index),
        "source_only_isotropic_pixel_scale": pixels_per_unit,
        "source_only_pixel_intercept_yx": intercept.tolist(),
        "source_pixel_fit": rms_pixel_error(source_error),
        "target_pixel_check_using_source_calibration": rms_pixel_error(target_error),
        "panel_order": list(PANEL_OFFSETS),
        "stroke_assignment_agreement_out_of_64": agreements.tolist(),
        "reconstructed_costs": costs.tolist(),
        "rounding_matches_all_printed_costs": True,
        "continuous_near_counts": np.sum(continuous_distance < 0.03, axis=-1).tolist(),
        "matching_uniform_interior_grids": [
            {"subdivisions": int(GRID_STEPS[index]),
             "time_points_excluding_endpoints": int(GRID_STEPS[index] - 1),
             "exact_count_interval_by_panel": bounds_for_counts(interior_distance[index]).tolist()}
            for index in matching_grids
        ],
        "cutoff": 0.03, "near_counts_for_interior_of_50_point_uniform_grid": PRINTED_COUNTS,
        "grid_search_subdivision_bounds": [int(GRID_STEPS.min()), int(GRID_STEPS.max())],
        "interpretation": (
            "Coordinate and pairing recipe reconstructed from raster. Costs and count labels were "
            "not used in the pixel calibration. The time grid was selected by comparing reproduced "
            "and printed counts; the lecture does not specify a unique rule."
        ),
    }, source, target, ordered_pairs


def cost_recovery(cost):
    return (cost[..., 0] - cost[..., 1]) / (cost[..., 0] - cost[..., 2])


def sample_metrics(source, target, matches):
    costs = np.mean(np.sum((source - target[matches])**2, axis=-1), axis=1)
    paths = path_geometry(source, target, matches, aspect=1)
    near = np.sum(sampled_distances(paths, [49], interior=True)[0] < 0.03, axis=-1)
    return costs, near


def ensemble(source_11, target_11, matches_11):
    simulation_seed = 318521
    bootstrap_seed = 390175
    children = np.random.SeedSequence(simulation_seed).spawn(500)
    costs, counts = [], []
    for child_seed in children:
        source, target = recipe(child_seed)
        matches = np.stack([assignment(source, target, k) for k in (1, 16, 64)])
        squared_costs, near = sample_metrics(source, target, matches)
        costs.append(squared_costs)
        counts.append(near)
    costs, counts = np.array(costs), np.array(counts)
    cost_11, count_11 = sample_metrics(source_11, target_11, matches_11)
    rng = np.random.default_rng(bootstrap_seed)
    resampling = rng.integers(0, len(children), size=(10_000, len(children)))
    cost_means = np.stack([costs[:, k][resampling].mean(axis=1) for k in range(3)], axis=1)
    count_means = np.stack([counts[:, k][resampling].mean(axis=1) for k in range(3)], axis=1)

    def describe(values, boot_means, at_seed_11):
        return {
            "mean": values.mean(axis=0).tolist(),
            "std_across_draws": values.std(axis=0, ddof=1).tolist(),
            "bootstrap_95_interval_on_mean": np.quantile(boot_means, [0.025, 0.975], axis=0).T.tolist(),
            "seed_11": at_seed_11.tolist(),
            "ensemble_fraction_below_seed_11": np.mean(values < at_seed_11, axis=0).tolist(),
            "ensemble_fraction_at_or_below_seed_11": np.mean(values <= at_seed_11, axis=0).tolist(),
        }

    individual_gain_share = cost_recovery(costs)
    summary = {
        "independent_draws": len(children), "seed_sequence_root": simulation_seed,
        "seed_sequence_children": "numpy.random.SeedSequence(root).spawn(500)",
        "bootstrap_draws": len(resampling), "bootstrap_seed": bootstrap_seed,
        "panel_order": list(PANEL_OFFSETS),
        "common_near_threshold": 0.03, "common_uniform_interior_subdivisions": 49,
        "mean_squared_cost": describe(costs, cost_means, cost_11),
        "near_meetings": describe(counts, count_means, count_11),
        "share_of_mean_full_cost_reduction": {
            "estimate": float(cost_recovery(costs.mean(axis=0))),
            "paired_bootstrap_95_interval": np.quantile(cost_recovery(cost_means), [0.025, 0.975]).tolist(),
            "seed_11_share": float(cost_recovery(cost_11)),
            "seed_11_empirical_percentile_over_individual_draw_shares": float(
                100 * np.mean(individual_gain_share <= cost_recovery(cost_11))
            ),
        },
        "scope": (
            "Ensemble draws are independent of the reconstructed seed-11 figure. Metrics are paired within "
            "each draw. The interval resamples whole draws. The fixed time grid is one recovered compatible "
            "convention, and the original lecture code is unavailable."
        ),
    }
    return summary, costs, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/lecture_count_seed")
    args = parser.parse_args()
    summary, source, target, pairs = reconstruct(args.coordinates)
    write_json(args.output / "regenerated_recipe.json", summary)
    np.savez_compressed(args.output / "regenerated_clouds.npz", source_xy=source, target_xy=target,
                        independent_target_indices=pairs[0], minibatch_target_indices=pairs[1],
                        full_target_indices=pairs[2])
    aggregate, costs, counts = ensemble(source, target, pairs)
    write_json(args.output / "independent_ensemble.json", aggregate)
    np.savez_compressed(args.output / "independent_ensemble_draw_metrics.npz", squared_costs=costs, near_counts=counts)


if __name__ == "__main__":
    main()
