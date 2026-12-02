"""Test common near-meeting conventions and recoverable Gaussian seed hypotheses."""

import argparse
import hashlib
import heapq
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from flow import ROOT, write_json
from lecture_figure_audit import PANEL_OFFSETS, PRINTED_COSTS, PRINTED_COUNTS


DEFAULT_COORDS = ROOT / "results/overnight/lecture_figure/lecture_figure_coordinates.npz"
ASPECT_BOUNDS = (0.9, 1.1)
COUNT_UNITS = 0.03
COST_HALF_ROUNDING_UNIT = 0.005
NORMAL_OFFSETS = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256)
GRID_STEPS = np.arange(5, 257)
MANUAL_MARKER = -1


def bounds_for_counts(distances):
    """Get (strict lower, inclusive upper) bounds for distance < cutoff."""
    count = np.asarray(PRINTED_COUNTS)
    sorted_distance = np.sort(distances, axis=-1)
    panel = np.arange(len(count))
    return np.stack((sorted_distance[..., panel, count - 1], sorted_distance[..., panel, count]), axis=-1)


def intersect_count_bounds(panel_windows):
    return np.stack((panel_windows[..., 0].max(axis=-1), panel_windows[..., 1].min(axis=-1)), axis=-1)


def rounding_cutoffs(costs):
    """Scaling is in pixels per data unit and tied to all three rounded costs."""
    printed = np.asarray(PRINTED_COSTS)
    return np.stack((COUNT_UNITS * np.sqrt(costs / (printed + COST_HALF_ROUNDING_UNIT)),
                     COUNT_UNITS * np.sqrt(costs / (printed - COST_HALF_ROUNDING_UNIT))), axis=-1)


def aspect_range_for_rounded_costs(cost_by_axis, bounds):
    """Solve all affine inequalities for the squared horizontal aspect exactly."""
    printed = np.asarray(PRINTED_COSTS)
    lower_scale = cost_by_axis / (printed[:, None] + COST_HALF_ROUNDING_UNIT)
    upper_scale = cost_by_axis / (printed[:, None] - COST_HALF_ROUNDING_UNIT)
    lo, hi = np.square(bounds)
    for lower, upper in product(lower_scale, upper_scale):
        offset, slope = lower - upper
        if abs(slope) < 1e-9:
            if offset > 0:
                return None
            continue
        limit = -offset / slope
        if slope > 0:
            hi = min(hi, limit)
        else:
            lo = max(lo, limit)
    return (np.sqrt(lo), np.sqrt(hi)) if lo <= hi else None


def path_geometry(source, target, matches, aspect):
    y, x = np.triu_indices(len(source), k=1)
    multiplier = [1.0, aspect]
    start = (source[y] - source[x]) * multiplier
    endpoints = target[matches]
    velocity = (endpoints[:, y] - endpoints[:, x]) * multiplier - start
    denom = np.sum(velocity**2, axis=-1)
    time = np.divide(-np.sum(velocity * start, axis=-1), denom, where=denom > 0, out=np.zeros_like(denom))
    return start, velocity, time


def distances_at(start, velocity, time):
    return np.linalg.norm(start + velocity * time[..., None], axis=-1)


def sampled_distances(geometry, steps, interior=False):
    start, velocity, time = geometry
    margin = int(interior)
    steps = np.asarray(steps)[:, None, None]
    step = np.clip(np.rint(time * steps), margin, steps - margin)
    return distances_at(start, velocity, step / steps)


def geometry_report(source, target, matches):
    nominal = path_geometry(source, target, matches, 1.0)
    exact = distances_at(*nominal[:2], np.clip(nominal[2], 0, 1))
    nominal_count_windows = bounds_for_counts(exact)
    cost_by_axis = np.square(source - target[matches]).mean(axis=1)
    nominal_cost_windows = rounding_cutoffs(cost_by_axis.sum(axis=1))
    aspect_interval = aspect_range_for_rounded_costs(cost_by_axis, ASPECT_BOUNDS)
    if aspect_interval is None:
        raise ValueError("There is no common cost-consistent scale even before testing counts.")
    aspects = np.unique(np.append(np.linspace(*aspect_interval, num=41), 1.0))
    least_cost_cutoff = rounding_cutoffs(cost_by_axis @ [1, aspect_interval[0]**2])[:, 0].max()
    greatest_cost_cutoff = rounding_cutoffs(cost_by_axis @ [1, aspect_interval[1]**2])[:, 1].min()
    # Euclidean norm equivalence bounds all times and therefore the distance order statistic.
    independent_continuum_upper_bound = nominal_count_windows[0, 1] * max(1.0, aspect_interval[1])
    matches_found = []
    at_nominal_aspect = {}
    for aspect in aspects:
        geometry = path_geometry(source, target, matches, aspect)
        cost_windows = rounding_cutoffs(cost_by_axis @ [1, aspect**2])
        common_cost = intersect_count_bounds(cost_windows)
        if common_cost[0] > common_cost[1]:
            continue
        midpoint = float(common_cost.mean())
        for interior in (False, True):
            distances = sampled_distances(geometry, GRID_STEPS, interior)
            windows = intersect_count_bounds(bounds_for_counts(distances))
            intersection = np.stack((np.maximum(windows[:, 0], common_cost[0]),
                                     np.minimum(windows[:, 1], common_cost[1])), axis=-1)
            compatible = np.flatnonzero(intersection[:, 0] < intersection[:, 1])
            for k in compatible:
                matches_found.append({
                    "xy_aspect": float(aspect), "time_subdivisions": int(GRID_STEPS[k]),
                    "omit_endpoints": interior, "cutoff_px": intersection[k].tolist(),
                })
            if aspect == 1.0:
                mode = "interior" if interior else "closed"
                counts = np.sum(distances < midpoint, axis=-1)
                at_nominal_aspect[mode] = {
                    str(steps): counts[k].tolist() for k, steps in enumerate(GRID_STEPS)
                    if steps in (5, 8, 10, 20, 30, 40, 50, 64, 80, 100, 200, 256)
                }

    nominal_cutoff = float(intersect_count_bounds(nominal_cost_windows).mean())
    rng = np.random.default_rng(510075)
    modes = [(m["time_subdivisions"], m["omit_endpoints"], m["xy_aspect"], np.mean(m["cutoff_px"]))
             for m in sorted(matches_found, key=lambda match: (
                 abs(match["xy_aspect"] - 1), match["time_subdivisions"], match["omit_endpoints"]
             ))[:5]]
    robust = [{"subdivisions": None, "omit_endpoints": False, "aspect": 1.0, "cutoff": nominal_cutoff,
               "votes": 0, "trials": []}]
    robust += [{"subdivisions": steps, "omit_endpoints": interior, "aspect": aspect, "cutoff": cutoff,
                "votes": 0, "trials": []} for steps, interior, aspect, cutoff in modes]
    for _ in range(256):
        src = source + rng.uniform(-0.5, 0.5, size=source.shape)
        dst = target + rng.uniform(-0.5, 0.5, size=target.shape)
        src[MANUAL_MARKER] += rng.uniform(-0.5, 0.5, size=2)
        dst[MANUAL_MARKER] += rng.uniform(-0.5, 0.5, size=2)
        for record in robust:
            geometry = path_geometry(src, dst, matches, record["aspect"])
            if record["subdivisions"] is None:
                distance = distances_at(*geometry[:2], np.clip(geometry[2], 0, 1))
            else:
                distance = sampled_distances(geometry, [record["subdivisions"]], record["omit_endpoints"])[0]
            counts = np.sum(distance < record["cutoff"], axis=-1)
            record["trials"].append(counts)
            record["votes"] += int(np.array_equal(counts, PRINTED_COUNTS))
    for record in robust:
        record["count_quantiles_p05_p50_p95"] = np.percentile(record.pop("trials"), [5, 50, 95], axis=0).tolist()
    return {
        "panel_order": list(PANEL_OFFSETS),
        "printed_counts": PRINTED_COUNTS,
        "nominal_continuum_pixel_cutoff_by_panel": nominal_count_windows.tolist(),
        "nominal_continuum_intersection_bounds": intersect_count_bounds(nominal_count_windows).tolist(),
        "nominal_cost_rounding_pixel_cutoff_by_panel": nominal_cost_windows.tolist(),
        "nominal_common_cost_consistent_cutoff": intersect_count_bounds(nominal_cost_windows).tolist(),
        "cost_compatible_aspect_range": list(aspect_interval),
        "cost_compatible_cutoff_union_bounds": [least_cost_cutoff, greatest_cost_cutoff],
        "continuous_independent_count_window_upper_bound_over_compatible_aspects": independent_continuum_upper_bound,
        "no_continuous_solution_over_cost_compatible_aspects": bool(independent_continuum_upper_bound < least_cost_cutoff),
        "sampled_at_nominal_midpoint": at_nominal_aspect,
        "temporal_sensitivity": {
            "aspect_samples": aspects.tolist(), "trial_count": int(2 * len(aspects) * len(GRID_STEPS)),
            "compatible_records": matches_found,
        },
        "marker_sensitivity_method": (
            "Shared offsets per marker across panels, uniform +/-0.5 pixels on each axis; two manual markers "
            "receive an extra independent +/-0.5 pixel shift. 256 draws, fixed time rule and cutoff."
        ),
        "marker_sensitivity": robust,
    }


def standardized(values, axis=0):
    return (values - values.mean(axis=axis, keepdims=True)) / values.std(axis=axis, keepdims=True)


def best_axis_quantile_error(clouds, target_quantiles):
    q = np.sort(standardized(clouds, axis=1), axis=1)
    directions = np.stack((q, -q[:, ::-1, :]), axis=-1)
    # Squared error for (candidate, candidate axis, target axis, sign).
    errors = np.mean((directions[:, :, :, None, :] - target_quantiles[None, :, None, :, None])**2, axis=1)
    errors = errors.min(axis=-1)
    return np.sqrt(0.5 * np.minimum(errors[:, 0, 0] + errors[:, 1, 1], errors[:, 0, 1] + errors[:, 1, 0]))


def normal_streams(seed, engine, count):
    length = 2 * count
    if engine in ("PCG64", "RandomState"):
        rng = np.random.default_rng(seed) if engine == "PCG64" else np.random.RandomState(seed)
        stream = rng.standard_normal(max(NORMAL_OFFSETS) + length)
        return np.stack([stream[offset:offset + length] for offset in NORMAL_OFFSETS])
    import torch
    dtype = torch.float32 if "float32" in engine else torch.float64
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if "separate" in engine:
        candidates = []
        for offset in NORMAL_OFFSETS:
            rng.manual_seed(seed)
            if offset:
                torch.randn(offset, generator=rng, dtype=dtype)
            candidates.append(torch.randn(length, generator=rng, dtype=dtype).numpy())
        return np.stack(candidates)
    stream = torch.randn(max(NORMAL_OFFSETS) + length, generator=rng, dtype=dtype).numpy()
    return np.stack([stream[offset:offset + length] for offset in NORMAL_OFFSETS])


def candidate_clouds(seed, engine, count):
    streams = normal_streams(seed, engine, count)
    return np.concatenate((streams.reshape(len(NORMAL_OFFSETS), count, 2),
                           streams.reshape(len(NORMAL_OFFSETS), 2, count).transpose(0, 2, 1)), axis=0)


def joint_alignment(candidate, source):
    observed = standardized(source)
    results = []
    for perm, signs in product(permutations((0, 1)), product((-1, 1), repeat=2)):
        transformed = standardized(candidate[:, perm] * signs)
        distance = cdist(observed, transformed, metric="sqeuclidean")
        row, col = linear_sum_assignment(distance)
        predicted_pixels = transformed[col] * source.std(axis=0) + source.mean(axis=0)
        mismatch = predicted_pixels - source[row]
        results.append({
            "standardized_coordinate_rms": float(np.sqrt(np.mean(distance[row, col]) / 2)),
            "coordinate_pixel_rms": float(np.sqrt(np.mean(mismatch**2))),
            "max_point_pixel_error": float(np.linalg.norm(mismatch, axis=1).max()),
            "mapping_candidate_axis_for_observed_yx": list(perm),
            "mapping_axis_signs": list(signs),
        })
    return min(results, key=lambda item: item["standardized_coordinate_rms"])


def seed_scan(source, engine, seeds):
    target_quantiles = np.sort(standardized(source), axis=0)
    best = []
    retained = 32
    for seed in range(seeds):
        candidates = candidate_clouds(seed, engine, len(source))
        error = best_axis_quantile_error(candidates, target_quantiles)
        for index in np.argsort(error)[:3]:
            score = float(error[index])
            proposal = (-score, seed, int(index))
            if len(best) < retained:
                heapq.heappush(best, proposal)
            elif proposal > best[0]:
                heapq.heapreplace(best, proposal)
    results = []
    for inverse_score, seed, index in sorted(best, reverse=True):
        candidate = candidate_clouds(seed, engine, len(source))[index]
        results.append({
            "seed": seed, "normal_stream_offset": NORMAL_OFFSETS[index % len(NORMAL_OFFSETS)],
            "layout": "point_major" if index < len(NORMAL_OFFSETS) else "axis_major",
            "standardized_marginal_quantile_rms": -inverse_score,
            **joint_alignment(candidate, source),
        })
    return {
        "best_marginal_candidates": results[:5],
        "best_joint_among_top_32_marginals": min(results, key=lambda item: item["standardized_coordinate_rms"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/lecture_count_seed/diagnostic.json")
    parser.add_argument("--seeds", type=int, default=10_000)
    parser.add_argument("--skip-torch", action="store_true")
    config = parser.parse_args()
    with np.load(config.coordinates) as archive:
        source, target = archive["source_yx_px"], archive["target_yx_px"]
        matches = np.stack([archive[f"{panel}_target_indices"] for panel in PANEL_OFFSETS])
    geometry = geometry_report(source, target, matches)
    print("Geometry completed.", flush=True)

    engines = ["PCG64", "RandomState"]
    if not config.skip_torch:
        import torch
        torch.set_num_threads(1)
        engines += ["torch_float32_contiguous", "torch_float32_separate", "torch_float64_contiguous"]
    scans = {}
    for engine in engines:
        scans[engine] = seed_scan(source, engine, config.seeds)
        print(engine, scans[engine]["best_joint_among_top_32_marginals"], flush=True)
    rng = np.random.default_rng(55709)
    control_index = len(NORMAL_OFFSETS) + NORMAL_OFFSETS.index(32)
    sample = candidate_clouds(147, "PCG64", len(source))[control_index][:, ::-1] * [-127, 151]
    sample += [502, 415]
    sample += rng.uniform(-0.2, 0.2, size=sample.shape)
    control = seed_scan(sample, "PCG64", 200)["best_joint_among_top_32_marginals"]
    if (control["seed"], control["normal_stream_offset"], control["layout"]) != (147, 32, "axis_major"):
        raise ValueError("The corrupted-point positive control did not recover its known seed.")
    write_json(config.output, {
        "coordinates_sha256": hashlib.sha256(config.coordinates.read_bytes()).hexdigest(),
        "geometry": geometry,
        "seed_search": {
            "seed_inclusive_bounds": [0, config.seeds - 1],
            "offset_grid": NORMAL_OFFSETS, "normal_offsets_including_partial_point": True,
            "layouts": ["point_major", "axis_major"],
            "conditional_top_three_per_seed_and_top_32_per_engine": True,
            "positive_control": control, "engines": scans,
        },
    })


if __name__ == "__main__":
    main()
