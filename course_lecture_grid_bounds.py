"""Certify the compatible uniform time grids for Lecture 11 Figure 2."""

import argparse
from pathlib import Path

import numpy as np

from flow import ROOT, write_json
from lecture_count_seed_diagnostic import DEFAULT_COORDS, distances_at, path_geometry
from lecture_figure_audit import PRINTED_COUNTS
from lecture_recipe_reconstruction import reconstruct


OUTPUT = ROOT / "results/overnight/lecture_count_seed/grid_bounds.json"
CUTOFF = 0.03
GRID_RULES = {
    "interior": "j/n for j=1,...,n-1. Both endpoints excluded.",
    "closed": "j/n for j=0,...,n. Both endpoints included.",
    "left": "j/n for j=0,...,n-1. Only t=0 included.",
    "midpoint": "(j+1/2)/n for j=0,...,n-1. Midpoints of the n equal intervals.",
}


def under_cutoff_intervals(start, velocity, closest_time):
    """Get the boundaries in [0,1] of each pair's strict distance sublevel set."""
    speed = np.linalg.norm(velocity, axis=-1)
    minimum = distances_at(start, velocity, closest_time)
    remaining = np.maximum(CUTOFF**2 - minimum**2, 0)
    half = np.divide(np.sqrt(remaining), speed, where=speed > 0, out=np.zeros_like(speed))
    low = np.clip(closest_time - half, 0, 1)
    high = np.clip(closest_time + half, 0, 1)
    stationary_inside = (speed == 0) & (minimum < CUTOFF)
    low[stationary_inside] = 0
    high[stationary_inside] = 1
    return low, high


def grid_times(n):
    return {
        "interior": np.arange(1, n) / n,
        "closed": np.arange(n + 1) / n,
        "left": np.arange(n) / n,
        "midpoint": (np.arange(n) + 0.5) / n,
    }


def direct_counts(start, velocity, times):
    displacement = start[..., None, :] + velocity[..., None, :] * times[:, None]
    squared_distance = np.sum(displacement**2, axis=-1)
    return np.any(squared_distance < CUTOFF**2, axis=-1).sum(axis=-1).tolist()


def verify(coordinates):
    reconstructed, source, target, matches = reconstruct(coordinates)
    start, velocity, closest = path_geometry(source, target, matches, aspect=1.0)
    continuous = np.sum(distances_at(start, velocity, np.clip(closest, 0, 1)) < CUTOFF, axis=-1).tolist()
    if continuous != reconstructed["continuous_near_counts"]:
        raise ValueError("Continuous counts differ from the regenerated recipe.")

    low, high = under_cutoff_intervals(start, velocity, closest)
    minibatch = reconstructed["panel_order"].index("minibatch")
    required_hits = PRINTED_COUNTS[minibatch] + 1
    lengths = high[minibatch] - low[minibatch]
    order = np.argsort(-lengths, kind="stable")
    witness = order[required_hits - 1]
    critical_length = float(lengths[witness])
    if critical_length <= 0:
        raise ValueError("The regenerated OT-16 paths do not certify a finite spacing bound.")
    first_impossible = int(np.floor(1 / critical_length)) + 1
    if not 1 / first_impossible < critical_length <= 1 / (first_impossible - 1):
        raise ValueError("The uniform-spacing certificate failed.")
    i, j = np.triu_indices(len(source), k=1)

    enumeration = []
    compatible = {name: [] for name in GRID_RULES}
    for n in range(1, first_impossible):
        counts = {name: direct_counts(start, velocity, times) for name, times in grid_times(n).items()}
        enumeration.append({"subdivisions": n, "counts": counts})
        for name, panel_counts in counts.items():
            if panel_counts == PRINTED_COUNTS:
                compatible[name].append(n)
    archived_interior = [row["subdivisions"] for row in reconstructed["matching_uniform_interior_grids"]]
    if compatible["interior"] != archived_interior:
        raise ValueError("Direct evaluation disagrees with the published interior grid computation.")

    return {
        "coordinate_archive_sha256": reconstructed["coordinate_archive_sha256"],
        "regenerated_seed": reconstructed["seed"],
        "panel_order": reconstructed["panel_order"],
        "distance_rule": "Count each unordered pair once if the same-time Euclidean distance is strictly below the cutoff.",
        "strict_cutoff": CUTOFF,
        "printed_counts": PRINTED_COUNTS,
        "continuous_minimization_counts": continuous,
        "endpoint_only_counts": {name: direct_counts(start, velocity, np.array([time]))
                                 for name, time in (("t0", 0), ("t1", 1))},
        "grid_rules": GRID_RULES,
        "spacing_certificate": {
            "panel": "minibatch",
            "interval_rank_descending": required_hits,
            "source_pair_indices_zero_based": [int(i[witness]), int(j[witness])],
            "interval_in_unit_time": [float(low[minibatch, witness]), float(high[minibatch, witness])],
            "interval_length": critical_length,
            "first_impossible_subdivision_count": first_impossible,
            "logic": "Each pair's below-cutoff set is an interval because squared separation is quadratic in time. "
                     "Any interval longer than 1/n contains a grid point strictly inside it under each listed rule. "
                     "At least 13 OT-16 pairs then qualify, exceeding the printed 12.",
        },
        "direct_enumeration_subdivision_range": [1, first_impossible - 1],
        "compatible_subdivisions": compatible,
        "compatible_interior_sample_counts": [n - 1 for n in compatible["interior"]],
        "direct_counts": enumeration,
        "scope": "The enumeration is exhaustive within the listed grid families for the regenerated point recipe "
                 "and the stated cutoff. Figure 2 shows endpoint markers and straight strokes. Its caption gives "
                 "the same-time condition and distance threshold. Several compatible rules remain.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, default=DEFAULT_COORDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    write_json(args.output, verify(args.coordinates))
