"""Digitize the pairing diagram in the course's Lecture 11 PDF, page 21."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


PANEL_OFFSETS = {"independent": 0.0, "minibatch": 1021.5, "full": 2043.0}
PRINTED_COSTS = [4.81, 0.99, 0.75]
PRINTED_COUNTS = [27, 12, 3]
# Two nearly occluded centers. Estimates use the visibly doubled marks and
# separate strokes into those marks in the other panels, without slide costs.
OCCLUDED_CENTERS_YX = {"source": [499.5, 404.5], "target": [517.5, 596.5]}


def extract_figure(pdf_path):
    import fitz  # PyMuPDF is only needed for PDF extraction.
    from PIL import Image

    with fitz.open(pdf_path) as document:
        entries = document[20].get_images(full=True)
        image_ref, mask_ref, *_ = next(im for im in entries if tuple(im[2:4]) == (3080, 1120))
        image = fitz.Pixmap(document, image_ref)
        alpha = fitz.Pixmap(document, mask_ref)
        rgb = np.frombuffer(image.samples, np.uint8).reshape(1120, 3080, 3).astype(np.float32)
        mask = np.frombuffer(alpha.samples, np.uint8).reshape(1120, 3080, 1) / 255.0
        rgba = Image.frombytes("RGBA", (3080, 1120), fitz.Pixmap(image, alpha).samples)
    standard = np.rint(rgb * mask + 255.0 * (1 - mask)).astype(np.int16)
    # The initial segmentation uses a conservative stroke core. Treating the
    # premultiplied raster as straight alpha emphasizes near-opaque pixels.
    canvas = Image.new("RGBA", rgba.size, "white")
    canvas.alpha_composite(rgba)
    conservative = np.asarray(canvas.convert("RGB"), dtype=np.int16)
    return conservative, standard, (image_ref, mask_ref)


def marker_fit(component, valid, physical_pixels, possible_centers, radius, minimum_gain):
    """Fit a union of fixed-radius disk masks on a half-pixel center grid."""
    disk_pixels = cdist(possible_centers, physical_pixels, metric="sqeuclidean") <= radius**2
    disk_pixels = disk_pixels.astype(np.float32)
    pixel_score = np.where(component, 1, -1).astype(np.float32) * valid
    picked = []

    def contribution(current):
        covered = disk_pixels[current].any(axis=0) if current else np.zeros(len(pixel_score), dtype=bool)
        return disk_pixels @ (pixel_score * ~covered)

    while len(picked) < 8:
        gains = contribution(picked)
        best = int(np.argmax(gains))
        if gains[best] < minimum_gain:
            break
        picked.append(best)
        for _ in range(3):
            old = picked.copy()
            for index in range(len(picked)):
                alternatives = contribution(picked[:index] + picked[index + 1:])
                picked[index] = int(np.argmax(alternatives))
            if picked == old:
                break
    return possible_centers[picked]


def pixel_grid(y_start, y_stop, x_start, x_stop, step=1):
    y, x = np.meshgrid(np.arange(y_start, y_stop, step), np.arange(x_start, x_stop, step), indexing="ij")
    return np.column_stack((y.ravel(), x.ravel()))


def find_markers(image):
    """Find center locations in the least-overplotted, full-OT panel."""
    rgb = image[:, 2043:3043]
    luminance = rgb.mean(axis=-1)
    targets = luminance < 80
    sources = (luminance > 105) & (luminance < 157) & (rgb[:, :, 2] - rgb[:, :, 0] < 17)
    output = {}
    for name, mask, radius, min_gain in (("source", sources, 7.54, 24), ("target", targets, 7.52, 10)):
        mask[:130] = False
        mask[870:] = False
        labels, _ = ndimage.label(mask)
        sizes = np.bincount(labels.ravel())
        centers = []
        for index, (y, x) in enumerate(ndimage.find_objects(labels), start=1):
            if sizes[index] < 35:
                continue
            pixels = pixel_grid(y.start - 4, y.stop + 4, x.start - 4, x.stop + 4)
            candidate = pixel_grid(y.start - 2, y.stop + 2, x.start - 2, x.stop + 2, step=0.5)
            coords = tuple(pixels.T)
            valid = ~targets[coords] if name == "source" else np.ones(len(pixels), dtype=bool)
            fitted = marker_fit(labels[coords] == index, valid, pixels, candidate, radius, min_gain)
            centers.extend(fitted)
        assert len(centers) == 63, (name, len(centers))
        output[name] = np.vstack((centers, OCCLUDED_CENTERS_YX[name]))
    return output["source"], output["target"]


def match_strokes(image, offsets, source, target):
    """Read drawn pairings one-to-one from their blue straight-line strokes."""
    lengths = cdist(source, target)
    time = np.linspace(0, 1, 512)
    paths = source[:, None, None, :] * (1 - time[None, None, :, None]) + (
        target[None, :, None, :] * time[None, None, :, None]
    )
    # Pixels within marker disks carry little line-direction evidence.
    disks = np.zeros((1120, 1000), dtype=bool)
    for y, x in np.vstack((source, target)):
        yi, xi = round(y), round(x)
        grid_y, grid_x = np.ogrid[yi - 11:yi + 12, xi - 11:xi + 12]
        disks[yi - 11:yi + 12, xi - 11:xi + 12] |= (grid_y - y)**2 + (grid_x - x)**2 <= 10.5**2
    row, col = np.rint(paths).astype(int).transpose(3, 0, 1, 2)
    eligible = ~disks[row, col]
    counts = eligible.sum(axis=-1)
    weight = np.minimum(1, counts * (lengths + 1) / 512 / 8)
    assignments = {}
    for name, offset in offsets.items():
        start = int(offset)
        rgb = image[:, start:start + 1000]
        stroke = (rgb[:, :, 0] < 210) & (rgb[:, :, 2] - rgb[:, :, 0] >= 14)
        distance = ndimage.distance_transform_edt(~stroke)
        columns = np.rint(paths[:, :, :, 1] + offset - start).astype(int)
        dist = distance[row, columns]
        support = (np.exp(-dist**2 / 8) * eligible).sum(axis=-1) / np.maximum(1, counts)
        # Weak tie-breaking for very short, entirely occluded line segments.
        scores = support * weight + (1 - weight) * 0.91
        rows, match = linear_sum_assignment(-scores + 0.0001 * lengths)
        assignments[name] = (match, scores[rows, match])
    return assignments


def squared_costs(source, target, matches, xy_aspect=1.0):
    return np.array([
        np.mean(np.sum(((target[match] - source) * [1.0, xy_aspect])**2, axis=-1))
        for match in matches
    ])


def relative_costs(cost):
    return {
        "minibatch_over_independent": float(cost[1] / cost[0]),
        "full_over_independent": float(cost[2] / cost[0]),
        "share_of_full_cost_reduction": float((cost[0] - cost[1]) / (cost[0] - cost[2])),
    }


def separation(source, paired, grid=None):
    row, col = np.triu_indices(len(source), k=1)
    start = source[row] - source[col]
    change = paired[row] - paired[col] - start
    if grid is None:
        norm = np.sum(change**2, axis=1)
        closest = np.divide(-np.sum(start * change, axis=1), norm, where=norm > 0, out=np.zeros_like(norm))
        return np.linalg.norm(start + change * np.clip(closest, 0, 1)[:, None], axis=1)
    times = np.linspace(0, 1, grid)
    paths = start[:, None, :] + change[:, None, :] * times[None, :, None]
    return np.linalg.norm(paths, axis=2).min(axis=1)


def near_meeting_sensitivity(source, target, matches, pixel_cutoff):
    paired = [target[match] for match in matches]
    distances = [separation(source, endpoints) for endpoints in paired]
    continuous = [{
        "pixel_cutoff": float(pixel_cutoff + offset),
        "counts": [int(np.count_nonzero(dist < pixel_cutoff + offset)) for dist in distances],
    } for offset in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    grids = [{
        "time_points_including_endpoints": grid,
        "counts": [int(np.count_nonzero(separation(source, endpoints, grid) < pixel_cutoff))
                   for endpoints in paired],
    } for grid in (11, 21, 31, 41, 51, 81, 101, 201)]
    return {"continuous_threshold_sweep": continuous, "uniform_time_grid_sweep": grids}


def marker_position_sensitivity(source, target, matches):
    rng = np.random.default_rng(11021)
    shares, counts = [], []
    for _ in range(256):
        src = source + rng.uniform(-0.5, 0.5, source.shape)
        dst = target + rng.uniform(-0.5, 0.5, target.shape)
        cost = squared_costs(src, dst, matches)
        shares.append(relative_costs(cost)["share_of_full_cost_reduction"])
        cutoff = 0.03 * np.sqrt(cost[2] / PRINTED_COSTS[2])
        counts.append([int(np.count_nonzero(separation(src, dst[match]) < cutoff)) for match in matches])
    return {
        "assumption": "256 independent uniform perturbations of +/-0.5 pixel in both axes per marker, fixed matching",
        "share_p05_p50_p95": np.percentile(shares, [5, 50, 95]).tolist(),
        "continuous_counts_p05_p50_p95": np.percentile(counts, [5, 50, 95], axis=0).tolist(),
    }


def audit(pdf_path, output):
    image, standard, (image_ref, mask_ref) = extract_figure(pdf_path)
    source, target = find_markers(image)
    assignment = match_strokes(image, PANEL_OFFSETS, source, target)
    matches, scores = zip(*assignment.values(), strict=True)
    costs = squared_costs(source, target, matches)
    pixel_scale = np.sqrt(costs[2] / PRINTED_COSTS[2])
    cost_matrix = cdist(source, target, metric="sqeuclidean")
    row, optimal = linear_sum_assignment(cost_matrix)
    alt_source, alt_target = find_markers(standard)
    alt_assignment = match_strokes(standard, PANEL_OFFSETS, alt_source, alt_target)
    alt_matches = [match for match, _ in alt_assignment.values()]
    alt_costs = squared_costs(alt_source, alt_target, alt_matches)
    with pdf_path.open("rb") as original:
        digest = hashlib.file_digest(original, "sha256").hexdigest()
    result = {
        "source_lecture_pdf": pdf_path.name,
        "source_sha256": digest,
        "pdf_page_one_based": 21,
        "image_xref": image_ref,
        "alpha_mask_xref": mask_ref,
        "image_width_height_px": [3080, 1120],
        "panel_order": list(PANEL_OFFSETS),
        "panel_x_offsets_px": PANEL_OFFSETS,
        "marker_count_per_class": len(source),
        "manually_resolved_occlusions_yx": OCCLUDED_CENTERS_YX,
        "minimum_line_match_scores": [float(score.min()) for score in scores],
        "mean_line_match_scores": [float(score.mean()) for score in scores],
        "full_panel_edges_also_selected_by_pixel_ot": int(np.count_nonzero(matches[2] == optimal)),
        "pixel_ot_cost": float(cost_matrix[row, optimal].mean()),
        "mean_squared_pixel_costs": costs.tolist(),
        "printed_costs": PRINTED_COSTS,
        "printed_near_meetings": PRINTED_COUNTS,
        "relative_costs_from_raster": relative_costs(costs),
        "relative_costs_from_printed_labels": relative_costs(PRINTED_COSTS),
        "opacity_sensitivity": {
            "conservative_core_relative_costs": relative_costs(costs),
            "standard_composite_relative_costs": relative_costs(alt_costs),
        },
        "aspect_sensitivity": {
            str(aspect): relative_costs(squared_costs(source, target, matches, aspect))
            for aspect in (0.9, 0.95, 1.0, 1.05, 1.1)
        },
        "calibrated_px_per_unit": float(pixel_scale),
        "calibrated_mean_squared_costs": (costs / pixel_scale**2).tolist(),
        "calibration_note": "Calibration uses only the printed full-OT cost of 0.75; the anchor is not an independent test.",
        "near_meetings_sensitivity": near_meeting_sensitivity(source, target, matches, 0.03 * pixel_scale),
        "marker_position_sensitivity": marker_position_sensitivity(source, target, matches),
        "limitations": (
            "Raster reconstruction assumes shared isotropic scale (the underlying source coordinates, seed and "
            "axis aspect are unavailable). Stroke correspondence and occluded markers remain approximate. "
            "Threshold and time-grid sweeps are descriptive sensitivity checks, not independent fits to slide counts."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lecture_figure_audit.json").open("w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    np.savez_compressed(output / "lecture_figure_coordinates.npz", source_yx_px=source, target_yx_px=target,
                        **{f"{label}_target_indices": match for label, match in zip(PANEL_OFFSETS, matches, strict=True)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lecture_pdf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reproduction/overnight/lecture_figure"))
    options = parser.parse_args()
    audit(options.lecture_pdf, options.output)
