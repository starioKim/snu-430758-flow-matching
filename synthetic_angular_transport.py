"""Fit train-only ordered support quantile transport on frozen thin-moon fields."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from flow import ROOT, config_hash, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from regimes import regime_configs, target_distance, target_sampler
from synthetic_endpoint_bridge import file_digest, frozen_json
from synthetic_width_repair import AUDIT_SEEDS, REGIME, SOLVERS, SURROGATE_ROOT, WidthProfile, sector_mass
from train import Velocity, solve


CALIBRATION_POINTS = 16384
REAL_SEED, START_SEED, AUDIT_SEED = 2190371, 2190383, 2190409
CLOUDS, POINTS = 12, 2048
BOOTSTRAP_SEED, DRAWS = 2190413, 10000
METHODS = ("identity", "within_chain", "global")
GATES = {"cut_edge_ratio": 1.25, "min_patches": 4, "max_turn_degrees": 90,
         "real_polyline_to_bank_rms": 2.0, "min_points_per_chain": 256, "max_coordinate_atom": 0.10}


class GateFailure(ValueError):
    def __init__(self, message, observed):
        super().__init__(message)
        self.observed = observed


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def ordered_paths(profile):
    lock = read_config(SURROGATE_ROOT / "fit_lock.json")["regimes"][REGIME]
    cells = lock["by_k"][str(lock["selected_k"])]["cells"]
    patches = np.split(profile.nodes.numpy().astype(np.float64), np.cumsum([row["points"] for row in cells])[:-1])
    centers = np.stack([patch.mean(0) for patch in patches])
    edges = minimum_spanning_tree(cdist(centers, centers)).tocoo()
    order = np.argsort(edges.data)
    cut = int(order[-1])
    ratio = float(edges.data[cut] / edges.data[order[-2]])
    receipt = {"cut_over_next_edge": ratio, "cut_edge": [int(edges.row[cut]), int(edges.col[cut])],
               "cut_edge_length": float(edges.data[cut]), "centers_sha256": digest(centers)}
    if len(edges.data) != len(centers) - 1 or ratio < GATES["cut_edge_ratio"]:
        raise GateFailure("Patch centers do not have a well-separated MST cut.", receipt)
    neighbors = [[] for _ in centers]
    for i in order[:-1]:
        u, v = edges.row[i], edges.col[i]
        neighbors[u].append(v)
        neighbors[v].append(u)
    if max(map(len, neighbors)) > 2:
        raise GateFailure("The MST cut leaves a branching patch graph.", {**receipt, "degrees": list(map(len, neighbors))})
    chains, visited = [], set()
    endpoints = sorted((i for i, adjacent in enumerate(neighbors) if len(adjacent) <= 1),
                       key=lambda i: tuple(centers[i]))
    for start in endpoints:
        if start in visited:
            continue
        chain, current = [], start
        while current not in visited:
            chain.append(current)
            visited.add(current)
            available = [node for node in neighbors[current] if node not in visited]
            if not available:
                break
            current = available[0]
        chains.append(chain)
    receipt["chains"] = [[int(i) for i in chain] for chain in chains]
    if len(chains) != 2 or len(visited) != len(centers) or min(map(len, chains)) < GATES["min_patches"]:
        raise GateFailure("The cut does not give two sufficiently long ordered chains.", receipt)

    def exterior(outer, inner):
        vectors = patches[outer] - centers[outer]
        return patches[outer][np.argmax(vectors @ (centers[outer] - centers[inner]))]

    paths = [np.vstack([exterior(chain[0], chain[1]), centers[chain], exterior(chain[-1], chain[-2])])
             for chain in chains]
    paths = [path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12]] for path in paths]
    turns = []
    for path in paths:
        directions = np.diff(path, axis=0)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        turns.append(float(np.rad2deg(np.arccos(np.clip(np.sum(directions[:-1] * directions[1:], axis=1), -1, 1))).max()))
    receipt["max_turn_degrees"] = turns
    if max(turns) > GATES["max_turn_degrees"]:
        raise GateFailure("An ordered chain turns too sharply for a stable normal frame.", receipt)
    return paths, receipt


class Support:
    def __init__(self, paths):
        lengths = [np.linalg.norm(np.diff(path, axis=0), axis=1) for path in paths]
        self.bases = [np.r_[0, np.cumsum(value)] for value in lengths]
        self.offsets = np.r_[0, np.cumsum([len(value) for value in lengths])]
        self.start = np.concatenate([path[:-1] for path in paths])
        self.length = np.concatenate(lengths)
        self.unit = np.concatenate([np.diff(path, axis=0) / length[:, None]
                                    for path, length in zip(paths, lengths, strict=True)])
        self.which = np.repeat(np.arange(len(paths)), np.diff(self.offsets))
        self.arc_start = np.concatenate([base[:-1] for base in self.bases])

    def encode(self, points):
        displacement = points[:, None, :] - self.start
        progress = np.clip(np.einsum("nsi,si->ns", displacement, self.unit), 0, self.length)
        residue = displacement - progress[..., None] * self.unit
        segment = np.argmin(np.sum(residue**2, axis=-1), axis=1)
        row = np.arange(len(points))
        residual = residue[row, segment]
        chain = self.which[segment]
        coordinate = self.arc_start[segment] + progress[row, segment]
        # An interior knot has two adjacent frames. Use the same side in encode and decode.
        unit = self.unit[self.segments_at(chain, coordinate)]
        tangent = np.sum(residual * unit, axis=1)
        normal = unit[:, 0] * residual[:, 1] - unit[:, 1] * residual[:, 0]
        return chain, coordinate, tangent, normal

    def segments_at(self, chain, coordinate):
        segment = np.empty(len(chain), dtype=np.intp)
        for k, grid in enumerate(self.bases):
            members = chain == k
            index = np.searchsorted(grid[1:], coordinate[members], side="right").clip(0, len(grid) - 2)
            segment[members] = self.offsets[k] + index
        return segment

    def decode(self, chain, coordinate, tangent, normal):
        segment = self.segments_at(chain, coordinate)
        unit = self.unit[segment]
        perpendicular = np.column_stack((-unit[:, 1], unit[:, 0]))
        along = coordinate - self.arc_start[segment] + tangent
        return self.start[segment] + along[:, None] * unit + normal[:, None] * perpendicular


def empirical(chain, values, label):
    rows, counts, atoms = [], [], []
    for k in range(2):
        sample = np.sort(values[chain == k])
        counts.append(len(sample))
        if len(sample) < GATES["min_points_per_chain"]:
            raise GateFailure(f"{label} calibration has too few points on chain {k}.", {"counts": counts})
        coordinates, first, repeats = np.unique(sample, return_index=True, return_counts=True)
        atoms.append(float(repeats.max() / len(sample)))
        midranks = (first + repeats / 2) / len(sample)
        rows.append((coordinates, midranks))
    if max(atoms) > GATES["max_coordinate_atom"]:
        raise GateFailure(f"{label} calibration puts too much tied mass at one coordinate.",
                          {"max_atoms": atoms, "counts": counts})
    return rows, np.asarray(counts) / sum(counts), {"counts": counts, "max_atoms": atoms}


def correct(points, support, source, target, method):
    chain, position, parallel, normal = support.encode(points)
    source_tables, source_mass, _ = source
    target_tables, target_mass, _ = target
    quantiles = np.empty(len(points))
    for k, (coordinates, ranks) in enumerate(source_tables):
        members = chain == k
        quantiles[members] = np.interp(position[members], coordinates, ranks)
    destination = chain.copy()
    if method == "global":
        full = np.where(chain == 0, 0, source_mass[0]) + source_mass[chain] * quantiles
        destination = (full >= target_mass[0]).astype(np.intp)
        quantiles = (full - np.where(destination == 0, 0, target_mass[0])) / target_mass[destination]
    for k, (coordinates, ranks) in enumerate(target_tables):
        members = destination == k
        position[members] = np.interp(quantiles[members], ranks, coordinates)
    corrected = support.decode(destination, position, parallel, normal)
    return corrected, destination != chain, destination


def audit_clouds(settings):
    starts, target = [], []
    draw = target_sampler(settings["target_kind"])
    for cloud in range(CLOUDS):
        noise, real = np.random.SeedSequence([AUDIT_SEED, cloud]).spawn(2)
        starts.append(np.random.default_rng(noise).standard_normal((POINTS, 2), dtype=np.float32))
        target.append(draw(np.random.default_rng(real), POINTS, settings["data_noise"]))
    return np.stack(starts), np.stack(target)


def reference_scores(real, settings, directions):
    distance = np.stack([target_distance(cloud, settings["target_kind"]) for cloud in real])
    return np.sort(real @ directions, axis=1), np.sort(distance, axis=1), sector_mass(real, settings)


def measures(points, reference, settings, directions):
    projection, distance, mass = reference
    samples = points.reshape(CLOUDS, POINTS, 2)
    radii = np.stack([target_distance(cloud, settings["target_kind"]) for cloud in samples])
    sw2 = np.sqrt(np.mean((np.sort(samples @ directions, axis=1) - projection)**2, axis=(1, 2)))
    width = np.mean(np.abs(np.sort(radii, axis=1) - distance), axis=1)
    angular = 0.5 * np.abs(sector_mass(samples, settings) - mass).sum(axis=1)
    return {"sw2": sw2, "width_w1": width, "width_w1_sigma": width / settings["data_noise"], "angular_mass_tv": angular}


def median_timings(field, initial, points, solver, support, source, target):
    candidate = {"teacher": lambda: solve(field, initial, *solver),
                 **{method: lambda method=method: correct(points, support, source, target, method)
                    for method in METHODS[1:]}}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    data = {name: [] for name in candidate}
    for cycle in range(9):
        for name in rng.permutation(tuple(candidate)):
            began = perf_counter()
            candidate[name]()
            if cycle >= 2:
                data[name].append(1000 * (perf_counter() - began))
    return {name: float(np.median(values)) for name, values in data.items()}


def load_fields(args, receipt, config, profile):
    fields, hashes = {}, {}
    fits = receipt["audit"]["fits"]["width"]
    if tuple(item["identity"]["seed"] for item in fits) != AUDIT_SEEDS:
        raise ValueError("The width audit does not use the original five frozen fit seeds.")
    settings = config["experiment"]
    for item in fits:
        checkpoint = args.width_work / item["checkpoint"]
        identity = item["identity"]
        seed = identity["seed"]
        if (file_digest(checkpoint) != item["checkpoint_sha256"] or identity["group"] != 16
                or identity["config_sha256"] != config_hash(config) or identity["support"] != profile.receipt
                or identity["updates"] != settings["updates"] or identity["objective"] != "global"
                or identity["width_strength"] != receipt["strength_lock"]["selected_strength"]):
            raise ValueError(f"Checkpoint does not replay the original width fit at seed {seed}.")
        field = Velocity(settings["width"], settings["depth"]).eval()
        field.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        fields[seed], hashes[seed] = field, item["checkpoint_sha256"]
    return fields, hashes


def calibration(args, paths, profile, fields, settings, graph):
    support = Support(paths)
    real = target_sampler(settings["target_kind"])(np.random.default_rng(REAL_SEED), CALIBRATION_POINTS,
                                                    settings["data_noise"])
    chain, position, tangent, normal = support.encode(real)
    identity_error = float(np.abs(support.decode(chain, position, tangent, normal) - real).max())
    polyline_rms = float(np.sqrt(np.mean(tangent**2 + normal**2)))
    bank_rms = float(np.sqrt(np.mean(profile.distance(real)**2)))
    real_ratio = polyline_rms / bank_rms
    required = {**graph, "identity_reconstruction_max_abs": identity_error,
                "real_training_polyline_rms": polyline_rms, "real_training_bank_rms": bank_rms,
                "real_training_rms_ratio": real_ratio}
    frozen_json(args.work / "chain_diagnostics.json", required)
    if real_ratio > GATES["real_polyline_to_bank_rms"] or identity_error > 1e-10:
        raise GateFailure("The ordered support fails the real-training reconstruction gate.", required)
    target = empirical(chain, position, "Target")
    starts = np.random.default_rng(START_SEED).standard_normal((CALIBRATION_POINTS, 2), dtype=np.float32)
    sources, locked = {}, {}
    for name, solver in SOLVERS.items():
        sources[name], locked[name] = {}, {}
        for seed, field in fields.items():
            proposals = solve(field, torch.from_numpy(starts), *solver)
            coordinates = support.encode(proposals)
            try:
                fitted = empirical(*coordinates[:2], f"{name}/{seed}")
            except GateFailure as failure:
                locked[name][str(seed)] = {"fail": str(failure), **failure.observed}
                continue
            _, mass, evidence = fitted
            path = args.work / "maps" / f"{name}-{seed}.npz"
            arrays = {f"{label}_{column}_{k}": values for label, entry in (("source", fitted), ("target", target))
                      for k, table in enumerate(entry[0]) for column, values in zip(("coordinates", "midranks"), table)}
            write_arrays(path, **arrays, source_mass=mass, target_mass=target[1], path0=paths[0], path1=paths[1])
            sources[name][seed] = fitted
            locked[name][str(seed)] = {**evidence, "proposal_sha256": digest(proposals), "map_sha256": file_digest(path)}
    enabled = [name for name in SOLVERS if len(sources[name]) == len(fields)]
    frozen_json(args.work / "calibration_lock.json", {
        "enabled_solvers": enabled, "map_receipts": locked, "geometry": required,
        "training_target": {**target[2], "points_sha256": digest(real)}, "generated_starts_sha256": digest(starts),
    })
    return support, sources, target, enabled


def evaluate(args, fields, settings, support, sources, target, enabled):
    starts, real = audit_clouds(settings)
    write_arrays(args.work / "audit_inputs.npz", starts=starts, real=real)
    theta = np.arange(settings["projection_count"]) * np.pi / settings["projection_count"]
    directions = np.stack((np.cos(theta), np.sin(theta)))
    reference = reference_scores(real, settings, directions)
    boot = bootstrap_weights(len(fields), CLOUDS, DRAWS, np.random.default_rng(BOOTSTRAP_SEED))
    results = {}
    all_starts = torch.from_numpy(starts.reshape(-1, 2))
    for name in enabled:
        recipe = SOLVERS[name]
        scores = {method: [] for method in METHODS}
        timing = {}
        for seed, field in fields.items():
            original = solve(field, all_starts, *recipe)
            baseline_chain = support.encode(original)[0]
            source = sources[name][seed]
            timing[seed] = median_timings(field, all_starts[:POINTS], original[:POINTS], recipe, support, source, target)
            for method in METHODS:
                changed = np.zeros(len(original), dtype=bool)
                destination = baseline_chain
                values = original
                if method != "identity":
                    values, changed, destination = correct(original, support, source, target, method)
                metrics = measures(values, reference, settings, directions)
                metrics["chain_reassignment_rate"] = changed.reshape(CLOUDS, POINTS).mean(1)
                metrics["routed_chain_one_mass"] = (destination == 1).reshape(CLOUDS, POINTS).mean(1)
                metrics["decoded_nearest_chain_one_mass"] = (support.encode(values)[0] == 1).reshape(CLOUDS, POINTS).mean(1)
                scores[method].append(metrics)
        matrix = {method: {metric: np.stack([row[metric] for row in rows]) for metric in rows[0]}
                  for method, rows in scores.items()}
        results[name] = {
            "means": {method: {metric: summarize(values, boot) for metric, values in row.items()}
                      for method, row in matrix.items()},
            "paired_minus_identity": {
                method: {metric: summarize(values - matrix["identity"][metric], boot) for metric, values in matrix[method].items()}
                for method in METHODS[1:]
            },
            "timing_ms_for_2048": {"by_seed": timing,
                                  "median_seed_ms": {key: float(np.median([row[key] for row in timing.values()]))
                                                     for key in next(iter(timing.values()))}},
        }
    return results


def run(args):
    config = dict(regime_configs(ROOT / "regimes_config.json"))[REGIME]
    receipt = read_config(args.width_receipt)
    profile = WidthProfile(config)
    design = {
        "source_sha256": file_digest(args.width_receipt), "script_sha256": file_digest(Path(__file__)),
        "fit_seeds": list(AUDIT_SEEDS), "target_calibration_seed": REAL_SEED, "proposal_calibration_seed": START_SEED,
        "calibration_points": CALIBRATION_POINTS, "audit_seed": AUDIT_SEED, "audit_clouds": CLOUDS,
        "audit_points": POINTS, "methods": list(METHODS), "gates": GATES, "primary": "midpoint_2 angular_mass_tv",
        "chart": "Largest MST edge cut, two ordered chains of patch means extended by their terminal patch nodes.",
        "variants": "Within-chain empirical quantiles preserve assigned component mass, global empirical quantiles "
                    "map across component CDF blocks. Both rotate the entire nearest-polyline residual.",
        "audit_metrics": "SW2, true support-radius W1 (also divided by sigma), and 4 equal-angle bins per arc.",
        "timing": "Warmed interleaved correction-only CPU times from fixed endpoints, teacher-only times separately.",
        "bootstrap_draws": DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
    }
    frozen_json(args.work / "design.json", design)
    fields, hashes = load_fields(args, receipt, config, profile)
    settings = config["experiment"]
    try:
        paths, graph = ordered_paths(profile)
        support, sources, target, enabled = calibration(args, paths, profile, fields, settings, graph)
        if "midpoint_2" not in enabled:
            raise GateFailure("The primary solver failed its frozen calibration gate.",
                              read_config(args.work / "calibration_lock.json"))
    except GateFailure as failure:
        write_json(args.output, {"status": "rejected_before_audit", "design": design, "reason": str(failure),
                                 "observed": failure.observed, "checkpoint_sha256_by_seed": hashes})
        print(f"Stopped before test cloud generation. {failure}", flush=True)
        return
    results = evaluate(args, fields, settings, support, sources, target, enabled)
    write_json(args.output, {
        "status": "audited", "design": design, "checkpoint_sha256_by_seed": hashes,
        "calibration_lock_sha256": file_digest(args.work / "calibration_lock.json"),
        "audit_inputs_sha256": file_digest(args.work / "audit_inputs.npz"),
        "calibration": read_config(args.work / "calibration_lock.json"), "results": results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width-receipt", type=Path, default=ROOT / "results/overnight/synthetic_width_repair.json")
    parser.add_argument("--width-work", type=Path, default=ROOT / "reproduction/overnight/synthetic_width_repair")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/overnight/synthetic_angular_transport.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        run(args)
