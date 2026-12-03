"""Reaudit the Euler–midpoint width reversal with a support fitted on training data."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from flow import ROOT, read_config, write_json
from overnight_evaluation import bootstrap_weights, summarize, write_arrays
from quadratic_chart_audit import array_sha, fitted_charts, software_receipt
from regimes import target_sampler


OVERNIGHT = ROOT / "overnight"
OUTPUT = ROOT / "results/overnight/surrogate_support"
COHORTS = ("discovery", "confirmation", "fresh20")
REGIMES = ("moons_002", "moons_012", "ring8_002", "ring8_012")
FRESH_REGIMES = ("moons_002", "ring8_002")
SOLVERS = ("euler_4", "midpoint_4")
GROUP = 16
K_GRID = (2, 4, 8, 16, 32)
KMEANS_RESTARTS = 5
TRAIN_POINTS = 8192
VALIDATION_POINTS = 4096
FIT_SEED = 803917
ANISOTROPY_GATE = 4.0
TANGENT_QUANTILES = (0.01, 0.99)
MAX_NODE_ERROR = 2e-4
BOOTSTRAP_SEED = 273901
BOOTSTRAP_DRAWS = 10000


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    return {
        "cohorts": {"discovery": list(REGIMES), "confirmation": list(REGIMES), "fresh20": list(FRESH_REGIMES)},
        "primary": "Fresh20 thin moons at OT-16, midpoint4 minus Euler4 surrogate local W1 and its paired interval.",
        "direction": "Positive midpoint-minus-Euler means midpoint has larger width error.",
        "nfe": 4, "ot_group": GROUP, "solvers": list(SOLVERS),
        "training": {"points": TRAIN_POINTS, "k_validation_points": VALIDATION_POINTS,
                     "seed_sequence": [FIT_SEED, "regime ordinal", "0 fit, 1 K validation"],
                     "fit_separate_from_solver_training_and_all_audit_draws": True},
        "fit": {"k_grid": list(K_GRID), "kmeans_restarts": KMEANS_RESTARTS,
                "k_rule": "Maximum exact validation log density under a one-quadratic normal mixture. "
                          "Ties choose smaller K.",
                "chart_gate": "Trace-ridged empirical PCA tangent variance divided by normal variance",
                "chart_gate_at_least": ANISOTROPY_GATE, "bounded_tangent_quantiles": list(TANGENT_QUANTILES),
                "non_chart_cell": "K-means training cell centroid"},
        "sensitivity": {"fixed_k": [8, 32], "cohort": "fresh20"},
        "distance": "Nearest point in a deterministic KD-tree bank. Charts are sampled over their bounded "
                    "tangent coordinate. Node count uses a derivative bound to certify the nearest-node error.",
        "maximum_node_distance_error": MAX_NODE_ERROR,
        "width_score": "Raw-coordinate W1 between each solver and independent target distances measured "
                       "against the same frozen support. True sigma is available only in the oracle comparison.",
        "uncertainty": "Crossed paired resampling of model seeds and audit clouds, conditional on the frozen "
                       "support and archived sampling recipe. Intervals are pointwise.",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
    }


def fit_support_bank(points, labels, affine, quadratic):
    nodes, cells = [], []
    for cell, center in enumerate(affine.centers):
        axes = affine.axes[cell]
        st = affine.tangent_scale[cell]
        anisotropy = (st / affine.normal_scale[cell])**2
        if anisotropy >= ANISOTROPY_GATE:
            tangent = (points[labels == cell] - center) @ axes[:, 0] / st
            low, high = np.quantile(tangent, TANGENT_QUANTILES)
            a, b, c = quadratic.curve[cell]
            max_speed = np.hypot(st, max(abs(b + 2 * c * low), abs(b + 2 * c * high)))
            segments = max(1, int(np.ceil((high - low) * max_speed / (2 * MAX_NODE_ERROR))))
            u = np.linspace(low, high, segments + 1)
            normal = a + b * u + c * (u**2 - 1)
            back = center + np.column_stack((st * u, normal)) @ axes.T
            max_error = (high - low) * max_speed / (2 * segments)
            cells.append({"type": "quadratic", "anisotropy": float(anisotropy), "points": len(back),
                          "u_bounds": [float(low), float(high)], "max_discretization_error": float(max_error)})
        else:
            back = center[None, :]
            cells.append({"type": "point", "anisotropy": float(anisotropy), "points": 1,
                          "max_discretization_error": 0.0})
        nodes.append(back)
    return np.concatenate(nodes), cells


def lock_fits(output, discovery_root):
    path = output / "fit_lock.json"
    if path.is_file():
        locked = read_config(path)
        if locked["protocol"] != protocol():
            raise ValueError("Use a new output folder for a different surrogate protocol.")
        for name, receipt in locked["regimes"].items():
            if file_sha(output / "banks" / f"{name}.npz") != receipt["banks_sha256"]:
                raise ValueError(f"Frozen support nodes changed for {name}.")
        return

    manifest = read_config(discovery_root / "index.json")
    regimes = {item["name"]: item for item in manifest["regimes"]}
    receipts = {}
    for ordinal, name in enumerate(REGIMES):
        started = perf_counter()
        regime = regimes[name]
        sample = target_sampler(regime["target_kind"])
        train = sample(np.random.default_rng([FIT_SEED, ordinal, 0]), TRAIN_POINTS, regime["sigma"])
        validation = sample(np.random.default_rng([FIT_SEED, ordinal, 1]), VALIDATION_POINTS, regime["sigma"])
        bank, detail, density = {}, {}, {}
        for k in K_GRID:
            labels = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=FIT_SEED).fit_predict(train)
            charts, _, _ = fitted_charts(train, labels, k)
            density[k] = float(charts["quadratic"].log_density(validation).mean())
            bank[f"k{k}"], cells = fit_support_bank(train, labels, charts["affine"], charts["quadratic"])
            detail[k] = {"cells": cells, "quadratic_cells": sum(cell["type"] == "quadratic" for cell in cells),
                         "kdtree_nodes": len(bank[f"k{k}"]),
                         "max_discretization_error": max(cell["max_discretization_error"] for cell in cells)}
        chosen = max(K_GRID, key=lambda k: (density[k], -k))
        bank_path = output / "banks" / f"{name}.npz"
        write_arrays(bank_path, **bank)
        receipts[name] = {"selected_k": chosen, "by_k": detail, "validation_mean_log_density": density,
                          "training_points_sha256": array_sha(train), "validation_points_sha256": array_sha(validation),
                          "banks_sha256": file_sha(bank_path), "fit_seconds": perf_counter() - started,
                          "training_config_hash": regime["training_config_hash"]}
    write_json(path, {"protocol": protocol(), "regimes": receipts, "software": software_receipt(),
                      "fit_locked_without_opening_endpoint_or_target_archives": True})


def sources(cohort, args):
    canonical = {"discovery": args.discovery, "confirmation": args.confirmation, "fresh20": args.fresh20}[cohort]
    methods = args.discovery_replay if cohort == "discovery" and args.discovery_replay else canonical / "methods"
    listed = FRESH_REGIMES if cohort == "fresh20" else REGIMES
    index = read_config(canonical / "index.json")
    regimes = [r for r in index["regimes"] if r["name"] in listed]
    if [r["name"] for r in regimes] != list(listed):
        raise ValueError(f"Missing or misordered regime metadata for {cohort}.")
    count = 20 if cohort == "fresh20" else 5
    if any(len(set(r["training_seeds"])) != count or len(r["training_seeds"]) != count for r in regimes):
        raise ValueError(f"The declared {cohort} comparison requires {count} distinct teacher seeds per regime.")
    return canonical, methods, index, regimes


def load_clouds(canonical, regime, index):
    name = regime["name"]
    start_path = canonical / "data" / name / "starts.npz"
    target_path = canonical / "evaluation_targets" / name / "targets.npz"
    with np.load(start_path, allow_pickle=False) as arrays:
        starts = arrays["audit"]
    with np.load(target_path, allow_pickle=False) as arrays:
        targets, directions = arrays["audit"], arrays["directions"]
    shape = (index["cloud_counts"]["audit"], index["points_per_cloud"], 2)
    if starts.shape != shape or targets.shape != shape or directions.shape != (2, regime["projections"]):
        raise ValueError(f"Mismatching canonical cloud dimensions for {name}.")
    return targets, directions, {"shape": list(shape), "start_archive_sha256": file_sha(start_path),
                                 "target_archive_sha256": file_sha(target_path),
                                 "audit_start_array_sha256": array_sha(starts),
                                 "audit_target_array_sha256": array_sha(targets)}


def read_endpoints(canonical, methods, regime, seed, provenance, check_legacy, *, group=GROUP):
    samples, receipts = {}, {}
    for solver in SOLVERS:
        entry = Path(f"fm_{group}_{solver}") / regime["name"] / f"seed{seed}.npz"
        path = methods / entry
        meta = read_config(path.with_suffix(".json"))
        if (meta["method"], meta["teacher_group"], meta["nfe"], meta["starts_sha256"]) != (
            "baseline", group, 4, provenance["start_archive_sha256"]
        ) or not meta.get("teacher_sha256"):
            raise ValueError(f"Missing fixed sampler or teacher provenance for {path}.")
        with np.load(path, allow_pickle=False) as packed:
            values = packed["audit"]
        if list(values.shape) != provenance["shape"] or not np.isfinite(values).all():
            raise ValueError(f"Mismatching solver cloud shape in {path}.")
        if check_legacy:
            with np.load(canonical / "methods" / entry, allow_pickle=False) as legacy:
                if not np.array_equal(values, legacy["audit"]):
                    raise ValueError(f"Cold replay does not reproduce the original discovery samples for {entry}.")
        samples[solver] = values
        receipts[solver] = {"teacher_sha256": meta["teacher_sha256"], "audit_endpoint_array_sha256": array_sha(values)}
    if receipts[SOLVERS[0]]["teacher_sha256"] != receipts[SOLVERS[1]]["teacher_sha256"]:
        raise ValueError(f"Solver comparison crosses two different teachers for seed {seed}.")
    return samples, receipts


def query(tree, points):
    return tree.query(points.reshape(-1, 2), workers=1)[0].reshape(points.shape[:-1])


def row_w1(distance, sorted_target):
    return np.mean(np.abs(np.sort(distance, axis=1) - sorted_target), axis=1)


def distance_mode(output, locked, name, cohort):
    chosen = locked["regimes"][name]["selected_k"]
    names = {"selected": chosen}
    if cohort == "fresh20":
        names.update(k8=8, k32=32)
    path = output / "banks" / f"{name}.npz"
    if file_sha(path) != locked["regimes"][name]["banks_sha256"]:
        raise ValueError("Frozen support bank hash changed.")
    with np.load(path, allow_pickle=False) as banks:
        trees = {k: cKDTree(banks[f"k{k}"], leafsize=24) for k in sorted(set(names.values()))}
    return names, trees


def blind_score(cohort, args):
    canonical, methods, index, regimes = sources(cohort, args)
    lock_path = args.output / "fit_lock.json"
    locked = read_config(lock_path)
    if locked["protocol"] != protocol():
        raise ValueError("Read a matching locked support protocol first.")
    rows = {}
    for regime in regimes:
        name = regime["name"]
        if regime["training_config_hash"] != locked["regimes"][name]["training_config_hash"]:
            raise ValueError(f"Target sampling protocol changed in {cohort}/{name}.")
        targets, directions, provenance = load_clouds(canonical, regime, index)
        sorted_projection = np.sort(targets @ directions, axis=1)
        mode, trees = distance_mode(args.output, locked, name, cohort)
        target_distances = {k: np.sort(query(tree, targets), axis=1) for k, tree in trees.items()}
        raw = {k: {solver: [] for solver in SOLVERS} for k in trees}
        global_scores = {solver: [] for solver in SOLVERS}
        all_receipts = {}
        check_legacy = cohort == "discovery" and methods.resolve() != (canonical / "methods").resolve()
        for seed in regime["training_seeds"]:
            samples, receipts = read_endpoints(canonical, methods, regime, seed, provenance, check_legacy)
            all_receipts[str(seed)] = receipts
            for solver, endpoints in samples.items():
                projected = np.sort(endpoints @ directions, axis=1)
                global_scores[solver].append(np.sqrt(np.mean((projected - sorted_projection)**2, axis=(1, 2))).tolist())
                for k, tree in trees.items():
                    raw[k][solver].append(row_w1(query(tree, endpoints), target_distances[k]).tolist())
        rows[name] = {"seeds": regime["training_seeds"], "provenance": provenance,
                      "solver_receipts_by_seed": all_receipts,
                      "surrogate_modes": {label: {"k": k, "local_w1_raw": raw[k]} for label, k in mode.items()},
                      "sw2": global_scores}
        print(f"Scored frozen surrogate for {cohort}/{name}.", flush=True)
    path = args.output / f"surrogate_{cohort}.json"
    receipt = {"cohort": cohort, "fit_lock_sha256": file_sha(lock_path),
               "scored_without_oracle_support": True, "regimes": rows}
    if path.is_file():
        if read_config(path) != receipt:
            raise ValueError(f"Use a new output folder if the original blind scores or input records changed for {cohort}.")
        return
    write_json(path, receipt)


def pair_rows(rows, weights, scale=1):
    arrays = {solver: np.asarray(rows[solver], dtype=np.float64) / scale for solver in SOLVERS}
    delta = arrays["midpoint_4"] - arrays["euler_4"]
    return {**{solver: summarize(values, weights) for solver, values in arrays.items()},
            "midpoint_minus_euler": summarize(delta, weights)}


def decisive_sign(stat, margin=0):
    low, high = stat["ci95"]
    return 1 if low > margin else -1 if high < -margin else 0


def compare_mode(surrogate, oracle, surrogate_distances, oracle_distances, weights, sigma, mesh_bound):
    model_delta = np.asarray(surrogate["midpoint_4"]) - surrogate["euler_4"]
    oracle_delta = np.asarray(oracle["midpoint_4"]) - oracle["euler_4"]
    gap_stat, oracle_stat = summarize(model_delta, weights), summarize(oracle_delta, weights)
    model_sign, oracle_sign = decisive_sign(gap_stat, 2 * mesh_bound), decisive_sign(oracle_stat)
    coefficient = (float(spearmanr(model_delta.ravel(), oracle_delta.ravel()).statistic)
                   if np.ptp(model_delta) > 0 and np.ptp(oracle_delta) > 0 else None)
    paired_target_shift = surrogate_distances - oracle_distances
    score_errors = {solver: np.asarray(surrogate[solver]) - oracle[solver] for solver in SOLVERS}
    agreement = summarize((np.sign(model_delta) == np.sign(oracle_delta)).astype(float), weights)
    agreement["ci95"] = np.clip(agreement["ci95"], 0, 1).tolist()
    return {
        "local_w1_raw": pair_rows(surrogate, weights), "local_w1_over_true_sigma": pair_rows(surrogate, weights, sigma),
        "rank": {"aggregate_mean_sign_matches_oracle": bool(np.sign(gap_stat["mean"]) == np.sign(oracle_stat["mean"])),
                 "aggregate_ci_direction_surrogate": model_sign, "aggregate_ci_direction_oracle": oracle_sign,
                 "both_ci_directions_match_and_resolved": bool(model_sign == oracle_sign and model_sign != 0),
                 "seed_cloud_sign_agreement": agreement,
                 "seed_cloud_spearman_for_gaps": coefficient},
        "calibration": {
            "target_mean_raw_distance_surrogate": float(surrogate_distances.mean()),
            "target_mean_raw_distance_oracle": float(oracle_distances.mean()),
            "target_mean_radius_ratio_surrogate_to_oracle": float(surrogate_distances.mean() / oracle_distances.mean()),
            "pointwise_target_mean_absolute_distance_error_raw": float(np.mean(np.abs(paired_target_shift))),
            "target_radius_distribution_w1_raw": float(np.mean(np.abs(np.sort(surrogate_distances, axis=1)
                                                                       - np.sort(oracle_distances, axis=1)))),
            "local_score_bias_raw_vs_oracle": {solver: summarize(error, weights) for solver, error in score_errors.items()},
            "solver_gap_bias_raw_vs_oracle": summarize(model_delta - oracle_delta, weights),
            "solver_gap_bias_over_true_sigma_vs_oracle": summarize((model_delta - oracle_delta) / sigma, weights),
        },
        "max_discretization_error_in_distance": mesh_bound,
        "max_discretization_error_in_solver_gap": 2 * mesh_bound,
    }


def reveal(cohort, args):
    from regimes import target_distance

    canonical, methods, index, regimes = sources(cohort, args)
    fit_path = args.output / "fit_lock.json"
    scored_path = args.output / f"surrogate_{cohort}.json"
    fit, scored = read_config(fit_path), read_config(scored_path)
    if (fit["protocol"] != protocol() or scored["cohort"] != cohort or not scored["scored_without_oracle_support"]
            or scored["fit_lock_sha256"] != file_sha(fit_path)):
        raise ValueError(f"The locked surrogate scores do not match the frozen support for {cohort}.")
    rows = {}
    for regime in regimes:
        name, sigma, kind = regime["name"], regime["sigma"], regime["target_kind"]
        raw = scored["regimes"][name]
        targets, _, provenance = load_clouds(canonical, regime, index)
        if provenance != raw["provenance"] or raw["seeds"] != regime["training_seeds"]:
            raise ValueError(f"Audit clouds changed after surrogate scoring for {cohort}/{name}.")
        oracle_targets = target_distance(targets.reshape(-1, 2), kind).reshape(targets.shape[:-1])
        sorted_oracle = np.sort(oracle_targets, axis=1)
        modes, trees = distance_mode(args.output, fit, name, cohort)
        if modes != {label: row["k"] for label, row in raw["surrogate_modes"].items()}:
            raise ValueError("Surrogate component choice changed before oracle reveal.")
        oracle_scores = {solver: [] for solver in SOLVERS}
        for seed in regime["training_seeds"]:
            samples, receipts = read_endpoints(canonical, methods, regime, seed, provenance, check_legacy=False)
            if receipts != raw["solver_receipts_by_seed"][str(seed)]:
                raise ValueError(f"Solver samples changed after surrogate scoring for {cohort}/{name} seed {seed}.")
            for solver, points in samples.items():
                distances = target_distance(points.reshape(-1, 2), kind).reshape(points.shape[:-1])
                oracle_scores[solver].append(row_w1(distances, sorted_oracle).tolist())
        weights = bootstrap_weights(len(raw["seeds"]), len(targets), BOOTSTRAP_DRAWS,
                                    np.random.default_rng(BOOTSTRAP_SEED))
        model_values = {}
        for label, k in modes.items():
            detail = fit["regimes"][name]["by_k"][str(k)]
            score = compare_mode(raw["surrogate_modes"][label]["local_w1_raw"], oracle_scores,
                                 query(trees[k], targets), oracle_targets, weights, sigma,
                                 detail["max_discretization_error"])
            model_values[label] = {"k": k, "quadratic_cells": detail["quadratic_cells"], **score}
        sw2 = pair_rows(raw["sw2"], weights)
        oracle_width = pair_rows(oracle_scores, weights, sigma)
        rows[name] = {
            "seeds": raw["seeds"], "audit_shape": provenance["shape"], "provenance": provenance,
            "true_sigma_used_only_for_post_reveal_display": sigma, "sw2": sw2,
            "oracle_local_w1_raw": pair_rows(oracle_scores, weights), "oracle_local_w1_over_true_sigma": oracle_width,
            "surrogate_modes": model_values, "raw_oracle_w1_by_seed_and_cloud": oracle_scores,
            "global_local_preference_reversal_oracle": bool(sw2["midpoint_minus_euler"]["mean"] < 0
                                                           and oracle_width["midpoint_minus_euler"]["mean"] > 0),
            "global_local_preference_reversal_surrogate": bool(sw2["midpoint_minus_euler"]["mean"] < 0 and
                model_values["selected"]["local_w1_raw"]["midpoint_minus_euler"]["mean"] > 0),
        }
        print(f"Compared oracle and frozen surrogate for {cohort}/{name}.", flush=True)
    return {"surrogate_scores_sha256": file_sha(scored_path), "regimes": rows}


def figure(cohorts, path):
    import matplotlib.pyplot as plt

    short = {"moons_002": "Thin moons", "moons_012": "Broad moons", "ring8_002": "Thin ring", "ring8_012": "Broad ring"}
    labels = {"discovery": "Original", "confirmation": "Confirmation", "fresh20": "Fresh 20"}
    entries = [(cohort, name, row) for cohort, pack in cohorts.items() for name, row in pack["regimes"].items()]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.4), sharex=True, layout="constrained")
    styles = {"oracle": ("#3b637a", "Exact support"), "selected": ("#b2563a", "Train-only support")}
    for key, offset in (("oracle", -0.10), ("selected", 0.10)):
        values = [(row["oracle_local_w1_over_true_sigma"] if key == "oracle" else
                   row["surrogate_modes"]["selected"]["local_w1_over_true_sigma"])["midpoint_minus_euler"]
                  for _, _, row in entries]
        means = np.array([value["mean"] for value in values])
        bounds = np.array([value["ci95"] for value in values]).T
        span = np.maximum(np.stack((means - bounds[0], bounds[1] - means)), 0)
        color, name = styles[key]
        axes[0].errorbar(np.arange(len(entries)) + offset, means, yerr=span, fmt="o", color=color, capsize=2, label=name)
    axes[0].set_ylabel(r"Midpoint − Euler width $W_1/\sigma$")
    axes[0].axhline(0, color="#849099", lw=0.8, ls="--")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    ratios = [row["surrogate_modes"]["selected"]["calibration"]["target_mean_radius_ratio_surrogate_to_oracle"]
              for _, _, row in entries]
    axes[1].plot(np.arange(len(entries)), ratios, linestyle="none", marker="o", color=styles["selected"][0])
    axes[1].axhline(1, color="#849099", lw=0.8, ls="--")
    axes[1].set_ylabel("Target radius scale\nSurrogate / exact")
    axes[1].set_xticks(np.arange(len(entries)), [f"{labels[cohort]}\n{short[name]}" for cohort, name, _ in entries],
                       fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def compare(args):
    cohorts = {cohort: reveal(cohort, args) for cohort in args.cohorts}
    lock = args.output / "fit_lock.json"
    write_json(args.output / "comparison.json", {
        "fit_lock_sha256": file_sha(lock), "cohorts": cohorts, "software": software_receipt(),
        "width_units": "Raw coordinates during scoring. Division by oracle sigma after reveal only aligns display units.",
        "mesh_bound_note": "Nearest-node error is one-sided. For the two scored distance distributions, each "
                           "sorted coordinate changes by at most δ, so one W1 changes by at most δ and their "
                           "solver contrast changes by at most 2δ. This bounds numerical error only.",
        "scope": "The audit cohorts share one frozen support per regime, fitted only on independent training draws. "
                 "Oracle agreement concerns these 2D distributions, solver budget and archives. "
                 "Signed orders and cross-support calibration are separate outcomes.",
    })
    figure(cohorts, args.output / "comparison.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "compare", "all"))
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=list(COHORTS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--discovery", type=Path, default=OVERNIGHT)
    parser.add_argument("--discovery-replay", type=Path,
                        help="Compare a rebuilt method archive with legacy discovery samples missing teacher hashes.")
    parser.add_argument("--confirmation", type=Path, default=OVERNIGHT / "confirm")
    parser.add_argument("--fresh20", type=Path, default=OVERNIGHT / "fresh20")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or len(args.cohorts) != len(set(args.cohorts)):
        parser.error("Use a positive thread count and a unique list of cohorts.")
    with threadpool_limits(limits=args.threads):
        if args.action in ("fit", "all"):
            lock_fits(args.output, args.discovery)
        if args.action in ("score", "all"):
            for cohort in args.cohorts:
                blind_score(cohort, args)
        if args.action in ("compare", "all"):
            compare(args)
