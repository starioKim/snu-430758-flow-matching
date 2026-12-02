"""Profile frozen samplers with common device-resident, interleaved timing."""

import argparse
import hashlib
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch

from distill_solver import StepVelocity, rollout as distill_rollout
from flow import ROOT, read_config, write_json
from overnight_baselines import TABLEAUX, open_teacher
from overnight_evaluation import confirm_index
from terminal_transport import BASE_STEPS, load_corrector
from train import Velocity, configure_device, synchronize


def linear_combination(coefficients, values):
    terms = [v if a == 1 else a * v for a, v in zip(coefficients, values, strict=True) if a]
    result = terms[0]
    for other in terms[1:]:
        result = result + other
    return result


def fixed_plan(model, initial, edges, tableaus):
    """Share exactly the same stage kernel across all velocity-based samplers."""
    points = initial
    for left, right, (locations, weights) in zip(edges[:-1], edges[1:], tableaus, strict=True):
        step = right - left
        stages = []
        for fraction, earlier in locations:
            value = points + step * linear_combination(earlier, stages) if earlier else points
            stages.append(model.at(left + step * fraction, value))
        points = points + step * linear_combination(weights, stages)
    return points


def uniform(solver, steps):
    return np.linspace(0.0, 1.0, steps + 1).tolist(), (TABLEAUX[solver],) * steps


def schedule_tables(stages):
    tables = []
    for fraction in stages:
        if fraction:
            later = 0.5 / fraction
            tables.append((((0, ()), (fraction, (fraction,))), (1 - later, later)))
        else:
            tables.append(TABLEAUX["euler"])
    return tables


def checkpoint(path, base):
    path = Path(path)
    candidates = (path,) if path.is_absolute() else (base / path, ROOT / path, path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Checkpoint not available: {path}")


def model_at(path, architecture, settings, device):
    model = architecture(settings["width"], settings["depth"]).to(device).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def load_runner(args, regime, seed, setting, meta, device, cache):
    nfe = meta["nfe"]
    if meta["method"] in {"mixture", "cluster_flow"}:
        # Keep the empirical prior's optional training dependencies out of older benchmark runs.
        from cluster_flow import load_clusters, sample_clusters

        path = checkpoint(meta["weights"], args.cluster_weights)
        prior, model = load_clusters(path, device, width=meta.get("width", 64), depth=meta.get("depth", 2))
        if len(prior.means) != meta["cluster_count"]:
            raise ValueError("Cluster checkpoint count differs from the archive.")
        affine = meta["method"] == "mixture"
        if (model is None) != affine or (nfe == 0) != affine:
            raise ValueError("Cluster checkpoint does not match the recorded neural budget.")
        return lambda points: sample_clusters(prior, model, points, meta["solver"], nfe)

    teacher_dir = args.teachers / regime
    settings = read_config(teacher_dir / "config.json")["experiment"]
    group = meta["teacher_group"]
    if setting.startswith("ot") and meta["method"] == "distill":
        path = checkpoint(meta["weights"], args.root)
        model = model_at(path, StepVelocity, settings, device)
        return lambda points: distill_rollout(model, points, nfe)
    if setting.startswith("joint_"):
        path = checkpoint(meta["weights"], args.root)
        model = model_at(path, Velocity, settings, device)
        edges, tables = uniform("euler", nfe)
        return lambda points: fixed_plan(model, points, edges, tables)

    if group not in cache:
        cache[group] = open_teacher(teacher_dir, group, seed, device)
    model, receipt = cache[group]
    if "teacher_sha256" in meta and meta["teacher_sha256"] != receipt["teacher_sha256"]:
        raise ValueError(f"{regime}/{setting}/seed{seed}: the teacher weights digest differs from the archive.")
    if setting.startswith("fm_"):
        solver = setting.rsplit("_", 2)[-2]
        stages = len(TABLEAUX[solver][0])
        if nfe % stages:
            raise ValueError("Inconsistent baseline solver and evaluation count.")
        edges, tables = uniform(solver, nfe // stages)
    elif meta["method"] == "schedule":
        edges, stage_weights = meta["calibration"]["plan"]
        tables = schedule_tables(stage_weights)
    elif meta["method"] == "mesh":
        edges = meta["mesh"]
        tables = (TABLEAUX["euler"],) * (len(edges) - 1)
    elif meta["method"] == "terminal":
        solver, steps = BASE_STEPS[meta["base"]]
        edges, tables = uniform(solver, steps)
        strength = meta["strength"]
        corrector = None
        if strength:
            path = checkpoint(meta["terminal_cost"]["checkpoint"], args.terminal_weights)
            corrector = load_corrector(path, settings, device)
        if sum(len(t[0]) for t in tables) + int(corrector is not None) != nfe:
            raise ValueError("Inconsistent terminal evaluation count.")
        if corrector is not None:
            def corrected(points):
                endpoint = fixed_plan(model, points, edges, tables)
                return endpoint + strength * corrector(endpoint)
            return corrected
    else:
        raise ValueError(f"No timing adapter for {setting} ({meta['method']}).")
    if len(edges) != len(tables) + 1 or sum(len(t[0]) for t in tables) != nfe:
        raise ValueError(f"Inconsistent plan or evaluation count for {setting}.")
    return lambda points: fixed_plan(model, points, edges, tables)


def verify_prediction(path, runner, canonical, tolerance):
    """A checkpoint must regenerate archived points before it enters the comparison."""
    with np.load(path) as data:
        expected = data["selection"][0, :len(canonical)]
    actual = runner(canonical).cpu().numpy()
    if expected.shape != actual.shape or not np.allclose(expected, actual, atol=tolerance, rtol=tolerance):
        raise ValueError(f"Checkpoint/plan does not reproduce archived outputs for {path}.")
    return float(np.max(np.abs(expected - actual)))


def choose_settings(args, regime, selection):
    if args.settings:
        return sorted(set(args.settings))
    info = selection["regimes"][regime]
    methods = info["choices"]
    settings = set()
    for detail in methods.values():
        for budget in args.caps:
            setting = detail["best_under_call_budget"].get(str(budget))
            if setting:
                settings.add(setting)
                group = info["candidates"][setting]["costs"].get("teacher_group")
                matched = info.get("baseline_by_teacher_group", {}).get(str(group), {})
                baseline = matched.get("best_under_call_budget", {}).get(str(budget))
                if baseline:
                    settings.add(baseline)
        joint = detail["lowest_calls_passing_both"]
        if joint and info["candidates"][joint]["costs"]["nfe"] <= max(args.caps):
            settings.add(joint)
    return sorted(settings)


def time_trials(runners, inputs, device, repeats, warmup, rng):
    jobs = [(setting, batch) for setting in runners for batch in inputs]
    values = {job: [] for job in jobs}
    for index in rng.permutation(len(jobs)):
        setting, batch = jobs[index]
        for _ in range(warmup):
            runners[setting](inputs[batch])
        synchronize(device)
    for _ in range(repeats):
        for index in rng.permutation(len(jobs)):
            setting, batch = jobs[index]
            sample, run = inputs[batch], runners[setting]
            synchronize(device)
            started = time.perf_counter_ns()
            run(sample)
            synchronize(device)
            values[(setting, batch)].append((time.perf_counter_ns() - started) / 1e6)
    return values


def timing_environment(device):
    gpu = {}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu = {"name": props.name, "memory_bytes": props.total_memory,
               "compute_capability": [props.major, props.minor]}
    return {
        "device": device.type, "gpu": gpu or None, "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "platform": platform.platform(),
        "hostname": platform.node(), "torch_threads": torch.get_num_threads(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }


@torch.inference_mode()
def run(args, device):
    index = read_config(args.root / "index.json")
    selection = None if args.settings else read_config(args.selection)
    if selection is not None:
        if args.confirm:
            confirm_index(selection["index"], index)
        elif selection["index"] != index:
            raise ValueError("Frozen selection refers to a different prepared evaluation index.")
    available = {info["name"]: info for info in index["regimes"]}
    allowed = available if selection is None else selection["regimes"]
    regimes = args.regimes or list(allowed)
    if not set(regimes) <= set(allowed):
        raise ValueError("Each timed regime must exist in the prepared index and frozen selection.")
    measured, skipped = [], []
    for i, regime in enumerate(regimes):
        settings = choose_settings(args, regime, selection)
        pack = args.root / "data" / regime / "starts.npz"
        starts_hash = hashlib.sha256(pack.read_bytes()).hexdigest()
        with np.load(pack) as saved:
            probe = torch.as_tensor(saved["selection"][0, :32], dtype=torch.float32, device=device)
        selection_seeds = selection and not args.confirm and selection.get("model_seed_subset")
        seeds = args.seeds or (selection_seeds or available[regime]["training_seeds"])[:2]
        for seed in seeds:
            rng = np.random.default_rng(np.random.SeedSequence([args.random_seed, i, seed]))
            pool = rng.standard_normal((max(args.batch_sizes), 2), dtype=np.float32)
            resident = torch.as_tensor(pool, device=device)
            inputs = {size: resident[:size] for size in args.batch_sizes}
            cache, runners, details = {}, {}, {}
            for setting in settings:
                record = {"regime": regime, "seed": seed, "setting": setting}
                path = args.root / "methods" / setting / regime / f"seed{seed}.npz"
                try:
                    meta = read_config(path.with_suffix(".json"))
                    if "starts_sha256" in meta and meta["starts_sha256"] != starts_hash:
                        raise ValueError("The recorded start pack does not match the timed regime.")
                    runner = load_runner(args, regime, seed, setting, meta, device, cache)
                    error = verify_prediction(path, runner, probe, args.verify_tolerance)
                    detail = dict(record, method=meta["method"], nfe=meta["nfe"],
                                  macs_per_sample=meta.get("macs_per_sample"),
                                  archive_probe_max_abs_error=error)
                    if meta["method"] in {"mixture", "cluster_flow"}:
                        detail["non_neural_work_included"] = meta["non_neural_work"]
                        detail["routing_precision"] = "float64 CDF and inverse CDF"
                    runners[setting], details[setting] = runner, detail
                except (FileNotFoundError, KeyError, RuntimeError, ValueError) as error:
                    skipped.append(dict(record, reason=str(error)))
            timings = time_trials(runners, inputs, device, args.repeats, args.warmup, rng)
            for (setting, batch), latencies in timings.items():
                measured.append(dict(details[setting], batch=batch, latency_ms=latencies,
                                     median_ms=float(np.median(latencies)),
                                     quantiles_ms=np.quantile(latencies, [0.1, 0.9]).tolist()))
            print(f"{regime} seed {seed}: timed {len(runners)}/{len(settings)} settings.", flush=True)
    return {
        "environment": timing_environment(device),
        "protocol": {"warmup": args.warmup, "repeats": args.repeats,
                     "resident_input_output": True, "verify_tolerance": args.verify_tolerance,
                     "random_seed": args.random_seed, "batches": args.batch_sizes,
                     "selection": str(args.selection) if selection else None,
                     "confirmation": args.confirm,
                     "scope": "Single synchronized request, excluding loading or host transfers.",
                     "precision": "float32", "trial_order": "Independent random order each round."},
        "timings": measured, "skipped": skipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "overnight")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--confirm", action="store_true",
                        help="Replay frozen choices on a prepared index with fresh training and draw seeds.")
    parser.add_argument("--teachers", type=Path, default=ROOT / "reproduction/overnight/teachers")
    parser.add_argument("--terminal-weights", type=Path)
    parser.add_argument("--cluster-weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--settings", nargs="+", help="Time explicit IDs instead of loading frozen choices.")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--caps", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 128, 2048])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--verify-tolerance", type=float, default=5e-5)
    parser.add_argument("--random-seed", type=int, default=761933)
    args = parser.parse_args()
    args.selection = args.selection or args.root / "selection.json"
    args.terminal_weights = args.terminal_weights or args.root / "terminal_weights"
    args.cluster_weights = args.cluster_weights or args.root / "cluster_weights"
    if args.confirm and args.settings:
        parser.error("--confirm replays frozen selection and cannot be combined with --settings.")
    if min(args.batch_sizes + args.caps + [args.warmup, args.repeats]) < 1 or args.verify_tolerance <= 0:
        parser.error("Batch sizes, caps, warmup, repeats, and verification tolerance must be positive.")
    report = run(args, configure_device(args.device))
    output = args.output or args.root / f"timings_{args.device}.json"
    write_json(output, report)
    print(f"Wrote {len(report['timings'])} profiles and {len(report['skipped'])} skip receipts to {output}.")
    if not report["timings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
