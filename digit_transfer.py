"""Transfer the low-budget flow comparison to held-out handwritten digits."""

import argparse
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
import torch
from scipy.spatial import cKDTree
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from flow import ROOT, assignment, read_config, write_json
from train import configure_device, solve, synchronize


_SPLIT_SEED = 827105
_GENERATION_SEED = 940322
_GROUPS = (16, 64)
_BUDGETS = (2, 3, 4, 5, 8)
_DISTILL_BASES = (("euler", 2), ("midpoint", 2), ("euler", 4), ("midpoint", 4))
_STRENGTHS = (0.5, 0.75, 1.0, 1.25)
_SUPPORT_SW2_SLACK = 0.025
_RK4_STEPS = 64
_AUXILIARY_GRADIENT_CAP = 0.35


def rng_for(seed, stream, generation_seed=_GENERATION_SEED):
    return np.random.default_rng(np.random.SeedSequence([generation_seed, seed, stream]))


def prepare(components, split_seed=_SPLIT_SEED):
    digits = load_digits()
    labels = digits.target
    train, holdout = train_test_split(np.arange(len(labels)), test_size=0.4,
                                      random_state=split_seed, stratify=labels)
    selection, audit = train_test_split(holdout, test_size=0.5, random_state=split_seed + 1,
                                         stratify=labels[holdout])
    anchors, _ = train_test_split(train, train_size=0.5, random_state=split_seed + 2,
                                  stratify=labels[train])
    pca = PCA(n_components=components, svd_solver="full").fit(digits.data[train])
    projected_train = pca.transform(digits.data[train])
    scale = float(np.sqrt(np.mean(projected_train**2)))
    latent = np.empty((len(labels), components), dtype=np.float32)
    latent[train] = projected_train / scale
    latent[selection] = pca.transform(digits.data[selection]) / scale
    classifier = LogisticRegression(max_iter=1000, random_state=split_seed)
    classifier.fit(latent[train], labels[train])
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(latent[anchors])
    return {
        "latent": latent,
        "raw_pixels": digits.data,
        "labels": labels,
        "indices": {"train": train, "selection": selection, "audit": audit, "anchors": anchors},
        "pca": pca,
        "pca_scale": scale,
        "classifier": classifier,
        "neighbors": neighbors,
    }


def dense(input_width, output_width, width, depth, zero_terminal=False):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_width, width), nn.SiLU()))
        input_width = width
    last = nn.Linear(input_width, output_width)
    if zero_terminal:
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class DigitVelocity(nn.Module):
    def __init__(self, dims, width, depth):
        super().__init__()
        self.network = dense(dims + 1, dims, width, depth)

    def forward(self, points, times):
        return self.network(torch.cat((points, times), dim=1))

    def at(self, time, points):
        return self(points, points.new_full((len(points), 1), time))


class BudgetResidual(nn.Module):
    """One residual predicts corrections across solver orders and budgets."""

    def __init__(self, dims, width, depth):
        super().__init__()
        self.network = dense(dims + 2, dims, width, depth, zero_terminal=True)

    @staticmethod
    def condition(points, base):
        method, nfe = base
        return points.new_tensor([float(method == "midpoint"), math.log2(nfe) / 2]).expand(len(points), -1)

    def forward(self, points, conditions):
        return self.network(torch.cat((points, conditions), dim=1))


@torch.no_grad()
def control_rollout_gradient(base, auxiliary, project_conflicts):
    """Scale the auxiliary gradient and optionally remove its conflicting component before Adam."""
    base_norm = torch.linalg.vector_norm(base)
    has_base = base_norm > 0
    base_denominator = torch.where(has_base, base_norm, 1.0)
    unit_base = base / base_denominator
    overlap = torch.dot(auxiliary, unit_base)
    raw_norm = torch.linalg.vector_norm(auxiliary)
    if project_conflicts:
        auxiliary = auxiliary - overlap.clamp_max(0) * unit_base
    projected_norm = torch.linalg.vector_norm(auxiliary)
    cap = _AUXILIARY_GRADIENT_CAP * base_norm
    capped = projected_norm > cap
    denominator = torch.where(projected_norm > 0, projected_norm, 1.0)
    scale = torch.where(capped, cap / denominator, 1.0)
    diagnostics = torch.stack((
        has_base, overlap < 0, capped,
        torch.where(has_base, raw_norm / base_denominator, 0.0),
        torch.where(has_base, projected_norm / base_denominator, 0.0),
        torch.where(has_base, projected_norm * scale / base_denominator, 0.0),
    ))
    return base + scale * auxiliary, diagnostics


def update(optimizer, ema, model, loss, iteration, total, auxiliary=None, *, project_conflicts=False):
    fraction = iteration / max(total - 1, 1)
    optimizer.param_groups[0]["lr"] = 0.0001 + 0.0019 * (1 + math.cos(math.pi * fraction)) / 2
    optimizer.zero_grad(set_to_none=True)
    diagnostics = None
    if auxiliary is None:
        loss.backward()
    else:
        parameters = tuple(model.parameters())
        base_grads = torch.autograd.grad(loss, parameters, retain_graph=True)
        auxiliary_grads = torch.autograd.grad(auxiliary, parameters)
        base = torch.cat([gradient.flatten() for gradient in base_grads])
        extra = torch.cat([gradient.flatten() for gradient in auxiliary_grads])
        combined, diagnostics = control_rollout_gradient(base, extra, project_conflicts)
        sizes = [parameter.numel() for parameter in parameters]
        for parameter, gradient in zip(parameters, combined.split(sizes), strict=True):
            parameter.grad = gradient.view_as(parameter)
    optimizer.step()
    ema.update_parameters(model)
    return diagnostics


def optimizer_and_ema(model, device):
    return (torch.optim.Adam(model.parameters(), lr=0.002, fused=device.type == "cuda"),
            AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99)))


def calibrate_rollouts(train, args):
    sample = train
    maximum = getattr(args, "bandwidth_calibration_points", None)
    if maximum is not None and maximum < len(train):
        rng = rng_for(args.split_seed, 6, args.generation_seed)
        sample = train[rng.choice(len(train), size=maximum, replace=False)]
    if args.bandwidth_neighbors >= len(sample):
        raise ValueError("Bandwidth neighbors must fit within the training examples.")
    distances = cKDTree(sample).query(sample, k=args.bandwidth_neighbors + 1)[0]
    local_scale = float(np.median(distances[:, -1]))
    spread_squared = float(np.mean((train - train.mean(axis=0)) ** 2))
    return (local_scale, 2 * local_scale, 4 * local_scale), spread_squared, len(sample)


def rollout_gradient_norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True)
    return float(torch.linalg.vector_norm(torch.stack([gradient.detach().norm() for gradient in gradients])))


def fit_velocity(train, group, seed, args, device, *, rollout_axes=None, rollout_scale=1.0):
    torch.manual_seed(seed)
    rng = rng_for(seed, 0, args.generation_seed)
    dims = train.shape[1]
    if rollout_axes is not None:
        if (args.fit_objective != "global" or rollout_axes.ndim != 2 or rollout_axes.shape[1] != dims
                or not 0 < rollout_axes.shape[0] < dims or not np.isfinite(rollout_axes).all()
                or not np.isfinite(rollout_scale) or rollout_scale <= 0):
            raise ValueError("Global rollout projection requires finite axes and a positive scale in the input space.")
        rollout_matrix = np.ascontiguousarray(rollout_axes.T * rollout_scale)
        rollout_tensor = torch.from_numpy(rollout_matrix).to(device)
    model = DigitVelocity(dims, args.width, args.depth).to(device)
    optimizer, ema = optimizer_and_ema(model, device)
    independent_cost = assigned_cost = assignment_seconds = 0.0
    coupling_indices = hashlib.sha256()
    synchronize(device)
    started = perf_counter()
    use_rollout = args.fit_objective != "velocity"
    cap_global = args.fit_objective == "global" and getattr(args, "cap_global_rollout", False)
    control_moments = args.fit_objective in ("capped_anisotropic", "protected_anisotropic")
    use_gradient_control = cap_global or control_moments
    project_conflicts = args.fit_objective == "protected_anisotropic"
    moment_mode = "anisotropic" if control_moments else args.fit_objective
    use_moments = moment_mode in ("anisotropic", "spherical")
    if use_gradient_control:
        gradient_diagnostics = torch.zeros(6, device=device)
    if use_rollout:
        from joint_rollout import local_discrepancy, projected_error, rollout

        if use_moments:
            from anisotropic_moments import fit_penalty

            moment_penalty, moment_calibration = fit_penalty(train, args.split_seed, moment_mode, device)
            spread_squared = moment_calibration["training_coordinate_variance"]
            moment_calibration["rollout_objective_weight"] = args.local_weight
        else:
            bandwidths, spread_squared, bandwidth_points = calibrate_rollouts(train, args)
            inverse_bandwidths = tuple(0.5 / sigma**2 for sigma in bandwidths)
            if rollout_axes is not None:
                projected_train = train @ rollout_matrix
                spread_squared = float(np.mean((projected_train - projected_train.mean(axis=0)) ** 2))
                if not np.isfinite(spread_squared) or spread_squared <= 0:
                    raise ValueError("The projected training coordinates have no finite positive variance.")
        projection_rng = rng_for(seed, 5, args.generation_seed)
    rollout_history = []
    first_projected_rollout = None
    for iteration in range(args.fit_updates):
        shape = (args.batch, dims)
        source = rng.standard_normal(shape, dtype=np.float32)
        train_indices = rng.integers(len(train), size=args.batch)
        data = train[train_indices]
        target = data + args.jitter * rng.standard_normal(shape, dtype=np.float32)
        times = rng.random((args.batch, 1), dtype=np.float32)
        before = perf_counter()
        match = assignment(source, target, group)
        paired = target[match]
        assignment_seconds += perf_counter() - before
        coupling_indices.update(train_indices.astype("<i8", copy=False).tobytes())
        coupling_indices.update(match.astype("<i8", copy=False).tobytes())
        displacement = paired - source
        independent_cost += float(np.mean(np.sum((target - source) ** 2, axis=1)))
        assigned_cost += float(np.mean(np.sum(displacement**2, axis=1)))
        x = torch.from_numpy(source + times * displacement).to(device)
        t = torch.from_numpy(times).to(device)
        y = torch.from_numpy(displacement).to(device)
        flow_loss = (model(x, t) - y).square().mean()
        loss = flow_loss
        auxiliary = None
        if use_rollout and iteration >= args.rollout_warmup:
            count = args.endpoint_batch
            after_warmup = iteration - args.rollout_warmup
            budget = args.rollout_budgets[after_warmup % len(args.rollout_budgets)]
            weight = min(1.0, (after_warmup + 1) / args.rollout_ramp)
            latents = torch.from_numpy(source[:count]).to(device)
            truth = torch.from_numpy(data[:count]).to(device)
            directions = projection_rng.standard_normal((dims, args.rollout_projections), dtype=np.float32)
            if rollout_axes is not None:
                directions = rollout_axes @ directions
            directions /= np.linalg.norm(directions, axis=0, keepdims=True)
            generated = rollout(model, latents, budget)
            if rollout_axes is not None:
                generated, truth = generated @ rollout_tensor, truth @ rollout_tensor
            projected = projected_error(generated, truth, torch.from_numpy(directions).to(device)) / spread_squared
            if rollout_axes is not None and after_warmup == 0:
                parameters = tuple(model.parameters())
                digest = hashlib.sha256()
                for parameter in parameters:
                    digest.update(parameter.detach().cpu().numpy().tobytes())
                velocity_norm = rollout_gradient_norm(flow_loss, parameters)
                endpoint_norm = rollout_gradient_norm(projected, parameters)
                first_projected_rollout = {
                    "update": iteration + 1, "budget": budget,
                    "warmup_parameter_sha256": digest.hexdigest(),
                    "coupling_prefix_sha256": coupling_indices.hexdigest(),
                    "velocity_gradient_norm": velocity_norm, "endpoint_gradient_norm_before_ramp": endpoint_norm,
                    "endpoint_gradient_norm_after_ramp": weight * args.global_weight * endpoint_norm,
                    "endpoint_direction_seed_stream": 5,
                }
            discrepancy = loss.new_zeros(())
            if args.fit_objective == "local":
                discrepancy = local_discrepancy(generated, truth, inverse_bandwidths)
            elif use_moments:
                discrepancy, moment_terms = moment_penalty(generated)
            if cap_global:
                auxiliary = weight * args.global_weight * projected
            elif control_moments:
                loss = flow_loss + weight * (args.global_weight * projected)
                auxiliary = weight * args.local_weight * discrepancy
            else:
                loss = flow_loss + weight * (args.global_weight * projected + args.local_weight * discrepancy)
            if (iteration + 1) % 250 == 0 or iteration + 1 == args.fit_updates:
                row = {"update": iteration + 1, "budget": budget, "ramp": weight,
                       "velocity_mse": float(flow_loss.detach()), "projected_error": float(projected.detach())}
                if use_moments:
                    row["local_moments"] = float(discrepancy.detach())
                    row.update({name: float(value.detach()) for name, value in
                                zip(("moment_mass", "moment_first", "moment_second"), moment_terms, strict=True)})
                else:
                    row["local_mmd"] = float(discrepancy.detach())
                rollout_history.append(row)
        diagnostics = update(optimizer, ema, model, loss, iteration, args.fit_updates, auxiliary,
                             project_conflicts=project_conflicts)
        if diagnostics is not None:
            gradient_diagnostics.add_(diagnostics)
    synchronize(device)
    metrics = {
        "train_seconds": perf_counter() - started,
        "assignment_seconds": assignment_seconds,
        "independent_squared_pair_cost": independent_cost / args.fit_updates,
        "assigned_squared_pair_cost": assigned_cost / args.fit_updates,
        "coupling_indices_sha256": coupling_indices.hexdigest(),
        "terminal_training_jitter": args.jitter,
    }
    if use_moments:
        metrics.update(rollout_coordinate_variance=spread_squared, rollout_moment_calibration=moment_calibration,
                       rollout_history=rollout_history)
    elif use_rollout:
        metrics.update(rollout_bandwidths=bandwidths, rollout_coordinate_variance=spread_squared,
                       rollout_bandwidth_calibration_points=bandwidth_points,
                       rollout_history=rollout_history)
    if first_projected_rollout is not None:
        metrics["first_projected_rollout"] = first_projected_rollout
    if use_gradient_control:
        updates = args.fit_updates - args.rollout_warmup
        nonzero, conflicts, capped, raw, projected, applied = gradient_diagnostics.tolist()
        metrics["rollout_gradient_control"] = {
            "scope": "First-order gradient before Adam. Audit SW2 is measured separately.",
            "auxiliary_norm_cap_relative_to_base": _AUXILIARY_GRADIENT_CAP,
            "project_conflicts": project_conflicts,
            "rollout_updates": updates,
            "nonzero_base_gradient_updates": int(nonzero),
            "raw_conflict_rate": conflicts / updates,
            "norm_cap_rate": capped / updates,
            "mean_raw_auxiliary_norm_relative_to_base": raw / nonzero if nonzero else None,
            "mean_projected_auxiliary_norm_relative_to_base": projected / nonzero if nonzero else None,
            "mean_applied_auxiliary_norm_relative_to_base": applied / nonzero if nonzero else None,
        }
        if cap_global:
            metrics["rollout_gradient_control"].update(base_loss="velocity_mse", auxiliary_loss="weighted_global_rollout")
    return ema.module.eval(), metrics


def coarse(teacher, starts, method, nfe):
    return solve(teacher, starts, method, nfe // (2 if method == "midpoint" else 1), device_output=True)


def fit_residual(teacher, seed, args, device):
    dims = args.components
    rng = rng_for(seed, 1, args.generation_seed)
    torch.manual_seed(seed)
    synchronize(device)
    started = perf_counter()
    starts = torch.from_numpy(rng.standard_normal((args.query_points, dims), dtype=np.float32)).to(device)
    reference = solve(teacher, starts, "rk4", _RK4_STEPS, device_output=True)
    points, conditions, targets = [], [], []
    for base in _DISTILL_BASES:
        endpoint = coarse(teacher, starts, *base)
        points.append(endpoint)
        conditions.append(BudgetResidual.condition(endpoint, base))
        targets.append(reference - endpoint)
    x = torch.cat(points)
    conditions = torch.cat(conditions)
    y = torch.cat(targets)
    synchronize(device)
    query_seconds = perf_counter() - started
    model = BudgetResidual(dims, args.width, args.depth).to(device)
    optimizer, ema = optimizer_and_ema(model, device)
    synchronize(device)
    started = perf_counter()
    for iteration in range(args.residual_updates):
        sample = torch.as_tensor(rng.integers(len(x), size=args.batch), device=device)
        loss = (model(x[sample], conditions[sample]) - y[sample]).square().mean()
        update(optimizer, ema, model, loss, iteration, args.residual_updates)
    synchronize(device)
    return ema.module.eval(), {
        "residual_query_seconds": query_seconds,
        "residual_optimizer_seconds": perf_counter() - started,
        "residual_query_points": args.query_points,
        "residual_reference_calls": 4 * _RK4_STEPS,
    }


def make_grid(args):
    def macs(input_width):
        return args.width * (input_width + args.components) + (args.depth - 1) * args.width**2

    options = {}
    for method, nfes in (("euler", (1, 2, 3, 4, 5, 6, 8)), ("midpoint", (2, 4, 6, 8))):
        for nfe in nfes:
            options[f"{method}_{nfe}"] = {"base": (method, nfe), "strength": 0.0, "nfe": nfe,
                                          "macs": nfe * macs(args.components + 1)}
    for method, nfe in _DISTILL_BASES:
        for strength in _STRENGTHS:
            name = f"residual_{method}_{nfe}_s{round(100 * strength):03d}"
            options[name] = {"base": (method, nfe), "strength": strength, "nfe": nfe + 1,
                             "macs": nfe * macs(args.components + 1) + macs(args.components + 2)}
    options["reference"] = {"nfe": 4 * _RK4_STEPS, "macs": 4 * _RK4_STEPS * macs(args.components + 1)}
    return options


def evaluation_context(dataset, split, directions, radius_limits=None):
    idx = dataset["indices"][split]
    target = dataset["latent"][idx]
    labels = dataset["labels"][idx]
    nearest = dataset["neighbors"]
    distances = nearest.kneighbors(target, return_distance=True)[0].ravel()
    predicted = dataset["classifier"].predict(target)
    if radius_limits is None:
        radius_limits = np.quantile(distances, [0.05, 0.95])
    return {
        "size": len(idx),
        "target_projection": np.sort(target @ directions, axis=0),
        "sorted_radii": np.sort(distances),
        "class_mass": np.bincount(labels, minlength=10) / len(labels),
        "classifier_class_mass": np.bincount(predicted, minlength=10) / len(labels),
        "classifier_accuracy": float(np.mean(predicted == labels)),
        "tail_limits": radius_limits,
        "target_tail_fractions": [float(np.mean(distances < radius_limits[0])),
                                  float(np.mean(distances > radius_limits[1]))],
    }


def measure(samples, context, dataset, directions):
    delta = np.sort(samples @ directions, axis=0) - context["target_projection"]
    distances = dataset["neighbors"].kneighbors(samples, return_distance=True)[0].ravel()
    labels = dataset["classifier"].predict(samples)
    mass = np.bincount(labels, minlength=10) / len(labels)
    lo, hi = context["tail_limits"]
    return {
        "sw2": float(np.sqrt(np.mean(delta**2))),
        "nn_radius_w1": float(np.mean(np.abs(np.sort(distances) - context["sorted_radii"]))),
        "sample_below_selection_p05": float(np.mean(distances < lo)),
        "sample_above_selection_p95": float(np.mean(distances > hi)),
        "class_tv": float(0.5 * np.abs(mass - context["class_mass"]).sum()),
        "class_tv_from_classifier_on_real": float(0.5 * np.abs(mass - context["classifier_class_mass"]).sum()),
        "classes_over_one_percent": int(np.count_nonzero(mass >= 0.01)),
        "class_mass": mass.tolist(),
    }


@torch.inference_mode()
def evaluate(teacher, residual, split, dataset, grid, directions, radius_limits, args, device):
    context = evaluation_context(dataset, split, directions, radius_limits)
    rng = rng_for(args.split_seed, 3 if split == "selection" else 4, args.generation_seed)
    dims = args.components
    repeats = args.selection_repeats if split == "selection" else args.audit_repeats
    starts = torch.from_numpy(rng.standard_normal((repeats * context["size"], dims), dtype=np.float32)).to(device)
    endpoints, displacements = {}, {}
    metrics = {}
    for name, option in grid.items():
        if name == "reference":
            output = solve(teacher, starts, "rk4", _RK4_STEPS, device_output=True)
        else:
            base = option["base"]
            if base not in endpoints:
                endpoints[base] = coarse(teacher, starts, *base)
            output = endpoints[base]
            if option["strength"]:
                if base not in displacements:
                    displacements[base] = residual(output, BudgetResidual.condition(output, base))
                output = output + option["strength"] * displacements[base]
        scores = [measure(batch, context, dataset, directions)
                  for batch in output.cpu().numpy().reshape(repeats, context["size"], dims)]
        metrics[name] = {key: np.mean([score[key] for score in scores], axis=0).tolist() for key in scores[0]}
    return metrics


def choose(selection_runs, grid, budgets):
    policy = {}
    for group, records in selection_runs.items():
        def average(name, metric):
            return float(np.mean([run[name][metric] for run in records.values()]))

        policy[group] = {}
        for budget in budgets:
            eligible = [name for name, option in grid.items() if option["nfe"] <= budget and name != "reference"]
            def preference(name):
                return average(name, "sw2"), grid[name]["macs"], name

            sw_first = min(eligible, key=preference)
            ceiling = average(sw_first, "sw2") + _SUPPORT_SW2_SLACK
            support = [name for name in eligible if average(name, "sw2") <= ceiling]
            support_first = min(support, key=lambda name: (average(name, "nn_radius_w1"), grid[name]["macs"], name))
            numerical = min((name for name in eligible if grid[name]["strength"] == 0), key=preference)
            corrected = min((name for name in eligible if grid[name]["strength"] > 0), key=preference, default=None)
            policy[group][budget] = {"sw2_first": sw_first, "support_first": support_first,
                                     "numerical_only": numerical, "residual_only": corrected,
                                     "selection_sw2_ceiling": ceiling}
    return policy


def summarize(runs, args):
    # Preserve pairs across methods and groups through the fixed seed labels.
    seeds = args.seeds
    rng = rng_for(args.split_seed, 9, args.generation_seed)
    bootstrap = rng.integers(len(seeds), size=(4000, len(seeds)))
    aggregated = {}
    for group, rows in runs.items():
        aggregated[group] = {}
        for name, metrics in rows[seeds[0]].items():
            result = {}
            for metric in metrics:
                values = np.asarray([rows[seed][name][metric] for seed in seeds])
                intervals = np.quantile(values[bootstrap].mean(axis=1), [0.025, 0.975], axis=0)
                result[metric] = {"mean": values.mean(axis=0).tolist(), "paired_seed_ci": intervals.tolist()}
            aggregated[group][name] = result
    return aggregated


def compare_policies(audit, policy, args):
    seeds = args.seeds
    rng = rng_for(args.split_seed, 9, args.generation_seed)
    bootstrap = rng.integers(len(seeds), size=(4000, len(seeds)))
    measures = ("sw2", "nn_radius_w1", "class_tv")
    comparisons = {}
    for group, budgets in policy.items():
        by_budget = {}
        for budget, names in budgets.items():
            result = {}
            for first, second in (("support_first", "sw2_first"), ("residual_only", "numerical_only")):
                if names[first] is None or names[first] == names[second]:
                    continue
                delta = {}
                for measure in measures:
                    values = np.asarray([audit[group][seed][names[first]][measure] -
                                         audit[group][seed][names[second]][measure] for seed in seeds])
                    interval = np.quantile(values[bootstrap].mean(axis=1), [0.025, 0.975])
                    delta[measure] = {"mean": float(values.mean()), "paired_seed_ci": interval.tolist()}
                result[f"{first}_minus_{second}"] = delta
            by_budget[budget] = result
        comparisons[group] = by_budget
    return comparisons


def atomic_torch_save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.pt")
    torch.save(payload, temp)
    temp.replace(path)


def run(args):
    device = configure_device(args.device)
    dataset = prepare(args.components, args.split_seed)
    idx = dataset["indices"]
    pca = dataset["pca"]
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        previous = read_config(protocol_path)
        fields = (("split_seed", _SPLIT_SEED), ("generation_seed", _GENERATION_SEED),
                  ("fit_objective", "velocity"))
        if any(previous.get(key, default) != getattr(args, key) for key, default in fields):
            raise ValueError("Use a separate output directory for different dataset seeds or fit objectives.")
    proto = {key: value for key, value in vars(args).items() if key not in ("out",)}
    proto.update(budgets=_BUDGETS,
                 support_sw2_slack=_SUPPORT_SW2_SLACK, pca_global_scale=dataset["pca_scale"],
                 explained_variance_ratio=float(pca.explained_variance_ratio_.sum()),
                 split_sizes={name: len(values) for name, values in idx.items()},
                 sklearn_version=sklearn.__version__, torch_version=torch.__version__,
                 slurm_job=os.environ.get("SLURM_JOB_ID"),
                 device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    write_json(protocol_path, proto)
    np.savez_compressed(args.out / "split_indices.npz", **idx)
    directions = rng_for(args.split_seed, 2, args.generation_seed).normal(size=(args.components, args.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    selection_context = evaluation_context(dataset, "selection", directions)
    radius_limits = selection_context["tail_limits"]
    grid = make_grid(args)
    selection = {group: {} for group in args.groups}
    fit_costs = {group: {} for group in args.groups}
    for group in args.groups:
        for seed in args.seeds:
            print(f"Digit {args.fit_objective} fit OT-{group} seed {seed}", flush=True)
            teacher, teacher_cost = fit_velocity(dataset["latent"][idx["train"]], group, seed, args, device)
            residual, residual_cost = fit_residual(teacher, seed, args, device)
            fit_costs[group][seed] = dict(teacher_cost, **residual_cost)
            models = {"teacher": {name: value.cpu() for name, value in teacher.state_dict().items()},
                      "residual": {name: value.cpu() for name, value in residual.state_dict().items()}}
            atomic_torch_save(args.out / "weights" / f"group{group}_seed{seed}.pt", models)
            selection[group][seed] = evaluate(
                teacher, residual, "selection", dataset, grid, directions, radius_limits, args, device)
            write_json(args.out / "selection" / f"group{group}_seed{seed}.json", selection[group][seed])
            print(f"Digit OT-{group} seed {seed} selection complete, {teacher_cost['train_seconds']:.2f}s fit",
                  flush=True)

    policy = choose(selection, grid, _BUDGETS)
    write_json(args.out / "locked_policy.json", {"policy": policy, "selection_only": True, "grid": grid})
    print("Selection locked. Beginning audit.", flush=True)

    dataset["latent"][idx["audit"]] = pca.transform(dataset["raw_pixels"][idx["audit"]]) / dataset["pca_scale"]
    audit = {group: {} for group in args.groups}
    for group in args.groups:
        for seed in args.seeds:
            weights = torch.load(args.out / "weights" / f"group{group}_seed{seed}.pt",
                                 map_location=device, weights_only=True)
            teacher = DigitVelocity(args.components, args.width, args.depth).to(device).eval()
            residual = BudgetResidual(args.components, args.width, args.depth).to(device).eval()
            teacher.load_state_dict(weights["teacher"])
            residual.load_state_dict(weights["residual"])
            audit[group][seed] = evaluate(
                teacher, residual, "audit", dataset, grid, directions, radius_limits, args, device)
            write_json(args.out / "audit" / f"group{group}_seed{seed}.json", audit[group][seed])
    audit_summary = summarize(audit, args)
    locked_audit = {group: {budget: {rule: {"setting": name, **grid[name], **audit_summary[group][name]}
                              for rule, name in choices.items()
                              if rule != "selection_sw2_ceiling" and name is not None}
                            for budget, choices in budgets.items()} for group, budgets in policy.items()}
    audit_context = evaluation_context(dataset, "audit", directions, radius_limits)
    write_json(args.out / "summary.json", {
        "protocol": proto,
        "fit_costs": fit_costs,
        "selection_sw2_and_support": summarize(selection, args),
        "audit": audit_summary,
        "locked_audit": locked_audit,
        "locked_audit_paired_contrasts": compare_policies(audit, policy, args),
        "train_only_classifier_accuracy": {"selection": selection_context["classifier_accuracy"],
                                           "audit": audit_context["classifier_accuracy"]},
        "anchor_limits_from_selection": radius_limits.tolist(),
        "target_tail_fractions": {"selection": selection_context["target_tail_fractions"],
                                  "audit": audit_context["target_tail_fractions"]},
    })


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--groups", type=int, nargs="+", choices=_GROUPS, default=list(_GROUPS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43, 61, 89])
    parser.add_argument("--split-seed", type=int, default=_SPLIT_SEED)
    parser.add_argument("--generation-seed", type=int, default=_GENERATION_SEED)
    parser.add_argument("--components", type=int, default=12)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--fit-updates", type=int, default=5000)
    parser.add_argument("--residual-updates", type=int, default=1400)
    parser.add_argument("--query-points", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--jitter", type=float, default=0.04)
    parser.add_argument("--directions", type=int, default=128)
    parser.add_argument("--selection-repeats", type=int, default=3)
    parser.add_argument("--audit-repeats", type=int, default=6)
    parser.add_argument("--fit-objective", choices=("velocity", "global", "local"), default="velocity")
    parser.add_argument("--rollout-warmup", type=int, default=800)
    parser.add_argument("--rollout-ramp", type=int, default=600)
    parser.add_argument("--rollout-budgets", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--endpoint-batch", type=int, default=128)
    parser.add_argument("--rollout-projections", type=int, default=32)
    parser.add_argument("--bandwidth-neighbors", type=int, default=12)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--local-weight", type=float, default=0.35)
    args = parser.parse_args(argv)
    if not 1 <= args.components <= 64:
        parser.error("--components must be in [1,64].")
    if min(args.width, args.depth, args.fit_updates, args.residual_updates, args.query_points, args.batch,
           args.directions, args.selection_repeats, args.audit_repeats) <= 0:
        parser.error("Model, training, and evaluation sizes must be positive.")
    if not np.isfinite(args.jitter) or args.jitter < 0 or any(args.batch % group for group in args.groups):
        parser.error("Use nonnegative finite jitter and a batch that is divisible by each OT group.")
    if not 0 <= args.split_seed <= 2**32 - 3 or args.generation_seed < 0 or min(args.seeds) < 0:
        parser.error("Seeds must be nonnegative. The split seed must leave room for two split offsets.")
    if args.fit_objective != "velocity":
        if not 0 <= args.rollout_warmup < args.fit_updates:
            parser.error("At least one optimization step must follow the rollout warmup.")
        if min(args.rollout_ramp, args.endpoint_batch, args.rollout_projections, *args.rollout_budgets) < 1:
            parser.error("Rollout sizes must be positive.")
        if args.endpoint_batch > args.batch or args.bandwidth_neighbors < 1:
            parser.error("Endpoint batch must fit in a training batch and bandwidth neighbors within the train data.")
        if not all(np.isfinite(x) and x >= 0 for x in (args.global_weight, args.local_weight)):
            parser.error("Rollout objective weights must be nonnegative and finite.")
    if args.out is None:
        name = "digits" if args.fit_objective == "velocity" else f"digits_{args.fit_objective}"
        args.out = ROOT / "reproduction" / "overnight" / name
    return args


if __name__ == "__main__":
    run(parse_args())
