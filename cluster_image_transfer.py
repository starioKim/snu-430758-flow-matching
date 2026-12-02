"""Train-only density selection and cluster-local flow on Digits, MNIST or Fashion-MNIST."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from torch import nn

import digit_transfer as digits
import mnist_transfer as mnist
from cluster_flow import ClusterPrior
from flow import ROOT, assignment, read_config, write_json
from train import configure_device, solve, synchronize


BASE = ROOT / "reproduction" / "overnight"
FAMILIES = ("full", "diagonal", "spherical")
GRID = (("euler", 1, 1), ("euler", 2, 1), ("midpoint", 2, 2),
        ("euler", 4, 1), ("midpoint", 4, 2))
METRICS = ("sw2", "nn_radius_w1", "class_tv", "sample_above_selection_p95")
PROTOCOL_KEYS = (
    "components", "width", "depth", "batch", "fit_updates", "jitter", "split_seed", "generation_seed",
    "directions", "selection_repeats", "audit_repeats", "pca_global_scale", "split_sizes",
    "train_limit", "selection_limit", "audit_limit", "anchor_points", "eval_points", "dataset_sha256",
    "audit_exclusion_sha256",
)


def archive_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def verify_official_domain(config, dataset, folder):
    digest, source, _ = mnist.dataset_identity(dataset)
    identity = (config.get("dataset_kind", "mnist"), config.get("dataset_sha256"), config.get("source_url"),
                config.get("official_test_separate"))
    if identity != (dataset, digest, source, True):
        raise ValueError(f"{folder} is not an archive of the official {dataset} train/test protocol.")


def read_baselines(args):
    defaults = {"digits": "digits_split2", "mnist": "mnist_confirm" if args.mnist_complement else "mnist",
                "fashion": "fashion_confirm_cpu"}[args.dataset]
    official = args.dataset != "digits"
    folders = {
        "velocity": args.velocity_baseline or BASE / f"{defaults}_velocity",
        "global": args.global_baseline or BASE / f"{defaults}_global",
    }
    protocol = None
    shared_seeds = None
    exclusions = {}
    for name, folder in folders.items():
        config = read_config(folder / "protocol.json")
        if config["fit_objective"] != name or args.group not in config["groups"]:
            raise ValueError(f"Incorrect objective or OT group in {folder}.")
        if protocol is not None and any(protocol.get(key) != config.get(key) for key in PROTOCOL_KEYS):
            raise ValueError("Velocity and global archives have different data or training protocols.")
        protocol = config if protocol is None else protocol
        seeds = set(config["seeds"])
        shared_seeds = seeds if shared_seeds is None else shared_seeds.intersection(seeds)
        if official:
            verify_official_domain(config, args.dataset, folder)
            exclusions[name] = mnist.read_exclusion(folder, config)
    seeds = protocol["seeds"] if args.seeds is None else args.seeds
    if not set(seeds).issubset(shared_seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use unique seeds from the existing paired archives.")
    archived = SimpleNamespace(**protocol)
    if official:
        excluded = exclusions["velocity"]
        if not np.array_equal(excluded, exclusions["global"]):
            raise ValueError("Velocity and global archives exclude different official test images.")
        if (args.mnist_complement or args.dataset == "fashion") and not len(excluded):
            raise ValueError("A confirmation run requires baseline archives with a frozen exclusion list.")
        if len(excluded):
            earlier = args.old_fashion_split if args.dataset == "fashion" else args.old_mnist_split
            earlier_protocol = earlier.with_name("protocol.json")
            if args.dataset == "fashion" or earlier_protocol.is_file():
                verify_official_domain(read_config(earlier_protocol), args.dataset, earlier.parent)
            previous_ids = mnist.prior_audit_indices(earlier)
            if not np.array_equal(excluded, previous_ids):
                raise ValueError("Frozen exclusions differ from the earlier official audit cloud IDs.")
            archived.earlier_audit_split = earlier
        eligible = mnist._TEST_COUNT - len(excluded)
        expected = min(archived.audit_limit or eligible, eligible)
        if expected != archived.split_sizes["audit"]:
            raise ValueError("The archived audit pool size does not match its frozen exclusions and limit.")
        archived.audit_exclusion = excluded
    return folders, archived, seeds


def digit_clouds(dataset, split, directions, protocol, radius_limits=None):
    context = digits.evaluation_context(dataset, split, directions, radius_limits)
    stream = 3 if split == "selection" else 4
    repeats = protocol.selection_repeats if split == "selection" else protocol.audit_repeats
    rng = digits.rng_for(protocol.split_seed, stream, protocol.generation_seed)
    starts = rng.standard_normal((repeats * context["size"], protocol.components), dtype=np.float32)
    return [context] * repeats, starts, np.tile(dataset["indices"][split], (repeats, 1)), context["tail_limits"]


def training_data(args, protocol, directions):
    if args.dataset == "digits":
        dataset = digits.prepare(protocol.components, protocol.split_seed)
        indices = dataset["indices"]
        selection = digit_clouds(dataset, "selection", directions, protocol)
        train = dataset["latent"][indices["train"]]
        raw = dataset["raw_pixels"][indices["train"]]

        def audit():
            idx = indices["audit"]
            dataset["latent"][idx] = dataset["pca"].transform(dataset["raw_pixels"][idx]) / dataset["pca_scale"]
            return digit_clouds(dataset, "audit", directions, protocol, selection[-1]), {}

        train_indices = {key: value for key, value in indices.items() if key != "audit"}
        return train, raw, dataset, selection, train_indices, audit

    protocol.dataset = args.fashion_data if args.dataset == "fashion" else args.mnist_data
    protocol.dataset_kind = args.dataset
    digest, _, _ = mnist.acquire_official(protocol.dataset, protocol.dataset_kind)
    if digest != protocol.dataset_sha256:
        raise ValueError("Verified dataset does not match the archived baseline dataset hash.")
    pca, scale, train, metrics, selection_pool, indices = mnist.prepare_training(protocol)
    pixels, _ = mnist.load_partition(protocol.dataset, protocol.dataset_kind, "train")
    raw = mnist.flatten(pixels[indices["train"]])
    selection = mnist.prepare_clouds(selection_pool, metrics, directions, "selection", protocol)
    train_indices = {**indices, "selection_cloud_indices": selection[2]}

    def audit():
        pool = mnist.load_audit(protocol, pca, scale)
        excluded = protocol.audit_exclusion
        if (len(pool[2]) != protocol.split_sizes["audit"]
                or np.intersect1d(pool[2], excluded, assume_unique=True).size):
            raise ValueError("Loaded official audit images differ from the frozen eligible pool.")
        if not protocol.audit_limit:
            expected = np.setdiff1d(np.arange(mnist._TEST_COUNT), excluded, assume_unique=True)
            if not np.array_equal(np.sort(pool[2]), expected):
                raise ValueError("Loaded official audit pool is not exactly the frozen complement.")
        pack = mnist.prepare_clouds(pool, metrics, directions, "audit", protocol, selection[-1])
        audit_indices = {"audit": pool[2] + mnist._TRAIN_COUNT,
                         "audit_cloud_indices": pack[2] + mnist._TRAIN_COUNT}
        return (pack[0], pack[1], audit_indices["audit_cloud_indices"], pack[3]), audit_indices

    return train, raw, metrics, selection, train_indices, audit


def verify_indices(folders, indices):
    for folder in folders.values():
        with np.load(folder / "split_indices.npz", allow_pickle=False) as saved:
            for name, actual in indices.items():
                if not np.array_equal(saved[name], actual):
                    raise ValueError(f"Reconstructed {name} does not match {folder}.")


def verify_cloud_starts(folders, protocol, split, starts):
    digest = hashlib.sha256(starts.tobytes()).hexdigest()
    if hasattr(protocol, "audit_exclusion"):
        for folder in folders.values():
            path = folder / "cloud_provenance.json"
            if not path.exists() and not len(protocol.audit_exclusion):
                continue
            archived = read_config(path)
            if (archived["dataset_sha256"] != protocol.dataset_sha256
                    or archived[f"{split}_starts_sha256"] != digest):
                raise ValueError(f"Reconstructed {split} starts do not match {folder}.")
    return digest


def inner_features(raw, args, protocol, indices):
    rng = np.random.default_rng(np.random.SeedSequence([protocol.split_seed, args.inner_seed]))
    partition = rng.permutation(len(raw))
    count = int(round(args.inner_fraction * len(raw)))
    val, fit = partition[:count], partition[count:]
    if count < 2 or len(fit) <= max(max(args.k_values), protocol.components):
        raise ValueError("The inner density split is too small for the requested K and PCA grid.")
    randomized = args.dataset != "digits"
    model = PCA(n_components=protocol.components, svd_solver="randomized" if randomized else "full",
                random_state=args.inner_seed)
    x = model.fit_transform(raw[fit])
    moment = float(np.sqrt(np.mean(x**2)))
    return x / moment, model.transform(raw[val]) / moment, indices[fit], indices[val]


def partition(points, k, seed, args):
    model = (MiniBatchKMeans(n_clusters=k, n_init=args.kmeans_restarts, random_state=seed, batch_size=2048)
             if len(points) >= args.minibatch_threshold
             else KMeans(n_clusters=k, n_init=args.kmeans_restarts, random_state=seed))
    labels = model.fit_predict(points)
    return labels, type(model).__name__


def mixture_factors(points, labels, k, args, jitter):
    dimensions = points.shape[1]
    counts = np.bincount(labels, minlength=k)
    if min(counts) < 2:
        raise ValueError("Each fitted component needs at least two training points.")
    identity = np.eye(dimensions)
    means, factors = [], {family: [] for family in FAMILIES}
    for cluster in range(k):
        batch = points[labels == cluster].astype(np.float64)
        mean = batch.mean(axis=0)
        centered = batch - mean
        covariance = centered.T @ centered / (len(batch) - 1)
        typical_variance = np.trace(covariance) / dimensions
        regularization = max(args.ridge * typical_variance, 1e-6) + jitter**2
        means.append(mean)
        factors["full"].append(np.linalg.cholesky(covariance + regularization * identity))
        factors["diagonal"].append(np.diag(np.sqrt(np.diagonal(covariance) + regularization)))
        factors["spherical"].append(np.sqrt(typical_variance + regularization) * identity)
    means = np.stack(means)
    return counts, {name: (counts / len(points), means, np.stack(matrix)) for name, matrix in factors.items()}


def log_density(mixture, targets):
    probabilities, means, matrices = mixture
    component_scores = []
    for weight, mean, matrix in zip(probabilities, means, matrices, strict=True):
        values = solve_triangular(matrix, (targets - mean).T, lower=True, check_finite=False)
        normalizer = np.log(np.diag(matrix)).sum() + targets.shape[1] * np.log(2 * np.pi) / 2
        component_scores.append(np.log(weight) - normalizer - np.sum(values**2, axis=0) / 2)
    return float(logsumexp(component_scores, axis=0).mean())


def select_priors(inner, validation, full_train, args, protocol, seed, device):
    started = perf_counter()
    grid = {}
    for k in args.k_values:
        labels, estimator = partition(inner, k, seed, args)
        try:
            counts, mixture = mixture_factors(inner, labels, k, args, protocol.jitter)
        except ValueError as error:
            grid[k] = {"error": str(error), "partition": estimator}
            continue
        grid[k] = {"density": {name: log_density(candidate, validation) for name, candidate in mixture.items()},
                   "partition": estimator, "min_component_count": int(min(counts))}
    valid = [k for k in args.k_values if "density" in grid[k]]
    if not valid:
        raise ValueError("Every candidate K had an underpopulated inner component.")
    choices = {
        family: sorted(valid, key=lambda k: (-grid[k]["density"][family], k)) for family in FAMILIES
    }
    grid_seconds = perf_counter() - started
    by_k = {}
    candidates, time_by_k, locked = {}, {}, {}
    for family in FAMILIES:
        for k in choices[family]:
            if k not in by_k:
                before = perf_counter()
                labels, estimator = partition(full_train, k, seed, args)
                try:
                    counts, fitted = mixture_factors(full_train, labels, k, args, protocol.jitter)
                except ValueError:
                    by_k[k] = None
                else:
                    by_k[k] = (labels, counts, fitted, estimator)
                time_by_k[k] = perf_counter() - before
            if by_k[k] is None:
                continue
            labels, counts, fitted, estimator = by_k[k]
            prior = ClusterPrior(*fitted[family]).to(device)
            candidates[family] = (prior, labels)
            locked[family] = {"k": k, "inner_mean_log_likelihood": grid[k]["density"][family],
                              "min_component_count": int(min(counts)), "final_partition": estimator,
                              "final_fit_seconds": time_by_k[k]}
            break
    if len(locked) != len(FAMILIES):
        raise ValueError("No density-ranked prior could be refit on the complete training pool.")
    winner = min(locked, key=lambda family: (-locked[family]["inner_mean_log_likelihood"],
                                             locked[family]["k"], FAMILIES.index(family)))
    return candidates, {"density_candidates": grid, "families": locked, "winner": winner,
                         "inner_search_seconds": grid_seconds, "full_prior_refits_seconds": time_by_k}


class LocalField(nn.Module):
    def __init__(self, dims, k, embedding, width, depth):
        super().__init__()
        self.embedding = nn.Embedding(k, embedding)
        self.field = digits.dense(dims + 1 + embedding, dims, width, depth, zero_terminal=True)

    def forward(self, points, time, embedding):
        return self.field(torch.cat((points, time, embedding), dim=1))


class Conditioned:
    def __init__(self, field, embedding):
        self.field = field
        self.embedding = embedding

    def at(self, time, points):
        return self.field(points, points.new_full((len(points), 1), time), self.embedding)


def fit_local(prior, labels, train, args, protocol, seed, device):
    torch.manual_seed(seed)
    started = perf_counter()
    factors = prior.factors.cpu().numpy()
    means = prior.means.cpu().numpy()
    k, dims = means.shape
    inverse = np.stack([np.linalg.inv(matrix).T for matrix in factors])
    bank = [(train[labels == index] - means[index]) @ inverse[index] for index in range(k)]
    preparation = perf_counter() - started
    model = LocalField(dims, k, args.embedding, protocol.width, protocol.depth).to(device)
    optimizer, ema = digits.optimizer_and_ema(model, device)
    rng = digits.rng_for(seed, 21, protocol.generation_seed)
    probabilities = prior.probabilities.cpu().numpy()
    batch, updates = protocol.batch, args.updates or protocol.fit_updates
    times, costs = 0.0, 0.0
    visits = np.zeros(k, dtype=np.int64)
    synchronize(device)
    started = perf_counter()
    for step in range(updates):
        cluster = rng.choice(k, p=probabilities)
        visits[cluster] += 1
        source = rng.standard_normal((batch, dims), dtype=np.float32)
        targets = bank[cluster][rng.integers(len(bank[cluster]), size=batch)]
        perturbation = rng.standard_normal((batch, dims), dtype=np.float32) @ inverse[cluster]
        targets = targets + protocol.jitter * perturbation
        t = rng.random((batch, 1), dtype=np.float32)
        before = perf_counter()
        pairs = targets[assignment(source, targets, args.group)]
        times += perf_counter() - before
        delta = pairs - source
        costs += float(np.mean(np.sum(delta**2, axis=1)))
        x = torch.as_tensor(source + t * delta, device=device)
        ts = torch.as_tensor(t, device=device)
        expected = torch.as_tensor(delta, device=device)
        context = model.embedding.weight[cluster].expand(batch, -1)
        loss = (model(x, ts, context) - expected).square().mean()
        digits.update(optimizer, ema, model, loss, step, updates)
    synchronize(device)
    return ema.module.eval(), {
        "local_bank_seconds": preparation, "local_flow_seconds": perf_counter() - started,
        "assignment_seconds": times, "mean_whitened_pair_cost": costs / updates,
        "cluster_visits": visits.tolist(), "updates": updates, "last_loss": float(loss.detach()),
    }


@torch.inference_mode()
def sample(prior, model, points, solver="euler", steps=1):
    values, components = prior.route(points)
    if model is not None:
        field = Conditioned(model, model.embedding(components))
        values = solve(field, values, solver, steps, device_output=True)
    return prior.decode(values, components)


def prior_state(prior):
    return {field: getattr(prior, field).cpu() for field in ("probabilities", "means", "factors")}


def restore(path, protocol, args, device):
    states = torch.load(path, weights_only=True, map_location="cpu")
    mixture = {name: ClusterPrior(**fields).to(device) for name, fields in states["priors"].items()}
    for prior in mixture.values():
        prior.sort_by_prototype = getattr(args, "sort_by_prototype", False)
    winner = states["winner"]
    k = len(mixture[winner].probabilities)
    model = LocalField(protocol.components, k, args.embedding, protocol.width, protocol.depth).to(device).eval()
    model.load_state_dict(states["local"])
    return mixture, winner, model


def repeat_latency(sampler, points, args, device):
    if not args.timing_repetitions:
        return None
    starts = points[:args.timing_batch]
    for _ in range(3):
        sampler(starts)
    synchronize(device)
    values = []
    for _ in range(args.timing_repetitions):
        before = perf_counter()
        sampler(starts)
        synchronize(device)
        values.append((perf_counter() - before) * 1000)
    return float(np.median(values))


def measures(sampler, starts, pack, dataset, directions):
    contexts = pack[0]
    results = sampler(starts).cpu().numpy().reshape(len(contexts), contexts[0]["size"], -1)
    if not np.isfinite(results).all():
        raise RuntimeError("Sampler returned non-finite image coefficients.")
    rows = [digits.measure(points, context, dataset, directions)
            for points, context in zip(results, contexts, strict=True)]
    return {metric: [row[metric] for row in rows] for metric in rows[0]}


def baseline_samplers(folder, args, protocol, seed, device):
    path = folder / "weights" / f"group{args.group}_seed{seed}.pt"
    states = torch.load(path, weights_only=True, map_location="cpu")
    model = digits.DigitVelocity(protocol.components, protocol.width, protocol.depth).to(device).eval()
    model.load_state_dict(states["teacher"])
    return {f"{method}_{calls}": lambda points, method=method, steps=calls // per_step: solve(
        model, points, method, steps, device_output=True) for method, calls, per_step in GRID}


def eval_seed(args, protocol, folders, seed, pack, dataset, directions, device, split, run_metadata):
    states, winner, local = restore(args.output / "weights" / f"seed{seed}.pt", protocol, args, device)
    points = torch.from_numpy(pack[1]).to(device)
    samplers = {f"affine_{name}": lambda starts, prior=prior: sample(prior, None, starts)
                for name, prior in states.items()}
    samplers.update({f"cluster_{method}_{calls}": lambda starts, method=method, steps=calls // per_step: sample(
        states[winner], local, starts, method, steps) for method, calls, per_step in GRID})
    for baseline, folder in folders.items():
        samplers.update({f"{baseline}_{name}": sampler for name, sampler in baseline_samplers(
            folder, args, protocol, seed, device).items()})
    metrics = {}
    latency = {}
    timing_rng = digits.rng_for(seed, 25, protocol.generation_seed)
    for index in timing_rng.permutation(len(samplers)):
        name = list(samplers)[index]
        sampler = samplers[name]
        metrics[name] = measures(sampler, points, pack, dataset, directions)
        if split == "audit":
            latency[name] = repeat_latency(sampler, points, args, device)
    metrics["affine_selected"] = metrics[f"affine_{winner}"]
    if latency:
        latency["affine_selected"] = latency[f"affine_{winner}"]
    result = {"metrics": metrics, "sample_ms_per_batch": latency, "actual_batch": min(len(points), args.timing_batch)}
    if split == "audit":
        replay = {}
        for name, folder in folders.items():
            archived = read_config(folder / "audit" / f"group{args.group}_seed{seed}.json")
            replay[name] = {
                setting: {metric: float(np.mean(metrics[f"{name}_{setting}"][metric]) - expected[metric])
                          for metric in METRICS}
                for setting, expected in archived.items() if f"{name}_{setting}" in metrics
            }
        result["baseline_replay_deltas"] = replay
    width, depth, dims = protocol.width, protocol.depth, protocol.components
    baseline_call = width * (2 * dims + 1) + (depth - 1) * width**2
    local_call = baseline_call + width * args.embedding
    result["inference_compute"] = {
        name: ({"nfe": 0, "macs": dims**2} if name.startswith("affine_")
               else {"nfe": int(name.rsplit("_", 1)[1]),
                     "macs": int(name.rsplit("_", 1)[1]) * (local_call if name.startswith("cluster_") else baseline_call)
                     + (dims**2 if name.startswith("cluster_") else 0)})
        for name in metrics
    }
    result["winner"] = winner
    result["fit_costs"] = run_metadata
    return result


def summarize(audit, seeds, args):
    first = audit[str(seeds[0])]["metrics"]
    clouds = len(next(iter(first.values()))["sw2"])
    rng = np.random.default_rng(args.bootstrap_seed)
    seed_ids = rng.integers(len(seeds), size=(args.bootstrap_draws, len(seeds)))
    cloud_ids = rng.integers(clouds, size=(args.bootstrap_draws, clouds))

    def estimate(values):
        bootstrap = values[seed_ids[:, :, None], cloud_ids[:, None, :]].mean(axis=(1, 2))
        return {"mean": float(values.mean()), "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}

    scores = {
        name: {metric: np.array([audit[str(seed)]["metrics"][name][metric] for seed in seeds])
               for metric in METRICS} for name in first
    }
    pairs = []
    for method, calls, _ in GRID:
        for baseline in ("velocity", "global"):
            pairs.extend([(f"cluster_{method}_{calls}", f"{baseline}_{method}_{calls}"),
                          ("affine_selected", f"{baseline}_{method}_{calls}")])
        pairs.append((f"cluster_{method}_{calls}", "affine_selected"))
    pairs.extend((("affine_full", "affine_diagonal"), ("affine_full", "affine_spherical")))
    return {
        "metrics": {name: {metric: estimate(values) for metric, values in row.items()}
                    for name, row in scores.items()},
        "paired_differences": {
            f"{left}_minus_{right}": {metric: estimate(scores[left][metric] - scores[right][metric])
                                      for metric in METRICS} for left, right in pairs
        },
    }


def run(args, device):
    folders, protocol, seeds = read_baselines(args)
    excluded = getattr(protocol, "audit_exclusion", np.empty(0, dtype=np.int64))
    exclusion_sha = getattr(protocol, "audit_exclusion_sha256", None)
    default_name = f"{args.dataset}_confirm_cluster" if len(excluded) else f"{args.dataset}_cluster"
    args.output = args.output or BASE / default_name
    if any(folder.resolve() == args.output.resolve() for folder in folders.values()):
        raise ValueError("Cluster output must be separate from the original baseline archives.")
    frozen = args.output / "locked_protocol.json"
    if frozen.exists() and read_config(frozen).get("audit_exclusion_sha256") != exclusion_sha:
        raise ValueError("Use a separate output directory for a different official audit pool.")
    baseline_reports = {name: read_config(folder / "summary.json") for name, folder in folders.items()}
    settings = {
        name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()
        if name != "output"
    }
    settings["source_sha256"] = archive_sha(Path(__file__))
    directions = digits.rng_for(protocol.split_seed, 2, protocol.generation_seed).normal(
        size=(protocol.components, protocol.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    train, raw, dataset, selection, indices, open_audit = training_data(args, protocol, directions)
    verify_indices(folders, indices)
    selection_sha = verify_cloud_starts(folders, protocol, "selection", selection[1])
    before = perf_counter()
    inner, density, inner_indices, density_indices = inner_features(raw, args, protocol, indices["train"])
    inner_projection_seconds = perf_counter() - before
    exclusions = {"excluded_test_indices": excluded} if len(excluded) else {}
    save_arrays(args.output / "selection_inputs.npz", **indices, **exclusions, inner_fit=inner_indices,
                inner_density=density_indices, selection_starts=selection[1], selection_clouds=selection[2],
                directions=directions)
    records = {}
    selections = {}
    device_label = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    for seed in seeds:
        path = args.output / "weights" / f"seed{seed}.pt"
        metadata = path.with_suffix(".json")
        fingerprint = {
            "settings": settings, "seed": seed, "train_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
            "original_protocol": {key: getattr(protocol, key, None) for key in PROTOCOL_KEYS},
            "device": device_label, "torch": torch.__version__, "sklearn": sklearn.__version__,
        }
        cached = read_config(metadata) if path.exists() and metadata.exists() else {}
        if cached.get("fingerprint") == fingerprint and archive_sha(path) == cached["weights_sha256"]:
            print(f"Reuse {args.dataset} unsupervised cluster transfer, seed {seed}", flush=True)
            choices, costs, winner = cached["choices"], cached["costs"], cached["choices"]["winner"]
        else:
            print(f"Fit {args.dataset} unsupervised cluster transfer, seed {seed}", flush=True)
            priors, choices = select_priors(inner, density, train, args, protocol, seed, device)
            winner = choices["winner"]
            model, costs = fit_local(*priors[winner], train, args, protocol, seed, device)
            digits.atomic_torch_save(path, {
                "winner": winner, "priors": {name: prior_state(prior) for name, (prior, _) in priors.items()},
                "local": {name: value.cpu() for name, value in model.state_dict().items()},
            })
            write_json(metadata, {"fingerprint": fingerprint, "choices": choices, "costs": costs,
                                  "weights_sha256": archive_sha(path)})
        search = inner_projection_seconds + choices["inner_search_seconds"]
        baseline_costs = {
            name: {
                "fit_seconds": archived["fit_costs"][str(args.group)][str(seed)]["train_seconds"],
                "device": archived["protocol"].get("device_name"),
            }
            for name, archived in baseline_reports.items()
        }
        records[str(seed)] = {
            **choices, "local": costs, "baselines": baseline_costs,
            "inner_projection_seconds_shared": inner_projection_seconds,
            "training_jitter_std": protocol.jitter, "prior_added_jitter_variance": protocol.jitter**2,
            "affine_end_to_end_seconds": {
                name: search + details["final_fit_seconds"] for name, details in choices["families"].items()
            },
            "cluster_end_to_end_seconds": search + choices["families"][winner]["final_fit_seconds"]
            + costs["local_bank_seconds"] + costs["local_flow_seconds"],
            "weights_sha256": archive_sha(path),
        }
        selections[str(seed)] = eval_seed(args, protocol, folders, seed, selection, dataset, directions,
                                         device, "selection", records[str(seed)])
    lock = {"selection_only": True, "prior_choice_uses_inner_train_density_only": True,
            "all_budgets_fixed_before_official_audit": True, "grid": GRID, "seeds": seeds,
            "audit_exclusion_sha256": exclusion_sha, "excluded_official_test_count": len(excluded),
            "choices_by_seed": records, "selection_inputs_sha256": archive_sha(args.output / "selection_inputs.npz")}
    write_json(args.output / "locked_protocol.json", lock)
    write_json(args.output / "selection.json", selections)
    print("Cluster fits and fixed budgets locked. Opening held-out audit.", flush=True)
    audit, extra_indices = open_audit()
    if args.dataset == "digits":
        extra_indices = {"audit": audit[2][0]}
    verify_indices(folders, extra_indices)
    audit_sha = verify_cloud_starts(folders, protocol, "audit", audit[1])
    save_arrays(args.output / "audit_inputs.npz", **extra_indices, audit_starts=audit[1],
                audit_clouds=audit[2], directions=directions)
    audit_results = {
        str(seed): eval_seed(args, protocol, folders, seed, audit, dataset, directions,
                             device, "audit", records[str(seed)]) for seed in seeds
    }
    write_json(args.output / "audit_by_seed.json", audit_results)
    write_json(args.output / "summary.json", {
        "dataset": args.dataset, "components": protocol.components, "seeds": seeds, "group": args.group,
        "settings": settings,
        "training_device": device_label, "torch": torch.__version__, "sklearn": sklearn.__version__,
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "original_baseline_protocol": {
            key: getattr(protocol, key, None) for key in PROTOCOL_KEYS},
        "same_neural_update_count_as_baselines": not args.updates or args.updates == protocol.fit_updates,
        "split_size": {"train": len(train), "inner_fit": len(inner), "inner_density": len(density),
                       "audit_clouds": len(audit[0]), "audit_points_per_cloud": audit[0][0]["size"]},
        "audit_inputs_sha256": archive_sha(args.output / "audit_inputs.npz"),
        "starts_sha256": {"selection": selection_sha, "audit": audit_sha},
        "audit_exclusion_sha256": exclusion_sha, "excluded_official_test_count": len(excluded),
        "earlier_audit_split_archive_sha256": archive_sha(protocol.earlier_audit_split) if len(excluded) else None,
        "baseline_archive_sha256": {
            name: {field: archive_sha(folder / field) for field in ("protocol.json", "split_indices.npz")}
            for name, folder in folders.items()
        },
        "frozen_lock_sha256": archive_sha(args.output / "locked_protocol.json"),
        "audit_repeated_same_target_cloud": args.dataset == "digits",
        "fit_by_seed": records,
        "timing_batch_and_compute": {key: audit_results[str(seeds[0])][key]
                                     for key in ("actual_batch", "inference_compute")},
        "inference_ms_by_seed": {seed: value["sample_ms_per_batch"] for seed, value in audit_results.items()},
        "bootstrap_draws": args.bootstrap_draws, **summarize(audit_results, seeds, args),
    })


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("digits", "mnist", "fashion"), default="digits")
    parser.add_argument("--mnist-data", type=Path, default=BASE / "datasets" / "mnist.npz")
    parser.add_argument("--fashion-data", type=Path, default=BASE / "datasets" / "fashion_mnist",
                        help="Cache for the official Fashion-MNIST gzip archives.")
    parser.add_argument("--mnist-complement", action="store_true",
                        help="Require matching frozen official test exclusions in both MNIST baselines.")
    parser.add_argument("--old-mnist-split", type=Path, default=BASE / "mnist_velocity" / "split_indices.npz",
                        help="Earlier official test audit cloud archive defining the exclusion set.")
    parser.add_argument("--old-fashion-split", type=Path, default=BASE / "fashion_velocity" / "split_indices.npz",
                        help="Earlier Fashion-MNIST audit cloud archive defining the required exclusions.")
    parser.add_argument("--velocity-baseline", type=Path)
    parser.add_argument("--global-baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sort-by-prototype", action="store_true",
                        help="Group exact CPU local affine maps by prototype at batches of 1,024 and up.")
    parser.add_argument("--group", type=int, choices=(16, 64), default=16)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--updates", type=int, help="Use the original neural update count unless explicitly overridden.")
    parser.add_argument("--k-values", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    parser.add_argument("--kmeans-restarts", type=int, default=5)
    parser.add_argument("--minibatch-threshold", type=int, default=8192)
    parser.add_argument("--ridge", type=float, default=0.003)
    parser.add_argument("--inner-fraction", type=float, default=0.2)
    parser.add_argument("--inner-seed", type=int, default=991417)
    parser.add_argument("--embedding", type=int, default=8)
    parser.add_argument("--timing-batch", type=int, default=1024)
    parser.add_argument("--timing-repetitions", type=int, default=12)
    parser.add_argument("--bootstrap-draws", type=int, default=4000)
    parser.add_argument("--bootstrap-seed", type=int, default=375923)
    args = parser.parse_args()
    if args.mnist_complement and args.dataset != "mnist":
        parser.error("--mnist-complement requires --dataset mnist.")
    if args.sort_by_prototype and args.device != "cpu":
        parser.error("--sort-by-prototype is a CPU backend.")
    args.k_values = sorted(set(args.k_values))
    if (min(args.k_values) < 2 or not 0 < args.inner_fraction < 0.5 or not np.isfinite(args.ridge)
            or args.ridge <= 0 or min(args.kmeans_restarts, args.minibatch_threshold, args.embedding,
                                      args.timing_batch, args.bootstrap_draws) < 1
            or args.timing_repetitions < 0 or args.updates is not None and args.updates < 1):
        parser.error("Use positive training and timing sizes and a nonempty inner validation fraction below one half.")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments, configure_device(arguments.device))
