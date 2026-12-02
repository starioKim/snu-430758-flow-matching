"""Stress-test the paired flow objectives on the official MNIST test set."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from digit_transfer import (
    DigitVelocity,
    atomic_torch_save,
    choose,
    coarse,
    compare_policies,
    evaluation_context,
    fit_velocity,
    measure,
    rng_for,
    summarize,
)
from flow import ROOT, read_config, write_json
from train import configure_device, solve


MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
_SPLIT_SEED = 610714
_GENERATION_SEED = 193177
_BUDGETS = (2, 4)
_TRAIN_COUNT = 60000
_TEST_COUNT = 10000
_RK4_STEPS = 64


def dataset_identity(kind):
    if kind == "fashion":
        from fashion_mnist_data import DATASET_SHA256, SOURCE_URL

        return DATASET_SHA256, SOURCE_URL, "Fashion-MNIST 28x28"
    if kind != "mnist":
        raise ValueError(f"Unknown 28-by-28 dataset {kind}.")
    return MNIST_SHA256, MNIST_URL, "MNIST 28x28"


def load_partition(path, kind, split):
    if split not in ("train", "test"):
        raise ValueError(f"Unknown official dataset partition {split}.")
    if kind == "fashion":
        from fashion_mnist_data import load_test, load_training

        return (load_training if split == "train" else load_test)(path)
    with np.load(path, allow_pickle=False) as source:
        return source[f"x_{split}"], source[f"y_{split}"]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def acquire(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="mnist.", suffix=".download", delete=False) as file:
            temporary = Path(file.name)
        try:
            with urlopen(MNIST_URL, timeout=60) as source, temporary.open("wb") as file:
                shutil.copyfileobj(source, file)
            if sha256(temporary) != MNIST_SHA256:
                raise ValueError("Downloaded file does not match the upstream MNIST SHA256.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    digest = sha256(path)
    if digest != MNIST_SHA256:
        raise ValueError(f"Cached {path} does not match the upstream MNIST SHA256.")
    print(f"Verified official MNIST SHA256 {digest}", flush=True)
    return digest


def acquire_official(path, kind):
    identity = dataset_identity(kind)
    if kind == "fashion":
        from fashion_mnist_data import prepare

        digest = prepare(path)
    else:
        digest = acquire(path)
    if digest != identity[0]:
        raise ValueError("Verified source files differ from the official dataset identity.")
    return identity


def stratified_limit(indices, labels, count, seed):
    if count == 0 or count >= len(indices):
        return indices
    # Largest-remainder proportional allocation avoids requiring all classes in
    # the unused complement when a limit is close to the full split size.
    rng = np.random.default_rng(seed)
    by_class = [indices[labels[indices] == label] for label in range(10)]
    desired = count * np.array([len(bucket) for bucket in by_class]) / len(indices)
    take = np.floor(desired).astype(int)
    remainder = count - take.sum()
    take[np.argsort(-(desired - take), kind="stable")[:remainder]] += 1
    selected = np.concatenate([rng.choice(bucket, size=size, replace=False)
                               for bucket, size in zip(by_class, take, strict=True)])
    return rng.permutation(selected)


def flatten(images):
    return images.reshape(-1, 28 * 28).astype(np.float32) / 255


def prior_audit_indices(path):
    with np.load(path, allow_pickle=False) as archive:
        labels = archive["audit_cloud_indices"]
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("The older split must contain a two-dimensional official audit index array.")
    labels = np.sort(labels.ravel().astype(np.int64) - _TRAIN_COUNT)
    if len(labels) == 0 or labels[0] < 0 or labels[-1] >= _TEST_COUNT or np.any(np.diff(labels) == 0):
        raise ValueError("The older audit must contain distinct indices from the official test split.")
    return labels


def exclusion_fingerprint(excluded):
    return hashlib.sha256(excluded.tobytes()).hexdigest() if len(excluded) else None


def read_exclusion(directory, protocol):
    fingerprint = protocol.get("audit_exclusion_sha256")
    if fingerprint is None:
        return np.empty(0, dtype=np.int64)
    excluded = np.load(directory / "excluded_test_indices.npy", allow_pickle=False)
    if (excluded.ndim != 1 or excluded.dtype != np.int64 or len(excluded) == 0
            or excluded[0] < 0 or excluded[-1] >= _TEST_COUNT or np.any(np.diff(excluded) <= 0)
            or exclusion_fingerprint(excluded) != fingerprint):
        raise ValueError(f"Invalid archived official test exclusion list in {directory}.")
    return excluded


def audit_indices(labels, limit, seed, excluded=()):
    eligible = np.setdiff1d(np.arange(len(labels)), excluded, assume_unique=True)
    return stratified_limit(eligible, labels, limit, seed)


def prepare_training(args):
    pixels, labels = load_partition(args.dataset, getattr(args, "dataset_kind", "mnist"), "train")
    if pixels.shape != (_TRAIN_COUNT, 28, 28) or labels.shape != (_TRAIN_COUNT,):
        raise ValueError("Unexpected official training split shape.")
    train, selection = train_test_split(np.arange(_TRAIN_COUNT), test_size=6000,
                                        random_state=args.split_seed, stratify=labels)
    train = stratified_limit(train, labels, args.train_limit, args.split_seed + 1)
    selection = stratified_limit(selection, labels, args.selection_limit, args.split_seed + 2)
    anchors = stratified_limit(train, labels, args.anchor_points, args.split_seed + 3)
    if args.components > len(train) or len(np.unique(labels[train])) != 10:
        raise ValueError("The train subset must support the requested PCA width and have all ten classes.")
    model = PCA(n_components=args.components, svd_solver="randomized", random_state=args.split_seed)
    train_pixels = flatten(pixels[train])
    model.fit(train_pixels)
    projected = model.transform(train_pixels)
    scale = float(np.sqrt(np.mean(projected**2)))
    features = projected / scale
    selection_features = model.transform(flatten(pixels[selection])) / scale
    positions = np.empty(_TRAIN_COUNT, dtype=np.intp)
    positions[train] = np.arange(len(train))
    nearest = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(features[positions[anchors]])
    classifier = LogisticRegression(max_iter=1000, random_state=args.split_seed).fit(features, labels[train])
    return model, scale, features, {
        "classifier": classifier, "neighbors": nearest,
    }, (selection_features, labels[selection], selection), {"train": train, "selection": selection, "anchors": anchors}


def load_audit(args, pca, scale):
    pixels, labels = load_partition(args.dataset, getattr(args, "dataset_kind", "mnist"), "test")
    if pixels.shape != (_TEST_COUNT, 28, 28) or labels.shape != (_TEST_COUNT,):
        raise ValueError("Unexpected official test split shape.")
    indices = audit_indices(labels, args.audit_limit, args.split_seed + 4, getattr(args, "audit_exclusion", ()))
    return pca.transform(flatten(pixels[indices])) / scale, labels[indices], indices


def prepare_clouds(pool, metrics, directions, split, args, radius_limits=None):
    features, labels, ids = pool
    selection = split == "selection"
    rng = rng_for(args.split_seed, 3 if selection else 4, args.generation_seed)
    repeats = args.selection_repeats if selection else args.audit_repeats
    size = min(args.eval_points, len(features) // repeats)
    if size < 2:
        raise ValueError(f"The {split} subset is too small for {repeats} disjoint clouds.")
    rows = rng.permutation(len(features))[:repeats * size].reshape(repeats, size)
    if radius_limits is None:
        distances = metrics["neighbors"].kneighbors(features, return_distance=True)[0]
        radius_limits = np.quantile(distances, [0.05, 0.95])
    dataset = dict(metrics, latent=features, labels=labels)
    contexts = [evaluation_context(dict(dataset, indices={"cloud": cloud}), "cloud", directions, radius_limits)
                for cloud in rows]
    starts = rng.standard_normal((repeats * size, args.components), dtype=np.float32)
    return contexts, starts, ids[rows], radius_limits


def solver_grid(args):
    one_call = args.width * (2 * args.components + 1) + (args.depth - 1) * args.width**2
    grid = {f"{method}_{nfe}": {"base": (method, nfe), "nfe": nfe,
                              "strength": 0, "macs": nfe * one_call}
            for method in ("euler", "midpoint") for nfe in _BUDGETS}
    grid["reference"] = {"nfe": 4 * _RK4_STEPS, "macs": 4 * _RK4_STEPS * one_call}
    return grid


@torch.inference_mode()
def evaluate(model, grid, clouds, metrics, directions, device):
    contexts, starts, _, _ = clouds
    latents = torch.from_numpy(starts).to(device)
    scores = {}
    per_cloud = {}
    for name, config in grid.items():
        if name == "reference":
            output = solve(model, latents, "rk4", _RK4_STEPS, device_output=True)
        else:
            output = coarse(model, latents, *config["base"])
        samples = output.cpu().numpy().reshape(len(contexts), contexts[0]["size"], starts.shape[1])
        rows = [measure(sample, context, metrics, directions)
                for sample, context in zip(samples, contexts, strict=True)]
        scores[name] = {key: np.mean([row[key] for row in rows], axis=0).tolist() for key in rows[0]}
        per_cloud[name] = {key: [row[key] for row in rows] for key in rows[0]}
    return scores, per_cloud


def persist_model(path, model):
    atomic_torch_save(path, {"teacher": {key: value.cpu() for key, value in model.state_dict().items()}})


def cloud_mean(clouds, field):
    return np.mean([context[field] for context in clouds[0]], axis=0).tolist()


def starts_digest(clouds):
    return hashlib.sha256(clouds[1].tobytes()).hexdigest()


def audit_metric_close(name, current, previous, sample_count):
    # A single borderline distance or classifier decision can round differently
    # across devices. Require the original precision on the two smooth scores.
    proportions = {"sample_below_selection_p05", "sample_above_selection_p95",
                   "class_tv", "class_tv_from_classifier_on_real", "class_mass"}
    tolerance = 1 / sample_count + 1e-12 if name in proportions else 2e-5
    return np.allclose(current, previous, rtol=1e-4, atol=tolerance)


def audit_models(args, grid, clouds, metrics, directions, device):
    digest = starts_digest(clouds)
    audit = {group: {} for group in args.groups}
    for group in args.groups:
        for seed in args.seeds:
            stem = f"group{group}_seed{seed}"
            path = args.out / "weights" / f"{stem}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            model = DigitVelocity(args.components, args.width, args.depth).to(device).eval()
            model.load_state_dict(state["teacher"])
            means, per_cloud = evaluate(model, grid, clouds, metrics, directions, device)
            receipt_path = args.out / "audit" / f"{stem}.json"
            replay_count_changes = {}
            if args.recompute_audit_clouds:
                previous = read_config(receipt_path)
                for name, values in means.items():
                    different = {key: (previous[name][key], values[key]) for key in values
                                 if not audit_metric_close(key, values[key], previous[name][key], len(clouds[1]))}
                    if different:
                        raise ValueError(f"Replayed audit differs for {stem}/{name}: {different}.")
                    discrete = {key: [previous[name][key], values[key]] for key in values
                                if not np.allclose(values[key], previous[name][key], rtol=1e-4, atol=2e-5)}
                    if discrete:
                        replay_count_changes[name] = discrete
            else:
                write_json(receipt_path, means)
            write_json(args.out / "audit_clouds" / f"{stem}.json", {
                "group": group, "seed": seed, "starts_sha256": digest,
                "checkpoint_sha256": sha256(path), "metrics": per_cloud,
                "device": str(device),
                "replay_count_changes": replay_count_changes,
            })
            audit[group][seed] = means
    return audit


def read_replay_protocol(args):
    protocol = read_config(args.out / "protocol.json")
    kind = getattr(args, "dataset_kind", "mnist")
    if protocol.get("dataset_kind", "mnist") != kind or protocol["dataset_sha256"] != dataset_identity(kind)[0]:
        raise ValueError("Frozen report uses a different dataset.")
    for key in vars(args):
        if key not in ("out", "dataset", "recompute_audit_clouds", "device") and key in protocol:
            setattr(args, key, protocol[key])
    args.audit_exclusion = read_exclusion(args.out, protocol)


def run(args):
    digest, source_url, title = acquire_official(args.dataset, args.dataset_kind)
    if args.recompute_audit_clouds:
        read_replay_protocol(args)
    elif args.audit_exclude_split:
        receipt = args.audit_exclude_split.with_name("protocol.json")
        if receipt.is_file() and read_config(receipt)["dataset_sha256"] != digest:
            raise ValueError("Earlier audit indices are from a different official dataset.")
        if not receipt.is_file() and args.dataset_kind == "fashion":
            raise ValueError("Fashion-MNIST test exclusions require the earlier dataset protocol receipt.")
        args.audit_exclusion = prior_audit_indices(args.audit_exclude_split)
    else:
        args.audit_exclusion = np.empty(0, dtype=np.int64)
    device = configure_device(args.device)
    pca, scale, train, metrics, selection_pool, indices = prepare_training(args)
    directions = rng_for(args.split_seed, 2, args.generation_seed).normal(size=(args.components, args.directions))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    selection_clouds = prepare_clouds(selection_pool, metrics, directions, "selection", args)
    grid = solver_grid(args)
    if args.recompute_audit_clouds:
        if not read_config(args.out / "locked_policy.json")["selection_only"]:
            raise ValueError("Audit replay requires a locked selection policy.")
        audit_clouds = prepare_clouds(load_audit(args, pca, scale), metrics, directions, "audit", args,
                                      selection_clouds[-1])
        with np.load(args.out / "split_indices.npz") as saved:
            if not np.array_equal(saved["selection_cloud_indices"], selection_clouds[2]) or not np.array_equal(
                saved["audit_cloud_indices"], audit_clouds[2] + _TRAIN_COUNT
            ):
                raise ValueError("Frozen and replayed reference cloud indices differ.")
        audit_models(args, grid, audit_clouds, metrics, directions, device)
        write_json(args.out / "cloud_provenance.json", {
            "dataset_sha256": digest,
            "selection_starts_sha256": starts_digest(selection_clouds),
            "audit_starts_sha256": starts_digest(audit_clouds),
        })
        return
    protocol_path = args.out / "protocol.json"
    fields = {key: value for key, value in vars(args).items() if key not in (
        "dataset", "dataset_kind", "out", "recompute_audit_clouds", "audit_exclude_split", "audit_exclusion"
    )}
    if args.dataset_kind != "mnist":
        fields["dataset_kind"] = args.dataset_kind
    fields["audit_exclusion_sha256"] = exclusion_fingerprint(args.audit_exclusion)
    if protocol_path.is_file():
        previous = read_config(protocol_path)
        if any(previous.get(key) != value for key, value in fields.items()):
            raise ValueError("Use a separate output directory for a different MNIST protocol.")
    sizes = {key: len(value) for key, value in indices.items()}
    eligible_count = _TEST_COUNT - len(args.audit_exclusion)
    sizes["audit"] = min(args.audit_limit or eligible_count, eligible_count)
    if sizes["audit"] < 2 * args.audit_repeats:
        raise ValueError("The remaining official test images cannot fill the requested audit clouds.")
    proto = dict(fields, dataset=title, source_url=source_url, dataset_sha256=digest,
                 budgets=list(_BUDGETS), official_test_separate=True, split_sizes=sizes,
                 pca_global_scale=scale, explained_variance_ratio=float(pca.explained_variance_ratio_.sum()),
                 local_pca="train-only randomized PCA", cloud_sampling="Disjoint within each split, without replacement.",
                 sklearn_version=sklearn.__version__, torch_version=torch.__version__,
                 slurm_job=os.environ.get("SLURM_JOB_ID"),
                 device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    write_json(protocol_path, proto)
    if len(args.audit_exclusion):
        exclusion_path = args.out / "excluded_test_indices.tmp.npy"
        np.save(exclusion_path, args.audit_exclusion)
        exclusion_path.replace(args.out / "excluded_test_indices.npy")
    selection = {group: {} for group in args.groups}
    fit_costs = {group: {} for group in args.groups}
    for group in args.groups:
        for seed in args.seeds:
            print(f"{title} {args.fit_objective}, OT-{group}, seed {seed}", flush=True)
            teacher, stats = fit_velocity(train, group, seed, args, device)
            fit_costs[group][seed] = stats
            persist_model(args.out / "weights" / f"group{group}_seed{seed}.pt", teacher)
            selection[group][seed], _ = evaluate(teacher, grid, selection_clouds, metrics, directions, device)
            write_json(args.out / "selection" / f"group{group}_seed{seed}.json", selection[group][seed])
            print(f"Fit {stats['train_seconds']:.2f}s", flush=True)
    policy = choose(selection, grid, _BUDGETS)
    write_json(args.out / "locked_policy.json", {"policy": policy, "selection_only": True, "grid": grid})
    print("Selection locked. Opening the official test split.", flush=True)

    audit_pool = load_audit(args, pca, scale)
    audit_clouds = prepare_clouds(audit_pool, metrics, directions, "audit", args, selection_clouds[-1])
    audit = audit_models(args, grid, audit_clouds, metrics, directions, device)
    write_json(args.out / "cloud_provenance.json", {
        "dataset_sha256": digest,
        "selection_starts_sha256": starts_digest(selection_clouds),
        "audit_starts_sha256": starts_digest(audit_clouds),
    })
    audit_stats = summarize(audit, args)
    locked_audit = {group: {budget: {rule: {"setting": name, **grid[name], **audit_stats[group][name]}
                              for rule, name in choices.items() if rule != "selection_sw2_ceiling" and name is not None}
                            for budget, choices in budgets.items()} for group, budgets in policy.items()}
    save_indices = args.out / "split_indices.tmp.npz"
    np.savez_compressed(save_indices, **indices, audit=audit_pool[2] + _TRAIN_COUNT,
                        selection_cloud_indices=selection_clouds[2], audit_cloud_indices=audit_clouds[2] + _TRAIN_COUNT)
    save_indices.replace(args.out / "split_indices.npz")
    write_json(args.out / "summary.json", {
        "protocol": proto,
        "fit_costs": fit_costs,
        "selection_sw2_and_support": summarize(selection, args),
        "audit": audit_stats,
        "locked_audit": locked_audit,
        "locked_audit_paired_contrasts": compare_policies(audit, policy, args),
        "train_only_classifier_accuracy": {"selection": cloud_mean(selection_clouds, "classifier_accuracy"),
                                           "audit": cloud_mean(audit_clouds, "classifier_accuracy")},
        "anchor_limits_from_selection": selection_clouds[-1].tolist(),
        "target_tail_fractions": {"selection": cloud_mean(selection_clouds, "target_tail_fractions"),
                                  "audit": cloud_mean(audit_clouds, "target_tail_fractions")},
        "clouds": {"selection_size": selection_clouds[0][0]["size"], "audit_size": audit_clouds[0][0]["size"]},
    })


def parse_args(argv=None):
    base = ROOT / "reproduction" / "overnight"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-kind", choices=("mnist", "fashion"), default="mnist")
    parser.add_argument("--dataset", type=Path, help="Official MNIST NPZ or Fashion-MNIST gzip cache.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--groups", type=int, nargs="+", choices=(16, 64), default=[16, 64])
    parser.add_argument("--seeds", type=int, nargs="+", default=[103, 127, 151, 181, 211])
    parser.add_argument("--split-seed", type=int, default=_SPLIT_SEED)
    parser.add_argument("--generation-seed", type=int, default=_GENERATION_SEED)
    parser.add_argument("--components", type=int, default=32)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--fit-updates", type=int, default=6500)
    parser.add_argument("--fit-objective", choices=("velocity", "global", "local", "anisotropic", "spherical",
                                                     "capped_anisotropic", "protected_anisotropic"),
                        default="velocity")
    parser.add_argument("--jitter", type=float, default=0.04)
    parser.add_argument("--directions", type=int, default=128)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--selection-limit", type=int, default=0)
    parser.add_argument("--audit-limit", type=int, default=0)
    parser.add_argument("--audit-exclude-split", type=Path,
                        help="Exclude the exact evaluated official test images in an earlier split_indices.npz.")
    parser.add_argument("--rollout-warmup", type=int, default=800)
    parser.add_argument("--rollout-ramp", type=int, default=600)
    parser.add_argument("--rollout-budgets", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--endpoint-batch", type=int, default=128)
    parser.add_argument("--rollout-projections", type=int, default=32)
    parser.add_argument("--bandwidth-neighbors", type=int, default=12)
    parser.add_argument("--bandwidth-calibration-points", type=int, default=2048)
    parser.add_argument("--global-weight", type=float, default=1.0)
    parser.add_argument("--local-weight", type=float, default=0.35)
    parser.add_argument("--anchor-points", type=int, default=2048)
    parser.add_argument("--eval-points", type=int, default=1024)
    parser.add_argument("--selection-repeats", type=int, default=3)
    parser.add_argument("--audit-repeats", type=int, default=6)
    parser.add_argument("--recompute-audit-clouds", action="store_true",
                        help="Backfill per-cloud metrics from an existing locked audit and weights.")
    args = parser.parse_args(argv)
    positive = (args.components, args.width, args.depth, args.batch, args.fit_updates, args.directions,
                args.anchor_points, args.eval_points, args.selection_repeats, args.audit_repeats)
    if min(positive) < 1 or args.components > 784 or args.eval_points > 1024:
        parser.error("Use positive model/evaluation sizes, up to 784 PCA components and 1024 points per cloud.")
    if min(args.train_limit, args.selection_limit, args.audit_limit, args.generation_seed, *args.seeds) < 0:
        parser.error("Dataset limits and seeds must be nonnegative.")
    if args.recompute_audit_clouds and args.audit_exclude_split:
        parser.error("Audit replay uses the archived test exclusions.")
    if len(args.seeds) != len(set(args.seeds)) or len(args.groups) != len(set(args.groups)):
        parser.error("Use unique training seeds and OT groups.")
    if not 0 <= args.split_seed <= 2**32 - 5:
        parser.error("The split seed must leave room for four split offsets.")
    if any(args.batch % group for group in args.groups) or not np.isfinite(args.jitter) or args.jitter < 0:
        parser.error("Use positive compatible OT batch sizes and nonnegative finite jitter.")
    if args.fit_objective != "velocity":
        if not 0 <= args.rollout_warmup < args.fit_updates:
            parser.error("At least one update must follow rollout warmup.")
        if min(args.rollout_ramp, args.endpoint_batch, args.rollout_projections,
               args.bandwidth_neighbors, *args.rollout_budgets) < 1 or args.endpoint_batch > args.batch:
            parser.error("Use positive rollout sizes and an endpoint batch within the fit batch.")
        if args.bandwidth_calibration_points <= args.bandwidth_neighbors:
            parser.error("Bandwidth calibration needs more samples than its neighborhood size.")
        if not all(np.isfinite(x) and x >= 0 for x in (args.global_weight, args.local_weight)):
            parser.error("Rollout weights must be nonnegative and finite.")
    if args.dataset is None:
        artifact = "mnist.npz" if args.dataset_kind == "mnist" else "fashion_mnist"
        args.dataset = base / "datasets" / artifact
    if args.out is None:
        args.out = base / f"{args.dataset_kind}_{args.fit_objective}"
    return args


if __name__ == "__main__":
    run(parse_args())
