"""Shared OT settings, protocol checks and training-stream fingerprints."""

import hashlib

import numpy as np

from flow import assignment, read_config, write_json
from regimes import target_sampler


GROUP = 16
OBJECTIVE = {"warmup": 800, "ramp": 600, "budgets": [1, 2, 4], "endpoint_batch": 128,
             "projections": 32, "global_weight": 2.0, "local_weight": 0.35,
             "bandwidth_seed": 1759127}


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_json(path, record):
    if path.exists():
        if read_config(path) != record:
            raise ValueError(f"Use a new work directory for a different protocol: {path}")
    else:
        write_json(path, record)


def pairing_digest(settings, seed, updates, *, group=GROUP):
    """Recreate the source, target, time, and index stream used by joint_rollout.fit."""
    rng = np.random.default_rng(seed)
    sample_target = target_sampler(settings["target_kind"])
    batch, noise = settings["optimizer_batch"], settings["data_noise"]
    digest = hashlib.sha256()
    for _ in range(updates):
        source = rng.standard_normal((batch, 2), dtype=np.float32)
        target = sample_target(rng, batch, noise).astype(np.float32)
        times = rng.random((batch, 1), dtype=np.float32)
        pairs = assignment(source, target, group)
        for values in (source, target, times, pairs.astype("<i8", copy=False)):
            digest.update(values.tobytes())
    return digest.hexdigest()
