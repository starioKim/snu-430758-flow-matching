"""Sampling distributions, quadratic assignments, and experiment I/O."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent


def read_config(path):
    return json.loads(Path(path).read_text())


def config_hash(config):
    data = json.dumps({key: config[key] for key in ("benchmark", "experiment")}, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def moons(rng, count, noise):
    angle = rng.uniform(0, np.pi, size=count)
    lower = rng.integers(0, 2, size=count)
    x = np.cos(angle)
    y = np.sin(angle)
    points = np.column_stack((np.where(lower, 1 - x, x), np.where(lower, 0.5 - y, y)))
    return points + rng.normal(scale=noise, size=(count, 2))


def assignment(source, target, group_size):
    count, dimensions = source.shape
    if target.shape != source.shape or group_size < 1 or count % group_size:
        raise ValueError("Source and target must have equal shape and fit whole groups.")
    if group_size == 1:
        return np.arange(count)

    source = source.reshape(-1, group_size, dimensions)
    target = target.reshape(-1, group_size, dimensions)
    difference = source[:, :, None, :] - target[:, None, :, :]
    costs = np.einsum("...d,...d->...", difference, difference)
    matches = np.empty((len(costs), group_size), dtype=int)
    for index, cost in enumerate(costs):
        rows, columns = linear_sum_assignment(cost)
        matches[index, rows] = index * group_size + columns
    return matches.ravel()
