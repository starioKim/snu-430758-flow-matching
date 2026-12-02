"""Target geometries and configuration for the paired regime experiment."""

from copy import deepcopy

import numpy as np

from flow import ROOT, moons, read_config

RING8_RADIUS = 1.15
_RING8_ANGLES = np.arange(8) * np.pi / 4
_RING8_CENTERS = RING8_RADIUS * np.column_stack((np.cos(_RING8_ANGLES), np.sin(_RING8_ANGLES)))


def ring8_centers():
    return _RING8_CENTERS.copy()


def ring8(rng, count, noise):
    # Match the draw shapes and order in moons to pair starts, times, and noise
    # across geometries as well as across couplings.
    angle = rng.uniform(0, np.pi, size=count)
    half = rng.integers(0, 2, size=count)
    mode = np.searchsorted(np.arange(1, 4) * np.pi / 4, angle) + 4 * half
    return _RING8_CENTERS[mode] + rng.normal(scale=noise, size=(count, 2))


def target_sampler(kind):
    return {"moons": moons, "ring8": ring8}[kind]


def ring8_mode_indices(points):
    residuals = points[:, None, :] - _RING8_CENTERS[None, :, :]
    return np.argmin(np.sum(residuals**2, axis=-1), axis=1)


def target_distance(points, kind):
    """Euclidean distance to the noiseless geometric support."""
    if kind == "ring8":
        residuals = points[:, None, :] - _RING8_CENTERS[None, :, :]
        return np.sqrt(np.min(np.sum(residuals**2, axis=-1), axis=1))
    if kind != "moons":
        raise ValueError(f"Unknown target {kind!r}.")
    distances = []
    for center, sign in (((0.0, 0.0), 1), ((1.0, 0.5), -1)):
        relative = points - center
        circular = np.abs(np.linalg.norm(relative, axis=1) - 1)
        endpoint = np.hypot(np.abs(relative[:, 0]) - 1, relative[:, 1])
        distances.append(np.where(sign * relative[:, 1] >= 0, circular, endpoint))
    return np.minimum(*distances)


def regime_configs(path):
    manifest = read_config(path)
    base = read_config(ROOT / manifest["base_config"])
    for condition in manifest["conditions"]:
        config = deepcopy(base)
        config["experiment"].update(
            target_kind=condition["target_kind"],
            data_noise=condition["data_noise"],
            audit_seed=manifest["audit_seed"],
        )
        yield condition["name"], config
