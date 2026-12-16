"""Read the archived teacher outputs used by the path diagnostics."""

import numpy as np

from flow import read_config


GROUPS = (16, 64)
REGIMES = ("moons_002", "ring8_002")


def load_samples(root, name, group, seed, solver, nfe, start_hash, teacher_hash):
    path = root / "methods" / f"fm_{group}_{solver}" / name / f"seed{seed}.npz"
    receipt = read_config(path.with_suffix(".json"))
    keys = ("method", "teacher_group", "nfe", "starts_sha256", "teacher_sha256")
    if tuple(receipt[key] for key in keys) != ("baseline", group, nfe, start_hash, teacher_hash):
        raise ValueError(f"Archived samples do not match the frozen teacher and starts: {path}")
    with np.load(path) as pack:
        return pack["audit"].astype(np.float64)
