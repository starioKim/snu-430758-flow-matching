"""Order the training patches into two chains for the coverage loss."""

import hashlib

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

from flow import read_config
from synthetic_width_repair import REGIME, SURROGATE_ROOT


GATES = {"cut_edge_ratio": 1.25, "min_patches": 4, "max_turn_degrees": 90}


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
