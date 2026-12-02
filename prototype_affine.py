"""Apply CPU affine maps without copying a dense matrix for every endpoint."""

import torch
from torch.nn.functional import linear


SORTED_BATCH_MINIMUM = 1024


def sorted_affine(points, route, matrices, biases, centers=None):
    """Apply each occupied prototype matrix once, then restore sample order."""
    labels, order = torch.sort(route, stable=True)
    cells, counts = torch.unique_consecutive(labels, return_counts=True)
    ordered = points.index_select(0, order)
    transformed = torch.empty_like(ordered)
    offset = 0
    for cell, count in zip(cells.tolist(), counts.tolist(), strict=True):
        group = ordered.narrow(0, offset, count)
        if centers is not None:
            group = group - centers[cell]
        transformed.narrow(0, offset, count).copy_(linear(group, matrices[cell], biases[cell]))
        offset += count
    return torch.empty_like(points).index_copy_(0, order, transformed)
