"""Widest-axis median tree with contiguous leaves, for benchmark use."""

import cupy as cp
import numpy as np
from numba import cuda
from scipy.spatial import cKDTree

from _leaf_scan import COUNT, FILL, NEAREST, scan


class LeafTree:
    def __init__(self, data, capacity, *, cooperative=False, register_topk=False):
        self.cooperative = cooperative or register_topk
        self.register_topk = register_topk
        self.arrays = self._build(data, capacity)

    @staticmethod
    def _build(data, capacity):
        return tuple(map(cp.asarray, LeafTree.host_layout(data, capacity)))

    @staticmethod
    def host_layout(data, capacity):
        tree = cKDTree(data, leafsize=capacity, balanced_tree=True, compact_nodes=True)
        points = data[tree.indices]
        lower, upper, nodes, pivots = [], [], [], []

        def pack(node, parent):
            position = len(nodes)
            nodes.append(None)
            lower.append(None)
            upper.append(None)
            pivots.append(node.split)
            start, end = node.start_idx, node.end_idx
            left, right = -1, -1
            if node.split_dim == -1:
                lower[position] = points[start:end].min(axis=0) if start < end else np.zeros(data.shape[1], data.dtype)
                upper[position] = points[start:end].max(axis=0) if start < end else lower[position]
            else:
                left = pack(node.lesser, position)
                right = pack(node.greater, position)
                lower[position] = np.minimum(lower[left], lower[right])
                upper[position] = np.maximum(upper[left], upper[right])
            nodes[position] = (start, end, parent, left, right, node.split_dim)
            return position

        pack(tree.tree, -1)
        return (points, tree.indices, np.asarray(lower), np.asarray(upper), np.asarray(nodes, dtype=np.int32),
                np.asarray(pivots, dtype=data.dtype))

    def query(self, queries, *, k=0, radius=0.0, lists=False):
        n = len(queries)
        distances = cp.empty((n, k), cp.float64)
        indices = cp.empty((n, k), cp.int64)
        counts = cp.empty(n, cp.int64)
        empty = cp.empty(0, cp.int64)
        threads = 128
        width = 32 if self.cooperative else 1
        blocks = (n * width + threads - 1) // threads
        stream = cp.cuda.get_current_stream()
        stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()

        def launch(mode, offsets, flat):
            if blocks:
                register_width = k if self.register_topk and k in (16, 64) else 0
                kernel = scan(mode, self.cooperative, queries.shape[1], register_width)
                arrays = (*self.arrays, queries, distances, indices, counts, offsets, flat)
                views = tuple(cuda.as_cuda_array(a, sync=False) for a in arrays)
                kernel[blocks, threads, stream](*views[:7], abs(float(radius)), *views[7:])

        launch(NEAREST if k else COUNT, empty, empty)
        if k:
            return distances.astype(queries.dtype), indices
        if not lists:
            return counts
        offsets = cp.empty(n + 1, cp.int64)
        offsets[0] = 0
        cp.cumsum(counts, out=offsets[1:])
        flat = cp.empty(int(offsets[-1].item()), cp.int64)
        launch(FILL, offsets, flat)
        return offsets, flat


class GPULeafTree(LeafTree):
    @staticmethod
    def _build(data, capacity):
        from _leaf_build import build

        return build(cp.asarray(data), capacity)
