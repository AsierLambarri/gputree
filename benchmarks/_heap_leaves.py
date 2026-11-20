"""Compare compiled warp k-NN on cyclic- and widest-axis heap geometry."""

import cupy as cp

from gputree._engine import KDTree as Engine
from gputree._query_packed import build_layout, query


class PackedLeafHeap:
    def __init__(self, data, height, *, widest=False, balanced=False):
        class Heap(Engine):
            _widest_levels = widest

        self.tree = Heap(data, balanced=balanced)
        stream = cp.cuda.get_current_stream()
        self.layout = build_layout(self.tree._points, self.tree._ids, self.tree._axes, height, stream)

    def query(self, queries, k):
        if k not in (1, 16, 64):
            raise ValueError("packed leaf benchmarks support k=1, 16 and 64")
        distances = cp.empty((len(queries), k), queries.dtype)
        indices = cp.empty((len(queries), k), cp.int64)
        counts = cp.empty(len(queries), cp.int64)
        query(self.layout, queries, k, distances, indices, counts, cp.cuda.get_current_stream())
        return distances, indices
