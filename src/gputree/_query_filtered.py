"""Exact nearest queries with a squared cutoff and optional deferred boxes."""

from functools import lru_cache
from math import inf, sqrt

from numba import cuda, float64, int64

from ._bounds import _classify_box
from ._query import _offer, _sift_down
from .device import _distance


@lru_cache(maxsize=None)
def query_kernel(dimensions, f32, boxes):
    @cuda.jit
    def search(points, ids, axes, lower, upper, queries, p, bound, inclusive, distances, indices, counts):
        i = cuda.grid(1)
        if i >= len(queries):
            return
        point = queries[i]
        row_d, row_i = distances[i], indices[i]
        k = row_d.size
        best, winner, size = inf, int64(-1), 0
        cutoff = bound
        cutoff_sq = cutoff * cutoff
        node, previous, depth = 0, -1, 0
        n = len(ids)
        while 0 <= node < n:
            parent = (node - 1) // 2
            entering = previous == parent
            if entering:
                distance = inf
                within = True
                if p == 2.0:
                    squared = 0.0
                    for axis in range(dimensions):
                        delta = float64(points[node, axis]) - float64(point[axis])
                        squared += delta * delta
                    if f32 or 1e-300 <= squared < inf:
                        within = squared <= cutoff_sq * (1.0 + 1e-15)
                        if within:
                            distance = sqrt(squared)
                    else:
                        distance = _distance(points, node, point, p)
                else:
                    distance = _distance(points, node, point, p)
                if within and (distance < bound or (inclusive and distance == bound)):
                    index = ids[node]
                    if k == 1:
                        if winner < 0 or (distance, index) < (best, winner):
                            best, winner, size = distance, index, 1
                            cutoff, cutoff_sq = best, best * best
                    elif distance <= cutoff:
                        size = _offer(row_d, row_i, size, distance, index)
                        if size == k:
                            cutoff = row_d[0]
                            cutoff_sq = cutoff * cutoff

            next_node, step = parent, -1
            left = 2 * node + 1
            if left < n:
                axis = axes[depth]
                delta = float64(point[axis]) - float64(points[node, axis])
                near = left + int(delta > 0.0)
                far = 2 * left + 1 - near
                if entering and near < n:
                    next_node, step = near, 1
                elif previous != far and far < n and abs(delta) <= cutoff:
                    if (not boxes or p != 2.0 or far >= len(lower) or
                            _classify_box(lower, upper, far, point, cutoff, cutoff_sq, False, dimensions) >= 0):
                        next_node, step = far, 1
            node, previous, depth = next_node, node, depth + step
        if k == 1:
            row_d[0], row_i[0] = best, winner
        else:
            for end in range(size - 1, 0, -1):
                row_d[0], row_d[end] = row_d[end], row_d[0]
                row_i[0], row_i[end] = row_i[end], row_i[0]
                _sift_down(row_d, row_i, 0, end)
            for j in range(size, k):
                row_d[j], row_i[j] = inf, -1
        counts[i] = size

    return search
