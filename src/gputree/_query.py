"""Batched nearest-neighbor search over the left-balanced heap."""

from math import inf, sqrt

from numba import cuda

from ._bounds import _classify_box, _compare_euclidean_sq
from .device import DeviceView, _advance, _distance, _euclidean_sq, _nearest


@cuda.jit(device=True, inline=True)
def _sift_down(distances, indices, root, size):
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and (distances[child + 1], indices[child + 1]) > (distances[child], indices[child]):
            child += 1
        if (distances[root], indices[root]) >= (distances[child], indices[child]):
            break
        distances[root], distances[child] = distances[child], distances[root]
        indices[root], indices[child] = indices[child], indices[root]
        root = child


@cuda.jit(device=True, inline=True)
def _offer(distances, indices, size, distance, index):
    if size < distances.size:
        slot = size
        while slot:
            parent = (slot - 1) // 2
            if (distances[parent], indices[parent]) >= (distance, index):
                break
            distances[slot], indices[slot] = distances[parent], indices[parent]
            slot = parent
        distances[slot], indices[slot] = distance, index
        return size + 1
    if (distance, index) < (distances[0], indices[0]):
        distances[0], indices[0] = distance, index
        _sift_down(distances, indices, 0, size)
    return size


# Specialize bounds at compile time to keep pruning branches out of the
# split-plane traversal loop. Python and native callers use the same kernels.
def _make_query_batch(use_bounds):
    @cuda.jit
    def query_batch(points, ids, axes, lower, upper, queries, p, bound, inclusive, distances, indices, counts):
        i = cuda.grid(1)
        if i >= queries.shape[0]:
            return
        view = DeviceView(points, ids, axes)
        point = queries[i]
        k = distances.shape[1]
        bounded = use_bounds and p == 2.0 and bound >= 0.0
        if k == 1 and not bounded:
            distance, index = _nearest(view, point, p, bound, inclusive)
            distances[i, 0] = distance
            indices[i, 0] = index
            counts[i] = int(index >= 0)
            return

        row_d = distances[i]
        row_i = indices[i]
        size = 0
        node, previous, depth = 0, -1, 0
        cutoff = bound
        cutoff_sq = bound * bound if bounded else 0.0
        best = inf
        while 0 <= node < ids.size:
            if previous == (node - 1) // 2:
                if bounded and node < lower.shape[0]:
                    if _classify_box(lower, upper, node, point, cutoff, cutoff_sq, False) < 0:
                        node, previous, depth = (node - 1) // 2, node, depth - 1
                        continue
                squared = _euclidean_sq(points, node, point) if bounded else 0.0
                if bounded and _compare_euclidean_sq(squared, cutoff, cutoff_sq) > 0:
                    node, previous, depth = _advance(view, point, node, previous, depth, cutoff)
                    continue
                if bounded and 1e-300 <= squared < inf:
                    distance = sqrt(squared)
                else:
                    distance = _distance(points, node, point, p)
                index = ids[node]
                if distance < bound or (inclusive and distance == bound):
                    if use_bounds and k == 1:
                        if not size or (distance, index) < (best, row_i[0]):
                            best, row_i[0], size = distance, index, 1
                        cutoff = best
                        cutoff_sq = best * best
                    elif size < k:
                        slot = size
                        size += 1
                        while slot > 0:
                            parent = (slot - 1) // 2
                            if (row_d[parent], row_i[parent]) >= (distance, index):
                                break
                            row_d[slot], row_i[slot] = row_d[parent], row_i[parent]
                            slot = parent
                        row_d[slot], row_i[slot] = distance, index
                    elif (distance, index) < (row_d[0], row_i[0]):
                        row_d[0], row_i[0] = distance, index
                        _sift_down(row_d, row_i, 0, size)
                    if size == k and (not use_bounds or k != 1):
                        cutoff = row_d[0]
                        if bounded:
                            cutoff_sq = cutoff * cutoff
            node, previous, depth = _advance(view, point, node, previous, depth, cutoff)

        if use_bounds and k == 1 and size:
            row_d[0] = best
        for end in range(size - 1, 0, -1):
            row_d[0], row_d[end] = row_d[end], row_d[0]
            row_i[0], row_i[end] = row_i[end], row_i[0]
            _sift_down(row_d, row_i, 0, end)
        for slot in range(size, k):
            row_d[slot], row_i[slot] = inf, -1
        counts[i] = size

    return query_batch


query_batch = _make_query_batch(False)
bounded_query_batch = _make_query_batch(True)
