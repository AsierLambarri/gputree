"""Exact warp k-NN over contiguous subtrees of the existing heap."""

from functools import lru_cache
from math import inf

import cupy as cp
from numba import cuda, float64, int64

from ._bounds import _classify_box
from ._radius_tiles import _stream, _views, build
from ._tiled import _warp_min
from ._warp import MASK, MISSING, _insert_warp, _merge_bitonic, _merge_split, _sort_warp
from .device import _distance


@cuda.jit
def _merge_boxes(points, lower, upper, start, size):
    i = cuda.grid(1)
    dimensions = points.shape[1]
    if i < size * dimensions:
        node, axis = start + i // dimensions, i % dimensions
        low = high = points[node, axis]
        for child in range(2 * node + 1, min(2 * node + 3, len(lower))):
            low = min(low, lower[child, axis])
            high = max(high, upper[child, axis])
        lower[node, axis], upper[node, axis] = low, high


@lru_cache(maxsize=None)
def _search(k, dimensions):
    @cuda.jit
    def search(points, ids, axes, ranges, lower, upper, top, queries, distances, indices, counts):
        thread = cuda.grid(1)
        query, lane = thread // 32, thread % 32
        if query >= len(queries):
            return
        point = queries[query]
        first, first_id = inf, int64(MISSING)
        second, second_id = inf, int64(MISSING)
        cutoff = cutoff_sq = inf
        n = len(lower)
        previous, node, depth = -1, 0, 0
        while 0 <= node < n:
            parent = (node - 1) // 2
            entering = previous == parent
            next_node, step = parent, -1
            if node < top:
                if entering:
                    distance, original = inf, int64(MISSING)
                    if lane == 0:
                        distance, original = _distance(points, node, point, 2.0), ids[node]
                    distance = cuda.shfl_sync(MASK, distance, 0)
                    original = cuda.shfl_sync(MASK, original, 0)
                    if distance <= cutoff:
                        if k == 1:
                            if (distance, original) < (first, first_id):
                                first, first_id, cutoff = distance, original, distance
                        else:
                            before = cuda.shfl_up_sync(MASK, first, 1)
                            before_id = cuda.shfl_up_sync(MASK, first_id, 1)
                            if k == 64:
                                last, last_id = cuda.shfl_sync(MASK, first, 31), cuda.shfl_sync(MASK, first_id, 31)
                                second_before = cuda.shfl_up_sync(MASK, second, 1)
                                second_before_id = cuda.shfl_up_sync(MASK, second_id, 1)
                                if lane == 0:
                                    second_before, second_before_id = last, last_id
                                second, second_id = _insert_warp(second, second_id, second_before, second_before_id,
                                                                 distance, original)
                            if lane == 0:
                                before, before_id = -inf, int64(-1)
                            first, first_id = _insert_warp(first, first_id, before, before_id, distance, original)
                            cutoff = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
                        cutoff_sq = cutoff * cutoff

                left = 2 * node + 1
                axis = axes[depth]
                delta = float64(point[axis]) - float64(points[node, axis])
                near = left + int(delta > 0.0)
                far = 2 * left + 1 - near
                if entering and near < n:
                    next_node, step = near, 1
                elif previous != far and far < n and abs(delta) <= cutoff:
                    if _classify_box(lower, upper, far, point, cutoff, cutoff_sq, False, dimensions) >= 0:
                        next_node, step = far, 1
            elif entering:
                tile = node - top + 1
                start, stop = ranges[tile, 0], ranges[tile, 1]
                for initial in range(start, stop, 32):
                    j = initial + lane
                    distance, original = inf, int64(MISSING)
                    if j < stop:
                        candidate = _distance(points, j, point, 2.0)
                        if candidate <= cutoff:
                            distance, original = candidate, ids[j]
                    if k == 1:
                        best, index = _warp_min(distance if original != MISSING else inf,
                                                original if original != MISSING else int64(-1))
                        distance = cuda.shfl_sync(MASK, best, 0)
                        original = cuda.shfl_sync(MASK, index, 0)
                        if original >= 0 and (distance, original) < (first, first_id):
                            first, first_id, cutoff = distance, original, distance
                    elif cuda.ballot_sync(MASK, original != MISSING):
                        distance, original = _sort_warp(distance, original, lane)
                        if k == 64:
                            low, low_id, _, _ = _merge_split(second, second_id, distance, original, lane)
                            distance, original = _merge_bitonic(low, low_id, lane)
                        low, low_id, high, high_id = _merge_split(first, first_id, distance, original, lane)
                        first, first_id = _merge_bitonic(low, low_id, lane)
                        if k == 64:
                            second, second_id = _merge_bitonic(high, high_id, lane)
                        cutoff = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
                    cutoff_sq = cutoff * cutoff
            previous, node, depth = node, next_node, depth + step

        if k == 1:
            found = int(first_id != MISSING)
        else:
            found = cuda.popc(cuda.ballot_sync(MASK, lane < k and first_id != MISSING))
            if k == 64:
                found += cuda.popc(cuda.ballot_sync(MASK, second_id != MISSING))
        if lane == 0:
            counts[query] = found
        if lane < k:
            distances[query, lane], indices[query, lane] = first, -1 if first_id == MISSING else first_id
        if k == 64:
            distances[query, lane + 32], indices[query, lane + 32] = second, -1 if second_id == MISSING else second_id

    return search


def build_layout(points, ids, axes, height, stream):
    native_stream = _stream(stream)
    packed, packed_ids, ranges, tile_lower, tile_upper = build(points, ids, height, stream)
    depth = max(0, len(points).bit_length() - height)
    top = (1 << depth) - 1
    n = min(2 * top + 1, len(points))
    dimensions = points.shape[1]
    lower = cp.empty((n, dimensions), points.dtype)
    upper = cp.empty_like(lower)
    lower[top:] = tile_lower[1:1 + n - top]
    upper[top:] = tile_upper[1:1 + n - top]
    buffers = _views(packed, lower, upper)
    for level in range(depth - 1, -1, -1):
        width = 1 << level
        grid = (width * dimensions + 127) // 128
        _merge_boxes[grid, 128, native_stream](*buffers, width - 1, width)
    return (packed, packed_ids, axes, ranges, lower, upper), top


def query(layout, queries, k, distances, indices, counts, stream):
    arrays, top = layout
    if len(queries):
        _search(k, queries.shape[1])[(len(queries) + 3) // 4, 128, _stream(stream)](
            *_views(*arrays), top, *_views(queries, distances, indices, counts),
        )
