"""Measure query grouping with a reusable source tree and bounded leaf work."""

from functools import lru_cache
from math import inf

import cupy as cp
from numba import cuda, float32, float64, int32, int64

from gputree._bounds import _classify_box, _compare_euclidean_sq
from gputree._radius_tiles import _stream, _views
from gputree._warp import MASK, MISSING
from gputree._wide_layout import TILE_CAPACITY, build as build_layout
from gputree._wide_tree import _make_seed, _select
from gputree.device import _distance


WAVE_LEAVES = 8


def build(tree, stream, *, spatial=False, axis_major=False):
    return build_layout(tree._points, tree._ids, tree._axes, stream, spatial=spatial, axis_major=axis_major)


@cuda.jit(device=True, inline=True)
def _after_subtree(node):
    while node & 1:
        node >>= 1
    return node + 1 if node else 0


@lru_cache(maxsize=None)
def _make_search(k, dimensions, group_size, single_precision, measure):
    merge = _select(k)
    coord_type = float32 if single_precision else float64

    @cuda.jit
    def search(points, ids, ranges, lower, upper, queries, order, seeds,
               distances, indices, counts, group_stats, point_stats):
        thread = cuda.threadIdx.x
        warp, lane = thread // 32, thread % 32
        group = cuda.blockIdx.x
        row = group * group_size + warp
        active = row < len(queries)
        query = 0
        if active:
            query = row if group_size == 1 else order[row]
        point = queries[query]

        qlower = cuda.shared.array(dimensions, float64)
        qupper = cuda.shared.array(dimensions, float64)
        cutoffs = cuda.shared.array(group_size, float64)
        work = cuda.shared.array(WAVE_LEAVES, int32)
        length = cuda.shared.array(1, int32)
        tile = cuda.shared.array((TILE_CAPACITY, dimensions), coord_type)
        tile_ids = cuda.shared.array(TILE_CAPACITY, int64)
        if thread < dimensions:
            low, high = inf, -inf
            for row_in_group in range(group * group_size, min((group + 1) * group_size, len(queries))):
                source_row = row_in_group if group_size == 1 else order[row_in_group]
                value = queries[source_row, thread]
                low, high = min(low, value), max(high, value)
            qlower[thread], qupper[thread] = low, high
        cutoff = seeds[query] if active else 0.0
        if lane == 0:
            cutoffs[warp] = cutoff
        cuda.syncthreads()

        first, first_id = inf, int64(MISSING)
        second, second_id = inf, int64(MISSING)
        node, visits, leaf_pairs, evaluated = 1, 0, 0, 0
        leaves = len(ranges)
        while True:
            if thread == 0:
                limit = 0.0
                for other_warp in range(group_size):
                    limit = max(limit, cutoffs[other_warp])
                limit_sq = limit * limit
                written = 0
                while node and written < WAVE_LEAVES:
                    gap_sq = 0.0
                    for axis in range(dimensions):
                        gap = max(0.0, float64(lower[node, axis]) - qupper[axis],
                                  qlower[axis] - float64(upper[node, axis]))
                        gap_sq += gap * gap
                    visits += 1
                    if _compare_euclidean_sq(gap_sq, limit, limit_sq) > 0:
                        node = _after_subtree(node)
                    elif node < leaves:
                        node *= 2
                    else:
                        work[written] = node
                        written += 1
                        node = _after_subtree(node)
                length[0] = written
                leaf_pairs += written
            cuda.syncthreads()
            todo = length[0]
            if todo == 0:
                break
            cutoff_sq = cutoff * cutoff
            for i in range(todo):
                leaf_node = work[i]
                start, stop = ranges[leaf_node - leaves, 0], ranges[leaf_node - leaves, 1]
                size = stop - start
                if group_size > 1:
                    for pos in range(thread, size, group_size * 32):
                        tile_ids[pos] = ids[start + pos]
                        for axis in range(dimensions):
                            tile[pos, axis] = points[start + pos, axis]
                    cuda.syncthreads()
                if active and (group_size == 1 or _classify_box(
                        lower, upper, leaf_node, point, cutoff, cutoff_sq, False, dimensions) >= 0):
                    if measure:
                        evaluated += size
                    for base in range(0, size, 32):
                        pos = base + lane
                        distance, original = inf, int64(MISSING)
                        if pos < size:
                            if group_size == 1:
                                candidate = _distance(points, start + pos, point, 2.0)
                                original = ids[start + pos]
                            else:
                                candidate = _distance(tile, pos, point, 2.0)
                                original = tile_ids[pos]
                            if candidate <= cutoff:
                                distance = candidate
                            else:
                                original = MISSING
                        first, first_id, second, second_id = merge(
                            first, first_id, second, second_id, distance, original, lane,
                        )
                    best_limit = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
                    cutoff = min(cutoff, best_limit)
                    cutoff_sq = cutoff * cutoff
                if group_size > 1:
                    cuda.syncthreads()
            if lane == 0:
                cutoffs[warp] = cutoff
            cuda.syncthreads()

        if active:
            found = cuda.popc(cuda.ballot_sync(MASK, lane < k and first_id != MISSING))
            if k == 64:
                found += cuda.popc(cuda.ballot_sync(MASK, second_id != MISSING))
            if lane == 0:
                counts[query] = found
                if measure:
                    point_stats[query] = evaluated
            if lane < k:
                distances[query, lane], indices[query, lane] = first, -1 if first_id == MISSING else first_id
            if k == 64:
                distances[query, lane + 32] = second
                indices[query, lane + 32] = -1 if second_id == MISSING else second_id
        if measure and thread == 0:
            group_stats[group, 0], group_stats[group, 1] = visits, leaf_pairs

    return search


def query(layout, queries, k, group_size, stream, *, measure=False):
    points, ids, ranges, lower, upper, heap, axes = layout
    n, dimensions = queries.shape
    out = cp.empty((n, k), points.dtype), cp.empty((n, k), cp.int64), cp.empty(n, cp.int64)
    if not n:
        return out, ()
    keys, seeds = cp.empty(n, cp.int32), cp.empty(n, cp.float64)
    native = _stream(stream)
    _make_seed(k)[(n + 3) // 4, 128, native](*_views(points, ids, ranges, heap, axes, queries, keys, seeds))
    order = cp.argsort(keys) if group_size > 1 else keys
    groups = (n + group_size - 1) // group_size
    group_stats = cp.empty((groups if measure else 0, 2), cp.int64)
    point_stats = cp.empty(n if measure else 0, cp.int64)
    search = _make_search(k, dimensions, group_size, points.dtype == cp.float32, measure)
    search[groups, 32 * group_size, native](
        *_views(points, ids, ranges, lower, upper, queries, order, seeds, *out, group_stats, point_stats),
    )
    return out, (group_stats, point_stats)
