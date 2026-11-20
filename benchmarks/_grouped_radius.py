"""Use spatial groups of query rows to cull radius tile interactions."""

from functools import lru_cache
from math import inf

import cupy as cp
from numba import cuda, float64, int32, uint32

from _morton_leaves import _keys
from gputree._bounds import _classify_box, _compare_euclidean_sq
from gputree._radius_tiles import _make_consumer, _stream, _views


@cuda.jit
def _query_boxes(queries, order, width, lower, upper):
    i = cuda.grid(1)
    dimensions = queries.shape[1]
    if i < lower.size:
        group, axis = i // dimensions, i % dimensions
        low, high = inf, -inf
        for j in range(group * width, min((group + 1) * width, len(queries))):
            value = float64(queries[order[j], axis])
            low, high = min(low, value), max(high, value)
        lower[group, axis], upper[group, axis] = low, high


@lru_cache(maxsize=None)
def _make_classify(dimensions, group_size):
    @cuda.jit
    def classify(bounds, lower, upper, low_q, high_q, queries, order, radii, lists, counts, tasks, length):
        i = cuda.grid(1)
        lane = cuda.threadIdx.x % 32
        tiles = len(bounds)
        group, tile = i // tiles, i % tiles
        valid = group < len(low_q)
        group_relation = -1
        if valid and radii[0] >= 0.0:
            radius = radii[0]
            radius_sq = radius * radius
            nearest = farthest = 0.0
            for axis in range(dimensions):
                a = float64(low_q[group, axis]) - float64(upper[tile, axis])
                b = float64(lower[tile, axis]) - float64(high_q[group, axis])
                near = max(0.0, a, b)
                far = max(abs(a), abs(b))
                nearest += near * near
                farthest += far * far
            if _compare_euclidean_sq(nearest, radius, radius_sq) > 0:
                group_relation = -1
            elif farthest >= 1e-290 and _compare_euclidean_sq(farthest, radius, radius_sq) < 0:
                group_relation = 1
            else:
                group_relation = 0

        for member in range(group_size):
            j = group * group_size + member
            relation, task = -1, 0
            if valid and j < len(queries):
                row = order[j]
                relation = group_relation
                if group_relation == 0:
                    radius = radii[row]
                    relation = _classify_box(lower, upper, tile, queries[row], radius, radius * radius, True, dimensions)
                counts[row, tile] = bounds[tile, 1] - bounds[tile, 0] if relation > 0 else 0
                task = row * tiles + tile
            active = relation == 0 or (lists and relation > 0)
            mask = uint32(cuda.ballot_sync(0xFFFFFFFF, active))
            if mask:
                start = int32(0)
                if lane == 0:
                    start = cuda.atomic.add(length, 0, cuda.popc(mask))
                start = cuda.shfl_sync(0xFFFFFFFF, start, 0)
                if active:
                    bit = uint32(1) << uint32(lane)
                    tasks[start + cuda.popc(mask & (bit - uint32(1)))] = ~task if relation > 0 else task

    return classify


def prepare(arrays, queries, radii, lists, stream, specialized, group_size):
    count, dimensions = queries.shape
    tiles = len(arrays[2])
    minimum = queries.min(axis=0).astype(cp.float64)
    maximum = queries.max(axis=0).astype(cp.float64)
    extent = cp.max(0.5 * maximum - 0.5 * minimum).reshape(1)
    keys = cp.empty(count, cp.uint64)
    native = _stream(stream)
    _keys[(count + 127) // 128, 128, native](*_views(queries, minimum, extent), 63 // dimensions, *_views(keys))
    order = cp.argsort(keys)
    groups = (count + group_size - 1) // group_size
    lower = cp.empty((groups, dimensions), queries.dtype)
    upper = cp.empty_like(lower)
    _query_boxes[(lower.size + 127) // 128, 128, native](*_views(queries, order), group_size, *_views(lower, upper))
    counts = cp.empty((count, tiles), cp.int32)
    if counts.size >= 2**31:
        raise OverflowError("too many grouped radius tasks")
    queue = cp.empty(counts.size, cp.int32)
    length = cp.zeros(1, cp.int32)
    work_items = groups * tiles
    _make_classify(dimensions, group_size)[(work_items + 127) // 128, 128, native](
        *_views(*arrays[2:], lower, upper, queries, order, radii), lists, *_views(counts, queue, length),
    )
    common = _views(*arrays[:3], queries, radii, queue, length)
    empty = cp.empty(0, cp.int64)
    workers = min(512, (counts.size + 3) // 4)
    _make_consumer(False, specialized)[workers, 128, native](*common, *_views(counts, empty, empty))
    return counts, common
