"""Partition an existing heap into independent spatial tiles for radius work."""

from functools import lru_cache
from math import inf, sqrt

import cupy as cp
from numba import cuda, float32, float64, int32, uint32, uint64

from ._bounds import _classify_box, _compare_euclidean_sq
from ._build import block_extrema
from .device import _distance, _euclidean_sq


@cuda.jit
def _pack(points, ids, depth, span, last, packed, packed_ids):
    node = cuda.grid(1)
    if node >= len(ids):
        return
    top = (1 << depth) - 1
    target = node
    if node >= top:
        level = 63 - cuda.clz(uint64(node + 1))
        local_level = level - depth
        root = (node + 1) >> local_level
        ordinal = root - (1 << depth)
        before = ordinal * (span - 1) + min(last, ordinal * span)
        local = (1 << local_level) - 1 + (node + 1) - (root << local_level)
        target = top + before + local
    packed_ids[target] = ids[node]
    for axis in range(points.shape[1]):
        packed[target, axis] = points[node, axis]


@cuda.jit
def _tile_metadata(points, top, span, last, bounds, lower, upper):
    dimensions = points.shape[1]
    tile, axis = cuda.blockIdx.x // dimensions, cuda.blockIdx.x % dimensions
    start, stop = 0, top
    if tile:
        ordinal = tile - 1
        start = top + ordinal * (span - 1) + min(last, ordinal * span)
        stop = start + span - 1 + min(span, max(0, last - ordinal * span))
    low, high = inf, -inf
    for i in range(start + cuda.threadIdx.x, stop, 128):
        coordinate = float64(points[i, axis])
        low, high = min(low, coordinate), max(high, coordinate)
    low, high = block_extrema(low, high)
    if cuda.threadIdx.x == 0:
        lower[tile, axis], upper[tile, axis] = low, high
        if axis == 0:
            bounds[tile, 0], bounds[tile, 1] = start, stop


@lru_cache(maxsize=None)
def _tile_operation(fill, float32_dimensions, screen=False, axis_major=False):
    @cuda.jit(device=True, inline=True)
    def visit(points, ids, start, stop, point, radius, relation, slot, flat):
        lane = cuda.threadIdx.x % 32
        squared_radius = radius * radius
        below = squared_radius * (1.0 - 1e-15)
        above = squared_radius * (1.0 + 1e-15)
        screen_radius = screen and 1e-20 < squared_radius < 1e20
        # Six binary32 subtractions, squares and positive additions have
        # relative error below 16 ulps in this range. The extra margin also
        # covers rounding the thresholds and tiny subnormal terms.
        screen_low = float32(squared_radius * (1.0 - 2.0**-16))
        screen_high = float32(squared_radius * (1.0 + 2.0**-16))
        if relation > 0:
            if fill:
                for j in range(start + lane, stop, 32):
                    flat[slot + j - start] = ids[j]
            slot += stop - start
        elif relation == 0:
            for first in range(start, stop, 32):
                j = first + lane
                match = False
                if j < stop:
                    decided = False
                    if screen_radius:
                        approx = float32(0.0)
                        for axis in range(float32_dimensions):
                            value = points[axis, j] if axis_major else points[j, axis]
                            delta = float32(value - point[axis])
                            approx += delta * delta
                        if 1e-20 < approx < 1e20:
                            match = approx < screen_low
                            decided = match or approx > screen_high
                    if float32_dimensions:
                        # Float32 coordinate differences and squares fit in the
                        # normal float64 range unless the difference is zero.
                        if not decided:
                            squared = 0.0
                            for axis in range(float32_dimensions):
                                value = points[axis, j] if axis_major else points[j, axis]
                                delta = float64(value) - float64(point[axis])
                                squared += delta * delta
                            match = squared < below or (squared <= above and sqrt(squared) <= radius)
                    else:
                        squared = _euclidean_sq(points, j, point)
                        comparison = _compare_euclidean_sq(squared, radius, squared_radius)
                        match = comparison < 0 or (comparison == 0 and _distance(points, j, point, 2.0) <= radius)
                mask = cuda.ballot_sync(0xFFFFFFFF, match)
                if fill and match:
                    bit = uint32(1) << uint32(lane)
                    flat[slot + cuda.popc(mask & (bit - uint32(1)))] = ids[j]
                slot += cuda.popc(mask)
        return slot

    return visit


@cuda.jit
def _classify_tasks(bounds, lower, upper, queries, radii, for_lists, counts, tasks, length):
    i = cuda.grid(1)
    lane = cuda.threadIdx.x % 32
    width = len(bounds)
    relation = -1
    if i < counts.size:
        query, tile = i // width, i % width
        radius = radii[query]
        if radius >= 0.0:
            relation = _classify_box(lower, upper, tile, queries[query], radius, radius * radius, True)
        counts[query, tile] = bounds[tile, 1] - bounds[tile, 0] if relation > 0 else 0
    active = relation == 0 or (for_lists and relation > 0)
    mask = uint32(cuda.ballot_sync(0xFFFFFFFF, active))
    if mask:
        head = int32(0)
        if lane == 0:
            head = cuda.atomic.add(length, 0, cuda.popc(mask))
        head = cuda.shfl_sync(0xFFFFFFFF, head, 0)
        if active:
            bit = uint32(1) << uint32(lane)
            tasks[head + cuda.popc(mask & (bit - uint32(1)))] = ~i if relation > 0 else i


@lru_cache(maxsize=None)
def _make_consumer(fill, float32_dimensions, screen=False, axis_major=False):
    visit = _tile_operation(fill, float32_dimensions, screen, axis_major)

    @cuda.jit
    def consume(points, ids, bounds, queries, radii, tasks, length, counts, offsets, flat):
        if fill and offsets[len(queries)] > flat.size:
            return
        lane = cuda.threadIdx.x % 32
        for pos in range(cuda.grid(1) // 32, length[0], cuda.gridsize(1) // 32):
            task = tasks[pos]
            accepted = task < 0
            if not fill and accepted:
                continue
            i = ~task if accepted else task
            query, tile = i // len(bounds), i % len(bounds)
            start, stop = bounds[tile, 0], bounds[tile, 1]
            slot = 0
            if fill:
                slot = offsets[query] + (counts[query, tile - 1] if tile else 0)
            slot = visit(points, ids, start, stop, queries[query], radii[query], int(accepted), slot, flat)
            if not fill and lane == 0:
                counts[query, tile] = slot

    return consume


def _stream(stream):
    return cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()


def _views(*arrays):
    return tuple(cuda.as_cuda_array(array, sync=False) for array in arrays)


def build(points, ids, height, stream, *, axis_major=False):
    n, dimensions = points.shape
    depth = max(0, n.bit_length() - height)
    top = (1 << depth) - 1
    span = 1 << max(0, n.bit_length() - depth - 1)
    last = n - ((1 << max(0, n.bit_length() - 1)) - 1)
    tiles = 1 + (1 << depth)
    packed = cp.empty_like(points)
    packed_ids = cp.empty_like(ids)
    bounds = cp.empty((tiles, 2), cp.int32)
    lower = cp.empty((tiles, dimensions), points.dtype)
    upper = cp.empty_like(lower)
    stream = _stream(stream)
    if n:
        _pack[(n + 127) // 128, 128, stream](*_views(points, ids), depth, span, last, *_views(packed, packed_ids))
    _tile_metadata[tiles * dimensions, 128, stream](*_views(packed), top, span, last, *_views(bounds, lower, upper))
    if axis_major:
        packed = cp.ascontiguousarray(packed.T)
    return packed, packed_ids, bounds, lower, upper


def prepare(arrays, queries, radii, lists, stream, specialized, screen=False, axis_major=False):
    count, tiles = len(queries), len(arrays[2])
    size = count * tiles
    if size >= 2**31:
        raise OverflowError("too many radius tile tasks")
    groups = cp.empty((count, tiles), cp.int32)
    tasks = cp.empty(size, cp.int32)
    length = cp.zeros(1, cp.int32)
    empty = cp.empty(0, cp.int64)
    common = _views(*arrays, queries, radii)
    native_stream = _stream(stream)
    _classify_tasks[(size + 127) // 128, 128, native_stream](
        *common[2:], lists, *_views(groups, tasks, length),
    )
    workers = min(512, (size + 3) // 4)
    worker_args = (*common[:3], *common[-2:], *_views(tasks, length))
    _make_consumer(False, specialized, screen, axis_major)[workers, 128, native_stream](
        *worker_args, *_views(groups, empty, empty),
    )
    return groups, worker_args


def fill(work, offsets, flat, stream, specialized, screen=False, axis_major=False):
    groups, worker_args = work
    workers = min(512, (groups.size + 3) // 4)
    _make_consumer(True, specialized, screen, axis_major)[workers, 128, _stream(stream)](
        *worker_args, *_views(groups, offsets, flat),
    )
