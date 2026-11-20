"""Levelwise widest-axis median construction over resident coordinates."""

from math import inf

import cupy as cp
from numba import cuda, float64

from _leaf_scan import AXIS, LEFT, PARENT, RIGHT, START, STOP
from gputree._build import block_extrema


_THREADS = 128
_TILE = 256


@cuda.jit
def _tile_bounds(points, ids, nodes, first, tiles, lower, upper):
    dimensions = points.shape[1]
    tile, axis = cuda.blockIdx.x // dimensions, cuda.blockIdx.x % dimensions
    node = first + tile // tiles
    begin = nodes[node, START]
    stop = nodes[node, STOP]
    begin_tile = begin + (tile % tiles) * _TILE
    if begin < 0 or begin_tile >= stop:
        return
    end = min(begin_tile + _TILE, stop)
    low, high = inf, -inf
    for i in range(begin_tile + cuda.threadIdx.x, end, _THREADS):
        value = float64(points[ids[i], axis])
        low, high = min(low, value), max(high, value)
    low, high = block_extrema(low, high)
    if cuda.threadIdx.x == 0:
        lower[tile, axis], upper[tile, axis] = low, high


@cuda.jit
def _range_bounds(nodes, first, tiles, tile_lower, tile_upper, lower, upper):
    dimensions = lower.shape[1]
    local, axis = cuda.blockIdx.x // dimensions, cuda.blockIdx.x % dimensions
    node = first + local
    start, stop = nodes[node, START], nodes[node, STOP]
    if start < 0 or start == stop:
        return
    low, high = inf, -inf
    count = (stop - start + _TILE - 1) // _TILE
    for tile in range(cuda.threadIdx.x, count, _THREADS):
        offset = local * tiles + tile
        low = min(low, float64(tile_lower[offset, axis]))
        high = max(high, float64(tile_upper[offset, axis]))
    low, high = block_extrema(low, high)
    if cuda.threadIdx.x == 0:
        lower[node, axis], upper[node, axis] = low, high


@cuda.jit
def _allocate_children(nodes, first, ranges, lower, upper, capacity):
    i = cuda.grid(1)
    if i >= ranges:
        return
    node = first + i
    start, stop = nodes[node, START], nodes[node, STOP]
    if start < 0 or stop - start <= capacity:
        return
    axis, widest, widest_half = -1, 0.0, 0.0
    for dimension in range(lower.shape[1]):
        lo, hi = float64(lower[node, dimension]), float64(upper[node, dimension])
        span = hi - lo
        half = (hi * 0.5 - lo * 0.5) if span == inf else 0.0
        if span > widest or (span == inf and widest == inf and half > widest_half):
            axis, widest, widest_half = dimension, span, half
    if axis == -1:
        return
    left, right = 2 * node + 1, 2 * node + 2
    mid = start + (stop - start) // 2
    nodes[node, AXIS], nodes[node, LEFT], nodes[node, RIGHT] = axis, left, right
    nodes[left, START], nodes[left, STOP], nodes[left, PARENT] = start, mid, node
    nodes[right, START], nodes[right, STOP], nodes[right, PARENT] = mid, stop, node


@cuda.jit
def _split_keys(points, ids, groups, nodes, coordinates, positions):
    i = cuda.grid(1)
    if i < len(ids):
        group = groups[i]
        axis = nodes[group, AXIS] if group >= 0 else -1
        positions[i] = int(axis >= 0)
        if axis == -1:
            groups[i] = -1
        else:
            coordinates[i] = points[ids[i], axis]


@cuda.jit
def _gather_active(groups, positions, active):
    i = cuda.grid(1)
    if i < len(groups) and groups[i] >= 0:
        active[positions[i] - 1] = i


@cuda.jit
def _retag(points, ids, groups, nodes, pivots, active):
    i = cuda.grid(1)
    if i < len(active):
        position = active[i]
        node = groups[position]
        right = nodes[node, RIGHT]
        mid = nodes[right, START]
        if position == mid:
            pivots[node] = points[ids[position], nodes[node, AXIS]]
        groups[position] = nodes[node, LEFT] if position < mid else right


@cuda.jit
def _merge(nodes, first, ranges, lower, upper):
    i = cuda.grid(1)
    dimensions = lower.shape[1]
    if i < ranges * dimensions:
        node, axis = first + i // dimensions, i % dimensions
        left = nodes[node, LEFT]
        if left >= 0:
            right = nodes[node, RIGHT]
            lower[node, axis] = min(lower[left, axis], lower[right, axis])
            upper[node, axis] = max(upper[left, axis], upper[right, axis])


def build(points, capacity):
    n, dimensions = points.shape
    if capacity < 1 or n >= 2**30:
        raise ValueError("invalid GPU leaf capacity or point count")
    depth_limit = (max(1, (n + capacity - 1) // capacity) - 1).bit_length()
    node_count = (2 << depth_limit) - 1
    nodes = cp.full((node_count, 6), -1, cp.int32)
    nodes[0, START], nodes[0, STOP] = 0, n
    pivots = cp.empty(node_count, points.dtype)
    lower = cp.empty((node_count, dimensions), points.dtype)
    upper = cp.empty_like(lower)
    ids = cp.arange(n, dtype=cp.int64)
    if not n:
        lower.fill(0)
        upper.fill(0)
        return points, ids, lower, upper, nodes, pivots

    tiles_per_level = [((n + ((1 << level) * _TILE) - 1) // ((1 << level) * _TILE))
                       for level in range(depth_limit + 1)]
    scratch_size = max(tiles * (1 << level) for level, tiles in enumerate(tiles_per_level))
    tile_lower = cp.empty((scratch_size, dimensions), points.dtype)
    tile_upper = cp.empty_like(tile_lower)
    groups = cp.zeros(n, dtype=cp.int32)
    coordinates = cp.empty(n, points.dtype)
    positions = cp.empty(n, dtype=cp.int32)
    active_positions = cp.empty(n, dtype=cp.int64)
    stream = cp.cuda.get_current_stream()
    stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()

    def launch(kernel, blocks, *args):
        views = (cuda.as_cuda_array(a, sync=False) if isinstance(a, cp.ndarray) else a for a in args)
        kernel[blocks, _THREADS, stream](*views)

    levels = []
    for level, tiles in enumerate(tiles_per_level):
        ranges = 1 << level
        first = ranges - 1
        launch(_tile_bounds, ranges * tiles * dimensions, points, ids, nodes, first, tiles, tile_lower, tile_upper)
        launch(_range_bounds, ranges * dimensions, nodes, first, tiles, tile_lower, tile_upper, lower, upper)
        if level == depth_limit:
            break
        launch(_allocate_children, (ranges + _THREADS - 1) // _THREADS, nodes, first, ranges, lower, upper, capacity)
        blocks = (n + _THREADS - 1) // _THREADS
        launch(_split_keys, blocks, points, ids, groups, nodes, coordinates, positions)
        cp.cumsum(positions, dtype=cp.int32, out=positions)
        active = active_positions[:int(positions[-1].item())]
        if not active.size:
            break
        launch(_gather_active, blocks, groups, positions, active)
        active_ids = ids[active]
        order = cp.lexsort(cp.stack((active_ids, coordinates[active], groups[active])))
        ids[active] = active_ids[order]
        launch(_retag, (len(active) + _THREADS - 1) // _THREADS, points, ids, groups, nodes, pivots, active)
        levels.append((first, ranges))
    for first, ranges in reversed(levels):
        launch(_merge, (ranges * dimensions + _THREADS - 1) // _THREADS, nodes, first, ranges, lower, upper)
    return points[ids], ids, lower, upper, nodes, pivots
