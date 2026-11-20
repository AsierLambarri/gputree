"""Construct the left-balanced heap and its derived subtree bounds."""

import cupy as cp
import numpy as np
from numba import cuda, float64

from .block import _build_small_tree, _pivot_index, finish_subtrees


_pack_float32_keys = cp.ElementwiseKernel(
    "raw float32 points, int64 ids, int64 tags, raw int64 axes, int64 level, int64 dimensions",
    "uint64 keys",
    """
    const unsigned bits = __float_as_uint(points[ids * dimensions + axes[level]]);
    const unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    keys = (static_cast<unsigned long long>(tags + 1) << 32) | ordered;
    """,
    "gputree_pack_float32_keys",
)


@cuda.jit
def retag(ids, tags, permutation, base, span, last):
    i = cuda.grid(1)
    if i >= ids.size:
        return
    node = tags[i]
    if node < 0:
        return
    pivot = _pivot_index(node, base, span, last)
    if i == pivot or span == 1:
        permutation[node] = ids[i]
        tags[i] = -1
    else:
        tags[i] = 2 * node + 1 + int(i > pivot)


@cuda.jit
def merge_bounds(points, lower, upper, start, size):
    i = cuda.grid(1)
    dimensions = points.shape[1]
    if i < size * dimensions:
        node, axis = start + i // dimensions, i % dimensions
        lo = hi = points[node, axis]
        for child in range(2 * node + 1, min(2 * node + 3, points.shape[0])):
            if child < lower.shape[0]:
                lo = min(lo, lower[child, axis])
                hi = max(hi, upper[child, axis])
            else:
                lo = min(lo, points[child, axis])
                hi = max(hi, points[child, axis])
        lower[node, axis], upper[node, axis] = lo, hi


@cuda.jit
def widest_level_axes(bbox, axes, spread_ratio):
    if cuda.grid(1) != 0:
        return
    spread = cuda.local.array(6, float64)
    dimensions = bbox.shape[1]
    smallest, largest = float64(np.inf), 0.0
    for axis in range(dimensions):
        spread[axis] = float64(bbox[1, axis]) * 0.5 - float64(bbox[0, axis]) * 0.5
        smallest = min(smallest, spread[axis])
        largest = max(largest, spread[axis])
    if spread_ratio > 0.0 and largest <= spread_ratio * smallest:
        for level in range(len(axes)):
            axes[level] = level % dimensions
        return
    for level in range(len(axes)):
        widest = 0
        for axis in range(1, dimensions):
            if spread[axis] > spread[widest]:
                widest = axis
        axes[level] = widest
        spread[widest] *= 0.5


def build_heap(source, tight_bbox, compact, balanced, subtree_capacity, stream, launch, *, widest_levels=False):
    n, dimensions = source.shape
    if subtree_capacity is None:
        # The measured range uses cyclic axes and both supported coordinate dtypes.
        cooperative = not compact and dimensions in (3, 6) and 4_096 <= n <= 1_048_576
        subtree_capacity = 512 if cooperative else 0
    height = n.bit_length()
    adaptive = widest_levels and dimensions <= 6 and n
    if adaptive:
        axes = cp.empty(height, dtype=cp.int64)
        spread_ratio = 0.0 if widest_levels is True else float(widest_levels)
        launch(widest_level_axes, 1, stream, tight_bbox, axes, spread_ratio)
    else:
        axes = cp.arange(height, dtype=cp.int64) % dimensions
    if compact and n and not adaptive:
        # A global spread ordering adds one small sort without per-node bounds.
        spread = tight_bbox[1].astype(cp.float64) - tight_bbox[0]
        axes = cp.argsort(-spread)[axes]
    permutation = cp.empty(n, dtype=cp.int64)
    if 0 < n <= 512:
        heap = cp.empty_like(source)
        threads = max(32, 1 << (n - 1).bit_length())
        nb_stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
        buffers = (cuda.as_cuda_array(a, sync=False) for a in (source, heap, permutation, axes))
        _build_small_tree[1, threads, nb_stream](*buffers)
        return heap, permutation, axes
    ids = cp.arange(n, dtype=cp.int64)
    tags = cp.zeros(n, dtype=cp.int64)
    last = n - ((1 << (height - 1)) - 1) if height else 0
    radix = source.dtype == np.float32 and not balanced and n < 2**32
    packed = cp.empty(n, dtype=cp.uint64) if radix and height > 1 else None
    for level in range(height):
        span = 1 << (height - level - 1)
        base = (1 << level) - 1
        if 2 * span <= subtree_capacity:
            nb_stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
            buffers = tuple(cuda.as_cuda_array(a, sync=False) for a in
                            (source, ids, permutation, axes))
            blocks = min(1 << level, n - base)
            finish_subtrees[blocks, subtree_capacity, nb_stream](
                *buffers, base, span, last, level, balanced,
            )
            break
        if span > 1:
            if packed is not None:
                _pack_float32_keys(source, ids, tags, axes, level, dimensions, packed)
                order = cp.argsort(packed)
            else:
                coordinates = source[ids, axes[level]]
                keys = (ids, coordinates, tags) if balanced else (coordinates, tags)
                # CUDA-resident arrays cannot approach the 2**53 exact integer
                # limit of the common float64 dtype required by CuPy lexsort.
                order = cp.lexsort(cp.stack(keys))
            tags, ids = tags[order], ids[order]
        launch(retag, n, stream, ids, tags, permutation, base, span, last)
    return source[permutation], permutation, axes


def build_bounds(points, enabled, stream, launch):
    n, dimensions = points.shape
    internal = n // 2 if enabled else 0
    lower = cp.empty((internal, dimensions), dtype=points.dtype)
    upper = cp.empty_like(lower)
    for level in range(internal.bit_length() - 1, -1, -1):
        start = (1 << level) - 1
        size = min(1 << level, internal - start)
        launch(merge_bounds, size * dimensions, stream, points, lower, upper, start, size)
    return lower, upper


@cuda.jit(device=True, inline=True)
def block_extrema(low, high):
    lane = cuda.threadIdx.x
    minimums = cuda.shared.array(128, float64)
    maximums = cuda.shared.array(128, float64)
    minimums[lane], maximums[lane] = low, high
    cuda.syncthreads()
    stride = 64
    while stride:
        if lane < stride:
            minimums[lane] = min(minimums[lane], minimums[lane + stride])
            maximums[lane] = max(maximums[lane], maximums[lane + stride])
        cuda.syncthreads()
        stride //= 2
    return minimums[0], maximums[0]


@cuda.jit
def _frontier_bounds(points, lower, upper, start):
    dimensions = points.shape[1]
    node = start + cuda.blockIdx.x // dimensions
    axis = cuda.blockIdx.x % dimensions
    lane = cuda.threadIdx.x
    low = high = float64(points[node, axis])
    first, stop = node, node + 1
    while first < len(points):
        for i in range(first + lane, min(stop, len(points)), 128):
            coordinate = float64(points[i, axis])
            low = min(low, coordinate)
            high = max(high, coordinate)
        first, stop = 2 * first + 1, 2 * stop + 1
    low, high = block_extrema(low, high)
    if lane == 0:
        lower[node, axis], upper[node, axis] = low, high


def build_top_bounds(points, levels, stream, launch):
    n, dimensions = points.shape
    internal = min(n // 2, (1 << levels) - 1)
    lower = cp.empty((internal, dimensions), dtype=points.dtype)
    upper = cp.empty_like(lower)
    if internal:
        frontier = internal.bit_length() - 1
        start = (1 << frontier) - 1
        numba_stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
        views = tuple(cuda.as_cuda_array(a, sync=False) for a in (points, lower, upper))
        _frontier_bounds[(internal - start) * dimensions, 128, numba_stream](*views, start)
        for level in range(frontier - 1, -1, -1):
            launch(merge_bounds, (1 << level) * dimensions, stream, points, lower, upper, (1 << level) - 1,
                   1 << level)
    return lower, upper
