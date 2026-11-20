"""Pack complete source subtrees and index their conservative bounds."""

from math import inf

import cupy as cp
from numba import cuda, uint32, uint64

from ._build import block_extrema
from ._radius_tiles import _stream, _views


TILE_CAPACITY = 128


@cuda.jit
def _route_pivots(points, axes, masks):
    node = cuda.grid(1) + 1
    leaves = len(masks)
    if node >= leaves:
        return
    pivot = points[node - 1]
    level = 63 - cuda.clz(uint64(node))
    child, axis_level = 2 * node, level + 1
    # Either child starts on the pivot's own split plane. Follow the
    # chosen child's remaining split planes using the pivot coordinates.
    while child < leaves:
        axis = axes[axis_level]
        child = 2 * child + int(pivot[axis] > points[child - 1, axis])
        axis_level += 1
    cuda.atomic.or_(masks, child - leaves, uint32(1) << uint32(level))


@cuda.jit
def _leaf_lengths(masks, span, last, lengths):
    leaf = cuda.grid(1)
    if leaf < len(masks):
        physical = span - 1 + min(span, max(0, last - leaf * span))
        lengths[leaf] = physical + cuda.popc(masks[leaf])


@cuda.jit
def _pack_leaves(points, ids, packed, packed_ids, ranges, depth, span, last, masks, ends):
    leaf, lane = cuda.blockIdx.x, cuda.threadIdx.x
    first_leaf = 1 << depth
    root = first_leaf + leaf
    start = leaf * (span - 1) + min(last, leaf * span)
    size = span - 1 + min(span, max(0, last - leaf * span))
    ancestors = 0
    if len(masks):
        mask = masks[leaf]
        ancestors = cuda.popc(mask)
        start = ends[leaf] - size - ancestors
    else:
        mask = uint32(0)
        # The control assigns each pivot to its leftmost descendant leaf.
        for level in range(1, depth + 1):
            stride = 1 << level
            start += (leaf + stride - 1) // stride
            ancestors += int(leaf % stride == 0)
    if lane < size:
        level = 63 - cuda.clz(uint64(lane + 1))
        node = (root << level) + lane - (1 << level)
    elif lane < size + ancestors:
        if len(masks):
            for _ in range(lane - size):
                mask &= mask - uint32(1)
            level = cuda.ffs(mask) - 1
            node = (root >> (depth - level)) - 1
        else:
            node = (root >> (lane - size + 1)) - 1
    else:
        node = -1
    if node >= 0:
        packed_ids[start + lane] = ids[node]
        for axis in range(points.shape[1]):
            packed[start + lane, axis] = points[node, axis]
    if lane == 0:
        ranges[leaf, 0], ranges[leaf, 1] = start, start + size + ancestors


@cuda.jit
def _leaf_boxes(points, ranges, lower, upper):
    dimensions = points.shape[1]
    leaf, axis = cuda.blockIdx.x // dimensions, cuda.blockIdx.x % dimensions
    start, stop = ranges[leaf, 0], ranges[leaf, 1]
    i = start + cuda.threadIdx.x
    low, high = inf, -inf
    if i < stop:
        low = high = points[i, axis]
    low, high = block_extrema(low, high)
    if cuda.threadIdx.x == 0:
        node = len(ranges) + leaf
        lower[node, axis], upper[node, axis] = low, high


@cuda.jit
def _parent_boxes(lower, upper, width):
    i = cuda.grid(1)
    dimensions = lower.shape[1]
    if i < width * dimensions:
        node, axis = width + i // dimensions, i % dimensions
        left, right = 2 * node, 2 * node + 1
        lower[node, axis] = min(lower[left, axis], lower[right, axis])
        upper[node, axis] = max(upper[left, axis], upper[right, axis])


def build(points, ids, axes, stream, *, spatial=False, axis_major=False):
    n, dimensions = points.shape
    if not 0 < n < 2**31:
        raise ValueError("the experiment requires between 1 and 2**31 - 1 source points")
    depth = max(0, n.bit_length() - 6)
    leaves = 1 << depth
    span = 1 << (n.bit_length() - depth - 1)
    last = n - ((1 << (n.bit_length() - 1)) - 1)
    order = "F" if axis_major else "C"
    packed, packed_ids = cp.empty_like(points, order=order), cp.empty_like(ids)
    ranges = cp.empty((leaves, 2), cp.int32)
    lower = cp.empty((2 * leaves, dimensions), points.dtype, order=order)
    upper = cp.empty_like(lower)
    native = _stream(stream)
    masks = cp.zeros(leaves, cp.uint32) if spatial else cp.empty(0, cp.uint32)
    if spatial:
        lengths = cp.empty(leaves, cp.int32)
        blocks = (leaves + 127) // 128
        _route_pivots[blocks, 128, native](*_views(points, axes, masks))
        _leaf_lengths[blocks, 128, native](_views(masks)[0], span, last, _views(lengths)[0])
        ends = cp.cumsum(lengths, dtype=cp.int32)
    else:
        ends = cp.empty(0, cp.int32)
    _pack_leaves[leaves, TILE_CAPACITY, native](
        *_views(points, ids, packed, packed_ids, ranges), depth, span, last, *_views(masks, ends),
    )
    boxes = _views(lower, upper)
    _leaf_boxes[leaves * dimensions, TILE_CAPACITY, native](*_views(packed, ranges), *boxes)
    for level in range(depth - 1, -1, -1):
        width = 1 << level
        _parent_boxes[(width * dimensions + 127) // 128, 128, native](*boxes, width)
    return packed, packed_ids, ranges, lower, upper, points, axes
