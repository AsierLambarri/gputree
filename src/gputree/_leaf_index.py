"""A bucketed copy of the heap with tight bounding boxes.

The heap is cut at a fixed depth so that every bottom subtree holds about 32
to 63 points. Each subtree is packed into a contiguous *leaf*. Interior
pivots above the cut also represent points: each one follows the split planes
below it to the leaf that contains it geometrically and is packed there, so
leaf boxes stay tight. Leaves are disjoint half-open ranges, and the leaves
below any interior node form one contiguous range.

Boxes use one-based node numbers: the root is node 1, node ``i`` has children
``2 * i`` and ``2 * i + 1``, and leaf ``j`` is node ``leaves + j``. Packed
coordinates and boxes are stored axis-major, so consecutive warp lanes read
consecutive memory for one axis.
"""

from collections import namedtuple
from math import inf

import numpy as np
from numba import cuda, float64, uint32, uint64

from ._device import (
    as_numba,
    empty,
    empty_like,
    inclusive_scan,
    numba_stream,
    zeros,
)

LEAF_CAPACITY = 128
"""Threads per packing block; leaves never exceed 63 points plus 25 pivots."""

LeafIndex = namedtuple(
    "LeafIndex", "points ids ranges lower upper heap axes depth views"
)
LeafIndex.__doc__ = """Device arrays of the leaf index.

Attributes
----------
points : array, shape (n, m), Fortran order
    Packed coordinates.
ids : int64 array, shape (n,)
    Original index of every packed point.
ranges : int32 array, shape (leaves, 2)
    Half-open packed range of every leaf.
lower, upper : arrays, shape (m, 2 * leaves)
    Box corners of every one-based node.
heap : array, shape (n, m)
    The heap coordinates, used to find each query's home leaf.
axes : int64 array
    Split axis of every heap level.
depth : int
    Number of box levels above the leaves; ``leaves == 2 ** depth``.
views : tuple
    Numba views of ``points, ids, ranges, lower, upper, heap, axes``,
    converted once for kernel launches.
"""


@cuda.jit
def _route_pivots(points, axes, masks):
    """Mark, in its leaf's mask, the level of every interior pivot above the cut."""
    node = cuda.grid(1) + 1
    leaves = len(masks)
    if node >= leaves:
        return
    pivot = points[node - 1]
    level = 63 - cuda.clz(uint64(node))
    child = 2 * node
    axis_level = level + 1
    # Both children start on the pivot's own plane; follow the planes below.
    while child < leaves:
        axis = axes[axis_level]
        child = 2 * child + int(pivot[axis] > points[child - 1, axis])
        axis_level += 1
    cuda.atomic.or_(masks, child - leaves, uint32(1) << uint32(level))


@cuda.jit
def _leaf_lengths(masks, span, last, lengths):
    """Compute the packed size of every leaf."""
    leaf = cuda.grid(1)
    if leaf < len(masks):
        subtree = span - 1 + min(span, max(0, last - leaf * span))
        lengths[leaf] = subtree + cuda.popc(masks[leaf])


@cuda.jit
def _pack_leaves(
    points, ids, packed, packed_ids, ranges, depth, span, last, masks, ends
):
    """Copy one leaf per block: its bottom subtree, then its routed pivots."""
    leaf = cuda.blockIdx.x
    lane = cuda.threadIdx.x
    root = (1 << depth) + leaf
    subtree = span - 1 + min(span, max(0, last - leaf * span))
    mask = masks[leaf]
    pivots = cuda.popc(mask)
    start = ends[leaf] - subtree - pivots
    node = -1
    if lane < subtree:
        # Level-order position ``lane`` inside the subtree, as a zero-based heap node.
        level = 63 - cuda.clz(uint64(lane + 1))
        node = (root << level) + lane - (1 << level)
    elif lane < subtree + pivots:
        for _ in range(lane - subtree):
            mask &= mask - uint32(1)
        level = cuda.ffs(mask) - 1
        node = (root >> (depth - level)) - 1
    if node >= 0:
        packed_ids[start + lane] = ids[node]
        for axis in range(points.shape[1]):
            packed[start + lane, axis] = points[node, axis]
    if lane == 0:
        ranges[leaf, 0] = start
        ranges[leaf, 1] = start + subtree + pivots


@cuda.jit(device=True, inline=True)
def block_extrema(low, high):
    """Return the block-wide minimum of ``low`` and maximum of ``high``.

    The block must have :data:`LEAF_CAPACITY` (128) threads.
    """
    lane = cuda.threadIdx.x
    minimums = cuda.shared.array(LEAF_CAPACITY, float64)
    maximums = cuda.shared.array(LEAF_CAPACITY, float64)
    minimums[lane] = low
    maximums[lane] = high
    cuda.syncthreads()
    stride = LEAF_CAPACITY // 2
    while stride:
        if lane < stride:
            minimums[lane] = min(minimums[lane], minimums[lane + stride])
            maximums[lane] = max(maximums[lane], maximums[lane + stride])
        cuda.syncthreads()
        stride //= 2
    return minimums[0], maximums[0]


@cuda.jit
def _leaf_boxes(points, ranges, lower, upper):
    """Compute the box of every leaf, one block per leaf and axis."""
    dimensions = points.shape[1]
    leaf = cuda.blockIdx.x // dimensions
    axis = cuda.blockIdx.x % dimensions
    position = ranges[leaf, 0] + cuda.threadIdx.x
    low, high = inf, -inf
    if position < ranges[leaf, 1]:
        low = high = float64(points[position, axis])
    low, high = block_extrema(low, high)
    if cuda.threadIdx.x == 0:
        node = len(ranges) + leaf
        lower[axis, node] = low
        upper[axis, node] = high


@cuda.jit
def _parent_boxes(lower, upper, first):
    """Merge the boxes of the ``first`` nodes starting at node ``first``."""
    i = cuda.grid(1)
    dimensions = lower.shape[0]
    if i < first * dimensions:
        node = first + i // dimensions
        axis = i % dimensions
        lower[axis, node] = min(lower[axis, 2 * node], lower[axis, 2 * node + 1])
        upper[axis, node] = max(upper[axis, 2 * node], upper[axis, 2 * node + 1])


def leaf_depth(n):
    """Return the number of box levels for ``n`` points."""
    return max(0, n.bit_length() - 6)


def _pack(heap, heap_ids, axes, depth, span, last, stream):
    """Pack every bottom subtree and its routed pivots into a contiguous leaf.

    Returns the packed coordinates, their original indices and the range of
    every leaf. Runs on ``stream``.
    """
    n, dimensions = heap.shape
    leaves = 1 << depth
    launch_stream = numba_stream(stream)
    packed = empty((n, dimensions), heap.dtype, "F", stream=stream)
    packed_ids = empty_like(heap_ids, stream=stream)
    ranges = empty((leaves, 2), np.int32, stream=stream)
    masks = zeros(leaves, np.uint32, stream=stream)
    lengths = empty(leaves, np.int32, stream=stream)
    blocks = (leaves + 127) // 128
    _route_pivots[blocks, 128, launch_stream](*as_numba(heap, axes, masks))
    _leaf_lengths[blocks, 128, launch_stream](
        as_numba(masks)[0], span, last, as_numba(lengths)[0]
    )
    ends = empty(leaves, np.int32, stream=stream)
    inclusive_scan(lengths, ends, stream)
    _pack_leaves[leaves, LEAF_CAPACITY, launch_stream](
        *as_numba(heap, heap_ids, packed, packed_ids, ranges),
        depth,
        span,
        last,
        *as_numba(masks, ends),
    )
    return packed, packed_ids, ranges


def _boxes(packed, ranges, depth, stream):
    """Compute the box of every leaf, then merge boxes up to the root.

    Returns axis-major ``lower`` and ``upper`` corners indexed by one-based
    node number. Runs on ``stream``.
    """
    dimensions = packed.shape[1]
    leaves = 1 << depth
    launch_stream = numba_stream(stream)
    lower = empty((dimensions, 2 * leaves), packed.dtype, stream=stream)
    upper = empty_like(lower, stream=stream)
    boxes = as_numba(lower, upper)
    _leaf_boxes[leaves * dimensions, LEAF_CAPACITY, launch_stream](
        *as_numba(packed, ranges), *boxes
    )
    for level in range(depth - 1, -1, -1):
        first = 1 << level
        _parent_boxes[(first * dimensions + 127) // 128, 128, launch_stream](
            *boxes, first
        )
    return lower, upper


def build_leaf_index(heap, heap_ids, axes, stream):
    """Build the leaf index of a non-empty heap.

    Parameters
    ----------
    heap : numba device array, shape (n, m)
        Heap coordinates.
    heap_ids : numba device array of int64
        Original index of every heap node.
    axes : numba device array of int64
        Split axis of every heap level.
    stream : cuda.core.Stream
        Stream for all work.

    Returns
    -------
    LeafIndex
    """
    n = heap.shape[0]
    if not 0 < n < 2**31:
        raise ValueError("the leaf index needs between 1 and 2**31 - 1 points")
    depth = leaf_depth(n)
    span = 1 << (n.bit_length() - depth - 1)
    last = n - ((1 << (n.bit_length() - 1)) - 1)
    packed, packed_ids, ranges = _pack(heap, heap_ids, axes, depth, span, last, stream)
    lower, upper = _boxes(packed, ranges, depth, stream)
    arrays = (packed, packed_ids, ranges, lower, upper, heap, axes)
    return LeafIndex(*arrays, depth, as_numba(*arrays))
