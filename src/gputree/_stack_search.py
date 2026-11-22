"""GPU searches over the box tree: one thread per query with a short stack.

The walk is the stack-based traversal of cudaKDTree, with cudaKDTree's
arithmetic, on the split planes of the box tree. One CUDA thread answers one
query and keeps its coordinates in registers. It goes to the child on the
query's side of every split plane and pushes the other child, with its
squared distance from the plane, on a stack that holds at most one entry per
level. A popped child is skipped when that distance exceeds the cutoff, which
shrinks as neighbors are found. The walk ends at buckets of a few points.

:func:`_next_bucket` is the walk. Each search loops over the buckets it
returns: :func:`_closest` keeps the nearest point, :func:`_k_nearest_packed`
(float32 trees) and :func:`_k_nearest` (float64 trees) rank ``k`` points in a
heap that can be sorted when the walk ends, and :func:`_within` counts or
lists the points within a radius. For float32 trees each heap entry packs the
squared distance and the original index into one int64, as cudaKDTree's
candidate lists do, so ranking is a single integer comparison.

Points are ranked by their squared Euclidean distance in the coordinate
precision (:func:`gputree._arithmetic.coordinate_squared_distance`), as in
numba-kdtree and cudaKDTree, and equal distances by original index. A subtree
is only skipped when its plane is strictly beyond the cutoff, so a search on
the CPU with the same arithmetic returns exactly the same results. Distances
are reported as the square roots of the squared distances.

Kernels are compiled for each dimension and coordinate type. Up to 64 k-NN
candidates stay in per-thread memory; more are ranked in the output row.
"""

import math
from collections import namedtuple
from functools import cache

import numpy as np
from numba import cuda, float32, from_dtype, int32, int64
from numba.cuda import libdevice

from ._arithmetic import coordinate_squared_distance, narrow
from ._box_tree import bucket_depth, leaf_start
from ._device import as_numba, launch_kernel

STACK_DEPTH = 32
"""Pending children per thread: one per level of a tree of fewer than 2**33 points."""

THREADS = 128
"""Threads per block."""

MAX_POINTS = 2**31 - 1
"""Largest tree searched: the heaps hold original indices as int32."""

_Tree = namedtuple("_Tree", ["points", "ids", "split_axes", "split_values", "depth"])
"""The tree arrays a search reads, and the number of split levels above the buckets."""


def _capacity(k):
    """Return the per-thread heap slots for ``k`` neighbors (0: the output row)."""
    if k <= 16:
        return 16
    return 64 if k <= 64 else 0


# Query and ranking -----------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _load_query(queries, query, point, dimensions):
    """Copy the coordinates of ``queries[query]`` into ``point``."""
    for axis in range(dimensions):
        point[axis] = queries[query, axis]


@cuda.jit(device=True, inline=True)
def _coordinate(point, axis, dimensions):
    """Return ``point[axis]``, selecting among registers in up to four dimensions.

    Indexing with a run-time axis would move ``point`` to per-thread memory.
    cudaKDTree selects the same way for points of three or four coordinates.
    """
    if dimensions > 4:
        return point[axis]
    value = point[0]
    for other in range(1, dimensions):
        if axis == other:
            value = point[other]
    return value


@cuda.jit(device=True, inline=True)
def _before(squared_a, index_a, squared_b, index_b):
    """Return True when ``(squared_a, index_a)`` ranks before the other pair."""
    return squared_a < squared_b or (squared_a == squared_b and index_a < index_b)


@cuda.jit(device=True, inline=True)
def _sift_down(squared, indices, size):
    """Restore a max-heap of ``(squared distance, index)`` pairs from its root."""
    root = 0
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and _before(
            squared[child], indices[child], squared[child + 1], indices[child + 1]
        ):
            child += 1
        if not _before(squared[root], indices[root], squared[child], indices[child]):
            return
        squared[root], squared[child] = squared[child], squared[root]
        indices[root], indices[child] = indices[child], indices[root]
        root = child


@cuda.jit(device=True, inline=True)
def _push(squared, indices, size, candidate, index):
    """Insert a pair into a max-heap of ``size`` ``(squared distance, index)`` pairs."""
    slot = size
    while slot:
        parent = (slot - 1) // 2
        if not _before(squared[parent], indices[parent], candidate, index):
            break
        squared[slot] = squared[parent]
        indices[slot] = indices[parent]
        slot = parent
    squared[slot] = candidate
    indices[slot] = index


# Walk ------------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _start(tree, nodes, gaps):
    """Push the root and return the stack size, 0 for an empty tree."""
    nodes[0] = 1
    gaps[0] = 0
    return 1 if tree.ids.shape[0] > 0 else 0


@cuda.jit(device=True, inline=True)
def _next_bucket(tree, point, dimensions, nodes, gaps, top, cutoff):
    """Return ``(bucket, top)``: the next bucket to scan, or 0 when the walk is over.

    Pending children whose squared plane distance exceeds ``cutoff`` are
    skipped. Going down, the far child of every split within ``cutoff`` is
    pushed with that distance, and the walk continues on the query's side.
    """
    buckets = int64(1) << tree.depth
    while top > 0:
        top -= 1
        if gaps[top] > cutoff:
            continue
        node = int64(nodes[top])
        while node < buckets:
            coordinate = _coordinate(point, tree.split_axes[node], dimensions)
            split = tree.split_values[node]
            near = 2 * node + (0 if coordinate < split else 1)
            offset = coordinate - split
            gap = offset * offset
            if gap <= cutoff:
                nodes[top] = near ^ 1
                gaps[top] = gap
                top += 1
            node = near
        return node, top
    return int64(0), top


@cuda.jit(device=True, inline=True)
def _bucket_rows(tree, bucket):
    """Return the packed rows ``(start, stop)`` of ``bucket``, a node number."""
    n = tree.ids.shape[0]
    first = bucket - (int64(1) << tree.depth)
    return leaf_start(first, n, tree.depth), leaf_start(first + 1, n, tree.depth)


# Searches --------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _closest(tree, point, dimensions, bound, nodes, gaps):
    """Return ``(squared distance, index)`` of the nearest point, or ``(.., -1)``.

    Only points strictly closer than ``bound`` count, unless it is infinite.
    """
    points, ids = tree.points, tree.ids
    limit = narrow(points, point, bound)
    best = limit * limit
    inclusive = bound == math.inf
    best_index = int32(-1)
    top = _start(tree, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, dimensions, nodes, gaps, top, best)
        if bucket == 0:
            return best, best_index
        start, stop = _bucket_rows(tree, bucket)
        for row in range(start, stop):
            squared = coordinate_squared_distance(points, row, point, dimensions)
            if squared > best:
                continue
            index = int32(ids[row])
            if best_index < 0:
                if squared == best and not inclusive:
                    continue
            elif not _before(squared, index, best, best_index):
                continue
            best = squared
            best_index = index


@cuda.jit(device=True, inline=True)
def _k_nearest(
    tree, point, dimensions, k, bound, nodes, gaps, heap_squared, heap_indices, sort
):
    """Rank the ``k`` nearest points into a heap and return how many were found.

    Only points strictly closer than ``bound`` count, unless it is infinite.
    On return the first entries of the heap arrays hold the neighbors, in
    ascending ``(squared distance, index)`` order when ``sort``.
    """
    points, ids = tree.points, tree.ids
    limit = narrow(points, point, bound)
    cutoff = limit * limit
    inclusive = bound == math.inf
    found = 0
    top = _start(tree, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, dimensions, nodes, gaps, top, cutoff)
        if bucket == 0:
            break
        start, stop = _bucket_rows(tree, bucket)
        for row in range(start, stop):
            squared = coordinate_squared_distance(points, row, point, dimensions)
            if squared > cutoff:
                continue
            index = int32(ids[row])
            if found < k:
                if squared == cutoff and not inclusive:
                    continue
                _push(heap_squared, heap_indices, found, squared, index)
                found += 1
                if found == k:
                    cutoff = heap_squared[0]
            elif _before(squared, index, heap_squared[0], heap_indices[0]):
                heap_squared[0] = squared
                heap_indices[0] = index
                _sift_down(heap_squared, heap_indices, found)
                cutoff = heap_squared[0]
    if sort:
        # Heap sort: repeatedly move the largest remaining entry to the end.
        for end in range(found - 1, 0, -1):
            heap_squared[0], heap_squared[end] = heap_squared[end], heap_squared[0]
            heap_indices[0], heap_indices[end] = heap_indices[end], heap_indices[0]
            _sift_down(heap_squared, heap_indices, end)
    return found


@cuda.jit(device=True, inline=True)
def _pack(squared, index):
    """Return one int64 key that orders like ``(squared, index)``.

    A nonnegative float32 orders like its bit pattern, so the squared distance
    fills the high 32 bits and the original index the low 32 bits.
    """
    return (int64(libdevice.float_as_int(squared)) << 32) | int64(index)


@cuda.jit(device=True, inline=True)
def _unpack(key):
    """Return the ``(squared distance, index)`` of a packed key."""
    return libdevice.int_as_float(int32(key >> 32)), key & 0xFFFFFFFF


@cuda.jit(device=True, inline=True)
def _sift_key(keys, size, key):
    """Put ``key`` at the root of a max-heap of ``size`` keys and sift it down."""
    slot = 0
    while True:
        child = 2 * slot + 1
        if child >= size:
            break
        if child + 1 < size and keys[child + 1] > keys[child]:
            child += 1
        if keys[child] <= key:
            break
        keys[slot] = keys[child]
        slot = child
    keys[slot] = key


@cuda.jit(device=True, inline=True)
def _k_nearest_packed(tree, point, dimensions, k, bound, nodes, gaps, keys, sort):
    """Rank the ``k`` nearest points of a float32 tree as packed keys.

    The heap starts full of keys that stand for the bound, as cudaKDTree's
    candidate lists do: a key enters when it ranks before the root. Only
    points strictly closer than ``bound`` count, unless it is infinite.
    Returns how many were found; the first keys hold them, ascending when
    ``sort``.
    """
    points, ids = tree.points, tree.ids
    limit = narrow(points, point, bound)
    cutoff = limit * limit
    sentinel = _pack(cutoff, MAX_POINTS if bound == math.inf else 0)
    for slot in range(k):
        keys[slot] = sentinel
    top = _start(tree, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, dimensions, nodes, gaps, top, cutoff)
        if bucket == 0:
            break
        start, stop = _bucket_rows(tree, bucket)
        for row in range(start, stop):
            squared = coordinate_squared_distance(points, row, point, dimensions)
            if squared > cutoff:
                continue
            key = _pack(squared, ids[row])
            if key < keys[0]:
                _sift_key(keys, k, key)
                cutoff = _unpack(keys[0])[0]
    found = 0
    for slot in range(k):
        if keys[slot] < sentinel:
            found += 1
    if sort:
        # Heap sort: repeatedly move the largest remaining key to the end.
        for end in range(k - 1, 0, -1):
            largest = keys[0]
            _sift_key(keys, end, keys[end])
            keys[end] = largest
    else:
        # Move the keys of found points to the front, in heap order.
        slot = 0
        for scan in range(k):
            if keys[scan] < sentinel:
                keys[slot] = keys[scan]
                slot += 1
    return found


@cuda.jit(device=True, inline=True)
def _within(tree, point, dimensions, r, nodes, gaps, write, output, start):
    """Count the points within ``r`` of ``point``; with ``write`` also list them.

    Matches go to ``output[start:]`` in visiting order. ``r`` is rounded to the
    coordinate precision and squared there, like the distances.
    """
    points, ids = tree.points, tree.ids
    radius = narrow(points, point, r)
    cutoff = radius * radius
    found = 0
    top = _start(tree, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, dimensions, nodes, gaps, top, cutoff)
        if bucket == 0:
            return found
        first, stop = _bucket_rows(tree, bucket)
        for row in range(first, stop):
            if coordinate_squared_distance(points, row, point, dimensions) <= cutoff:
                if write:
                    output[start + found] = ids[row]
                found += 1


# Kernels ---------------------------------------------------------------------------


@cache
def _closest_kernel(dimensions, dtype):
    """Return the nearest-point kernel for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        split_axes,
        split_values,
        depth,
        queries,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the nearest point of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        tree = _Tree(points, ids, split_axes, split_values, depth)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        best, best_index = _closest(tree, point, dimensions, bound, nodes, gaps)
        found = best_index >= 0
        distances[query, 0] = math.sqrt(best) if found else math.inf
        indices[query, 0] = best_index
        counts[query] = 1 if found else 0

    return search


@cache
def _k_nearest_kernel(dimensions, dtype, slots, sort):
    """Return the float64 k-NN kernel for one dimension, heap capacity and order."""
    element = from_dtype(dtype)
    local_slots = max(slots, 1)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        split_axes,
        split_values,
        depth,
        queries,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        tree = _Tree(points, ids, split_axes, split_values, depth)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        if slots == 0:
            # The heap lives in the output row; squared distances become
            # distances once it is sorted.
            found = _k_nearest(
                tree,
                point,
                dimensions,
                k,
                bound,
                nodes,
                gaps,
                distances[query],
                indices[query],
                sort,
            )
            for rank in range(found):
                distances[query, rank] = math.sqrt(distances[query, rank])
        else:
            heap_squared = cuda.local.array(local_slots, element)
            heap_indices = cuda.local.array(local_slots, int32)
            found = _k_nearest(
                tree,
                point,
                dimensions,
                k,
                bound,
                nodes,
                gaps,
                heap_squared,
                heap_indices,
                sort,
            )
            for rank in range(found):
                distances[query, rank] = math.sqrt(heap_squared[rank])
                indices[query, rank] = heap_indices[rank]
        for rank in range(found, k):
            distances[query, rank] = math.inf
            indices[query, rank] = -1
        counts[query] = found

    return search


@cache
def _packed_k_nearest_kernel(dimensions, slots, sort):
    """Return the float32 k-NN kernel for one dimension, heap capacity and order."""
    local_slots = max(slots, 1)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        split_axes,
        split_values,
        depth,
        queries,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        tree = _Tree(points, ids, split_axes, split_values, depth)
        point = cuda.local.array(dimensions, float32)
        _load_query(queries, query, point, dimensions)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, float32)
        if slots == 0:
            keys = indices[query]  # the heap lives in the output row
        else:
            keys = cuda.local.array(local_slots, int64)
        found = _k_nearest_packed(
            tree, point, dimensions, k, bound, nodes, gaps, keys, sort
        )
        for rank in range(found):
            squared, index = _unpack(keys[rank])
            distances[query, rank] = math.sqrt(squared)
            indices[query, rank] = index
        for rank in range(found, k):
            distances[query, rank] = math.inf
            indices[query, rank] = -1
        counts[query] = found

    return search


@cache
def _count_kernel(dimensions, dtype):
    """Return the radius-count kernel for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def search(points, ids, split_axes, split_values, depth, queries, radii, counts):
        """Count the points within the radius of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        tree = _Tree(points, ids, split_axes, split_values, depth)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        counts[query] = _within(
            tree, point, dimensions, radii[query], nodes, gaps, False, counts, 0
        )

    return search


@cache
def _fill_kernel(dimensions, dtype):
    """Return the radius-list kernel for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        split_axes,
        split_values,
        depth,
        queries,
        radii,
        offsets,
        output,
    ):
        """List the points within the radius of every query; nothing on overflow."""
        query = cuda.grid(1)
        if query >= queries.shape[0] or offsets[queries.shape[0]] > output.shape[0]:
            return
        tree = _Tree(points, ids, split_axes, split_values, depth)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        _within(
            tree,
            point,
            dimensions,
            radii[query],
            nodes,
            gaps,
            True,
            output,
            offsets[query],
        )

    return search


# Host entry points -----------------------------------------------------------------


def _tree_arguments(index):
    """Return the kernel arguments of a :class:`~gputree._box_tree.BoxTree`."""
    points, ids, _, _, _, split_axes, split_values = index.views
    if ids.shape[0] > MAX_POINTS:
        raise OverflowError(f"searches support trees of up to {MAX_POINTS} points")
    return points, ids, split_axes, split_values, bucket_depth(ids.shape[0])


def _blocks(n_queries):
    """Return the blocks covering ``n_queries`` queries."""
    return (n_queries + THREADS - 1) // THREADS


def nearest(index, queries, k, bound, distances, indices, counts, stream, sort=True):
    """Find the ``k`` nearest neighbors of every query with one thread each.

    ``distances`` must have the tree's dtype. Rows are sorted by distance, then
    original index, when ``sort``; otherwise their order is unspecified.
    """
    if not len(queries):
        return
    dimensions, dtype = queries.shape[1], queries.dtype
    if k == 1:
        kernel = _closest_kernel(dimensions, dtype)
        options = (float(bound),)
    elif dtype == np.float32:
        kernel = _packed_k_nearest_kernel(dimensions, _capacity(k), sort)
        options = (int(k), float(bound))
    else:
        kernel = _k_nearest_kernel(dimensions, dtype, _capacity(k), sort)
        options = (int(k), float(bound))
    launch_kernel(
        kernel,
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries),
        *options,
        *as_numba(distances, indices, counts),
    )


def count(index, queries, radii, counts, stream):
    """Count the points within ``radii[i]`` of every query ``i``."""
    if not len(queries):
        return
    launch_kernel(
        _count_kernel(queries.shape[1], queries.dtype),
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries, radii),
        *as_numba(counts),
    )


def fill(index, queries, radii, offsets, output, stream):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    Nothing is written when ``offsets[-1]`` exceeds the size of ``output``.
    """
    if not len(queries):
        return
    launch_kernel(
        _fill_kernel(queries.shape[1], queries.dtype),
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries, radii),
        *as_numba(offsets, output),
    )
