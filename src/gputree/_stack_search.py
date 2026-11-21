"""GPU searches over the box tree: one thread per query with a short stack.

The walk is the stack-based traversal of cudaKDTree, on the split planes of
the box tree. One CUDA thread answers one query. It goes to the child on the
query's side of every split plane and pushes the other child, with the
query's offset from the plane, on a stack that holds at most one entry per
level. A popped child is skipped when its offset exceeds the cutoff, which
shrinks as neighbors are found. The walk ends at buckets of a few points.

:func:`_next_bucket` is the walk. Each search loops over the buckets it
returns and decides what to do with their points: :func:`_closest` keeps the
nearest point, :func:`_k_nearest` ranks ``k`` points in a heap, and
:func:`_within` counts or lists the points within a radius. Points are first
screened in the coordinate precision and then measured exactly in float64,
and k-NN candidates are ranked by ``(distance, original index)``, as in the
device functions of :mod:`gputree._traversal`, so both return identical
results.

Like cudaKDTree, the searches use the Euclidean norm only: code for other
norms (``pow``) would cost every kernel registers. Kernels are compiled for
each dimension, so the screening loops are unrolled. Up to 64 k-NN candidates
stay in per-thread memory; more are ranked in the output row.
"""

import math
from collections import namedtuple
from functools import cache

from numba import cuda, float64, from_dtype, int32, int64, types
from numba.core.extending import overload

from ._arithmetic import (
    distance,
    inner_threshold,
    narrow,
    outer_threshold,
    plane_threshold,
    squared_distance,
)
from ._box_tree import bucket_depth, leaf_start
from ._device import as_numba, launch_kernel
from ._traversal import _before, _inclusive_bound, _push, _radius_limit, _sift_down

STACK_DEPTH = 32
"""Pending children per thread: one per level of a tree of fewer than 2**33 points."""

THREADS = 128
"""Threads per block."""

_Tree = namedtuple("_Tree", ["points", "ids", "split_axes", "split_values", "depth"])
"""The tree arrays a search reads, and the number of split levels above the buckets."""


def _capacity(k):
    """Return the per-thread heap slots for ``k`` neighbors (0: the output row)."""
    if k <= 16:
        return 16
    return 64 if k <= 64 else 0


def ranks_in_output(k):
    """Return True when k-NN ranks in the output row, which must then be float64."""
    return _capacity(k) == 0


# Screens ---------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _screen(points, row, point, dimensions):
    """Return the squared distance of ``points[row]`` in the coordinate precision."""
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        delta = narrow(points, point, point[axis]) - narrow(
            points, point, points[row, axis]
        )
        total += delta * delta
    return total


def _distance(points, row, point):
    """Return the exact Euclidean distance from ``points[row]`` to ``point``."""
    return distance(points, row, point, 2.0)


@overload(_distance, target="cuda")
def _distance_cuda(points, row, point):
    """Skip the rescaling of :func:`~gputree._arithmetic.distance` for float32 data.

    Squared differences of float32 coordinates, summed in float64, never
    overflow, and a nonzero sum is at least about 2e-90, far above the range
    that ``distance`` rescales. The square root of the sum is then exactly
    what ``distance`` returns, including ``0.0`` for a zero sum.
    """
    if points.dtype == types.float32 and point.dtype == types.float32:
        return lambda points, row, point: math.sqrt(
            squared_distance(points, row, point)
        )
    return lambda points, row, point: distance(points, row, point, 2.0)


# Walk ------------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _start(tree, point, nodes, gaps):
    """Push the root and return the stack size, 0 for an empty tree."""
    nodes[0] = 1
    gaps[0] = narrow(tree.points, point, 0.0)
    return 1 if tree.ids.shape[0] > 0 else 0


@cuda.jit(device=True, inline=True)
def _next_bucket(tree, point, nodes, gaps, top, plane):
    """Return ``(bucket, top)``: the next bucket to scan, or 0 when the walk is over.

    Pending children whose plane offset exceeds ``plane`` are skipped. Going
    down, the far child of every split within ``plane`` is pushed with its
    offset, and the walk continues on the query's side.
    """
    points = tree.points
    buckets = int64(1) << tree.depth
    while top > 0:
        top -= 1
        if gaps[top] > plane:
            continue
        node = int64(nodes[top])
        while node < buckets:
            offset = narrow(points, point, point[tree.split_axes[node]]) - narrow(
                points, point, tree.split_values[node]
            )
            near = 2 * node + (1 if offset >= 0 else 0)
            gap = abs(offset)
            if gap <= plane:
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
def _closest(tree, point, bound, dimensions, nodes, gaps):
    """Return ``(distance, index)`` of the nearest point.

    Same rules as :func:`gputree._traversal.nearest`.
    """
    points, ids = tree.points, tree.ids
    limit, inclusive = _inclusive_bound(bound, 2.0)
    best = math.inf
    best_index = int64(-1)
    outer = outer_threshold(points, point, limit)
    plane = plane_threshold(points, point, limit)
    top = _start(tree, point, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, nodes, gaps, top, plane)
        if bucket == 0:
            return best, best_index
        start, stop = _bucket_rows(tree, bucket)
        for row in range(start, stop):
            if _screen(points, row, point, dimensions) > outer:
                continue
            candidate = _distance(points, row, point)
            index = ids[row]
            admissible = candidate < limit or (inclusive and candidate == limit)
            if admissible and (
                best_index < 0 or _before(candidate, index, best, best_index)
            ):
                best = candidate
                best_index = index
                outer = outer_threshold(points, point, best)
                plane = plane_threshold(points, point, best)


@cuda.jit(device=True, inline=True)
def _k_nearest(
    tree, point, k, bound, dimensions, nodes, gaps, heap_distances, heap_indices
):
    """Rank the ``k`` nearest points into a heap and return how many were found.

    Same rules as :func:`gputree._traversal.nearest_k`. On return the first
    entries of the heap arrays hold the neighbors in ascending
    ``(distance, index)`` order.
    """
    points, ids = tree.points, tree.ids
    limit, inclusive = _inclusive_bound(bound, 2.0)
    outer = outer_threshold(points, point, limit)
    plane = plane_threshold(points, point, limit)
    found = 0
    top = _start(tree, point, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, nodes, gaps, top, plane)
        if bucket == 0:
            break
        start, stop = _bucket_rows(tree, bucket)
        for row in range(start, stop):
            if _screen(points, row, point, dimensions) > outer:
                continue
            candidate = _distance(points, row, point)
            if not (candidate < limit or (inclusive and candidate == limit)):
                continue
            index = ids[row]
            if found < k:
                _push(heap_distances, heap_indices, found, candidate, index)
                found += 1
            elif _before(candidate, index, heap_distances[0], heap_indices[0]):
                heap_distances[0] = candidate
                heap_indices[0] = index
                _sift_down(heap_distances, heap_indices, found)
            if found == k:
                outer = outer_threshold(points, point, heap_distances[0])
                plane = plane_threshold(points, point, heap_distances[0])
    # Heap sort: repeatedly move the largest remaining entry to the end.
    for end in range(found - 1, 0, -1):
        heap_distances[0], heap_distances[end] = heap_distances[end], heap_distances[0]
        heap_indices[0], heap_indices[end] = heap_indices[end], heap_indices[0]
        _sift_down(heap_distances, heap_indices, end)
    return found


@cuda.jit(device=True, inline=True)
def _within(tree, point, r, dimensions, nodes, gaps, write, output, start):
    """Count the points within ``r`` of ``point``; with ``write`` also list them.

    Matches go to ``output[start:]`` in visiting order. Same rules as
    :func:`gputree._traversal.radius_count`.
    """
    points, ids = tree.points, tree.ids
    radius = _radius_limit(r, 2.0)
    if not radius >= 0.0:
        return 0
    outer = outer_threshold(points, point, radius)
    inner = inner_threshold(points, point, radius)
    plane = plane_threshold(points, point, radius)
    found = 0
    top = _start(tree, point, nodes, gaps)
    while True:
        bucket, top = _next_bucket(tree, point, nodes, gaps, top, plane)
        if bucket == 0:
            return found
        first, stop = _bucket_rows(tree, bucket)
        for row in range(first, stop):
            screened = _screen(points, row, point, dimensions)
            if screened > outer:
                continue
            if screened < inner or _distance(points, row, point) <= radius:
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
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        best, best_index = _closest(
            tree, queries[query], bound, dimensions, nodes, gaps
        )
        distances[query, 0] = best
        indices[query, 0] = best_index
        counts[query] = 1 if best_index >= 0 else 0

    return search


@cache
def _k_nearest_kernel(dimensions, dtype, slots):
    """Return the k-NN kernel for one dimension, dtype and heap capacity."""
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
        point = queries[query]
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        if slots == 0:
            found = _k_nearest(
                tree,
                point,
                k,
                bound,
                dimensions,
                nodes,
                gaps,
                distances[query],
                indices[query],
            )
        else:
            heap_distances = cuda.local.array(local_slots, float64)
            heap_indices = cuda.local.array(local_slots, int64)
            found = _k_nearest(
                tree,
                point,
                k,
                bound,
                dimensions,
                nodes,
                gaps,
                heap_distances,
                heap_indices,
            )
            for rank in range(found):
                distances[query, rank] = heap_distances[rank]
                indices[query, rank] = heap_indices[rank]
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
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        counts[query] = _within(
            tree,
            queries[query],
            radii[query],
            dimensions,
            nodes,
            gaps,
            False,
            counts,
            0,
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
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        _within(
            tree,
            queries[query],
            radii[query],
            dimensions,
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
    depth = bucket_depth(ids.shape[0])
    if depth > 30:
        # Node numbers are int32 and the stack holds one entry per level.
        raise OverflowError("searches support trees of fewer than 2**33 points")
    return points, ids, split_axes, split_values, depth


def _blocks(n_queries):
    """Return the blocks covering ``n_queries`` queries."""
    return (n_queries + THREADS - 1) // THREADS


def nearest(index, queries, k, bound, distances, indices, counts, stream):
    """Find the ``k`` nearest neighbors of every query with one thread each.

    ``distances`` must be float64 when :func:`ranks_in_output` is True, so that ties
    are ranked at full precision; otherwise any float dtype.
    """
    if not len(queries):
        return
    dimensions, dtype = queries.shape[1], queries.dtype
    if k == 1:
        kernel = _closest_kernel(dimensions, dtype)
        options = (float(bound),)
    else:
        kernel = _k_nearest_kernel(dimensions, dtype, _capacity(k))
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
