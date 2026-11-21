"""Thread searches over the box tree with a short stack (the ``thread`` route).

One CUDA thread answers one query. The walk goes to the child on the query's
side of every split plane and pushes the other child, with the query's offset
from the plane, on a per-thread stack that holds at most one entry per level.
A popped child is skipped when its offset exceeds the cutoff, which shrinks as
neighbors are found, and once the cutoff is finite a child taken from the stack
is also skipped when it lies above the leaves and its tight box is out of reach.
Buckets of a few points are scanned with the same screens and exact float64
distances as the other routes, and k-NN candidates are ranked by
``(distance, original index)``, so every route returns identical results.

Kernels are compiled for each dimension, so the screening loops are unrolled.
Up to 64 k-NN candidates stay in per-thread memory; more are ranked in the
output row. Batches of at least :data:`ORDER_MIN_QUERIES` queries, except k-NN
with ``k = 1``, are sorted by home leaf first (:func:`plan`), so the threads of
a warp walk nearby paths.
"""

from functools import cache
from math import inf

from numba import cuda, float64, from_dtype, int32, int64

from ._arithmetic import (
    distance,
    inner_threshold,
    narrow,
    norm_thresholds,
    outer_threshold,
    plane_threshold,
    screened_norm,
)
from ._box_tree import bucket_depth, leaf_count, leaf_start
from ._device import as_numba, launch_kernel
from ._leaf_search import _box_gap, _point_gap, spatial_order
from ._traversal import (
    _before,
    _inclusive_bound,
    _push,
    _radius_limit,
    _sift_down,
    screened_box_norm,
)

STACK_DEPTH = 32
"""Pending children per thread: one per level of a tree of fewer than 2**33 points."""

THREADS = 128
"""Threads per block."""

ORDER_MIN_QUERIES = 1 << 18
"""Smallest batch sorted by home leaf.

Sorting gives no gain at 131,072 queries and a gain at 1,048,576.
"""


def _capacity(k):
    """Return the per-thread candidate slots for ``k`` neighbors (0: the output row)."""
    if k == 1:
        return 1
    if k <= 16:
        return 16
    return 64 if k <= 64 else 0


def ranks_in_output(k):
    """Return True when k-NN ranks in the output row, which must then be float64."""
    return _capacity(k) == 0


# Screens ---------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _point_measure(points, row, point, p, dimensions):
    """Return the screened measure of ``points[row]``, squared for ``p = 2``."""
    if p == 2.0:
        return _point_gap(points, row, point, dimensions)
    return screened_norm(points, row, point, p)


@cuda.jit(device=True, inline=True)
def _box_measure(lower, upper, node, point, points, p, dimensions):
    """Return the screened measure of the gap from ``point`` to box ``node``."""
    if p == 2.0:
        return _box_gap(lower, upper, node, point, points, dimensions)
    return screened_box_norm(lower, upper, node, point, p)


@cuda.jit(device=True, inline=True)
def _outer(points, point, limit, p):
    """Return the screened measure beyond which a point is farther than ``limit``."""
    if p == 2.0:
        return outer_threshold(points, point, limit)
    return norm_thresholds(points, point, limit, p)[0]


@cuda.jit(device=True, inline=True)
def _inner(points, point, limit, p):
    """Return the screened measure below which a point is within ``limit``."""
    if p == 2.0:
        return inner_threshold(points, point, limit)
    return norm_thresholds(points, point, limit, p)[1]


# Walk ------------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _start(tree, point, nodes, gaps):
    """Push the root and return the stack size, 0 for an empty tree."""
    points, ids = tree[0], tree[1]
    nodes[0] = 1
    gaps[0] = narrow(points, point, 0.0)
    return 1 if ids.shape[0] > 0 else 0


@cuda.jit(device=True, inline=True)
def _next_bucket(tree, point, p, dimensions, nodes, gaps, top, outer, plane, bounded):
    """Return ``(bucket, top)``: the next bucket to scan, or 0 when the walk is over.

    ``tree`` is the tuple of :func:`_tree_arguments`. Pending children whose
    plane offset now exceeds ``plane`` are skipped. Once ``bounded`` (the cutoff
    is finite), a popped node above the leaves is also skipped when its box is
    out of reach. Going down, the far child of every split within ``plane`` is
    pushed with its offset, and the walk continues on the query's side.
    """
    points, _, lower, upper, split_axes, split_values, boxed, buckets, _ = tree
    while top > 0:
        top -= 1
        if gaps[top] > plane:
            continue
        node = int64(nodes[top])
        if (
            bounded
            and node < boxed
            and _box_measure(lower, upper, node, point, points, p, dimensions) > outer
        ):
            continue
        while True:
            if node >= buckets:
                return node, top
            offset = narrow(points, point, point[split_axes[node]]) - narrow(
                points, point, split_values[node]
            )
            near = 2 * node + (1 if offset >= 0 else 0)
            gap = abs(offset)
            if gap <= plane:
                nodes[top] = near ^ 1
                gaps[top] = gap
                top += 1
            node = near
    return int64(0), top


@cuda.jit(device=True, inline=True)
def _bucket_rows(tree, bucket, n):
    """Return the packed rows ``(start, stop)`` of ``bucket``, a node number."""
    _, _, _, _, _, _, _, buckets, depth = tree
    first = bucket - buckets
    return leaf_start(first, n, depth), leaf_start(first + 1, n, depth)


# Searches --------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _nearest_one(tree, point, bound, p, dimensions, nodes, gaps):
    """Return ``(distance, index)`` of the nearest point.

    Same rules as :func:`gputree._traversal.nearest`.
    """
    points, ids = tree[0], tree[1]
    n = ids.shape[0]
    limit, inclusive = _inclusive_bound(bound, p)
    best = inf
    best_index = int64(-1)
    outer = _outer(points, point, limit, p)
    plane = plane_threshold(points, point, limit)
    bounded = plane < inf
    top = _start(tree, point, nodes, gaps)
    while True:
        bucket, top = _next_bucket(
            tree, point, p, dimensions, nodes, gaps, top, outer, plane, bounded
        )
        if bucket == 0:
            return best, best_index
        start, stop = _bucket_rows(tree, bucket, n)
        for row in range(start, stop):
            if _point_measure(points, row, point, p, dimensions) > outer:
                continue
            candidate = distance(points, row, point, p)
            index = ids[row]
            admissible = candidate < limit or (inclusive and candidate == limit)
            if admissible and (
                best_index < 0 or _before(candidate, index, best, best_index)
            ):
                best = candidate
                best_index = index
                outer = _outer(points, point, best, p)
                plane = plane_threshold(points, point, best)
                bounded = plane < inf


@cuda.jit(device=True, inline=True)
def _rank(
    tree, point, k, bound, p, dimensions, nodes, gaps, heap_distances, heap_indices
):
    """Rank the ``k`` nearest points into a heap and return how many were found.

    Same rules as :func:`gputree._traversal.nearest_k`. On return the first
    entries of the heap arrays hold the neighbors in ascending
    ``(distance, index)`` order.
    """
    points, ids = tree[0], tree[1]
    n = ids.shape[0]
    limit, inclusive = _inclusive_bound(bound, p)
    outer = _outer(points, point, limit, p)
    plane = plane_threshold(points, point, limit)
    bounded = plane < inf
    found = 0
    top = _start(tree, point, nodes, gaps) if k > 0 else 0
    while True:
        bucket, top = _next_bucket(
            tree, point, p, dimensions, nodes, gaps, top, outer, plane, bounded
        )
        if bucket == 0:
            break
        start, stop = _bucket_rows(tree, bucket, n)
        for row in range(start, stop):
            if _point_measure(points, row, point, p, dimensions) > outer:
                continue
            candidate = distance(points, row, point, p)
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
                outer = _outer(points, point, heap_distances[0], p)
                plane = plane_threshold(points, point, heap_distances[0])
                bounded = plane < inf
    # Heap sort: repeatedly move the largest remaining entry to the end.
    for end in range(found - 1, 0, -1):
        heap_distances[0], heap_distances[end] = heap_distances[end], heap_distances[0]
        heap_indices[0], heap_indices[end] = heap_indices[end], heap_indices[0]
        _sift_down(heap_distances, heap_indices, end)
    return found


@cuda.jit(device=True, inline=True)
def _radius_walk(tree, point, r, p, dimensions, nodes, gaps, write, output, start):
    """Count the points within ``r`` of ``point``; with ``write`` also list them.

    Matches go to ``output[start:]`` in visiting order. Same rules as
    :func:`gputree._traversal.radius_count`.
    """
    points, ids = tree[0], tree[1]
    n = ids.shape[0]
    radius = _radius_limit(r, p)
    if not radius >= 0.0 or n == 0:
        return 0
    outer = _outer(points, point, radius, p)
    inner = _inner(points, point, radius, p)
    plane = plane_threshold(points, point, radius)
    bounded = plane < inf
    found = 0
    top = _start(tree, point, nodes, gaps)
    while True:
        bucket, top = _next_bucket(
            tree, point, p, dimensions, nodes, gaps, top, outer, plane, bounded
        )
        if bucket == 0:
            return found
        first, stop = _bucket_rows(tree, bucket, n)
        for row in range(first, stop):
            screened = _point_measure(points, row, point, p, dimensions)
            if screened > outer:
                continue
            if screened < inner or distance(points, row, point, p) <= radius:
                if write:
                    output[start + found] = ids[row]
                found += 1


# Kernels ---------------------------------------------------------------------------


@cache
def _nearest_kernel(dimensions, dtype, slots, ordered):
    """Return the k-NN kernel for one dimension, dtype, candidate capacity and order."""
    element = from_dtype(dtype)
    local_slots = max(slots, 1)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        queries,
        order,
        k,
        bound,
        p,
        distances,
        indices,
        counts,
    ):
        """Thread-per-query k-NN search."""
        slot = cuda.grid(1)
        if slot >= queries.shape[0]:
            return
        query = order[slot] if ordered else slot
        point = queries[query]
        tree = (
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
        )
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        if slots == 1:
            best, best_index = _nearest_one(
                tree, point, bound, p, dimensions, nodes, gaps
            )
            distances[query, 0] = best
            indices[query, 0] = best_index
            counts[query] = 1 if best_index >= 0 else 0
            return
        if slots == 0:
            found = _rank(
                tree,
                point,
                k,
                bound,
                p,
                dimensions,
                nodes,
                gaps,
                distances[query],
                indices[query],
            )
        else:
            heap_distances = cuda.local.array(local_slots, float64)
            heap_indices = cuda.local.array(local_slots, int64)
            found = _rank(
                tree,
                point,
                k,
                bound,
                p,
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
            distances[query, rank] = inf
            indices[query, rank] = -1
        counts[query] = found

    return search


@cache
def _count_kernel(dimensions, dtype, ordered):
    """Return the radius-count kernel for one dimension, dtype and order."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        queries,
        order,
        radii,
        p,
        counts,
    ):
        """Thread-per-query radius count."""
        slot = cuda.grid(1)
        if slot >= queries.shape[0]:
            return
        query = order[slot] if ordered else slot
        tree = (
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
        )
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        counts[query] = _radius_walk(
            tree,
            queries[query],
            radii[query],
            p,
            dimensions,
            nodes,
            gaps,
            False,
            counts,
            0,
        )

    return search


@cache
def _fill_kernel(dimensions, dtype, ordered):
    """Return the radius-list kernel for one dimension, dtype and order."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        queries,
        order,
        radii,
        p,
        offsets,
        output,
    ):
        """Thread-per-query radius listing; nothing is written on overflow."""
        slot = cuda.grid(1)
        if slot >= queries.shape[0] or offsets[queries.shape[0]] > output.shape[0]:
            return
        query = order[slot] if ordered else slot
        tree = (
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
        )
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, element)
        _radius_walk(
            tree,
            queries[query],
            radii[query],
            p,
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
    points, ids, _, lower, upper, split_axes, split_values = index.views
    n = ids.shape[0]
    depth = bucket_depth(n)
    if depth > 30:
        # Node numbers are int32 and the stack holds one entry per level.
        raise OverflowError(
            "the thread route supports trees of fewer than 2**33 points"
        )
    return (
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        2 * leaf_count(n),
        1 << depth,
        depth,
    )


def _blocks(n_queries):
    """Return the blocks covering ``n_queries`` queries."""
    return (n_queries + THREADS - 1) // THREADS


def plan(index, queries, stream):
    """Return a query order by home leaf for large batches, else None."""
    if len(queries) >= ORDER_MIN_QUERIES:
        return spatial_order(index, queries, stream)
    return None


def nearest(index, queries, k, bound, p, distances, indices, counts, stream):
    """Find the ``k`` nearest neighbors of every query with one thread each.

    ``distances`` must be float64 when :func:`ranks_in_output` is True, so that ties
    are ranked at full precision; otherwise any float dtype.
    """
    if not len(queries):
        return
    # Sorting never paid off for k = 1, whose walks are short.
    order = plan(index, queries, stream) if k > 1 else None
    kernel = _nearest_kernel(
        queries.shape[1], queries.dtype, _capacity(k), order is not None
    )
    launch_kernel(
        kernel,
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries, order if order is not None else counts),
        int(k),
        float(bound),
        float(p),
        *as_numba(distances, indices, counts),
    )


def count(index, queries, radii, p, counts, stream, order=None):
    """Count the points within ``radii[i]`` of every query ``i``.

    ``order`` is the result of :func:`plan`, computed when omitted.
    """
    if not len(queries):
        return
    if order is None:
        order = plan(index, queries, stream)
    launch_kernel(
        _count_kernel(queries.shape[1], queries.dtype, order is not None),
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries, order if order is not None else counts, radii),
        float(p),
        *as_numba(counts),
    )


def fill(index, queries, radii, p, offsets, output, stream, order=None):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    Nothing is written when ``offsets[-1]`` exceeds the size of ``output``.
    ``order`` is the result of :func:`plan`, computed when omitted.
    """
    if not len(queries):
        return
    if order is None:
        order = plan(index, queries, stream)
    launch_kernel(
        _fill_kernel(queries.shape[1], queries.dtype, order is not None),
        _blocks(len(queries)),
        THREADS,
        stream,
        *_tree_arguments(index),
        *as_numba(queries, order if order is not None else offsets, radii),
        float(p),
        *as_numba(offsets, output),
    )
