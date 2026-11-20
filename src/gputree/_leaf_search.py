"""Warp-per-query searches over the leaf index.

One warp answers one query. The box hierarchy is walked four binary levels
at a time: every lane tests one of up to 16 child boxes, a ballot collects
the survivors, and the warp descends into the closest one. The lane whose
number equals the current level keeps the remaining children of that level
in registers, so backtracking needs no memory stack. When the warp returns to
the level it tested last, the children's gaps are still in registers and are
re-checked against the tightened cutoff before the next descent.

Leaves are scanned 32 points at a time. Each point is screened in the
coordinate precision and, if it may qualify, refined with the exact float64
distance. k-NN candidates are ranked by ``(distance, original index)`` in one
or two sorted register runs of 32 entries.
"""

from functools import cache
from math import inf

import numpy as np
from numba import cuda, int32, int64, uint32, uint64

from ._arithmetic import (
    distance,
    inner_threshold,
    narrow,
    outer_threshold,
)
from ._device import as_numba, empty, launch_kernel, radix_sort_pairs
from ._warp import (
    FULL_MASK,
    MISSING,
    insert_into_run,
    merge_bitonic,
    sort_run,
    split_runs,
    warp_argmin,
    warp_min_pair,
)

BITS = 4
"""Binary box levels evaluated per traversal step (up to 16 children)."""

MAX_K = 64
"""Largest k ranked in registers (two runs of 32)."""

SINGLE, ONE_RUN, TWO_RUNS = 0, 1, 2


def ranking_mode(k):
    """Return the register layout for ``k`` neighbors."""
    if k == 1:
        return SINGLE
    return ONE_RUN if k <= 32 else TWO_RUNS


@cuda.jit(device=True, inline=True)
def _level_shape(depth, level):
    """Return ``(width, shift)`` at ``level``.

    ``width`` is the number of children per node and ``2 ** shift`` the number
    of leaves per child.
    """
    remaining = depth - level * BITS
    shift = max(0, remaining - BITS)
    return 1 << (remaining - shift), shift


@cuda.jit(device=True, inline=True)
def _leaf_span(ranges, child, shift):
    """Return the packed range ``(start, stop)`` covered by a box node."""
    leaves = ranges.shape[0]
    first_leaf = (child << shift) - leaves
    return ranges[first_leaf, 0], ranges[first_leaf + (1 << shift) - 1, 1]


@cuda.jit(device=True, inline=True)
def _box_gap(lower, upper, box, point, points, dimensions):
    """Return the screened squared distance from ``point`` to a box."""
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        coordinate = narrow(points, point, point[axis])
        gap = max(
            narrow(points, point, lower[axis, box]) - coordinate,
            coordinate - narrow(points, point, upper[axis, box]),
        )
        if gap > 0:
            total += gap * gap
    return total


@cuda.jit(device=True, inline=True)
def _box_gaps(lower, upper, box, point, points, dimensions):
    """Return screened squared distances to the nearest and farthest box points."""
    near_total = narrow(points, point, 0.0)
    far_total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        coordinate = narrow(points, point, point[axis])
        below = narrow(points, point, lower[axis, box]) - coordinate
        above = coordinate - narrow(points, point, upper[axis, box])
        near = max(below, above)
        if near > 0:
            near_total += near * near
        far = max(abs(below), abs(above))
        far_total += far * far
    return near_total, far_total


@cuda.jit(device=True, inline=True)
def _point_gap(points, row, point, dimensions):
    """Return the screened squared distance between a packed point and ``point``."""
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        delta = narrow(points, point, point[axis]) - narrow(
            points, point, points[row, axis]
        )
        total += delta * delta
    return total


@cuda.jit(device=True, inline=True)
def _choose(gap, survive, mask, lane, missing):
    """Return the surviving lane with the smallest gap, preferring lower lanes."""
    chosen = warp_argmin(gap if survive else missing, lane)
    if not (mask >> uint32(chosen)) & uint32(1):
        chosen = cuda.ffs(mask) - 1
    return chosen


@cuda.jit(device=True, inline=True)
def _home_leaf(heap, axes, depth, point):
    """Follow the heap's split planes from the root to the query's leaf."""
    leaves = 1 << depth
    node = 1
    level = 0
    while node < leaves:
        node = 2 * node + int(point[axes[level]] > heap[node - 1, axes[level]])
        level += 1
    return node - leaves


@cuda.jit(device=True, inline=True)
def _seed_leaves(ranges, depth, leaf, k):
    """Widen the home leaf to the smallest ancestor range holding ``2 * k`` points."""
    first, stop = leaf, leaf + 1
    node = (1 << depth) + leaf
    level = depth
    while ranges[stop - 1, 1] - ranges[first, 0] < 2 * k and node > 1:
        node //= 2
        level -= 1
        width = 1 << (depth - level)
        first = (node - (1 << level)) * width
        stop = first + width
    return first, stop


@cuda.jit(device=True, inline=True)
def _offer(first, first_id, second, second_id, candidate, candidate_id, lane, mode):
    """Merge one candidate per lane (or ``MISSING``) into the ranked runs."""
    if mode == SINGLE:
        best, best_id = warp_min_pair(candidate, candidate_id)
        if (best, best_id) < (first, first_id):
            return best, best_id, second, second_id
        return first, first_id, second, second_id

    present = uint32(cuda.ballot_sync(FULL_MASK, candidate_id != MISSING))
    count = cuda.popc(present)
    if count == 0:
        return first, first_id, second, second_id
    if count <= (2 if mode == TWO_RUNS else 4):
        # Inserting a few candidates is cheaper than sorting a mostly empty run.
        while present:
            source = cuda.ffs(present) - 1
            value = cuda.shfl_sync(FULL_MASK, candidate, source)
            value_id = cuda.shfl_sync(FULL_MASK, candidate_id, source)
            if mode == TWO_RUNS:
                carry = cuda.shfl_sync(FULL_MASK, first, 31)
                carry_id = cuda.shfl_sync(FULL_MASK, first_id, 31)
                below = cuda.shfl_up_sync(FULL_MASK, second, 1)
                below_id = cuda.shfl_up_sync(FULL_MASK, second_id, 1)
                if lane == 0:
                    below, below_id = carry, carry_id
                second, second_id = insert_into_run(
                    second, second_id, below, below_id, value, value_id
                )
            below = cuda.shfl_up_sync(FULL_MASK, first, 1)
            below_id = cuda.shfl_up_sync(FULL_MASK, first_id, 1)
            if lane == 0:
                below, below_id = -inf, int64(-1)
            first, first_id = insert_into_run(
                first, first_id, below, below_id, value, value_id
            )
            present &= present - uint32(1)
        return first, first_id, second, second_id

    candidate, candidate_id = sort_run(candidate, candidate_id, lane)
    if mode == TWO_RUNS:
        low, low_id, _, _ = split_runs(second, second_id, candidate, candidate_id, lane)
        candidate, candidate_id = merge_bitonic(low, low_id, lane)
    low, low_id, high, high_id = split_runs(
        first, first_id, candidate, candidate_id, lane
    )
    first, first_id = merge_bitonic(low, low_id, lane)
    if mode == TWO_RUNS:
        second, second_id = merge_bitonic(high, high_id, lane)
    return first, first_id, second, second_id


@cuda.jit(device=True, inline=True)
def _kth_distance(first, second, k, mode):
    """Return the k-th ranked distance, or ``inf`` while fewer than k are known."""
    if mode == SINGLE:
        return first
    if mode == ONE_RUN:
        return cuda.shfl_sync(FULL_MASK, first, k - 1)
    return cuda.shfl_sync(FULL_MASK, second, k - 33)


@cuda.jit(device=True, inline=True)
def _scan(
    points,
    ids,
    start,
    stop,
    point,
    bound,
    inclusive,
    k,
    mode,
    dimensions,
    lane,
    ranking,
    limit,
    outer,
):
    """Rank the packed points ``start:stop`` and tighten the cutoff."""
    first, first_id, second, second_id = ranking
    for chunk in range(start, stop, 32):
        row = chunk + lane
        candidate, candidate_id = inf, int64(MISSING)
        if row < stop and _point_gap(points, row, point, dimensions) <= outer:
            exact = distance(points, row, point, 2.0)
            if exact <= limit and (exact < bound or inclusive):
                candidate, candidate_id = exact, ids[row]
        first, first_id, second, second_id = _offer(
            first,
            first_id,
            second,
            second_id,
            candidate,
            candidate_id,
            lane,
            mode,
        )
        kth = _kth_distance(first, second, k, mode)
        if kth < limit:
            limit = kth
            outer = outer_threshold(points, point, limit)
    return (first, first_id, second, second_id), limit, outer


@cuda.jit(device=True, inline=True)
def _descend(
    node,
    level,
    depth,
    saved_base,
    saved_mask,
    outer,
    seed_first,
    seed_stop,
    lower,
    upper,
    point,
    points,
    ranges,
    missing,
    lane,
    dimensions,
):
    """Test the children of box ``node`` and move into the closest survivor.

    Children that lie entirely inside the seed range are skipped. The lane
    numbered ``level`` keeps the remaining survivors for backtracking.

    Returns
    -------
    node, level, saved_base, saved_mask, gap, gap_level, descended
        The new traversal state. ``descended`` is False when no child
        survives; the caller then backtracks, and ``node`` is unchanged.
    """
    leaves = ranges.shape[0]
    width, shift = _level_shape(depth, level)
    base = node * int32(width)
    child = base + lane
    gap = missing
    survive = False
    if lane < width:
        first_leaf = (child << shift) - leaves
        if first_leaf < seed_first or first_leaf + (1 << shift) > seed_stop:
            gap = _box_gap(lower, upper, child, point, points, dimensions)
            survive = gap <= outer
    mask = uint32(cuda.ballot_sync(FULL_MASK, survive))
    if not mask:
        return node, level, saved_base, saved_mask, gap, level, False
    chosen = _choose(gap, survive, mask, lane, missing)
    if lane == level:
        saved_base = base
        saved_mask = mask ^ (uint32(1) << uint32(chosen))
    return base + int32(chosen), level + 1, saved_base, saved_mask, gap, level, True


@cuda.jit(device=True, inline=True)
def _backtrack(
    level,
    saved_base,
    saved_mask,
    gap,
    gap_level,
    outer,
    lower,
    upper,
    point,
    points,
    missing,
    lane,
    dimensions,
):
    """Climb to the deepest level that still has children to visit.

    Returns ``(node, level, saved_mask, gap, gap_level)``; ``node`` is 0 when
    the search is finished. When the warp returns to the level whose gaps are
    still in registers (``gap_level``), children the tightened cutoff now
    excludes are dropped. Reloading older levels costs more than it prunes.
    """
    node = int32(0)
    while level:
        level -= 1
        mask = uint32(cuda.shfl_sync(FULL_MASK, int32(saved_mask), level))
        if not mask:
            continue
        base = cuda.shfl_sync(FULL_MASK, saved_base, level)
        pending = (mask >> uint32(lane)) & uint32(1) != 0
        if level == gap_level:
            survive = pending and gap <= outer
        else:
            gap = missing
            gap_level = -1
            survive = pending
        mask = uint32(cuda.ballot_sync(FULL_MASK, survive))
        if mask:
            chosen = _choose(gap, survive, mask, lane, missing)
            if lane == level:
                saved_mask = mask ^ (uint32(1) << uint32(chosen))
            node = base + int32(chosen)
            level += 1
            break
    return node, level, saved_mask, gap, gap_level


@cuda.jit(device=True, inline=True)
def _store_ranking(ranking, query, lane, k, mode, distances, indices, counts):
    """Write one query's ranked neighbors from the warp's registers to global memory.

    Lane ``i`` holds rank ``i`` in the first run and rank ``i + 32`` in the
    second. Missing entries are stored as ``(inf, -1)``.
    """
    first, first_id, second, second_id = ranking
    found = cuda.popc(cuda.ballot_sync(FULL_MASK, lane < k and first_id != MISSING))
    if mode == TWO_RUNS:
        found += cuda.popc(
            cuda.ballot_sync(FULL_MASK, lane + 32 < k and second_id != MISSING)
        )
    if lane == 0:
        counts[query] = found
    if lane < k:
        distances[query, lane] = first
        indices[query, lane] = -1 if first_id == MISSING else first_id
    if mode == TWO_RUNS and lane + 32 < k:
        distances[query, lane + 32] = second
        indices[query, lane + 32] = -1 if second_id == MISSING else second_id


@cache
def _nearest_kernel(mode, dimensions):
    """Return the k-NN kernel for one ranking layout and dimension."""

    @cuda.jit(cache=True)
    def search(
        points,
        ids,
        ranges,
        lower,
        upper,
        heap,
        axes,
        depth,
        queries,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Warp-per-query k-NN search."""
        thread = cuda.grid(1)
        query = thread // 32
        lane = thread % 32
        if query >= queries.shape[0]:
            return
        point = queries[query]
        leaves = ranges.shape[0]
        inclusive = bound == inf
        missing = narrow(points, point, inf)
        ranking = (inf, int64(MISSING), inf, int64(MISSING))

        # Seed the ranking with a contiguous range around the query's own leaf.
        seed_first, seed_stop = _seed_leaves(
            ranges, depth, _home_leaf(heap, axes, depth, point), k
        )
        seed_start, seed_end = ranges[seed_first, 0], ranges[seed_stop - 1, 1]
        limit = bound
        outer = outer_threshold(points, point, limit)
        ranking, limit, outer = _scan(
            points,
            ids,
            seed_start,
            seed_end,
            point,
            bound,
            inclusive,
            k,
            mode,
            dimensions,
            lane,
            ranking,
            limit,
            outer,
        )

        node = int32(1 if seed_stop - seed_first < leaves else 0)
        level = 0
        saved_base = int32(0)
        saved_mask = uint32(0)
        gap = missing
        gap_level = -1  # The level whose child gaps are held in ``gap``.
        while node:
            descended = False
            if node < leaves:
                node, level, saved_base, saved_mask, gap, gap_level, descended = (
                    _descend(
                        node,
                        level,
                        depth,
                        saved_base,
                        saved_mask,
                        outer,
                        seed_first,
                        seed_stop,
                        lower,
                        upper,
                        point,
                        points,
                        ranges,
                        missing,
                        lane,
                        dimensions,
                    )
                )
            if descended:
                continue
            if node >= leaves:
                start, stop = _leaf_span(ranges, node, 0)
                ranking, limit, outer = _scan(
                    points,
                    ids,
                    start,
                    stop,
                    point,
                    bound,
                    inclusive,
                    k,
                    mode,
                    dimensions,
                    lane,
                    ranking,
                    limit,
                    outer,
                )

            node, level, saved_mask, gap, gap_level = _backtrack(
                level,
                saved_base,
                saved_mask,
                gap,
                gap_level,
                outer,
                lower,
                upper,
                point,
                points,
                missing,
                lane,
                dimensions,
            )

        _store_ranking(ranking, query, lane, k, mode, distances, indices, counts)

    return search


@cuda.jit(device=True, inline=True)
def _accept_boxes(ids, ranges, base, shift, inside, lane, slot, output):
    """Accept every child box that lies entirely within the radius.

    Returns ``slot`` advanced by the number of points in those boxes; their
    ids are copied to ``output`` unless it is None.
    """
    inside_mask = uint32(cuda.ballot_sync(FULL_MASK, inside))
    while inside_mask:
        start, stop = _leaf_span(ranges, base + cuda.ffs(inside_mask) - 1, shift)
        if output is not None:
            for row in range(start + lane, stop, 32):
                output[slot + row - start] = ids[row]
        slot += stop - start
        inside_mask &= inside_mask - uint32(1)
    return slot


@cuda.jit(device=True, inline=True)
def _scan_leaf(
    points,
    ids,
    ranges,
    node,
    point,
    radius,
    inner,
    outer,
    lane,
    slot,
    output,
    dimensions,
):
    """Test the points of one leaf against the radius, 32 at a time.

    Returns ``slot`` advanced by the number of matches; their ids are written
    to ``output`` unless it is None.
    """
    start, stop = _leaf_span(ranges, node, 0)
    for chunk in range(start, stop, 32):
        row = chunk + lane
        match = False
        if row < stop:
            approximate = _point_gap(points, row, point, dimensions)
            match = approximate < inner or (
                approximate <= outer and distance(points, row, point, 2.0) <= radius
            )
        matches = uint32(cuda.ballot_sync(FULL_MASK, match))
        if output is not None and match:
            below = matches & ((uint32(1) << uint32(lane)) - uint32(1))
            output[slot + cuda.popc(below)] = ids[row]
        slot += cuda.popc(matches)
    return slot


@cuda.jit(device=True)
def _radius_walk(
    points,
    ids,
    ranges,
    lower,
    upper,
    depth,
    point,
    radius,
    lane,
    slot,
    output,
    dimensions,
):
    """Visit every point within ``radius``; return ``slot`` advanced by the match count.

    Matches are written to ``output[slot:]`` in visiting order unless
    ``output`` is None, in which case they are only counted.
    """
    leaves = ranges.shape[0]
    outer = outer_threshold(points, point, radius)
    inner = inner_threshold(points, point, radius)
    node = 1
    level = 0
    saved_base = 0
    saved_mask = uint32(0)
    while node:
        if node < leaves:
            width, shift = _level_shape(depth, level)
            base = node * width
            inside = partial = False
            if lane < width:
                near, far = _box_gaps(
                    lower, upper, base + lane, point, points, dimensions
                )
                inside = far < inner
                partial = not inside and near <= outer
            slot = _accept_boxes(ids, ranges, base, shift, inside, lane, slot, output)
            mask = uint32(cuda.ballot_sync(FULL_MASK, partial))
            if mask:
                chosen = cuda.ffs(mask) - 1
                if lane == level:
                    saved_base = base
                    saved_mask = mask ^ (uint32(1) << uint32(chosen))
                node = base + chosen
                level += 1
                continue
        else:
            slot = _scan_leaf(
                points,
                ids,
                ranges,
                node,
                point,
                radius,
                inner,
                outer,
                lane,
                slot,
                output,
                dimensions,
            )

        node = 0
        while level:
            level -= 1
            mask = uint32(cuda.shfl_sync(FULL_MASK, int32(saved_mask), level))
            if mask:
                chosen = cuda.ffs(mask) - 1
                if lane == level:
                    saved_mask = mask ^ (uint32(1) << uint32(chosen))
                node = cuda.shfl_sync(FULL_MASK, saved_base, level) + chosen
                level += 1
                break
    return slot


@cache
def _count_kernel(dimensions, ordered):
    """Return the radius-count kernel for one dimension.

    With ``ordered`` the warp ``w`` answers query ``order[w]``.
    """

    @cuda.jit(cache=True)
    def count(points, ids, ranges, lower, upper, depth, queries, radii, order, counts):
        """Warp-per-query radius count."""
        thread = cuda.grid(1)
        query = thread // 32
        if query < queries.shape[0]:
            if ordered:
                query = order[query]
            radius = radii[query]
            total = int64(0)
            if radius >= 0.0:
                total = _radius_walk(
                    points,
                    ids,
                    ranges,
                    lower,
                    upper,
                    depth,
                    queries[query],
                    radius,
                    thread % 32,
                    int64(0),
                    None,
                    dimensions,
                )
            if thread % 32 == 0:
                counts[query] = total

    return count


@cache
def _fill_kernel(dimensions, ordered):
    """Return the radius-list kernel for one dimension."""

    @cuda.jit(cache=True)
    def fill(
        points, ids, ranges, lower, upper, depth, queries, radii, order, offsets, output
    ):
        """Warp-per-query radius listing into CSR slots."""
        thread = cuda.grid(1)
        query = thread // 32
        # Write nothing when the caller's buffer cannot hold every match.
        if query < queries.shape[0] and offsets[queries.shape[0]] <= output.shape[0]:
            if ordered:
                query = order[query]
            if radii[query] >= 0.0:
                _radius_walk(
                    points,
                    ids,
                    ranges,
                    lower,
                    upper,
                    depth,
                    queries[query],
                    radii[query],
                    thread % 32,
                    offsets[query],
                    output,
                    dimensions,
                )

    return fill


@cuda.jit(cache=True)
def _home_key_kernel(heap, axes, depth, queries, keys, values):
    """Write each query's home leaf as the sort key and its index as value."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        keys[query] = uint64(_home_leaf(heap, axes, depth, queries[query]))
        values[query] = query


def spatial_order(index, queries, stream):
    """Return the query permutation that groups queries by home leaf."""
    n = len(queries)
    keys = empty(n, np.uint64, stream=stream)
    values = empty(n, np.int64, stream=stream)
    launch_kernel(
        _home_key_kernel,
        (n + 127) // 128,
        128,
        stream,
        *as_numba(index.heap, index.axes),
        index.depth,
        *as_numba(queries, keys, values),
    )
    order = empty(n, np.int64, stream=stream)
    sorted_keys = empty(n, np.uint64, stream=stream)
    radix_sort_pairs(
        keys, values, sorted_keys, order, stream, end_bit=max(index.depth, 1)
    )
    return order


def nearest(index, queries, k, bound, distances, indices, counts, stream):
    """Find the ``k <= MAX_K`` nearest neighbors of every query.

    Parameters
    ----------
    index : LeafIndex
        Leaf index of the tree.
    queries : numba device array, shape (q, m)
        Query coordinates in the tree's dtype.
    k : int
        Number of neighbors.
    bound : float
        Strict upper bound on distances, or ``inf``.
    distances, indices, counts : numba device array
        Outputs of shapes ``(q, k)``, ``(q, k)`` and ``(q,)``.
    stream : cuda.core.Stream
        Stream for the launch.
    """
    if not len(queries):
        return
    kernel = _nearest_kernel(ranking_mode(k), queries.shape[1])
    launch_kernel(
        kernel,
        (len(queries) + 3) // 4,
        128,
        stream,
        *index.views,
        index.depth,
        *as_numba(queries),
        k,
        float(bound),
        *as_numba(distances, indices, counts),
    )


ORDER_MIN_POINTS = 1 << 18
"""Smallest tree for which sorting the queries pays off."""

ORDER_MIN_QUERIES = {False: 1 << 15, True: 1 << 13}
"""Smallest batch that is sorted by home leaf, for low and high (>= 5) dimensions."""


def _reorder(index, queries, stream):
    """Return a spatial query order for large batches on large trees, else None."""
    high = queries.shape[1] >= 5
    if (
        index.points.shape[0] >= ORDER_MIN_POINTS
        and len(queries) >= ORDER_MIN_QUERIES[high]
    ):
        return spatial_order(index, queries, stream)
    return None


def count(index, queries, radii, counts, stream, order=None):
    """Count the points within ``radii[i]`` of every query ``i``."""
    if len(queries):
        if order is None:
            order = _reorder(index, queries, stream)
        launch_kernel(
            _count_kernel(queries.shape[1], order is not None),
            (len(queries) + 3) // 4,
            128,
            stream,
            *index.views[:5],
            index.depth,
            *as_numba(queries, radii),
            *as_numba(order if order is not None else counts),
            *as_numba(counts),
        )


def fill(index, queries, radii, offsets, output, stream, order=None):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    Nothing is written when ``offsets[-1]`` exceeds the size of ``output``.
    """
    if len(queries):
        if order is None:
            order = _reorder(index, queries, stream)
        launch_kernel(
            _fill_kernel(queries.shape[1], order is not None),
            (len(queries) + 3) // 4,
            128,
            stream,
            *index.views[:5],
            index.depth,
            *as_numba(queries, radii),
            *as_numba(order if order is not None else offsets),
            *as_numba(offsets, output),
        )
