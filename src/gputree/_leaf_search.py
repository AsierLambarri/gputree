"""Warp searches over the box tree (the ``warp`` route).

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
or two sorted register runs of 32 entries; distances are compared through
their float64 bit patterns, which order the same way but use integer
instructions (float64 ones are slow on most GPUs).

Dense radius batches in few dimensions, such as every point of the tree,
are answered 32 queries per warp instead (:func:`plan`): the warp walks the
tree once for the group's box and every lane tests its own query against
each leaf, copied once to shared memory.
"""

from functools import cache
from math import inf

import numpy as np
from numba import cuda, float64, from_dtype, int32, int64, uint32
from numba.cuda import libdevice

from ._arithmetic import (
    distance,
    inner_threshold,
    narrow,
    outer_threshold,
)
from ._device import as_numba, empty, exclusive_offsets, launch_kernel, zeros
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

INF_KEY = 0x7FF0000000000000
"""Ranking key of an infinite distance (its float64 bit pattern)."""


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
def _home_leaf(split_axes, split_values, depth, point):
    """Follow the split planes from the root to the query's leaf."""
    leaves = 1 << depth
    node = 1
    while node < leaves:
        axis = split_axes[node]
        node = 2 * node + int(float64(point[axis]) >= float64(split_values[node]))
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
                below, below_id = int64(-1), int64(-1)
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
        key = first
    elif mode == ONE_RUN:
        key = cuda.shfl_sync(FULL_MASK, first, k - 1)
    else:
        key = cuda.shfl_sync(FULL_MASK, second, k - 33)
    return libdevice.longlong_as_double(key)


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
        candidate, candidate_id = int64(INF_KEY), int64(MISSING)
        if row < stop and _point_gap(points, row, point, dimensions) <= outer:
            exact = distance(points, row, point, 2.0)
            if exact <= limit and (exact < bound or inclusive):
                candidate = libdevice.double_as_longlong(exact)
                candidate_id = ids[row]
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
        distances[query, lane] = libdevice.longlong_as_double(first)
        indices[query, lane] = -1 if first_id == MISSING else first_id
    if mode == TWO_RUNS and lane + 32 < k:
        distances[query, lane + 32] = libdevice.longlong_as_double(second)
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
        ranking = (int64(INF_KEY), int64(MISSING), int64(INF_KEY), int64(MISSING))

        # Seed the ranking with a contiguous range around the query's own leaf.
        seed_first, seed_stop = _seed_leaves(
            ranges, depth, _home_leaf(split_axes, split_values, depth, point), k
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


GROUP_WARPS = 4
"""Warps per block of the grouped radius kernels."""

LEAF_ROWS = 64
"""Rows of a leaf tile in shared memory (leaves hold at most 63 points)."""

DENSE_RATIO = 32
"""Batches with at least this many queries per leaf may use the grouped kernels."""

GROUP_DIMENSIONS = 4
"""Most dimensions answered by the grouped kernels.

A group's box grows with the dimension, and from five dimensions on a lane
scans so many leaves for its neighbors that one warp per query is faster
(measured on an RTX 4060, see ``benchmarks/RESULTS.md``).
"""


@cuda.jit(device=True, inline=True)
def _group_gap(lower, upper, box, low_box, high_box, point, points, dimensions):
    """Return the screened squared distance between box ``box`` and the group box."""
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        gap = max(
            narrow(points, point, lower[axis, box])
            - narrow(points, point, high_box[axis]),
            narrow(points, point, low_box[axis])
            - narrow(points, point, upper[axis, box]),
        )
        if gap > 0:
            total += gap * gap
    return total


@cuda.jit(device=True)
def _group_walk(
    points,
    ids,
    ranges,
    lower,
    upper,
    depth,
    point,
    radius,
    valid,
    low_box,
    high_box,
    group_outer,
    tile,
    warp,
    lane,
    slot,
    output,
    dimensions,
):
    """Visit every leaf a group of 32 queries may match; each lane counts its query.

    The warp walks the box tree once, pruning with the distance between each
    box and the group's box. Every surviving leaf is copied to shared memory
    once and tested by every lane against its own query. Matches go to
    ``output[slot:]`` unless ``output`` is None. Returns the match count.
    """
    leaves = ranges.shape[0]
    outer = outer_threshold(points, point, radius)
    inner = inner_threshold(points, point, radius)
    count = int64(0)
    node = 1
    level = 0
    saved_base = 0
    saved_mask = uint32(0)
    while node:
        if node < leaves:
            width, shift = _level_shape(depth, level)
            base = node * width
            partial = False
            if lane < width:
                gap = _group_gap(
                    lower,
                    upper,
                    base + lane,
                    low_box,
                    high_box,
                    point,
                    points,
                    dimensions,
                )
                partial = gap <= group_outer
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
            start, stop = _leaf_span(ranges, node, 0)
            size = stop - start
            for row in range(lane, size, 32):
                for axis in range(dimensions):
                    tile[warp, row, axis] = points[start + row, axis]
            cuda.syncwarp(FULL_MASK)
            if valid:
                near, far = _box_gaps(lower, upper, node, point, points, dimensions)
                if far < inner:
                    if output is not None:
                        for row in range(size):
                            output[slot + count + row] = ids[start + row]
                    count += size
                elif near <= outer:
                    for row in range(size):
                        total = narrow(points, point, 0.0)
                        for axis in range(dimensions):
                            delta = narrow(points, point, point[axis]) - narrow(
                                points, point, tile[warp, row, axis]
                            )
                            total += delta * delta
                        if total < inner or (
                            total <= outer
                            and distance(points, start + row, point, 2.0) <= radius
                        ):
                            if output is not None:
                                output[slot + count] = ids[start + row]
                            count += 1
            cuda.syncwarp(FULL_MASK)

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
    return count


@cuda.jit(device=True, inline=True)
def _group_setup(queries, radii, order, low_box, high_box, lane, dimensions):
    """Load a lane's query and the group's box.

    Returns ``(query, radius, valid, widest, any_valid)``.

    Lanes past the batch or with a negative radius are not valid; they take
    the first valid lane's point so that the group box stays tight.
    """
    position = cuda.grid(1)
    active = position < queries.shape[0]
    query = order[position] if active else order[position - lane]
    radius = float64(radii[query])
    valid = active and radius >= 0.0
    mask = uint32(cuda.ballot_sync(FULL_MASK, valid))
    source = cuda.ffs(mask) - 1 if mask else 0
    widest = radius if valid else 0.0
    offset = 16
    while offset:
        widest = max(widest, cuda.shfl_xor_sync(FULL_MASK, widest, offset))
        offset //= 2
    point = queries[query]
    for axis in range(dimensions):
        value = cuda.shfl_sync(FULL_MASK, point[axis], source)
        if valid:
            value = point[axis]
        low, high = value, value
        offset = 16
        while offset:
            low = min(low, cuda.shfl_xor_sync(FULL_MASK, low, offset))
            high = max(high, cuda.shfl_xor_sync(FULL_MASK, high, offset))
            offset //= 2
        low_box[axis] = low
        high_box[axis] = high
    return query, radius, valid, widest, mask != 0


@cache
def _group_count_kernel(dimensions, dtype):
    """Return the grouped radius-count kernel for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def count(points, ids, ranges, lower, upper, depth, queries, radii, order, counts):
        """One warp per 32 consecutive queries of ``order``."""
        tile = cuda.shared.array((GROUP_WARPS, LEAF_ROWS, dimensions), element)
        low_box = cuda.local.array(dimensions, element)
        high_box = cuda.local.array(dimensions, element)
        lane = cuda.grid(1) % 32
        if cuda.grid(1) - lane >= queries.shape[0]:
            return
        query, radius, valid, widest, any_valid = _group_setup(
            queries, radii, order, low_box, high_box, lane, dimensions
        )
        total = int64(0)
        if any_valid:
            point = queries[query]
            total = _group_walk(
                points,
                ids,
                ranges,
                lower,
                upper,
                depth,
                point,
                radius,
                valid,
                low_box,
                high_box,
                outer_threshold(points, point, widest),
                tile,
                cuda.threadIdx.x // 32,
                lane,
                int64(0),
                None,
                dimensions,
            )
        if cuda.grid(1) < queries.shape[0]:
            counts[query] = total

    return count


@cache
def _group_fill_kernel(dimensions, dtype):
    """Return the grouped radius-list kernel for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True)
    def fill(
        points, ids, ranges, lower, upper, depth, queries, radii, order, offsets, output
    ):
        """One warp per 32 consecutive queries of ``order``, writing CSR rows."""
        tile = cuda.shared.array((GROUP_WARPS, LEAF_ROWS, dimensions), element)
        low_box = cuda.local.array(dimensions, element)
        high_box = cuda.local.array(dimensions, element)
        lane = cuda.grid(1) % 32
        if cuda.grid(1) - lane >= queries.shape[0]:
            return
        # Write nothing when the caller's buffer cannot hold every match.
        if offsets[queries.shape[0]] > output.shape[0]:
            return
        query, radius, valid, widest, any_valid = _group_setup(
            queries, radii, order, low_box, high_box, lane, dimensions
        )
        if any_valid:
            point = queries[query]
            _group_walk(
                points,
                ids,
                ranges,
                lower,
                upper,
                depth,
                point,
                radius,
                valid,
                low_box,
                high_box,
                outer_threshold(points, point, widest),
                tile,
                cuda.threadIdx.x // 32,
                lane,
                offsets[query],
                output,
                dimensions,
            )

    return fill


@cuda.jit(cache=True)
def _home_leaves(split_axes, split_values, depth, queries, homes, counts):
    """Store every query's home leaf and count the queries of each leaf."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        leaf = _home_leaf(split_axes, split_values, depth, queries[query])
        homes[query] = leaf
        cuda.atomic.add(counts, leaf, 1)


@cuda.jit(cache=True)
def _place_queries(homes, cursors, order):
    """Write every query index into the next free slot of its home leaf."""
    query = cuda.grid(1)
    if query < homes.shape[0]:
        order[cuda.atomic.add(cursors, homes[query], 1)] = query


def spatial_order(index, queries, stream):
    """Return a query permutation that groups queries by home leaf.

    A counting sort: count the queries of every leaf, scan the counts and
    place every query. The order within a leaf is unspecified.
    """
    n = len(queries)
    leaves = 1 << index.depth
    homes = empty(n, np.int64, stream=stream)
    counts = zeros(leaves, np.int64, stream=stream)
    blocks = (n + 127) // 128
    launch_kernel(
        _home_leaves,
        blocks,
        128,
        stream,
        *index.views[5:],
        index.depth,
        *as_numba(queries, homes, counts),
    )
    offsets = empty(leaves + 1, np.int64, stream=stream)
    exclusive_offsets(counts, offsets, stream)
    order = empty(n, np.int64, stream=stream)
    launch_kernel(
        _place_queries, blocks, 128, stream, *as_numba(homes, offsets[:leaves], order)
    )
    return order


def nearest(index, queries, k, bound, distances, indices, counts, stream):
    """Find the ``k <= MAX_K`` nearest neighbors of every query.

    Parameters
    ----------
    index : BoxTree
        The tree.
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


def plan(index, queries, stream):
    """Return ``(order, grouped)`` for a radius batch.

    Batches in at most :data:`GROUP_DIMENSIONS` dimensions with at least
    :data:`DENSE_RATIO` queries per leaf (such as every point of the tree)
    are sorted by home leaf and answered 32 queries per warp. Others use one
    warp per query, sorted by home leaf only when :func:`_reorder` says it
    pays off.
    """
    dense = len(queries) >= DENSE_RATIO * (1 << index.depth)
    if dense and queries.shape[1] <= GROUP_DIMENSIONS and len(queries) >= 64:
        return spatial_order(index, queries, stream), True
    return _reorder(index, queries, stream), False


def _group_blocks(n_queries):
    """Return the blocks of the grouped kernels for ``n_queries`` queries."""
    return (n_queries + 32 * GROUP_WARPS - 1) // (32 * GROUP_WARPS)


def count(index, queries, radii, counts, stream, schedule=None):
    """Count the points within ``radii[i]`` of every query ``i``.

    ``schedule`` is the result of :func:`plan`, computed when omitted.
    """
    if len(queries):
        order, grouped = schedule or plan(index, queries, stream)
        if grouped:
            launch_kernel(
                _group_count_kernel(queries.shape[1], queries.dtype),
                _group_blocks(len(queries)),
                32 * GROUP_WARPS,
                stream,
                *index.views[:5],
                index.depth,
                *as_numba(queries, radii, order, counts),
            )
            return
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


def fill(index, queries, radii, offsets, output, stream, schedule=None):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    Nothing is written when ``offsets[-1]`` exceeds the size of ``output``.
    """
    if len(queries):
        order, grouped = schedule or plan(index, queries, stream)
        if grouped:
            launch_kernel(
                _group_fill_kernel(queries.shape[1], queries.dtype),
                _group_blocks(len(queries)),
                32 * GROUP_WARPS,
                stream,
                *index.views[:5],
                index.depth,
                *as_numba(queries, radii, order, offsets, output),
            )
            return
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
