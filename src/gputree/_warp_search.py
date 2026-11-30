"""Warp-cooperative GPU searches over the box tree, one warp per query.

Every lane of a 32-thread warp walks the same closest-corner-tracking (CCT)
path in lockstep down to the leaves, so each split plane is one broadcast read
and lane ``t`` holds stack entry ``t`` (node, corner and corner distance) in
registers. Leaves are scanned 32 points at a time:

* :func:`_closest_leaf`: 5-step warp min-reduction for ``k == 1``.
* :func:`_insert_leaf` / :func:`_insert_leaf_64`: sorted k-NN lists held across
  the warp's lanes (1 key per lane for ``k <= 32``, 2 keys per lane for
  ``33 <= k <= 64``), switching to a branchless warp bitonic sort and merge
  when more than 4 candidates beat the current ``k``-th distance.
* :func:`_count_leaf` / :func:`_fill_leaf*`: radius counts and CSR lists using
  warp ballots and population counts.
"""

import math
from functools import cache

from numba import cuda, float32, from_dtype, int32, int64, uint32
from numba.cuda import libdevice

from ._arithmetic import coordinate_squared_distance
from ._stack_search import (
    LARGEST_KEY,
    MAX_POINTS,
    THREADS,
    _corner_distance,
    _decode_row,
    _decode_squared,
    _encode,
    _encode_by_index,
    _far_corner_distance,
    _indices_and_distances,
    _indices_only,
    _load_query,
    _make_get_coord,
    _project,
)

WARP = 32
"""Threads per warp; the warp walk answers one query per warp."""

WARP_MAX_K = 2 * WARP
"""Largest ``k`` supported by the warp walk (up to two keys per lane)."""

FULL_MASK = 0xFFFFFFFF


@cuda.jit(device=True, inline=True)
def _ballot(predicate):
    """Return the lanes of the warp where ``predicate`` holds, as a uint32 mask.

    ``cuda.ballot_sync`` returns an int32, so a mask with lane 31 would be
    negative and sign-extend in later bit arithmetic.
    """
    return uint32(cuda.ballot_sync(FULL_MASK, predicate))


@cache
def _make_warp_walk(dimensions, element, visit):
    """Return a CCT walk that one warp runs for one query, down to the leaves.

    Every lane walks the same path in step, so each split plane is one
    broadcast read for the warp, and the region of a child is tracked as in
    cudaKDTree's CCT, in registers. Lane ``t`` holds stack entry ``t`` (node,
    corner and corner distance), so pruned pops skip corner shuffles and
    distance recomputation. A leaf's rows are handed 32 at a time to
    ``visit(points, ids, point, dimensions, lane, start, stop, state,
    parameter, cull, output)``, which handles them for the whole warp and
    returns the new ``(state, cull)``, the same in every lane.
    """
    get_coord = _make_get_coord(dimensions)

    @cuda.jit(device=True, inline=True)
    def walk(
        point,
        lane,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        cull,
        state,
        parameter,
        output,
    ):
        """Walk from the root and return the final state."""
        n = int64(points.shape[0])
        if n == 0:
            return state
        corner = cuda.local.array(dimensions, element)
        stacked = cuda.local.array(dimensions, element)
        stacked_node = int32(0)
        stacked_dist = float32(0.0)
        _project(lower, upper, 1, point, corner, dimensions)
        if not (_corner_distance(corner, point, dimensions) <= cull):
            return state
        top = int32(0)
        node = int32(1)
        while True:
            if node >= leaves:
                leaf = int64(node - leaves)
                base = leaf * n
                start = int32(base >> leaf_depth)
                stop = int32((base + n) >> leaf_depth)
                state, cull = visit(
                    points,
                    ids,
                    point,
                    dimensions,
                    lane,
                    start,
                    stop,
                    state,
                    parameter,
                    cull,
                    output,
                )
                node = int32(0)
            if node == 0:
                while True:
                    if top == 0:
                        return state
                    top -= int32(1)
                    if cuda.shfl_sync(FULL_MASK, stacked_dist, int32(top)) >= cull:
                        continue
                    for axis in range(dimensions):
                        corner[axis] = cuda.shfl_sync(
                            FULL_MASK, stacked[axis], int32(top)
                        )
                    node = int32(cuda.shfl_sync(FULL_MASK, stacked_node, int32(top)))
                    break
                continue
            axis = split_axes[node]
            coordinate = get_coord(point, axis)
            split = split_values[node]
            close = int32(2 * node)
            if not coordinate < split:
                close += int32(1)
            far_dist = float32(
                _far_corner_distance(corner, point, axis, split, dimensions)
            )
            if far_dist < cull:
                if lane == top:
                    for other in range(dimensions):
                        stacked[other] = split if other == axis else corner[other]
                    stacked_node = int32(close ^ int32(1))
                    stacked_dist = far_dist
                top += int32(1)
            node = close

    return walk


@cuda.jit(device=True, inline=True)
def _closest_leaf(
    points, ids, point, dimensions, lane, start, stop, best, _, cull, output
):
    """Find the closest point of a leaf with a 5-step warp min-reduction."""
    candidate = best
    for base in range(start, stop, WARP):
        row = base + lane
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            key = _encode(float32(squared), row)
            if key < candidate:
                candidate = key
    offset = 16
    while offset:
        other = cuda.shfl_xor_sync(FULL_MASK, candidate, offset)
        if other < candidate:
            candidate = other
        offset //= 2
    return candidate, _decode_squared(candidate)


@cuda.jit(device=True, inline=True)
def _warp_compare(key, lane, mirrored, half):
    """One bitonic compare-exchange between lanes ``lane`` and ``lane ^ mirrored``."""
    other = cuda.shfl_xor_sync(FULL_MASK, key, mirrored)
    if (other < key) == ((lane & half) == 0):
        return other
    return key


@cuda.jit(device=True, inline=True)
def _warp_sort_32(key, lane):
    """Sort 32 int64 keys ascending across the lanes of a warp."""
    width = 2
    while width <= WARP:
        key = _warp_compare(key, lane, width - 1, width // 2)
        half = width // 4
        while half:
            key = _warp_compare(key, lane, half, half)
            half //= 2
        width *= 2
    return key


@cuda.jit(device=True, inline=True)
def _warp_merge_lower(first, second, lane):
    """Return the 32 smallest keys of two sorted ascending 32-lane sequences."""
    second_rev = cuda.shfl_xor_sync(FULL_MASK, second, WARP - 1)
    lower = min(first, second_rev)
    half = WARP // 2
    while half:
        lower = _warp_compare(lower, lane, half, half)
        half //= 2
    return lower


@cuda.jit(device=True, inline=True)
def _warp_merge_64(first, second, lane):
    """Merge two sorted ascending 32-lane sequences into ``(lower, upper)``."""
    first_rev = cuda.shfl_xor_sync(FULL_MASK, first, WARP - 1)
    second_rev = cuda.shfl_xor_sync(FULL_MASK, second, WARP - 1)
    lower = min(first, second_rev)
    upper = max(first_rev, second)
    half = WARP // 2
    while half:
        lower = _warp_compare(lower, lane, half, half)
        upper = _warp_compare(upper, lane, half, half)
        half //= 2
    return lower, upper


@cuda.jit(device=True, inline=True)
def _insert_leaf_64(
    points, ids, point, dimensions, lane, start, stop, keys, k, cull, output
):
    """Insert a leaf's points into a 64-key sorted list (two keys per lane).

    ``keys`` is ``(keys0, keys1)``: lanes hold sorted ranks ``0..31`` in
    ``keys0`` and ``32..63`` in ``keys1``, with ``32 < k <= 64``.
    """
    keys0, keys1 = keys
    last = int32(k - WARP - 1)
    for base in range(start, stop, WARP):
        row = base + lane
        candidate = int64(LARGEST_KEY)
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            candidate = _encode(float32(squared), row)
        kth = cuda.shfl_sync(FULL_MASK, keys1, last)
        pending = _ballot(candidate < kth)
        if not pending:
            continue
        if cuda.popc(pending) > 4:
            candidate = _warp_sort_32(candidate, lane)
            keys0, overflow = _warp_merge_64(keys0, candidate, lane)
            keys1 = _warp_merge_lower(keys1, overflow, lane)
            continue
        while pending:
            key = cuda.shfl_sync(FULL_MASK, candidate, int32(cuda.ffs(pending) - 1))
            last0 = cuda.shfl_sync(FULL_MASK, keys0, WARP - 1)
            if key < last0:
                rank = cuda.popc(_ballot(keys0 < key))
                shifted0 = cuda.shfl_up_sync(FULL_MASK, keys0, 1)
                if lane > rank:
                    keys0 = shifted0
                elif lane == rank:
                    keys0 = key
                shifted1 = cuda.shfl_up_sync(FULL_MASK, keys1, 1)
                keys1 = last0 if lane == 0 else shifted1
            else:
                rank = cuda.popc(_ballot(keys1 < key))
                shifted1 = cuda.shfl_up_sync(FULL_MASK, keys1, 1)
                if lane > rank:
                    keys1 = shifted1
                elif lane == rank:
                    keys1 = key
            kth = cuda.shfl_sync(FULL_MASK, keys1, last)
            pending = uint32(pending & (pending - uint32(1)) & _ballot(candidate < kth))
    return (keys0, keys1), _decode_squared(cuda.shfl_sync(FULL_MASK, keys1, last))


@cuda.jit(device=True, inline=True)
def _insert_leaf(
    points, ids, point, dimensions, lane, start, stop, keys, k, cull, output
):
    """Insert a leaf's points into the warp's sorted list of the ``k`` best keys.

    Lane ``j`` holds the ``j``-th smallest key. When few points beat the
    ``k``-th key they are inserted one by one with shifts; when many beat it
    (such as on the home leaf), a warp bitonic sort and half-merge inserts all
    32 candidates in one branchless pass.
    """
    last = int32(k - 1)
    for base in range(start, stop, WARP):
        row = base + lane
        candidate = int64(LARGEST_KEY)
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            candidate = _encode(float32(squared), row)
        kth = cuda.shfl_sync(FULL_MASK, keys, last)
        pending = _ballot(candidate < kth)
        if not pending:
            continue
        if cuda.popc(pending) > 4:
            candidate = _warp_sort_32(candidate, lane)
            keys = _warp_merge_lower(keys, candidate, lane)
            continue
        while pending:
            key = cuda.shfl_sync(FULL_MASK, candidate, int32(cuda.ffs(pending) - 1))
            rank = cuda.popc(_ballot(keys < key))
            shifted = cuda.shfl_up_sync(FULL_MASK, keys, 1)
            if lane > rank:
                keys = shifted
            elif lane == rank:
                keys = key
            kth = cuda.shfl_sync(FULL_MASK, keys, last)
            pending = uint32(pending & (pending - uint32(1)) & _ballot(candidate < kth))
    return keys, _decode_squared(cuda.shfl_sync(FULL_MASK, keys, last))


@cuda.jit(device=True, inline=True)
def _count_leaf(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    total,
    squared_radius,
    cull,
    output,
):
    """Add the leaf's points within the radius to ``total``."""
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        total += cuda.popc(_ballot(hit))
    return total, cull


@cuda.jit(device=True, inline=True)
def _fill_leaf(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    slot,
    squared_radius,
    cull,
    output,
):
    """Write the leaf's points within the radius to ``output[slot:]``, in row order."""
    below = (uint32(1) << uint32(lane)) - uint32(1)
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        hits = _ballot(hit)
        if hit:
            output[slot + cuda.popc(hits & below)] = ids[row]
        slot += cuda.popc(hits)
    return slot, cull


@cuda.jit(device=True, inline=True)
def _fill_leaf_distances(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    slot,
    squared_radius,
    cull,
    output,
):
    """As :func:`_fill_leaf`, also writing distances; ``output`` is the pair
    ``(indices, distances)``."""
    indices, distances = output
    below = (uint32(1) << uint32(lane)) - uint32(1)
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        squared = float32(0)
        if row < stop:
            squared = float32(
                coordinate_squared_distance(points, row, point, dimensions)
            )
            hit = squared <= squared_radius
        hits = _ballot(hit)
        if hit:
            target = slot + cuda.popc(hits & below)
            indices[target] = ids[row]
            distances[target] = squared
        slot += cuda.popc(hits)
    return slot, cull


def _make_fill_key_leaf(encode):
    """Return a leaf visitor that writes matches as the int64 keys of ``encode``.

    As :func:`_fill_leaf`; ``output`` is the key buffer, and
    ``encode(squared, identifier)`` packs a match with its original index.
    """

    @cuda.jit(device=True, inline=True)
    def visit(
        points,
        ids,
        point,
        dimensions,
        lane,
        start,
        stop,
        slot,
        squared_radius,
        cull,
        output,
    ):
        """Write the leaf's points within the radius to ``output[slot:]`` as keys."""
        below = (uint32(1) << uint32(lane)) - uint32(1)
        for base in range(start, stop, WARP):
            row = base + lane
            hit = False
            squared = float32(0)
            if row < stop:
                squared = float32(
                    coordinate_squared_distance(points, row, point, dimensions)
                )
                hit = squared <= squared_radius
            hits = _ballot(hit)
            if hit:
                output[slot + cuda.popc(hits & below)] = encode(squared, ids[row])
            slot += cuda.popc(hits)
        return slot, cull

    return visit


_fill_leaf_index_keys = _make_fill_key_leaf(_encode_by_index)
_fill_leaf_distance_keys = _make_fill_key_leaf(_encode)

_FILL_VISITORS = {
    "indices": (_fill_leaf, _indices_only),
    "distances": (_fill_leaf_distances, _indices_and_distances),
    "index_keys": (_fill_leaf_index_keys, _indices_only),
    "distance_keys": (_fill_leaf_distance_keys, _indices_only),
}
"""The leaf visitor and fill output of every fill layout, for the warp walk."""


@cache
def _warp_closest_kernel(dimensions, dtype):
    """Return the warp closest-point kernel (``k == 1``) for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _closest_leaf)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the nearest point of every query, one warp each."""
        query_idx = int64(cuda.blockIdx.x) * (THREADS // WARP) + (
            cuda.threadIdx.x // WARP
        )
        if query_idx >= queries.shape[0]:
            return
        query = int32(query_idx)
        lane = int32(cuda.threadIdx.x % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        best = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            cutoff,
            _encode(cutoff, int32(-1)),
            int32(1),
            distances,
        )
        if lane == 0:
            row = _decode_row(best)
            squared = _decode_squared(best)
            found = row >= 0 and (squared < cutoff or bound == math.inf)
            distances[query, 0] = squared if found else math.inf
            indices[query, 0] = ids[row] if found else -1
            counts[query] = 1 if found else 0

    return search


@cache
def _warp_nearest_kernel(dimensions, dtype):
    """Return the warp k-NN kernel (``k <= 32``) for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _insert_leaf)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors of every query, one warp each."""
        query_idx = int64(cuda.blockIdx.x) * (THREADS // WARP) + (
            cuda.threadIdx.x // WARP
        )
        if query_idx >= queries.shape[0]:
            return
        query = int32(query_idx)
        lane = int32(cuda.threadIdx.x % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        keys = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            cutoff,
            _encode(cutoff, int32(-1)),
            k,
            distances,
        )
        # Read the list out; points at a finite bound do not count.
        row = _decode_row(keys)
        squared = _decode_squared(keys)
        found = lane < k and row >= 0 and (squared < cutoff or bound == math.inf)
        if lane < k:
            distances[query, lane] = squared if found else math.inf
            indices[query, lane] = ids[row] if found else -1
        total = cuda.popc(_ballot(found))
        if lane == 0:
            counts[query] = total

    return search


@cache
def _warp_nearest_64_kernel(dimensions, dtype):
    """Return the warp k-NN kernel (``32 < k <= 64``) for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _insert_leaf_64)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors (``33 <= k <= 64``), one warp each."""
        query_idx = int64(cuda.blockIdx.x) * (THREADS // WARP) + (
            cuda.threadIdx.x // WARP
        )
        if query_idx >= queries.shape[0]:
            return
        query = int32(query_idx)
        lane = int32(cuda.threadIdx.x % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        empty_key = _encode(cutoff, int32(-1))
        keys0, keys1 = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            cutoff,
            (empty_key, empty_key),
            k,
            distances,
        )
        infinite = bound == math.inf
        row0 = _decode_row(keys0)
        sq0 = _decode_squared(keys0)
        found0 = row0 >= 0 and (sq0 < cutoff or infinite)
        distances[query, lane] = sq0 if found0 else math.inf
        indices[query, lane] = ids[row0] if found0 else -1
        slot1 = lane + WARP
        row1 = _decode_row(keys1)
        sq1 = _decode_squared(keys1)
        found1 = slot1 < k and row1 >= 0 and (sq1 < cutoff or infinite)
        if slot1 < k:
            distances[query, slot1] = sq1 if found1 else math.inf
            indices[query, slot1] = ids[row1] if found1 else -1
        total = cuda.popc(_ballot(found0)) + cuda.popc(_ballot(found1))
        if lane == 0:
            counts[query] = total

    return search


@cache
def _warp_count_kernel(dimensions, dtype, scalar=False):
    """Return the warp radius-count kernel for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _count_leaf)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        radii,
        counts,
    ):
        """Count the points within the radius of every query, one warp each."""
        query_idx = int64(cuda.blockIdx.x) * (THREADS // WARP) + (
            cuda.threadIdx.x // WARP
        )
        if query_idx >= queries.shape[0]:
            return
        query = int32(query_idx)
        lane = int32(cuda.threadIdx.x % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii) if scalar else float32(radii[query])
        squared_radius = radius * radius
        total = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            libdevice.nextafterf(squared_radius, float32(math.inf)),
            int64(0),
            squared_radius,
            counts,
        )
        if lane == 0:
            counts[query] = total

    return search


@cache
def _warp_fill_kernel(dimensions, dtype, layout="indices", scalar=False):
    """Return the warp radius-list kernel for one dimension, dtype and layout.

    ``layout`` is one of the keys of :data:`_FILL_VISITORS`, as in
    :func:`~gputree._stack_search._fill_kernel`.
    """
    element = from_dtype(dtype)
    visit, pack = _FILL_VISITORS[layout]
    walk = _make_warp_walk(dimensions, element, visit)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        radii,
        offsets,
        output,
        distances,
    ):
        """List the points within the radius of every query; nothing on overflow."""
        query_idx = int64(cuda.blockIdx.x) * (THREADS // WARP) + (
            cuda.threadIdx.x // WARP
        )
        n_queries = queries.shape[0]
        if query_idx >= n_queries:
            return
        total = offsets[n_queries]
        if total > output.shape[0] or total >= MAX_POINTS:
            return
        query = int32(query_idx)
        lane = int32(cuda.threadIdx.x % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii) if scalar else float32(radii[query])
        squared_radius = radius * radius
        walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            libdevice.nextafterf(squared_radius, float32(math.inf)),
            offsets[query],
            squared_radius,
            pack(output, distances),
        )

    return search
