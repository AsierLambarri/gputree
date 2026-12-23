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

from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import libdevice
from numba_cuda_mlir.numba_cuda.np.numpy_support import from_dtype
from numba_cuda_mlir.types import float32, int32, int64, uint32

from ._arithmetic import fused_multiply_add_in_type, narrow
from ._jit import register_cuda_hook
from ._stack_search import (
    LARGEST_KEY,
    MAX_OFFSETS,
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
def _coordinate_squared_distance_u32(points, row, point, dimensions):
    """Return squared Euclidean distance from ``point`` to ``points[row]``.

    ``row`` is a ``uint32`` strictly below ``MAX_POINTS`` (so bit 31 is 0),
    which lets ``numba-cuda-mlir`` omit negative-index wrap-around checks on
    every coordinate load while keeping the exact FMA order of
    :func:`~gputree._arithmetic.coordinate_squared_distance`.
    """
    total = narrow(points, point, 0.0)
    for axis in range(dimensions):
        delta = point[axis] - points[row, axis]
        total = fused_multiply_add_in_type(delta, delta, total)
    return total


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
        leaves_in,
        leaf_depth_in,
        cull,
        state,
        parameter,
        output,
    ):
        """Walk from the root and return the final state."""
        n = int64(points.shape[0])
        if n <= 0 or leaves_in <= 0 or leaves_in > (1 << 30):
            return state
        leaves = uint32(leaves_in)
        leaf_depth = int32(leaf_depth_in)
        ulane = uint32(lane)
        corner = cuda.local.array(dimensions, element)
        stacked = cuda.local.array(dimensions, element)
        stacked_node = uint32(0)
        stacked_dist = float32(0.0)
        _project(lower, upper, 1, point, corner, dimensions)
        if not (_corner_distance(corner, point, dimensions) <= cull):
            return state
        top = uint32(0)
        node = uint32(1)
        while node != uint32(0):
            while node < leaves:
                axis = split_axes[node]
                coordinate = get_coord(point, axis)
                split = split_values[node]
                close = uint32(node << uint32(1))
                if not coordinate < split:
                    close = uint32(close + uint32(1))
                far_dist = float32(
                    _far_corner_distance(corner, point, axis, split, dimensions)
                )
                if far_dist < cull and top < uint32(WARP):
                    if ulane == top:
                        for other in range(dimensions):
                            stacked[other] = split if other == axis else corner[other]
                        stacked_node = uint32(close ^ uint32(1))
                        stacked_dist = far_dist
                    top = uint32(top + uint32(1))
                node = close
            leaf = int64(uint32(node - leaves))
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
            node = uint32(0)
            while top > uint32(0):
                top = uint32(top - uint32(1))
                itop = int32(top)
                if cuda.shfl_sync(FULL_MASK, stacked_dist, itop) >= cull:
                    continue
                for axis in range(dimensions):
                    corner[axis] = cuda.shfl_sync(FULL_MASK, stacked[axis], itop)
                node = uint32(cuda.shfl_sync(FULL_MASK, stacked_node, itop))
                break
        return state

    return walk


@cuda.jit(device=True, inline=True)
def _closest_leaf(
    points, ids, point, dimensions, lane, start, stop, best, _, cull, output
):
    """Find the closest point of a leaf with a 5-step warp min-reduction."""
    candidate = int64(best)
    base = uint32(start)
    ustop = uint32(stop)
    ulane = uint32(lane)
    while base < ustop:
        row = uint32(base + ulane)
        if row < ustop:
            squared = _coordinate_squared_distance_u32(points, row, point, dimensions)
            key = _encode(float32(squared), int32(row))
            candidate = cuda.selp(key < candidate, key, candidate)
        base = uint32(base + uint32(WARP))
    other = cuda.shfl_xor_sync(FULL_MASK, candidate, int32(16))
    candidate = cuda.selp(other < candidate, other, candidate)
    other = cuda.shfl_xor_sync(FULL_MASK, candidate, int32(8))
    candidate = cuda.selp(other < candidate, other, candidate)
    other = cuda.shfl_xor_sync(FULL_MASK, candidate, int32(4))
    candidate = cuda.selp(other < candidate, other, candidate)
    other = cuda.shfl_xor_sync(FULL_MASK, candidate, int32(2))
    candidate = cuda.selp(other < candidate, other, candidate)
    other = cuda.shfl_xor_sync(FULL_MASK, candidate, int32(1))
    candidate = cuda.selp(other < candidate, other, candidate)
    return candidate, _decode_squared(candidate)


@cuda.jit(device=True, inline=True)
def _warp_compare(key, lane, mirrored, half):
    """One bitonic compare-exchange between lanes ``lane`` and ``lane ^ mirrored``."""
    other = cuda.shfl_xor_sync(FULL_MASK, key, int32(mirrored))
    return cuda.selp((other < key) == ((lane & int32(half)) == int32(0)), other, key)


@cuda.jit(device=True, inline=True)
def _warp_sort_32(key, lane):
    """Sort 32 int64 keys ascending across the lanes of a warp."""
    key = _warp_compare(key, lane, 1, 1)
    key = _warp_compare(key, lane, 3, 2)
    key = _warp_compare(key, lane, 1, 1)
    key = _warp_compare(key, lane, 7, 4)
    key = _warp_compare(key, lane, 2, 2)
    key = _warp_compare(key, lane, 1, 1)
    key = _warp_compare(key, lane, 15, 8)
    key = _warp_compare(key, lane, 4, 4)
    key = _warp_compare(key, lane, 2, 2)
    key = _warp_compare(key, lane, 1, 1)
    key = _warp_compare(key, lane, 31, 16)
    key = _warp_compare(key, lane, 8, 8)
    key = _warp_compare(key, lane, 4, 4)
    key = _warp_compare(key, lane, 2, 2)
    return _warp_compare(key, lane, 1, 1)


@cuda.jit(device=True, inline=True)
def _warp_merge_lower(first, second, lane):
    """Return the 32 smallest keys of two sorted ascending 32-lane sequences."""
    second_rev = cuda.shfl_xor_sync(FULL_MASK, second, int32(WARP - 1))
    lower = cuda.selp(first < second_rev, first, second_rev)
    lower = _warp_compare(lower, lane, 16, 16)
    lower = _warp_compare(lower, lane, 8, 8)
    lower = _warp_compare(lower, lane, 4, 4)
    lower = _warp_compare(lower, lane, 2, 2)
    return _warp_compare(lower, lane, 1, 1)


@cuda.jit(device=True, inline=True)
def _warp_merge_64(first, second, lane):
    """Merge two sorted ascending 32-lane sequences into ``(lower, upper)``."""
    first_rev = cuda.shfl_xor_sync(FULL_MASK, first, int32(WARP - 1))
    second_rev = cuda.shfl_xor_sync(FULL_MASK, second, int32(WARP - 1))
    lower = cuda.selp(first < second_rev, first, second_rev)
    upper = cuda.selp(first_rev > second, first_rev, second)
    lower = _warp_compare(lower, lane, 16, 16)
    upper = _warp_compare(upper, lane, 16, 16)
    lower = _warp_compare(lower, lane, 8, 8)
    upper = _warp_compare(upper, lane, 8, 8)
    lower = _warp_compare(lower, lane, 4, 4)
    upper = _warp_compare(upper, lane, 4, 4)
    lower = _warp_compare(lower, lane, 2, 2)
    upper = _warp_compare(upper, lane, 2, 2)
    lower = _warp_compare(lower, lane, 1, 1)
    upper = _warp_compare(upper, lane, 1, 1)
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
    last = int32(k - int32(WARP + 1))
    base = uint32(start)
    ustop = uint32(stop)
    ulane = uint32(lane)
    while base < ustop:
        row = uint32(base + ulane)
        squared = float32(math.inf)
        hit = False
        if row < ustop:
            squared = float32(
                _coordinate_squared_distance_u32(points, row, point, dimensions)
            )
            hit = squared <= cull
        if _ballot(hit) != uint32(0):
            candidate = _encode(squared, int32(row)) if hit else int64(LARGEST_KEY)
            kth = cuda.shfl_sync(FULL_MASK, keys1, last)
            pending = _ballot(candidate < kth)
            if pending != uint32(0):
                if cuda.popc(pending) > int32(4):
                    candidate = _warp_sort_32(candidate, lane)
                    keys0, overflow = _warp_merge_64(keys0, candidate, lane)
                    keys1 = _warp_merge_lower(keys1, overflow, lane)
                else:
                    while pending != uint32(0):
                        key = cuda.shfl_sync(
                            FULL_MASK, candidate, cuda.clz(cuda.brev(pending))
                        )
                        last0 = cuda.shfl_sync(FULL_MASK, keys0, int32(WARP - 1))
                        if key < last0:
                            rank = cuda.popc(_ballot(keys0 < key))
                            shifted0 = cuda.shfl_up_sync(FULL_MASK, keys0, int32(1))
                            keys0 = cuda.selp(
                                lane > rank,
                                shifted0,
                                cuda.selp(lane == rank, key, keys0),
                            )
                            shifted1 = cuda.shfl_up_sync(FULL_MASK, keys1, int32(1))
                            keys1 = cuda.selp(lane == int32(0), last0, shifted1)
                        else:
                            rank = cuda.popc(_ballot(keys1 < key))
                            shifted1 = cuda.shfl_up_sync(FULL_MASK, keys1, int32(1))
                            keys1 = cuda.selp(
                                lane > rank,
                                shifted1,
                                cuda.selp(lane == rank, key, keys1),
                            )
                        kth = cuda.shfl_sync(FULL_MASK, keys1, last)
                        pending = uint32(
                            pending & (pending - uint32(1)) & _ballot(candidate < kth)
                        )
                cull = cuda.shfl_sync(FULL_MASK, _decode_squared(keys1), last)
        base = uint32(base + uint32(WARP))
    return (keys0, keys1), cull


@cuda.jit(device=True, inline=True)
def _insert_leaf(
    points, ids, point, dimensions, lane, start, stop, keys, k, cull, output
):
    """Insert a leaf's points into the warp's sorted list of the ``k`` best keys.

    Lane ``j`` holds the ``j``-th smallest key. Chunks where no point beats
    the float32 ``cull`` bound skip 64-bit encoding and shuffles completely.
    """
    last = int32(k - int32(1))
    base = uint32(start)
    ustop = uint32(stop)
    ulane = uint32(lane)
    while base < ustop:
        row = uint32(base + ulane)
        squared = float32(math.inf)
        hit = False
        if row < ustop:
            squared = float32(
                _coordinate_squared_distance_u32(points, row, point, dimensions)
            )
            hit = squared <= cull
        if _ballot(hit) != uint32(0):
            candidate = _encode(squared, int32(row)) if hit else int64(LARGEST_KEY)
            kth = cuda.shfl_sync(FULL_MASK, keys, last)
            pending = _ballot(candidate < kth)
            if pending != uint32(0):
                if cuda.popc(pending) > int32(4):
                    candidate = _warp_sort_32(candidate, lane)
                    keys = _warp_merge_lower(keys, candidate, lane)
                else:
                    while pending != uint32(0):
                        key = cuda.shfl_sync(
                            FULL_MASK, candidate, cuda.clz(cuda.brev(pending))
                        )
                        rank = cuda.popc(_ballot(keys < key))
                        shifted = cuda.shfl_up_sync(FULL_MASK, keys, int32(1))
                        keys = cuda.selp(
                            lane > rank, shifted, cuda.selp(lane == rank, key, keys)
                        )
                        kth = cuda.shfl_sync(FULL_MASK, keys, last)
                        pending = uint32(
                            pending & (pending - uint32(1)) & _ballot(candidate < kth)
                        )
                cull = cuda.shfl_sync(FULL_MASK, _decode_squared(keys), last)
        base = uint32(base + uint32(WARP))
    return keys, cull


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
    base = uint32(start)
    ustop = uint32(stop)
    ulane = uint32(lane)
    while base < ustop:
        row = uint32(base + ulane)
        hit = False
        if row < ustop:
            squared = _coordinate_squared_distance_u32(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        total = uint32(total + uint32(cuda.popc(_ballot(hit))))
        base = uint32(base + uint32(WARP))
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
    ulane = uint32(lane)
    below = uint32((uint32(1) << ulane) - uint32(1))
    base = uint32(start)
    ustop = uint32(stop)
    while base < ustop:
        row = uint32(base + ulane)
        hit = False
        if row < ustop:
            squared = _coordinate_squared_distance_u32(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        hits = _ballot(hit)
        if hit:
            output[slot + int64(cuda.popc(hits & below))] = ids[row]
        slot = slot + int64(cuda.popc(hits))
        base = uint32(base + uint32(WARP))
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
    ulane = uint32(lane)
    below = uint32((uint32(1) << ulane) - uint32(1))
    base = uint32(start)
    ustop = uint32(stop)
    while base < ustop:
        row = uint32(base + ulane)
        hit = False
        squared = float32(0)
        if row < ustop:
            squared = float32(
                _coordinate_squared_distance_u32(points, row, point, dimensions)
            )
            hit = squared <= squared_radius
        hits = _ballot(hit)
        if hit:
            target = slot + int64(cuda.popc(hits & below))
            indices[target] = ids[row]
            distances[target] = squared
        slot = slot + int64(cuda.popc(hits))
        base = uint32(base + uint32(WARP))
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
        ulane = uint32(lane)
        below = uint32((uint32(1) << ulane) - uint32(1))
        base = uint32(start)
        ustop = uint32(stop)
        while base < ustop:
            row = uint32(base + ulane)
            hit = False
            squared = float32(0)
            if row < ustop:
                squared = float32(
                    _coordinate_squared_distance_u32(points, row, point, dimensions)
                )
                hit = squared <= squared_radius
            hits = _ballot(hit)
            if hit:
                output[slot + int64(cuda.popc(hits & below))] = encode(
                    squared, ids[row]
                )
            slot = slot + int64(cuda.popc(hits))
            base = uint32(base + uint32(WARP))
        return slot, cull

    return visit


_fill_leaf_index_keys = _make_fill_key_leaf(_encode_by_index)
_fill_leaf_distance_keys = _make_fill_key_leaf(_encode)

_WARP_VISITORS = (
    _closest_leaf,
    _insert_leaf,
    _insert_leaf_64,
    _count_leaf,
    _fill_leaf,
    _fill_leaf_distances,
    _fill_leaf_index_keys,
    _fill_leaf_distance_keys,
)
_WARP_CLOSEST = 0
_WARP_NEAREST = 1
_WARP_NEAREST_64 = 2
_WARP_COUNT = 3
_FILL_LAYOUT_IDS = {
    "indices": 4,
    "distances": 5,
    "index_keys": 6,
    "distance_keys": 7,
}
_FILL_PACKS = (
    None,
    None,
    None,
    None,
    _indices_only,
    _indices_and_distances,
    _indices_only,
    _indices_only,
)


def _run_warp_walk(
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
    dimensions,
    visitor_id,
):
    """Compile-time dispatch to :func:`_make_warp_walk` without closure dispatchers."""
    raise NotImplementedError


def _run_warp_fill_walk(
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
    slot,
    squared_radius,
    output,
    distances,
    dimensions,
    layout_id,
):
    """Compile-time dispatch to a fill warp walk without closure dispatchers."""
    raise NotImplementedError


def _register_cuda_overloads(extending, _mlir_types):
    """Lazily register warp-walk compile-time overloads on cold compilation."""

    @extending.overload(
        _run_warp_walk,
        prefer_literal=True,
        typing_registry=extending.typing_registry,
    )
    def _overload_warp_walk(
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
        dimensions,
        visitor_id,
    ):
        walk = _make_warp_walk(
            dimensions.literal_value,
            point.dtype,
            _WARP_VISITORS[visitor_id.literal_value],
        )

        def implementation(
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
            dimensions,
            visitor_id,
        ):
            return walk(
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
            )

        return implementation

    @extending.overload(
        _run_warp_fill_walk,
        prefer_literal=True,
        typing_registry=extending.typing_registry,
    )
    def _overload_warp_fill_walk(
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
        slot,
        squared_radius,
        output,
        distances,
        dimensions,
        layout_id,
    ):
        lid = layout_id.literal_value
        walk = _make_warp_walk(
            dimensions.literal_value, point.dtype, _WARP_VISITORS[lid]
        )
        pack = _FILL_PACKS[lid]

        def implementation(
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
            slot,
            squared_radius,
            output,
            distances,
            dimensions,
            layout_id,
        ):
            return walk(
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
                slot,
                squared_radius,
                pack(output, distances),
            )

        return implementation


register_cuda_hook(_register_cuda_overloads)


@cache
def _warp_closest_kernel(dimensions, dtype):
    """Return the warp closest-point kernel (``k == 1``) for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True, lto=True)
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
        query = int64(cuda.blockIdx.x) * (THREADS // WARP) + (cuda.threadIdx.x >> 5)
        if query >= queries.shape[0]:
            return
        lane = int32(cuda.laneid)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        best = _run_warp_walk(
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
            dimensions,
            _WARP_CLOSEST,
        )
        if lane == int32(0):
            row = _decode_row(best)
            squared = _decode_squared(best)
            found = row >= int32(0) and (squared < cutoff or bound == math.inf)
            distances[query, 0] = squared if found else math.inf
            indices[query, 0] = ids[uint32(row)] if found else -1
            counts[query] = 1 if found else 0

    return search


@cache
def _warp_nearest_kernel(dimensions, dtype):
    """Return the warp k-NN kernel (``k <= 32``) for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True, lto=True)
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
        query = int64(cuda.blockIdx.x) * (THREADS // WARP) + (cuda.threadIdx.x >> 5)
        if query >= queries.shape[0]:
            return
        lane = int32(cuda.laneid)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        k32 = int32(k)
        keys = _run_warp_walk(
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
            k32,
            distances,
            dimensions,
            _WARP_NEAREST,
        )
        # Read the list out; points at a finite bound do not count.
        row = _decode_row(keys)
        squared = _decode_squared(keys)
        found = (
            lane < k32 and row >= int32(0) and (squared < cutoff or bound == math.inf)
        )
        if lane < k32:
            distances[query, uint32(lane)] = squared if found else math.inf
            indices[query, uint32(lane)] = ids[uint32(row)] if found else -1
        total = cuda.popc(_ballot(found))
        if lane == int32(0):
            counts[query] = total

    return search


@cache
def _warp_nearest_64_kernel(dimensions, dtype):
    """Return the warp k-NN kernel (``32 < k <= 64``) for one dimension and dtype."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True, lto=True)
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
        query = int64(cuda.blockIdx.x) * (THREADS // WARP) + (cuda.threadIdx.x >> 5)
        if query >= queries.shape[0]:
            return
        lane = int32(cuda.laneid)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        empty_key = _encode(cutoff, int32(-1))
        k32 = int32(k)
        keys0, keys1 = _run_warp_walk(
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
            k32,
            distances,
            dimensions,
            _WARP_NEAREST_64,
        )
        infinite = bound == math.inf
        row0 = _decode_row(keys0)
        sq0 = _decode_squared(keys0)
        found0 = row0 >= int32(0) and (sq0 < cutoff or infinite)
        distances[query, uint32(lane)] = sq0 if found0 else math.inf
        indices[query, uint32(lane)] = ids[uint32(row0)] if found0 else -1
        slot1 = int32(lane + int32(WARP))
        row1 = _decode_row(keys1)
        sq1 = _decode_squared(keys1)
        found1 = slot1 < k32 and row1 >= int32(0) and (sq1 < cutoff or infinite)
        if slot1 < k32:
            distances[query, uint32(slot1)] = sq1 if found1 else math.inf
            indices[query, uint32(slot1)] = ids[uint32(row1)] if found1 else -1
        total = cuda.popc(_ballot(found0)) + cuda.popc(_ballot(found1))
        if lane == int32(0):
            counts[query] = total

    return search


@cache
def _warp_count_kernel(dimensions, dtype, scalar=False):
    """Return the warp radius-count kernel for one dimension and dtype."""
    element = from_dtype(dtype)
    is_scalar = bool(scalar)

    @cuda.jit(cache=True, lto=True)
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
        query = int64(cuda.blockIdx.x) * (THREADS // WARP) + (cuda.threadIdx.x >> 5)
        if query >= queries.shape[0]:
            return
        lane = int32(cuda.laneid)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii) if is_scalar else float32(radii[query])
        squared_radius = radius * radius
        total = _run_warp_walk(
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
            uint32(0),
            squared_radius,
            counts,
            dimensions,
            _WARP_COUNT,
        )
        if lane == int32(0):
            counts[query] = int32(total)

    return search


@cache
def _warp_fill_kernel(dimensions, dtype, layout="indices", scalar=False):
    """Return the warp radius-list kernel for one dimension, dtype and layout.

    ``layout`` is one of the keys of :data:`_FILL_LAYOUT_IDS`, as in
    :func:`~gputree._stack_search._fill_kernel`.
    """
    element = from_dtype(dtype)
    layout_id = _FILL_LAYOUT_IDS[layout]
    is_scalar = bool(scalar)

    @cuda.jit(cache=True, lto=True)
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
        query = int64(cuda.blockIdx.x) * (THREADS // WARP) + (cuda.threadIdx.x >> 5)
        n_queries = queries.shape[0]
        if query >= n_queries:
            return
        total = offsets[n_queries]
        if total < 0 or total > output.shape[0] or total >= int64(MAX_OFFSETS):
            return
        lane = int32(cuda.laneid)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii) if is_scalar else float32(radii[query])
        squared_radius = radius * radius
        _run_warp_fill_walk(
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
            int64(offsets[query]),
            squared_radius,
            output,
            distances,
            dimensions,
            layout_id,
        )

    return search
