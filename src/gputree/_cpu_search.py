"""Parallel cache-aware CPU searches over the box tree.

Implements exact ``k``-NN, radius count, and radius list searches (returning
flat CSR buffers for :class:`~gputree.Rows`) using ``@numba.njit(parallel=True)``.

Key design choices for CPU speed, memory efficiency, disk caching, and safety
-----------------------------------------------------------------------------
* **Zero per-query / in-``prange`` heap allocations**: per-thread traversal
  stacks and sort scratch are hoisted once before ``prange`` and indexed by
  :func:`numba.get_thread_id`.
* **Scalar-only ``@functools.cache`` kernel factories**: compile-time
  specialization across dimension (``2``, ``3``, ``6``, generic ``0``),
  ``k == 1`` vs general ``k``, radius scalar/array, sort order, and distance
  output eliminates dead branches and redundant IR with 100% warm disk-cache
  hit rates and zero ``NumbaWarning``.
* **In-place 1-pass radius compaction**: collects matches into a single flat
  buffer, compacts chunks in place when no chunk overflows, and shrinks the
  array via ``resize`` (``mremap`` on Linux) so peak RSS stays close to ``1.1x``
  output size instead of ``2.3x``.
* **AoS bounding boxes** (``boxes`` of shape ``(2 * leaves, 2, m)``): every
  node's ``lower`` and ``upper`` corners sit in one contiguous cache line.
* **Automatic serial fast path** for tiny batches (``< 64`` queries) or single
  thread, honoring ``numba.set_num_threads()``.
"""

import math
from functools import cache

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange, types
from numba.extending import overload

from ._box_tree import bucket_depth, leaf_depth, leaf_start
from ._cpu_build import _f32_bits, _u32_to_f32

_STACK_DEPTH = 32
# 512-byte per-thread stride eliminates Intel 128B spatial-prefetcher false sharing.
_STACK_STRIDE = 128
_KEY_PAD = 64
_F32_PAD = 128
_SERIAL_MAX_QUERIES = 64
_ONEPASS_MIN_QUERIES = 256
_ONEPASS_MAX_ESTIMATE = 48_000_000
_LOCAL_D2_CAP = 4096
_OFFSET_MAX = np.int64(9_223_372_036_854_775_807)

ORDER_NONE = 0
ORDER_INDEX = 1
ORDER_DISTANCE = 2

_EMPTY_MASK = np.empty(0, dtype=np.uint8)
_EMPTY_F32_1D = np.empty(0, dtype=np.float32)
_EMPTY_F32_2D = np.empty((1, 1), dtype=np.float32)
_NJIT_MAX_CHUNKS = 256


# Key packing & per-row sorting (internal uncached helpers) -------------------------


@njit(inline="always")
def _encode_key(squared, row):
    """Pack ``(float32 squared >= 0, int32 row)`` into a sortable ``int64`` key."""
    hi = np.int64(_f32_bits(np.float32(squared))) << np.int64(32)
    lo = np.int64(np.int32(row)) & np.int64(0xFFFFFFFF)
    return hi | lo


@njit(inline="always")
def _decode_squared(key):
    """Extract the ``float32`` squared distance from a packed key."""
    return _u32_to_f32(np.uint32(key >> np.int64(32)))


@njit(inline="always")
def _decode_row(key):
    """Extract the ``int32`` tree row (or ``-1``) from a packed key."""
    return np.int32(key & np.int64(0xFFFFFFFF))


@njit(inline="always")
def _sift_down_i64(keys, size, key):
    """Place ``key`` at the root of a max-heap of ``size`` int64 keys."""
    slot = np.int64(0)
    child = (slot << np.int64(1)) + np.int64(1)
    while child < size:
        child_key = keys[child]
        right = child + np.int64(1)
        if right < size:
            right_key = keys[right]
            if right_key > child_key:
                child = right
                child_key = right_key
        if child_key <= key:
            break
        keys[slot] = child_key
        slot = child
        child = (slot << np.int64(1)) + np.int64(1)
    keys[slot] = key


@njit(inline="always")
def _heapsort_i64(keys, k):
    """Sort a max-heap of ``k`` int64 keys in ascending order."""
    for end in range(k - 1, 0, -1):
        largest = keys[0]
        _sift_down_i64(keys, np.int64(end), keys[end])
        keys[end] = largest


@njit
def _sort_row_indices(out_ids, start, stop):
    """Sort ``out_ids[start:stop]`` ascending (insertion <= 32, heapsort > 32)."""
    length = stop - start
    if length <= 1:
        return
    if length <= 32:
        for i in range(start + 1, stop):
            val = out_ids[i]
            j = i - 1
            while j >= start and out_ids[j] > val:
                out_ids[j + 1] = out_ids[j]
                j -= 1
            out_ids[j + 1] = val
        return
    for root in range((length >> 1) - 1, -1, -1):
        slot = root
        val = out_ids[start + slot]
        child = (slot << 1) + 1
        while child < length:
            cval = out_ids[start + child]
            if child + 1 < length and out_ids[start + child + 1] > cval:
                child += 1
                cval = out_ids[start + child]
            if cval <= val:
                break
            out_ids[start + slot] = cval
            slot = child
            child = (slot << 1) + 1
        out_ids[start + slot] = val
    for end in range(length - 1, 0, -1):
        largest = out_ids[start]
        val = out_ids[start + end]
        out_ids[start + end] = largest
        slot = 0
        child = 1
        while child < end:
            cval = out_ids[start + child]
            if child + 1 < end and out_ids[start + child + 1] > cval:
                child += 1
                cval = out_ids[start + child]
            if cval <= val:
                break
            out_ids[start + slot] = cval
            slot = child
            child = (slot << 1) + 1
        out_ids[start + slot] = val


@njit
def _sort_row_by_index_with_dist(out_ids, out_d2, start, stop):
    """Sort ``(out_ids, out_d2)[start:stop]`` by ascending ``out_ids``."""
    length = stop - start
    if length <= 1:
        return
    if length <= 32:
        for i in range(start + 1, stop):
            vi = out_ids[i]
            vd = out_d2[i]
            j = i - 1
            while j >= start and out_ids[j] > vi:
                out_ids[j + 1] = out_ids[j]
                out_d2[j + 1] = out_d2[j]
                j -= 1
            out_ids[j + 1] = vi
            out_d2[j + 1] = vd
        return
    for root in range((length >> 1) - 1, -1, -1):
        slot = root
        vi = out_ids[start + slot]
        vd = out_d2[start + slot]
        child = (slot << 1) + 1
        while child < length:
            ci = out_ids[start + child]
            if child + 1 < length and out_ids[start + child + 1] > ci:
                child += 1
                ci = out_ids[start + child]
            if ci <= vi:
                break
            out_ids[start + slot] = ci
            out_d2[start + slot] = out_d2[start + child]
            slot = child
            child = (slot << 1) + 1
        out_ids[start + slot] = vi
        out_d2[start + slot] = vd
    for end in range(length - 1, 0, -1):
        li = out_ids[start]
        ld = out_d2[start]
        vi = out_ids[start + end]
        vd = out_d2[start + end]
        out_ids[start + end] = li
        out_d2[start + end] = ld
        slot = 0
        child = 1
        while child < end:
            ci = out_ids[start + child]
            if child + 1 < end and out_ids[start + child + 1] > ci:
                child += 1
                ci = out_ids[start + child]
            if ci <= vi:
                break
            out_ids[start + slot] = ci
            out_d2[start + slot] = out_d2[start + child]
            slot = child
            child = (slot << 1) + 1
        out_ids[start + slot] = vi
        out_d2[start + slot] = vd


@njit
def _sort_row_by_distance(out_ids, out_d2, start, stop):
    """Sort ``[start:stop)`` by ``(out_d2, out_ids)`` ascending."""
    length = stop - start
    if length <= 1:
        return
    if length <= 32:
        for i in range(start + 1, stop):
            vd = out_d2[i]
            vi = out_ids[i]
            j = i - 1
            while j >= start and (
                out_d2[j] > vd or (out_d2[j] == vd and out_ids[j] > vi)
            ):
                out_d2[j + 1] = out_d2[j]
                out_ids[j + 1] = out_ids[j]
                j -= 1
            out_d2[j + 1] = vd
            out_ids[j + 1] = vi
        return
    for root in range((length >> 1) - 1, -1, -1):
        slot = root
        vd = out_d2[start + slot]
        vi = out_ids[start + slot]
        child = (slot << 1) + 1
        while child < length:
            cd = out_d2[start + child]
            ci = out_ids[start + child]
            if child + 1 < length:
                rd = out_d2[start + child + 1]
                ri = out_ids[start + child + 1]
                if rd > cd or (rd == cd and ri > ci):
                    child += 1
                    cd = rd
                    ci = ri
            if cd < vd or (cd == vd and ci <= vi):
                break
            out_d2[start + slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        out_d2[start + slot] = vd
        out_ids[start + slot] = vi
    for end in range(length - 1, 0, -1):
        ld = out_d2[start]
        li = out_ids[start]
        vd = out_d2[start + end]
        vi = out_ids[start + end]
        out_d2[start + end] = ld
        out_ids[start + end] = li
        slot = 0
        child = 1
        while child < end:
            cd = out_d2[start + child]
            ci = out_ids[start + child]
            if child + 1 < end:
                rd = out_d2[start + child + 1]
                ri = out_ids[start + child + 1]
                if rd > cd or (rd == cd and ri > ci):
                    child += 1
                    cd = rd
                    ci = ri
            if cd < vd or (cd == vd and ci <= vi):
                break
            out_d2[start + slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        out_d2[start + slot] = vd
        out_ids[start + slot] = vi


@njit
def _sort_row_by_local_d2(out_ids, local_d2, start, n_row):
    """Sort ``out_ids[start:start+n_row]`` by ``(local_d2[i], out_ids[start+i])``."""
    if n_row <= 1:
        return
    if n_row <= 32:
        for i in range(1, n_row):
            vd = local_d2[i]
            vi = out_ids[start + i]
            j = i - 1
            while j >= 0 and (
                local_d2[j] > vd or (local_d2[j] == vd and out_ids[start + j] > vi)
            ):
                local_d2[j + 1] = local_d2[j]
                out_ids[start + j + 1] = out_ids[start + j]
                j -= 1
            local_d2[j + 1] = vd
            out_ids[start + j + 1] = vi
        return
    for root in range((n_row >> 1) - 1, -1, -1):
        slot = root
        vd = local_d2[slot]
        vi = out_ids[start + slot]
        child = (slot << 1) + 1
        while child < n_row:
            cd = local_d2[child]
            ci = out_ids[start + child]
            if child + 1 < n_row:
                rd = local_d2[child + 1]
                ri = out_ids[start + child + 1]
                if rd > cd or (rd == cd and ri > ci):
                    child += 1
                    cd = rd
                    ci = ri
            if cd < vd or (cd == vd and ci <= vi):
                break
            local_d2[slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        local_d2[slot] = vd
        out_ids[start + slot] = vi
    for end in range(n_row - 1, 0, -1):
        ld = local_d2[0]
        li = out_ids[start]
        vd = local_d2[end]
        vi = out_ids[start + end]
        local_d2[end] = ld
        out_ids[start + end] = li
        slot = 0
        child = 1
        while child < end:
            cd = local_d2[child]
            ci = out_ids[start + child]
            if child + 1 < end:
                rd = local_d2[child + 1]
                ri = out_ids[start + child + 1]
                if rd > cd or (rd == cd and ri > ci):
                    child += 1
                    cd = rd
                    ci = ri
            if cd < vd or (cd == vd and ci <= vi):
                break
            local_d2[slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        local_d2[slot] = vd
        out_ids[start + slot] = vi


# Module-level literal-dispatched geometry helpers ----------------------------------


def _load_q(queries, q, dim_tag):
    """Load query ``q`` into register tuple (2D/3D/6D) or sentinel (generic)."""
    raise NotImplementedError


def _get_coord(qp, queries, q, ax, dim_tag):
    """Read coordinate ``ax`` of query ``q``."""
    raise NotImplementedError


def _point_d2(points, row, qp, queries, q, m, dim_tag):
    """Squared float32 Euclidean distance from ``points[row]`` to query ``q``."""
    raise NotImplementedError


def _box_min_d2(boxes, node, qp, queries, q, m, dim_tag):
    """Squared float32 distance from query ``q`` to closest point of box ``node``."""
    raise NotImplementedError


def _box_max_d2(boxes, node, qp, queries, q, m, dim_tag):
    """Squared float32 distance from query ``q`` to farthest corner of box ``node``."""
    raise NotImplementedError


def _use_bmax(dim_tag):
    """Whether ``box_max_d2 <= r**2`` subtree short-circuit is enabled."""
    raise NotImplementedError


@overload(_load_q, prefer_literal=True)
def _ol_load_q(queries, q, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:
        return lambda queries, q, dim_tag: (
            queries[q, 0],
            queries[q, 1],
            queries[q, 2],
        )
    if d == 2:
        return lambda queries, q, dim_tag: (queries[q, 0], queries[q, 1])
    if d == 6:
        return lambda queries, q, dim_tag: (
            queries[q, 0],
            queries[q, 1],
            queries[q, 2],
            queries[q, 3],
            queries[q, 4],
            queries[q, 5],
        )
    return lambda queries, q, dim_tag: np.int32(0)


@overload(_get_coord, prefer_literal=True)
def _ol_get_coord(qp, queries, q, ax, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(qp, queries, q, ax, dim_tag):
            if ax == 0:
                return qp[0]
            if ax == 1:
                return qp[1]
            return qp[2]

        return impl3
    if d == 2:
        return lambda qp, queries, q, ax, dim_tag: qp[0] if ax == 0 else qp[1]
    if d == 6:

        def impl6(qp, queries, q, ax, dim_tag):
            if ax == 0:
                return qp[0]
            if ax == 1:
                return qp[1]
            if ax == 2:
                return qp[2]
            if ax == 3:
                return qp[3]
            if ax == 4:
                return qp[4]
            return qp[5]

        return impl6
    return lambda qp, queries, q, ax, dim_tag: queries[q, ax]


@overload(_point_d2, prefer_literal=True)
def _ol_point_d2(points, row, qp, queries, q, m, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(points, row, qp, queries, q, m, dim_tag):
            d0 = points[row, 0] - qp[0]
            d1 = points[row, 1] - qp[1]
            d2 = points[row, 2] - qp[2]
            return d0 * d0 + d1 * d1 + d2 * d2

        return impl3
    if d == 2:

        def impl2(points, row, qp, queries, q, m, dim_tag):
            d0 = points[row, 0] - qp[0]
            d1 = points[row, 1] - qp[1]
            return d0 * d0 + d1 * d1

        return impl2
    if d == 6:

        def impl6(points, row, qp, queries, q, m, dim_tag):
            d0 = points[row, 0] - qp[0]
            d1 = points[row, 1] - qp[1]
            d2 = points[row, 2] - qp[2]
            d3 = points[row, 3] - qp[3]
            d4 = points[row, 4] - qp[4]
            d5 = points[row, 5] - qp[5]
            return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5

        return impl6

    def implg(points, row, qp, queries, q, m, dim_tag):
        total = np.float32(0.0)
        for ax in range(m):
            diff = points[row, ax] - queries[q, ax]
            total = np.float32(total + diff * diff)
        return total

    return implg


@overload(_box_min_d2, prefer_literal=True)
def _ol_box_min_d2(boxes, node, qp, queries, q, m, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(boxes, node, qp, queries, q, m, dim_tag):
            z = np.float32(0.0)
            g0 = max(z, max(boxes[node, 0, 0] - qp[0], qp[0] - boxes[node, 1, 0]))
            g1 = max(z, max(boxes[node, 0, 1] - qp[1], qp[1] - boxes[node, 1, 1]))
            g2 = max(z, max(boxes[node, 0, 2] - qp[2], qp[2] - boxes[node, 1, 2]))
            return g0 * g0 + g1 * g1 + g2 * g2

        return impl3
    if d == 2:

        def impl2(boxes, node, qp, queries, q, m, dim_tag):
            z = np.float32(0.0)
            g0 = max(z, max(boxes[node, 0, 0] - qp[0], qp[0] - boxes[node, 1, 0]))
            g1 = max(z, max(boxes[node, 0, 1] - qp[1], qp[1] - boxes[node, 1, 1]))
            return g0 * g0 + g1 * g1

        return impl2
    if d == 6:

        def impl6(boxes, node, qp, queries, q, m, dim_tag):
            z = np.float32(0.0)
            g0 = max(z, max(boxes[node, 0, 0] - qp[0], qp[0] - boxes[node, 1, 0]))
            g1 = max(z, max(boxes[node, 0, 1] - qp[1], qp[1] - boxes[node, 1, 1]))
            g2 = max(z, max(boxes[node, 0, 2] - qp[2], qp[2] - boxes[node, 1, 2]))
            g3 = max(z, max(boxes[node, 0, 3] - qp[3], qp[3] - boxes[node, 1, 3]))
            g4 = max(z, max(boxes[node, 0, 4] - qp[4], qp[4] - boxes[node, 1, 4]))
            g5 = max(z, max(boxes[node, 0, 5] - qp[5], qp[5] - boxes[node, 1, 5]))
            return g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5

        return impl6

    def implg(boxes, node, qp, queries, q, m, dim_tag):
        total = np.float32(0.0)
        z = np.float32(0.0)
        for ax in range(m):
            qd = queries[q, ax]
            lo = boxes[node, 0, ax] - qd
            hi = qd - boxes[node, 1, ax]
            gap = lo if lo > hi else hi
            if gap > z:
                total = np.float32(total + gap * gap)
        return total

    return implg


@overload(_box_max_d2, prefer_literal=True)
def _ol_box_max_d2(boxes, node, qp, queries, q, m, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(boxes, node, qp, queries, q, m, dim_tag):
            f0 = max(abs(boxes[node, 0, 0] - qp[0]), abs(qp[0] - boxes[node, 1, 0]))
            f1 = max(abs(boxes[node, 0, 1] - qp[1]), abs(qp[1] - boxes[node, 1, 1]))
            f2 = max(abs(boxes[node, 0, 2] - qp[2]), abs(qp[2] - boxes[node, 1, 2]))
            return f0 * f0 + f1 * f1 + f2 * f2

        return impl3
    if d == 2:

        def impl2(boxes, node, qp, queries, q, m, dim_tag):
            f0 = max(abs(boxes[node, 0, 0] - qp[0]), abs(qp[0] - boxes[node, 1, 0]))
            f1 = max(abs(boxes[node, 0, 1] - qp[1]), abs(qp[1] - boxes[node, 1, 1]))
            return f0 * f0 + f1 * f1

        return impl2
    return lambda boxes, node, qp, queries, q, m, dim_tag: np.float32(math.inf)


@overload(_use_bmax, prefer_literal=True)
def _ol_use_bmax(dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d in (2, 3):
        return lambda dim_tag: True
    return lambda dim_tag: False


# Module-level single-query traversals (uncached; zero internal allocations) --------


@njit(inline="always")
def _closest_one(
    queries,
    q,
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    n,
    m,
    boxed,
    buckets,
    bdepth,
    bound,
    stack_node,
    stack_dist,
    out_dist,
    out_idx,
    out_cnt,
    dim_tag,
):
    """Answer ``k == 1`` nearest neighbor for query ``q``."""
    cutoff = np.float32(bound) * np.float32(bound)
    is_inf = bound == math.inf
    best_d2 = cutoff
    best_row = np.int32(-1)
    if n <= 0 or (not is_inf and cutoff <= np.float32(0.0)):
        out_dist[q, 0] = np.float32(math.inf)
        out_idx[q, 0] = np.int32(-1)
        out_cnt[q] = np.int32(0)
        return

    qp = _load_q(queries, q, dim_tag)
    stack_node[0] = np.int32(1)
    stack_dist[0] = np.float32(0.0)
    top = 1
    while top > 0:
        top -= 1
        if stack_dist[top] > best_d2 or (
            not is_inf and stack_dist[top] == best_d2 and best_row < 0
        ):
            continue
        node = stack_node[top]
        while node < buckets:
            ax = split_axes[node]
            sv = split_values[node]
            qv = _get_coord(qp, queries, q, ax, dim_tag)
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            if far < boxed:
                fd2 = _box_min_d2(boxes, far, qp, queries, q, m, dim_tag)
            else:
                off = qv - sv
                fd2 = off * off
            if (fd2 < best_d2 or (is_inf and fd2 == best_d2)) and top < _STACK_DEPTH:
                stack_node[top] = far
                stack_dist[top] = fd2
                top += 1
            if near < boxed and not (is_inf and best_row < 0):
                nd2 = _box_min_d2(boxes, near, qp, queries, q, m, dim_tag)
                if nd2 > best_d2 or (not is_inf and nd2 == best_d2):
                    node = np.int32(-1)
                    break
            node = near
        if node < 0:
            continue
        leaf = np.int64(node - buckets)
        start = leaf_start(leaf, n, bdepth)
        stop = leaf_start(leaf + np.int64(1), n, bdepth)
        for row in range(start, stop):
            d2 = _point_d2(points, row, qp, queries, q, m, dim_tag)
            if not is_inf and d2 >= cutoff:
                continue
            if d2 < best_d2 or (d2 == best_d2 and (best_row < 0 or row < best_row)):
                best_d2 = d2
                best_row = np.int32(row)

    if best_row >= 0:
        out_dist[q, 0] = best_d2
        out_idx[q, 0] = ids[best_row]
        out_cnt[q] = np.int32(1)
    else:
        out_dist[q, 0] = np.float32(math.inf)
        out_idx[q, 0] = np.int32(-1)
        out_cnt[q] = np.int32(0)


@njit(inline="always")
def _knn_one(
    queries,
    q,
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    n,
    m,
    boxed,
    buckets,
    bdepth,
    k,
    bound,
    sort_rows,
    stack_node,
    stack_dist,
    keys,
    out_dist,
    out_idx,
    out_cnt,
    dim_tag,
):
    """Answer general ``k >= 1`` nearest neighbors for query ``q``."""
    cutoff = np.float32(bound) * np.float32(bound)
    is_inf = bound == math.inf
    if n <= 0 or (not is_inf and cutoff <= np.float32(0.0)):
        for slot in range(k):
            out_dist[q, slot] = np.float32(math.inf)
            out_idx[q, slot] = np.int32(-1)
        out_cnt[q] = np.int32(0)
        return

    qp = _load_q(queries, q, dim_tag)
    empty = _encode_key(cutoff, np.int32(-1))
    for slot in range(k):
        keys[slot] = empty
    cull = cutoff
    k64 = np.int64(k)

    stack_node[0] = np.int32(1)
    stack_dist[0] = np.float32(0.0)
    top = 1
    while top > 0:
        top -= 1
        if stack_dist[top] > cull or (
            not is_inf and stack_dist[top] == cutoff and _decode_row(keys[0]) < 0
        ):
            continue
        node = stack_node[top]
        while node < buckets:
            ax = split_axes[node]
            sv = split_values[node]
            qv = _get_coord(qp, queries, q, ax, dim_tag)
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            if far < boxed:
                fd2 = _box_min_d2(boxes, far, qp, queries, q, m, dim_tag)
            else:
                off = qv - sv
                fd2 = off * off
            if (
                fd2 < cull or (fd2 == cull and (is_inf or fd2 < cutoff))
            ) and top < _STACK_DEPTH:
                stack_node[top] = far
                stack_dist[top] = fd2
                top += 1
            if near < boxed:
                nd2 = _box_min_d2(boxes, near, qp, queries, q, m, dim_tag)
                if nd2 > cull or (not is_inf and nd2 >= cutoff):
                    node = np.int32(-1)
                    break
            node = near
        if node < 0:
            continue
        leaf = np.int64(node - buckets)
        start = leaf_start(leaf, n, bdepth)
        stop = leaf_start(leaf + np.int64(1), n, bdepth)
        for row in range(start, stop):
            d2 = _point_d2(points, row, qp, queries, q, m, dim_tag)
            if d2 > cull or (not is_inf and d2 >= cutoff):
                continue
            key = _encode_key(d2, np.int32(row))
            if key < keys[0]:
                _sift_down_i64(keys, k64, key)
                cull = _decode_squared(keys[0])

    if sort_rows:
        _heapsort_i64(keys, k)

    found = np.int32(0)
    for slot in range(k):
        key = keys[slot]
        r_idx = _decode_row(key)
        if r_idx >= 0:
            out_dist[q, slot] = _decode_squared(key)
            out_idx[q, slot] = ids[r_idx]
            found += np.int32(1)
        else:
            out_dist[q, slot] = np.float32(math.inf)
            out_idx[q, slot] = np.int32(-1)
    out_cnt[q] = found


@njit(inline="always")
def _count_one(
    queries,
    q,
    points,
    boxes,
    split_axes,
    split_values,
    n,
    m,
    boxed,
    buckets,
    bdepth,
    ldepth,
    radius,
    stack_node,
    stack_level,
    dim_tag,
):
    """Count matches within ``radius`` for query ``q``."""
    if n <= 0 or not (radius >= np.float32(0.0)):
        return np.int32(0)
    r2 = np.float32(radius) * np.float32(radius)
    qp = _load_q(queries, q, dim_tag)
    if _box_min_d2(boxes, np.int32(1), qp, queries, q, m, dim_tag) > r2:
        return np.int32(0)
    found = np.int32(0)
    bmax_min = boxed >> np.int32(4)

    stack_node[0] = np.int32(1)
    stack_level[0] = np.int32(0)
    top = 1
    while top > 0:
        top -= 1
        node = stack_node[top]
        level = stack_level[top]
        while node > 0:
            if (
                _use_bmax(dim_tag)
                and node < boxed
                and (node == np.int32(1) or node >= bmax_min)
                and _box_max_d2(boxes, node, qp, queries, q, m, dim_tag) <= r2
            ):
                first_leaf = np.int64(node - (np.int32(1) << level)) << np.int64(
                    ldepth - level
                )
                span_leaves = np.int64(1) << np.int64(ldepth - level)
                s0 = leaf_start(first_leaf, n, ldepth)
                s1 = leaf_start(first_leaf + span_leaves, n, ldepth)
                found += np.int32(s1 - s0)
                break
            if node >= buckets:
                leaf = np.int64(node - buckets)
                start = leaf_start(leaf, n, bdepth)
                stop = leaf_start(leaf + np.int64(1), n, bdepth)
                for row in range(start, stop):
                    if _point_d2(points, row, qp, queries, q, m, dim_tag) <= r2:
                        found += np.int32(1)
                break
            ax = split_axes[node]
            sv = split_values[node]
            qv = _get_coord(qp, queries, q, ax, dim_tag)
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            next_level = level + np.int32(1)
            if far < boxed:
                if (
                    _box_min_d2(boxes, far, qp, queries, q, m, dim_tag) <= r2
                    and top < _STACK_DEPTH
                ):
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            else:
                off = qv - sv
                if off * off <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            if (
                near < boxed
                and _box_min_d2(boxes, near, qp, queries, q, m, dim_tag) > r2
            ):
                break
            node = near
            level = next_level
    return found


@njit(inline="always")
def _fill_one(
    queries,
    q,
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    n,
    m,
    boxed,
    buckets,
    bdepth,
    ldepth,
    radius,
    start_out,
    stop_out,
    stack_node,
    stack_level,
    local_d2,
    out_ids,
    out_d2,
    write_d2,
    order,
    dim_tag,
):
    """Write radius matches of query ``q`` into ``[start_out, stop_out)`` and sort."""
    if start_out >= stop_out or n <= 0 or not (radius >= np.float32(0.0)):
        return
    r2 = np.float32(radius) * np.float32(radius)
    qp = _load_q(queries, q, dim_tag)
    if _box_min_d2(boxes, np.int32(1), qp, queries, q, m, dim_tag) > r2:
        return
    cursor = start_out
    need_d2 = write_d2 or order == ORDER_DISTANCE
    need_local = not write_d2 and order == ORDER_DISTANCE
    bmax_min = boxed >> np.int32(4)

    stack_node[0] = np.int32(1)
    stack_level[0] = np.int32(0)
    top = 1
    while top > 0:
        top -= 1
        node = stack_node[top]
        level = stack_level[top]
        while node > 0:
            if (
                _use_bmax(dim_tag)
                and node < boxed
                and (node == np.int32(1) or node >= bmax_min)
                and _box_max_d2(boxes, node, qp, queries, q, m, dim_tag) <= r2
            ):
                first_leaf = np.int64(node - (np.int32(1) << level)) << np.int64(
                    ldepth - level
                )
                span_leaves = np.int64(1) << np.int64(ldepth - level)
                s0 = leaf_start(first_leaf, n, ldepth)
                s1 = leaf_start(first_leaf + span_leaves, n, ldepth)
                if not need_d2:
                    for row in range(s0, s1):
                        if cursor < stop_out:
                            out_ids[cursor] = ids[row]
                            cursor += 1
                elif write_d2:
                    for row in range(s0, s1):
                        if cursor < stop_out:
                            out_ids[cursor] = ids[row]
                            out_d2[cursor] = _point_d2(
                                points, row, qp, queries, q, m, dim_tag
                            )
                            cursor += 1
                else:
                    for row in range(s0, s1):
                        if cursor < stop_out:
                            out_ids[cursor] = ids[row]
                            local_d2[cursor - start_out] = _point_d2(
                                points, row, qp, queries, q, m, dim_tag
                            )
                            cursor += 1
                break
            if node >= buckets:
                leaf = np.int64(node - buckets)
                s0 = leaf_start(leaf, n, bdepth)
                s1 = leaf_start(leaf + np.int64(1), n, bdepth)
                for row in range(s0, s1):
                    d2 = _point_d2(points, row, qp, queries, q, m, dim_tag)
                    if d2 <= r2 and cursor < stop_out:
                        out_ids[cursor] = ids[row]
                        if write_d2:
                            out_d2[cursor] = d2
                        elif need_local:
                            local_d2[cursor - start_out] = d2
                        cursor += 1
                break
            ax = split_axes[node]
            sv = split_values[node]
            qv = _get_coord(qp, queries, q, ax, dim_tag)
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            next_level = level + np.int32(1)
            if far < boxed:
                if (
                    _box_min_d2(boxes, far, qp, queries, q, m, dim_tag) <= r2
                    and top < _STACK_DEPTH
                ):
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            else:
                off = qv - sv
                if off * off <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            if (
                near < boxed
                and _box_min_d2(boxes, near, qp, queries, q, m, dim_tag) > r2
            ):
                break
            node = near
            level = next_level

    if order == ORDER_INDEX:
        if write_d2:
            _sort_row_by_index_with_dist(out_ids, out_d2, start_out, cursor)
        else:
            _sort_row_indices(out_ids, start_out, cursor)
    elif order == ORDER_DISTANCE:
        if write_d2:
            _sort_row_by_distance(out_ids, out_d2, start_out, cursor)
        else:
            _sort_row_by_local_d2(out_ids, local_d2, start_out, cursor - start_out)


@njit(inline="always")
def _collect_one(
    queries,
    q,
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    n,
    m,
    boxed,
    buckets,
    bdepth,
    ldepth,
    radius,
    pos,
    cap,
    stack_node,
    stack_level,
    local_d2,
    buf_ids,
    buf_d2,
    write_d2,
    order,
    dim_tag,
):
    """Single-pass count + collect for query ``q`` into 1-D chunk scratch."""
    if n <= 0 or not (radius >= np.float32(0.0)):
        return np.int32(0), pos, False
    r2 = np.float32(radius) * np.float32(radius)
    qp = _load_q(queries, q, dim_tag)
    if _box_min_d2(boxes, np.int32(1), qp, queries, q, m, dim_tag) > r2:
        return np.int32(0), pos, False

    q_start = pos
    found = np.int32(0)
    ovf = False
    need_d2 = write_d2 or order == ORDER_DISTANCE
    need_local = not write_d2 and order == ORDER_DISTANCE
    bmax_min = boxed >> np.int32(4)

    stack_node[0] = np.int32(1)
    stack_level[0] = np.int32(0)
    top = 1
    while top > 0:
        top -= 1
        node = stack_node[top]
        level = stack_level[top]
        while node > 0:
            if (
                _use_bmax(dim_tag)
                and node < boxed
                and (node == np.int32(1) or node >= bmax_min)
                and _box_max_d2(boxes, node, qp, queries, q, m, dim_tag) <= r2
            ):
                first_leaf = np.int64(node - (np.int32(1) << level)) << np.int64(
                    ldepth - level
                )
                span_leaves = np.int64(1) << np.int64(ldepth - level)
                s0 = leaf_start(first_leaf, n, ldepth)
                s1 = leaf_start(first_leaf + span_leaves, n, ldepth)
                sub_cnt = np.int64(s1 - s0)
                prev_found = found
                found += np.int32(sub_cnt)
                if not ovf:
                    if pos + sub_cnt <= cap and (
                        not need_local or found <= _LOCAL_D2_CAP
                    ):
                        if not need_d2:
                            for row in range(s0, s1):
                                buf_ids[pos] = ids[row]
                                pos += 1
                        elif write_d2:
                            for row in range(s0, s1):
                                buf_ids[pos] = ids[row]
                                buf_d2[pos] = _point_d2(
                                    points, row, qp, queries, q, m, dim_tag
                                )
                                pos += 1
                        else:
                            li = np.int64(prev_found)
                            for row in range(s0, s1):
                                buf_ids[pos] = ids[row]
                                local_d2[li] = _point_d2(
                                    points, row, qp, queries, q, m, dim_tag
                                )
                                pos += 1
                                li += 1
                    else:
                        ovf = True
                break
            if node >= buckets:
                leaf = np.int64(node - buckets)
                s0 = leaf_start(leaf, n, bdepth)
                s1 = leaf_start(leaf + np.int64(1), n, bdepth)
                for row in range(s0, s1):
                    d2 = _point_d2(points, row, qp, queries, q, m, dim_tag)
                    if d2 <= r2:
                        found += np.int32(1)
                        if not ovf:
                            if pos < cap and (not need_local or found <= _LOCAL_D2_CAP):
                                buf_ids[pos] = ids[row]
                                if write_d2:
                                    buf_d2[pos] = d2
                                elif need_local:
                                    local_d2[found - 1] = d2
                                pos += 1
                            else:
                                ovf = True
                break
            ax = split_axes[node]
            sv = split_values[node]
            qv = _get_coord(qp, queries, q, ax, dim_tag)
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            next_level = level + np.int32(1)
            if far < boxed:
                if (
                    _box_min_d2(boxes, far, qp, queries, q, m, dim_tag) <= r2
                    and top < _STACK_DEPTH
                ):
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            else:
                off = qv - sv
                if off * off <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            if (
                near < boxed
                and _box_min_d2(boxes, near, qp, queries, q, m, dim_tag) > r2
            ):
                break
            node = near
            level = next_level

    if not ovf and found > 1:
        if order == ORDER_INDEX:
            if write_d2:
                _sort_row_by_index_with_dist(buf_ids, buf_d2, q_start, pos)
            else:
                _sort_row_indices(buf_ids, q_start, pos)
        elif order == ORDER_DISTANCE:
            if write_d2:
                _sort_row_by_distance(buf_ids, buf_d2, q_start, pos)
            else:
                _sort_row_by_local_d2(buf_ids, local_d2, q_start, pos - q_start)

    return found, pos, ovf


# Compaction & prefix-sum utilities -------------------------------------------------


@njit(cache=True)
def _prefix_sum_offsets(counts):
    """Compute exclusive int64 ``offsets`` of length ``len(counts) + 1`` and total."""
    n = counts.shape[0]
    offsets = np.empty(n + 1, dtype=np.int64)
    total = np.int64(0)
    offsets[0] = np.int64(0)
    for i in range(n):
        c = np.int64(counts[i])
        if _OFFSET_MAX - total <= c:
            return offsets, np.int64(-1)
        total += c
        offsets[i + 1] = total
    return offsets, total


@njit(cache=True)
def _any_overflow(overflow):
    """Return True if any chunk overflowed its optimistic 1-pass buffer."""
    for i in range(overflow.shape[0]):  # noqa: SIM110
        if overflow[i] != np.uint8(0):
            return True
    return False


@njit(cache=True)
def _compact_inplace(nc, n_q, cap, offsets, buf_ids, buf_d2, write_d2):
    """Compact non-overflowed 1-pass chunks left-to-right in place."""
    cap64 = np.int64(cap)
    for c in range(1, nc):
        q0 = (c * n_q) // nc
        q1 = ((c + 1) * n_q) // nc
        dst = offsets[q0]
        length = offsets[q1] - dst
        src = np.int64(c) * cap64
        if length <= 0 or dst == src:
            continue
        buf_ids[dst : dst + length] = buf_ids[src : src + length]
        if write_d2:
            buf_d2[dst : dst + length] = buf_d2[src : src + length]


@njit(parallel=True, cache=True)
def _compact_chunks_par(
    nc, n_q, offsets, overflow, buf_ids, buf_d2, out_ids, out_d2, write_d2
):
    """Copy non-overflowed chunks from ``buf_*`` into contiguous ``out_*``."""
    for c in prange(nc):
        if overflow[c] != np.uint8(0):
            continue
        q0 = (c * n_q) // nc
        q1 = ((c + 1) * n_q) // nc
        dst = offsets[q0]
        length = offsets[q1] - dst
        if write_d2:
            for i in range(length):
                out_ids[dst + i] = buf_ids[c, i]
                out_d2[dst + i] = buf_d2[c, i]
        else:
            for i in range(length):
                out_ids[dst + i] = buf_ids[c, i]


@njit(cache=True)
def _compact_chunks_ser(
    nc, n_q, offsets, overflow, buf_ids, buf_d2, out_ids, out_d2, write_d2
):
    """Serial copy of non-overflowed chunks from ``buf_*`` into ``out_*``."""
    for c in range(nc):
        if overflow[c] != np.uint8(0):
            continue
        q0 = (c * n_q) // nc
        q1 = ((c + 1) * n_q) // nc
        dst = offsets[q0]
        length = offsets[q1] - dst
        if write_d2:
            for i in range(length):
                out_ids[dst + i] = buf_ids[c, i]
                out_d2[dst + i] = buf_d2[c, i]
        else:
            for i in range(length):
                out_ids[dst + i] = buf_ids[c, i]


@njit(cache=True)
def _max_row_len(offsets):
    """Return the maximum CSR row length across ``offsets``."""
    n_q = offsets.shape[0] - 1
    best = np.int64(1)
    for q in range(n_q):
        ln = offsets[q + 1] - offsets[q]
        if ln > best:
            best = ln
    return best


# Scalar-only @functools.cache factories (zero closures on @njit -> 100% cache hit) -


@cache
def _make_knn_runner(dim_tag: int, is_k1: bool, sort_rows: bool, parallel: bool):
    """Return cached k-NN kernel specialized on scalar compile-time flags."""
    if parallel:
        if is_k1:

            @njit(parallel=True, cache=True)
            def _run_par_k1(
                queries, points, ids, boxes, sa, sv, k, bound, nc, n_threads
            ):
                n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
                ld, bd = leaf_depth(n), bucket_depth(n)
                boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
                out_dist = np.empty((n_q, 1), dtype=np.float32)
                out_idx = np.empty((n_q, 1), dtype=np.int32)
                out_cnt = np.empty(n_q, dtype=np.int32)
                s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
                s_dists = np.empty((n_threads, _STACK_STRIDE), dtype=np.float32)
                for c in prange(nc):
                    tid = get_thread_id()
                    q0 = (c * n_q) // nc
                    q1 = ((c + 1) * n_q) // nc
                    sn = s_nodes[tid]
                    sd = s_dists[tid]
                    for q in range(q0, q1):
                        _closest_one(
                            queries,
                            q,
                            points,
                            ids,
                            boxes,
                            sa,
                            sv,
                            n,
                            m,
                            boxed,
                            buckets,
                            bd,
                            bound,
                            sn,
                            sd,
                            out_dist,
                            out_idx,
                            out_cnt,
                            dim_tag,
                        )
                return out_dist, out_idx, out_cnt

            return _run_par_k1

        @njit(parallel=True, cache=True)
        def _run_par(queries, points, ids, boxes, sa, sv, k, bound, nc, n_threads):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            out_dist = np.empty((n_q, k), dtype=np.float32)
            out_idx = np.empty((n_q, k), dtype=np.int32)
            out_cnt = np.empty(n_q, dtype=np.int32)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_dists = np.empty((n_threads, _STACK_STRIDE), dtype=np.float32)
            t_keys = np.empty((n_threads, k + _KEY_PAD), dtype=np.int64)
            for c in prange(nc):
                tid = get_thread_id()
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[tid]
                sd = s_dists[tid]
                tk = t_keys[tid]
                for q in range(q0, q1):
                    _knn_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        k,
                        bound,
                        sort_rows,
                        sn,
                        sd,
                        tk,
                        out_dist,
                        out_idx,
                        out_cnt,
                        dim_tag,
                    )
            return out_dist, out_idx, out_cnt

        return _run_par

    @njit(cache=True)
    def _run_ser(queries, points, ids, boxes, sa, sv, k, bound, nc, n_threads):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        out_dist = np.empty((n_q, k), dtype=np.float32)
        out_idx = np.empty((n_q, k), dtype=np.int32)
        out_cnt = np.empty(n_q, dtype=np.int32)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sd = np.empty(_STACK_DEPTH, dtype=np.float32)
        if is_k1:
            for q in range(n_q):
                _closest_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    bound,
                    sn,
                    sd,
                    out_dist,
                    out_idx,
                    out_cnt,
                    dim_tag,
                )
        else:
            tk = np.empty(k, dtype=np.int64)
            for q in range(n_q):
                _knn_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    k,
                    bound,
                    sort_rows,
                    sn,
                    sd,
                    tk,
                    out_dist,
                    out_idx,
                    out_cnt,
                    dim_tag,
                )
        return out_dist, out_idx, out_cnt

    return _run_ser


@cache
def _make_count_runner(dim_tag: int, is_scalar: bool, parallel: bool):
    """Return cached radius-count kernel specialized on scalar compile-time flags."""
    if parallel:

        @njit(parallel=True, cache=True)
        def _run_par(queries, points, boxes, sa, sv, radii, nc, n_threads):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            counts = np.empty(n_q, dtype=np.int32)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            for c in prange(nc):
                tid = get_thread_id()
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                for q in range(q0, q1):
                    rq = r32 if is_scalar else radii[q]
                    counts[q] = _count_one(
                        queries,
                        q,
                        points,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        rq,
                        sn,
                        sl,
                        dim_tag,
                    )
            return counts

        return _run_par

    @njit(cache=True)
    def _run_ser(queries, points, boxes, sa, sv, radii, nc, n_threads):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        counts = np.empty(n_q, dtype=np.int32)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        for q in range(n_q):
            rq = r32 if is_scalar else radii[q]
            counts[q] = _count_one(
                queries,
                q,
                points,
                boxes,
                sa,
                sv,
                n,
                m,
                boxed,
                buckets,
                bd,
                ld,
                rq,
                sn,
                sl,
                dim_tag,
            )
        return counts

    return _run_ser


@cache
def _make_fill_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool, parallel: bool
):
    """Return cached radius-fill kernel specialized on compile-time flags."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    if parallel:

        @njit(parallel=True, cache=True)
        def _run_par(
            queries,
            points,
            ids,
            boxes,
            sa,
            sv,
            radii,
            offsets,
            out_ids,
            out_d2,
            nc,
            n_threads,
            mask,
            max_row,
        ):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            has_mask = mask.shape[0] > 0
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            t_local = np.empty(
                (n_threads, max_row + _F32_PAD if need_local else _F32_PAD),
                dtype=np.float32,
            )
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            for c in prange(nc):
                if has_mask and mask[c] == np.uint8(0):
                    continue
                tid = get_thread_id()
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                ld2 = t_local[tid]
                for q in range(q0, q1):
                    s0 = offsets[q]
                    s1 = offsets[q + 1]
                    if s0 < s1:
                        rq = r32 if is_scalar else radii[q]
                        _fill_one(
                            queries,
                            q,
                            points,
                            ids,
                            boxes,
                            sa,
                            sv,
                            n,
                            m,
                            boxed,
                            buckets,
                            bd,
                            ld,
                            rq,
                            s0,
                            s1,
                            sn,
                            sl,
                            ld2,
                            out_ids,
                            out_d2,
                            write_d2,
                            order,
                            dim_tag,
                        )

        return _run_par

    @njit(cache=True)
    def _run_ser(
        queries,
        points,
        ids,
        boxes,
        sa,
        sv,
        radii,
        offsets,
        out_ids,
        out_d2,
        nc,
        n_threads,
        mask,
        max_row,
    ):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        has_mask = mask.shape[0] > 0
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        ld2 = np.empty(max_row if need_local else 1, dtype=np.float32)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        for c in range(nc):
            if has_mask and mask[c] == np.uint8(0):
                continue
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            for q in range(q0, q1):
                s0 = offsets[q]
                s1 = offsets[q + 1]
                if s0 < s1:
                    rq = r32 if is_scalar else radii[q]
                    _fill_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        rq,
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        order,
                        dim_tag,
                    )

    return _run_ser


@cache
def _make_collect_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool, parallel: bool
):
    """Return cached 1-pass radius collector specialized on compile-time flags."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    ld_cap = _LOCAL_D2_CAP if need_local else 1
    if parallel:

        @njit(parallel=True, cache=True)
        def _run_par(
            queries,
            points,
            ids,
            boxes,
            sa,
            sv,
            radii,
            counts,
            buf_ids,
            buf_d2,
            nc,
            n_threads,
        ):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            cap = np.int64(buf_ids.shape[1])
            overflow = np.zeros(nc, dtype=np.uint8)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            t_local = np.empty(
                (n_threads, ld_cap + _F32_PAD if need_local else _F32_PAD),
                dtype=np.float32,
            )
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            for c in prange(nc):
                tid = get_thread_id()
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                ld2 = t_local[tid]
                b_ids = buf_ids[c]
                b_d2 = buf_d2[np.int64(c) if write_d2 else np.int64(0)]
                pos = np.int64(0)
                ovf = False
                for q in range(q0, q1):
                    rq = r32 if is_scalar else radii[q]
                    if ovf:
                        counts[q] = _count_one(
                            queries,
                            q,
                            points,
                            boxes,
                            sa,
                            sv,
                            n,
                            m,
                            boxed,
                            buckets,
                            bd,
                            ld,
                            rq,
                            sn,
                            sl,
                            dim_tag,
                        )
                    else:
                        found, pos, ovf = _collect_one(
                            queries,
                            q,
                            points,
                            ids,
                            boxes,
                            sa,
                            sv,
                            n,
                            m,
                            boxed,
                            buckets,
                            bd,
                            ld,
                            rq,
                            pos,
                            cap,
                            sn,
                            sl,
                            ld2,
                            b_ids,
                            b_d2,
                            write_d2,
                            order,
                            dim_tag,
                        )
                        counts[q] = found
                overflow[c] = np.uint8(1) if ovf else np.uint8(0)
            return overflow

        return _run_par

    @njit(cache=True)
    def _run_ser(
        queries,
        points,
        ids,
        boxes,
        sa,
        sv,
        radii,
        counts,
        buf_ids,
        buf_d2,
        nc,
        n_threads,
    ):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        cap = np.int64(buf_ids.shape[1])
        overflow = np.zeros(nc, dtype=np.uint8)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        ld2 = np.empty(ld_cap, dtype=np.float32)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        for c in range(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            b_ids = buf_ids[c]
            b_d2 = buf_d2[np.int64(c) if write_d2 else np.int64(0)]
            pos = np.int64(0)
            ovf = False
            for q in range(q0, q1):
                rq = r32 if is_scalar else radii[q]
                if ovf:
                    counts[q] = _count_one(
                        queries,
                        q,
                        points,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        rq,
                        sn,
                        sl,
                        dim_tag,
                    )
                else:
                    found, pos, ovf = _collect_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        rq,
                        pos,
                        cap,
                        sn,
                        sl,
                        ld2,
                        b_ids,
                        b_d2,
                        write_d2,
                        order,
                        dim_tag,
                    )
                    counts[q] = found
            overflow[c] = np.uint8(1) if ovf else np.uint8(0)
        return overflow

    return _run_ser


# Python-facing entry points --------------------------------------------------------


def _dim_key(m):
    """Return specialized dimension key (2, 3, 6) or 0 for generic."""
    return m if m in (2, 3, 6) else 0


def _order_code(order):
    """Map validated radius order string/None to kernel integer constant."""
    if order is None:
        return ORDER_NONE
    if order == "index":
        return ORDER_INDEX
    return ORDER_DISTANCE


def query_cpu(
    points, ids, boxes, split_axes, split_values, queries, k, bound, sort=True
):
    """Run exact ``k``-NN on CPU and return ``(distances, indices, counts)``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.empty((0, k), dtype=np.float32),
            np.empty((0, k), dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    dk = _dim_key(points.shape[1])
    k_int = int(k)
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _SERIAL_MAX_QUERIES and n_threads > 1
    nc = min(n_q, n_threads * 16) if parallel else 1
    runner = _make_knn_runner(dk, k_int == 1, bool(sort), parallel)
    return runner(
        queries,
        points,
        ids,
        boxes,
        split_axes,
        split_values,
        k_int,
        float(bound),
        nc,
        n_threads,
    )


def radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii):
    """Run radius match counting on CPU and return int32 ``counts``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    dk = _dim_key(points.shape[1])
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _SERIAL_MAX_QUERIES and n_threads > 1
    nc = min(n_q, n_threads * 16) if parallel else 1
    is_scalar = isinstance(radii, float)
    runner = _make_count_runner(dk, is_scalar, parallel)
    return runner(
        queries, points, boxes, split_axes, split_values, radii, nc, n_threads
    )


def radius_rows_cpu(
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    queries,
    radii,
    order=None,
    distances=False,
):
    """Run radius search on CPU and return CSR ``(offsets, ids, d2, counts)``.

    Uses a sample-sized 1-pass chunked collector with in-place compaction and
    ``resize`` for typical batch sizes (avoiding both a second tree walk and
    dual-buffer peak RSS), falling back cleanly to exact refill on skewed
    chunk overflow or two-pass count+fill for tiny/very dense outputs.
    """
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            (np.empty(0, dtype=np.float32) if distances else None),
            np.empty(0, dtype=np.int32),
        )
    dk = _dim_key(points.shape[1])
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _SERIAL_MAX_QUERIES and n_threads > 1
    code = _order_code(order)
    wd2 = bool(distances)
    is_scalar = isinstance(radii, float)

    if n_q >= _ONEPASS_MIN_QUERIES and points.shape[0] > 0:
        step = max(1, n_q // 128)
        sample_q = np.ascontiguousarray(queries[::step])
        sample_r = radii if is_scalar else np.ascontiguousarray(radii[::step])
        cnt_ser = _make_count_runner(dk, is_scalar, False)
        sample_cnt = cnt_ser(
            sample_q, points, boxes, split_axes, split_values, sample_r, 1, 1
        )
        mean_hits = float(sample_cnt.sum()) / float(sample_cnt.shape[0])
        max_est = _ONEPASS_MAX_ESTIMATE // 2 if wd2 else _ONEPASS_MAX_ESTIMATE
        if mean_hits * n_q <= max_est:
            nc = min(n_q, n_threads * 4) if parallel else min(n_q, 16)
            chunk_q = (n_q + nc - 1) // nc
            cap = max(512, int(chunk_q * max(mean_hits * 1.12 + 4.0, 4.0)))
            counts = np.empty(n_q, dtype=np.int32)
            buf_ids = np.empty(nc * cap, dtype=np.int32)
            view_ids = buf_ids.reshape(nc, cap)
            if wd2:
                buf_d2 = np.empty(nc * cap, dtype=np.float32)
                view_d2 = buf_d2.reshape(nc, cap)
            else:
                buf_d2 = _EMPTY_F32_1D
                view_d2 = _EMPTY_F32_2D
            collector = _make_collect_runner(dk, is_scalar, code, wd2, parallel)
            overflow = collector(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radii,
                counts,
                view_ids,
                view_d2,
                nc,
                n_threads,
            )
            offsets, total = _prefix_sum_offsets(counts)
            if total < 0:
                msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
                raise OverflowError(msg)
            total_int = int(total)
            if not _any_overflow(overflow):
                del view_ids, view_d2
                if total_int > 0:
                    _compact_inplace(nc, n_q, cap, offsets, buf_ids, buf_d2, wd2)
                buf_ids.resize(total_int, refcheck=False)
                if wd2:
                    buf_d2.resize(total_int, refcheck=False)
                    return offsets, buf_ids, buf_d2, counts
                return offsets, buf_ids, None, counts

            out_ids = np.empty(total_int, dtype=np.int32)
            out_d2 = np.empty(total_int, dtype=np.float32) if wd2 else _EMPTY_F32_1D
            if total_int > 0:
                (_compact_chunks_par if parallel else _compact_chunks_ser)(
                    nc, n_q, offsets, overflow, view_ids, view_d2, out_ids, out_d2, wd2
                )
            del view_ids, view_d2, buf_ids, buf_d2
            if total_int > 0:
                max_row = (
                    int(_max_row_len(offsets))
                    if (not wd2 and code == ORDER_DISTANCE)
                    else 1
                )
                filler = _make_fill_runner(dk, is_scalar, code, wd2, parallel)
                filler(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radii,
                    offsets,
                    out_ids,
                    out_d2,
                    nc,
                    n_threads,
                    overflow,
                    max_row,
                )
            return offsets, out_ids, (out_d2 if wd2 else None), counts

    # Two-pass fallback for tiny batches or very dense outputs (1.0x output RSS)
    counts = radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii)
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
        raise OverflowError(msg)
    total_int = int(total)
    out_ids = np.empty(total_int, dtype=np.int32)
    out_d2 = np.empty(total_int, dtype=np.float32) if wd2 else _EMPTY_F32_1D
    if total_int > 0:
        nc = min(n_q, n_threads * 16) if parallel else 1
        max_row = (
            int(_max_row_len(offsets)) if (not wd2 and code == ORDER_DISTANCE) else 1
        )
        filler = _make_fill_runner(dk, is_scalar, code, wd2, parallel)
        filler(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            radii,
            offsets,
            out_ids,
            out_d2,
            nc,
            n_threads,
            _EMPTY_MASK,
            max_row,
        )
    return offsets, out_ids, (out_d2 if wd2 else None), counts


# Lean nopython @njit entry points (zero-objmode support for cpuKDTree in @njit) ----


@njit(parallel=True, cache=True)
def _njit_knn_par(queries, points, ids, boxes, sa, sv, k, bound, sort_rows, nc, dim3):
    """Parallel k-NN kernel for nopython ``@njit`` callers (3D fast path + generic)."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    out_dist = np.empty((n_q, k), dtype=np.float32)
    out_idx = np.empty((n_q, k), dtype=np.int32)
    out_cnt = np.empty(n_q, dtype=np.int32)
    s_nodes = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    s_dists = np.empty((nc, _STACK_DEPTH), dtype=np.float32)
    t_keys = np.empty((nc, k), dtype=np.int64)
    if dim3:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sd = s_dists[c]
            if k == 1:
                for q in range(q0, q1):
                    _closest_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        bound,
                        sn,
                        sd,
                        out_dist,
                        out_idx,
                        out_cnt,
                        3,
                    )
            else:
                tk = t_keys[c]
                for q in range(q0, q1):
                    _knn_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        k,
                        bound,
                        sort_rows,
                        sn,
                        sd,
                        tk,
                        out_dist,
                        out_idx,
                        out_cnt,
                        3,
                    )
    else:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sd = s_dists[c]
            if k == 1:
                for q in range(q0, q1):
                    _closest_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        bound,
                        sn,
                        sd,
                        out_dist,
                        out_idx,
                        out_cnt,
                        0,
                    )
            else:
                tk = t_keys[c]
                for q in range(q0, q1):
                    _knn_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        k,
                        bound,
                        sort_rows,
                        sn,
                        sd,
                        tk,
                        out_dist,
                        out_idx,
                        out_cnt,
                        0,
                    )
    return out_dist, out_idx, out_cnt


@njit(cache=True)
def _njit_knn_ser(queries, points, ids, boxes, sa, sv, k, bound, sort_rows, dim3):
    """Serial k-NN kernel for small batches inside ``@njit`` loops."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    out_dist = np.empty((n_q, k), dtype=np.float32)
    out_idx = np.empty((n_q, k), dtype=np.int32)
    out_cnt = np.empty(n_q, dtype=np.int32)
    sn = np.empty(_STACK_DEPTH, dtype=np.int32)
    sd = np.empty(_STACK_DEPTH, dtype=np.float32)
    if k == 1:
        if dim3:
            for q in range(n_q):
                _closest_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    bound,
                    sn,
                    sd,
                    out_dist,
                    out_idx,
                    out_cnt,
                    3,
                )
        else:
            for q in range(n_q):
                _closest_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    bound,
                    sn,
                    sd,
                    out_dist,
                    out_idx,
                    out_cnt,
                    0,
                )
    else:
        tk = np.empty(k, dtype=np.int64)
        if dim3:
            for q in range(n_q):
                _knn_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    k,
                    bound,
                    sort_rows,
                    sn,
                    sd,
                    tk,
                    out_dist,
                    out_idx,
                    out_cnt,
                    3,
                )
        else:
            for q in range(n_q):
                _knn_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    k,
                    bound,
                    sort_rows,
                    sn,
                    sd,
                    tk,
                    out_dist,
                    out_idx,
                    out_cnt,
                    0,
                )
    return out_dist, out_idx, out_cnt


@njit(parallel=True, cache=True)
def _njit_cnt_s_par(queries, points, boxes, sa, sv, radius, nc, dim3):
    """Parallel scalar-radius count for ``@njit`` callers."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    counts = np.empty(n_q, dtype=np.int32)
    s_nodes = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    s_lvls = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    r32 = np.float32(radius)
    if dim3:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            for q in range(q0, q1):
                counts[q] = _count_one(
                    queries,
                    q,
                    points,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    r32,
                    sn,
                    sl,
                    3,
                )
    else:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            for q in range(q0, q1):
                counts[q] = _count_one(
                    queries,
                    q,
                    points,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    r32,
                    sn,
                    sl,
                    0,
                )
    return counts


@njit(cache=True)
def _njit_cnt_s_ser(queries, points, boxes, sa, sv, radius, dim3):
    """Serial scalar-radius count for small ``@njit`` batches."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    counts = np.empty(n_q, dtype=np.int32)
    sn = np.empty(_STACK_DEPTH, dtype=np.int32)
    sl = np.empty(_STACK_DEPTH, dtype=np.int32)
    r32 = np.float32(radius)
    if dim3:
        for q in range(n_q):
            counts[q] = _count_one(
                queries,
                q,
                points,
                boxes,
                sa,
                sv,
                n,
                m,
                boxed,
                buckets,
                bd,
                ld,
                r32,
                sn,
                sl,
                3,
            )
    else:
        for q in range(n_q):
            counts[q] = _count_one(
                queries,
                q,
                points,
                boxes,
                sa,
                sv,
                n,
                m,
                boxed,
                buckets,
                bd,
                ld,
                r32,
                sn,
                sl,
                0,
            )
    return counts


@njit(parallel=True, cache=True)
def _njit_cnt_a_par(queries, points, boxes, sa, sv, radii, nc, dim3):
    """Parallel array-radius count for ``@njit`` callers."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    counts = np.empty(n_q, dtype=np.int32)
    s_nodes = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    s_lvls = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    if dim3:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            for q in range(q0, q1):
                counts[q] = _count_one(
                    queries,
                    q,
                    points,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    radii[q],
                    sn,
                    sl,
                    3,
                )
    else:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            for q in range(q0, q1):
                counts[q] = _count_one(
                    queries,
                    q,
                    points,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    radii[q],
                    sn,
                    sl,
                    0,
                )
    return counts


@njit(cache=True)
def _njit_cnt_a_ser(queries, points, boxes, sa, sv, radii, dim3):
    """Serial array-radius count for small ``@njit`` batches."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    counts = np.empty(n_q, dtype=np.int32)
    sn = np.empty(_STACK_DEPTH, dtype=np.int32)
    sl = np.empty(_STACK_DEPTH, dtype=np.int32)
    if dim3:
        for q in range(n_q):
            counts[q] = _count_one(
                queries,
                q,
                points,
                boxes,
                sa,
                sv,
                n,
                m,
                boxed,
                buckets,
                bd,
                ld,
                radii[q],
                sn,
                sl,
                3,
            )
    else:
        for q in range(n_q):
            counts[q] = _count_one(
                queries,
                q,
                points,
                boxes,
                sa,
                sv,
                n,
                m,
                boxed,
                buckets,
                bd,
                ld,
                radii[q],
                sn,
                sl,
                0,
            )
    return counts


@njit(parallel=True, cache=True)
def _njit_fill_s_par(
    queries,
    points,
    ids,
    boxes,
    sa,
    sv,
    radius,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    nc,
    dim3,
):
    """Parallel scalar-radius fill for ``@njit`` callers."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    s_nodes = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    s_lvls = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    max_row = (
        _max_row_len(offsets)
        if (not write_d2 and order == ORDER_DISTANCE)
        else np.int64(1)
    )
    t_local = np.empty((nc, max_row), dtype=np.float32)
    r32 = np.float32(radius)
    if dim3:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            ld2 = t_local[c]
            for q in range(q0, q1):
                s0 = offsets[q]
                s1 = offsets[q + 1]
                if s0 < s1:
                    _fill_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        r32,
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        order,
                        3,
                    )
    else:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            ld2 = t_local[c]
            for q in range(q0, q1):
                s0 = offsets[q]
                s1 = offsets[q + 1]
                if s0 < s1:
                    _fill_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        r32,
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        order,
                        0,
                    )


@njit(cache=True)
def _njit_fill_s_ser(
    queries,
    points,
    ids,
    boxes,
    sa,
    sv,
    radius,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    dim3,
):
    """Serial scalar-radius fill for small ``@njit`` batches."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    sn = np.empty(_STACK_DEPTH, dtype=np.int32)
    sl = np.empty(_STACK_DEPTH, dtype=np.int32)
    max_row = (
        _max_row_len(offsets)
        if (not write_d2 and order == ORDER_DISTANCE)
        else np.int64(1)
    )
    ld2 = np.empty(max_row, dtype=np.float32)
    r32 = np.float32(radius)
    if dim3:
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 < s1:
                _fill_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    r32,
                    s0,
                    s1,
                    sn,
                    sl,
                    ld2,
                    out_ids,
                    out_d2,
                    write_d2,
                    order,
                    3,
                )
    else:
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 < s1:
                _fill_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    r32,
                    s0,
                    s1,
                    sn,
                    sl,
                    ld2,
                    out_ids,
                    out_d2,
                    write_d2,
                    order,
                    0,
                )


@njit(parallel=True, cache=True)
def _njit_fill_a_par(
    queries,
    points,
    ids,
    boxes,
    sa,
    sv,
    radii,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    nc,
    dim3,
):
    """Parallel array-radius fill for ``@njit`` callers."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    s_nodes = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    s_lvls = np.empty((nc, _STACK_DEPTH), dtype=np.int32)
    max_row = (
        _max_row_len(offsets)
        if (not write_d2 and order == ORDER_DISTANCE)
        else np.int64(1)
    )
    t_local = np.empty((nc, max_row), dtype=np.float32)
    if dim3:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            ld2 = t_local[c]
            for q in range(q0, q1):
                s0 = offsets[q]
                s1 = offsets[q + 1]
                if s0 < s1:
                    _fill_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        radii[q],
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        order,
                        3,
                    )
    else:
        for c in prange(nc):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            sn = s_nodes[c]
            sl = s_lvls[c]
            ld2 = t_local[c]
            for q in range(q0, q1):
                s0 = offsets[q]
                s1 = offsets[q + 1]
                if s0 < s1:
                    _fill_one(
                        queries,
                        q,
                        points,
                        ids,
                        boxes,
                        sa,
                        sv,
                        n,
                        m,
                        boxed,
                        buckets,
                        bd,
                        ld,
                        radii[q],
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        order,
                        0,
                    )


@njit(cache=True)
def _njit_fill_a_ser(
    queries,
    points,
    ids,
    boxes,
    sa,
    sv,
    radii,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    dim3,
):
    """Serial array-radius fill for small ``@njit`` batches."""
    n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    sn = np.empty(_STACK_DEPTH, dtype=np.int32)
    sl = np.empty(_STACK_DEPTH, dtype=np.int32)
    max_row = (
        _max_row_len(offsets)
        if (not write_d2 and order == ORDER_DISTANCE)
        else np.int64(1)
    )
    ld2 = np.empty(max_row, dtype=np.float32)
    if dim3:
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 < s1:
                _fill_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    radii[q],
                    s0,
                    s1,
                    sn,
                    sl,
                    ld2,
                    out_ids,
                    out_d2,
                    write_d2,
                    order,
                    3,
                )
    else:
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 < s1:
                _fill_one(
                    queries,
                    q,
                    points,
                    ids,
                    boxes,
                    sa,
                    sv,
                    n,
                    m,
                    boxed,
                    buckets,
                    bd,
                    ld,
                    radii[q],
                    s0,
                    s1,
                    sn,
                    sl,
                    ld2,
                    out_ids,
                    out_d2,
                    write_d2,
                    order,
                    0,
                )


@njit(cache=True)
def query_cpu_njit(
    points, ids, boxes, split_axes, split_values, queries, k, bound, sort_rows
):
    """Nopython ``@njit`` entry point for ``cpuKDTree.query``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.empty((0, k), dtype=np.float32),
            np.empty((0, k), dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    dim3 = points.shape[1] == 3
    if n_q >= _SERIAL_MAX_QUERIES:
        nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
        return _njit_knn_par(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            k,
            bound,
            sort_rows,
            nc,
            dim3,
        )
    return _njit_knn_ser(
        queries, points, ids, boxes, split_axes, split_values, k, bound, sort_rows, dim3
    )


@njit(cache=True)
def radius_counts_scalar_njit(points, boxes, split_axes, split_values, queries, radius):
    """Nopython ``@njit`` entry point for scalar-radius ``cpuKDTree.query_length``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    dim3 = points.shape[1] == 3
    if n_q >= _SERIAL_MAX_QUERIES:
        nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
        return _njit_cnt_s_par(
            queries, points, boxes, split_axes, split_values, radius, nc, dim3
        )
    return _njit_cnt_s_ser(
        queries, points, boxes, split_axes, split_values, radius, dim3
    )


@njit(cache=True)
def radius_counts_array_njit(points, boxes, split_axes, split_values, queries, radii):
    """Nopython ``@njit`` entry point for array-radius ``cpuKDTree.query_length``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    dim3 = points.shape[1] == 3
    if n_q >= _SERIAL_MAX_QUERIES:
        nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
        return _njit_cnt_a_par(
            queries, points, boxes, split_axes, split_values, radii, nc, dim3
        )
    return _njit_cnt_a_ser(
        queries, points, boxes, split_axes, split_values, radii, dim3
    )


@njit(cache=True)
def radius_rows_scalar_njit(
    points, ids, boxes, split_axes, split_values, queries, radius, order, write_d2
):
    """Nopython ``@njit`` entry point for scalar-radius ``cpuKDTree.query_radius``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )
    counts = radius_counts_scalar_njit(
        points, boxes, split_axes, split_values, queries, radius
    )
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        raise OverflowError("radius search returned more than 2**63 - 2 matches")
    out_ids = np.empty(total, dtype=np.int32)
    out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
    if total > 0:
        dim3 = points.shape[1] == 3
        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            _njit_fill_s_par(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radius,
                offsets,
                out_ids,
                out_d2,
                write_d2,
                order,
                nc,
                dim3,
            )
        else:
            _njit_fill_s_ser(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radius,
                offsets,
                out_ids,
                out_d2,
                write_d2,
                order,
                dim3,
            )
    return offsets, out_ids, out_d2, counts


@njit(cache=True)
def radius_rows_array_njit(
    points, ids, boxes, split_axes, split_values, queries, radii, order, write_d2
):
    """Nopython ``@njit`` entry point for array-radius ``cpuKDTree.query_radius``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int32),
        )
    counts = radius_counts_array_njit(
        points, boxes, split_axes, split_values, queries, radii
    )
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        raise OverflowError("radius search returned more than 2**63 - 2 matches")
    out_ids = np.empty(total, dtype=np.int32)
    out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
    if total > 0:
        dim3 = points.shape[1] == 3
        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            _njit_fill_a_par(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radii,
                offsets,
                out_ids,
                out_d2,
                write_d2,
                order,
                nc,
                dim3,
            )
        else:
            _njit_fill_a_ser(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radii,
                offsets,
                out_ids,
                out_d2,
                write_d2,
                order,
                dim3,
            )
    return offsets, out_ids, out_d2, counts


__all__ = [
    "ORDER_DISTANCE",
    "ORDER_INDEX",
    "ORDER_NONE",
    "query_cpu",
    "query_cpu_njit",
    "radius_counts_array_njit",
    "radius_counts_cpu",
    "radius_counts_scalar_njit",
    "radius_rows_array_njit",
    "radius_rows_cpu",
    "radius_rows_scalar_njit",
]
