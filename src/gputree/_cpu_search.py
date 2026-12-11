"""Parallel cache-aware CPU searches over the box tree.

Implements exact ``k``-NN, radius count, and radius list searches (returning
flat CSR buffers for :class:`~gputree.Rows`) using ``@numba.njit(parallel=True)``.

Key design choices for CPU speed, disk caching, and safety
----------------------------------------------------------
* **Zero per-query heap allocations**: parallel runners partition queries into
  ``16 * n_threads`` chunks and allocate traversal stacks and sort scratch once
  per chunk.
* **Module-level zero-closure kernels** with compile-time literal dimension
  overloads (``2``, ``3``, ``6``, and generic ``0``): compiles cleanly with
  ``cache=True`` and zero ``NumbaWarning``, keeping query coordinates pinned in
  scalar float32 registers.
* **AoS bounding boxes** (``boxes`` of shape ``(2 * leaves, 2, m)``): every
  node's ``lower`` and ``upper`` corners sit in one contiguous cache line.
* **Pre-push box pruning** for k-NN and radius searches, plus a subtree-
  contained ``max_box_d2 <= r**2`` short-circuit for 2D/3D radius searches.
* **In-L1 per-row sorting** inside the fill pass (insertion sort ``<= 32``,
  iterative heapsort ``> 32`` — guaranteed ``O(len * log len)``).
* **Automatic serial fast path** for tiny batches (``< 64`` queries) or single
  thread, honoring ``numba.set_num_threads()``.
"""

import math

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.extending import overload

from ._box_tree import bucket_depth, leaf_depth, leaf_start
from ._cpu_build import _f32_bits, _u32_to_f32

_STACK_DEPTH = 32
_SERIAL_MAX_QUERIES = 64
_ONEPASS_MIN_QUERIES = 256
_ONEPASS_MAX_ESTIMATE = 48_000_000
_LOCAL_D2_CAP = 4096
_OFFSET_MAX = np.int64(9_223_372_036_854_775_807)

ORDER_NONE = 0
ORDER_INDEX = 1
ORDER_DISTANCE = 2


@njit(cache=True, inline="always")
def _encode_key(squared, row):
    """Pack ``(float32 squared >= 0, int32 row)`` into a sortable ``int64`` key."""
    hi = np.int64(_f32_bits(np.float32(squared))) << np.int64(32)
    lo = np.int64(np.int32(row)) & np.int64(0xFFFFFFFF)
    return hi | lo


@njit(cache=True, inline="always")
def _decode_squared(key):
    """Extract the ``float32`` squared distance from a packed key."""
    return _u32_to_f32(np.uint32(key >> np.int64(32)))


@njit(cache=True, inline="always")
def _decode_row(key):
    """Extract the ``int32`` tree row (or ``-1``) from a packed key."""
    return np.int32(key & np.int64(0xFFFFFFFF))


@njit(cache=True, inline="always")
def _sift_down_i64(keys, size, key):
    """Place ``key`` at the root of a max-heap of ``size`` int64 keys."""
    slot = np.int64(0)
    while True:
        child = (slot << np.int64(1)) + np.int64(1)
        if child >= size:
            break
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
    keys[slot] = key


@njit(cache=True, inline="always")
def _heapsort_i64(keys, k):
    """Sort a max-heap of ``k`` int64 keys in ascending order."""
    for end in range(k - 1, 0, -1):
        largest = keys[0]
        _sift_down_i64(keys, np.int64(end), keys[end])
        keys[end] = largest


@njit(cache=True)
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
        while True:
            child = (slot << 1) + 1
            if child >= length:
                break
            cval = out_ids[start + child]
            if child + 1 < length and out_ids[start + child + 1] > cval:
                child += 1
                cval = out_ids[start + child]
            if cval <= val:
                break
            out_ids[start + slot] = cval
            slot = child
        out_ids[start + slot] = val
    for end in range(length - 1, 0, -1):
        largest = out_ids[start]
        val = out_ids[start + end]
        out_ids[start + end] = largest
        slot = 0
        while True:
            child = (slot << 1) + 1
            if child >= end:
                break
            cval = out_ids[start + child]
            if child + 1 < end and out_ids[start + child + 1] > cval:
                child += 1
                cval = out_ids[start + child]
            if cval <= val:
                break
            out_ids[start + slot] = cval
            slot = child
        out_ids[start + slot] = val


@njit(cache=True)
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
        while True:
            child = (slot << 1) + 1
            if child >= length:
                break
            ci = out_ids[start + child]
            if child + 1 < length and out_ids[start + child + 1] > ci:
                child += 1
                ci = out_ids[start + child]
            if ci <= vi:
                break
            out_ids[start + slot] = ci
            out_d2[start + slot] = out_d2[start + child]
            slot = child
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
        while True:
            child = (slot << 1) + 1
            if child >= end:
                break
            ci = out_ids[start + child]
            if child + 1 < end and out_ids[start + child + 1] > ci:
                child += 1
                ci = out_ids[start + child]
            if ci <= vi:
                break
            out_ids[start + slot] = ci
            out_d2[start + slot] = out_d2[start + child]
            slot = child
        out_ids[start + slot] = vi
        out_d2[start + slot] = vd


@njit(cache=True)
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
        while True:
            child = (slot << 1) + 1
            if child >= length:
                break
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
        while True:
            child = (slot << 1) + 1
            if child >= end:
                break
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
        out_d2[start + slot] = vd
        out_ids[start + slot] = vi


@njit(cache=True)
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
        while True:
            child = (slot << 1) + 1
            if child >= n_row:
                break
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
        while True:
            child = (slot << 1) + 1
            if child >= end:
                break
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
        local_d2[slot] = vd
        out_ids[start + slot] = vi


# Module-level literal-dispatched geometry helpers (zero closures -> clean cache) ---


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


# Module-level single-query traversals (zero internal allocations) ------------------


@njit(cache=True, inline="always")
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
            if near < boxed:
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


@njit(cache=True, inline="always")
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


@njit(cache=True, inline="always")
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
        while True:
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


@njit(cache=True, inline="always")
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
        while True:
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


# Chunk executors (inline into module-level par/ser runners) ------------------------


@njit(cache=True, inline="always")
def _knn_chunk(
    q0,
    q1,
    queries,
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
    out_dist,
    out_idx,
    out_cnt,
    dim_tag,
):
    """Run k-NN over queries ``[q0, q1)`` with one stack/keys allocation."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_dist = np.empty(_STACK_DEPTH, dtype=np.float32)
    if k == 1:
        for q in range(q0, q1):
            _closest_one(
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
                s_node,
                s_dist,
                out_dist,
                out_idx,
                out_cnt,
                dim_tag,
            )
    else:
        keys = np.empty(k, dtype=np.int64)
        for q in range(q0, q1):
            _knn_one(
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
                s_node,
                s_dist,
                keys,
                out_dist,
                out_idx,
                out_cnt,
                dim_tag,
            )


@njit(cache=True, inline="always")
def _cnt_s_chunk(
    q0,
    q1,
    queries,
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
    r32,
    counts,
    dim_tag,
):
    """Count scalar-radius matches over queries ``[q0, q1)``."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    for q in range(q0, q1):
        counts[q] = _count_one(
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
            r32,
            s_node,
            s_lvl,
            dim_tag,
        )


@njit(cache=True, inline="always")
def _cnt_a_chunk(
    q0,
    q1,
    queries,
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
    radii,
    counts,
    dim_tag,
):
    """Count per-query-radius matches over queries ``[q0, q1)``."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    for q in range(q0, q1):
        counts[q] = _count_one(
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
            radii[q],
            s_node,
            s_lvl,
            dim_tag,
        )


@njit(cache=True, inline="always")
def _fill_s_chunk(
    q0,
    q1,
    queries,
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
    r32,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    dim_tag,
):
    """Fill scalar-radius matches over queries ``[q0, q1)`` with one scratch buffer."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    max_row = np.int64(1)
    if not write_d2 and order == ORDER_DISTANCE:
        for q in range(q0, q1):
            ln = np.int64(offsets[q + 1]) - np.int64(offsets[q])
            if ln > max_row:
                max_row = ln
    local_d2 = np.empty(max_row, dtype=np.float32)
    for q in range(q0, q1):
        s0 = np.int64(offsets[q])
        s1 = np.int64(offsets[q + 1])
        if s0 < s1:
            _fill_one(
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
                r32,
                s0,
                s1,
                s_node,
                s_lvl,
                local_d2,
                out_ids,
                out_d2,
                write_d2,
                order,
                dim_tag,
            )


@njit(cache=True, inline="always")
def _fill_a_chunk(
    q0,
    q1,
    queries,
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
    radii,
    offsets,
    out_ids,
    out_d2,
    write_d2,
    order,
    dim_tag,
):
    """Fill per-query-radius matches over ``[q0, q1)`` with one scratch buffer."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    max_row = np.int64(1)
    if not write_d2 and order == ORDER_DISTANCE:
        for q in range(q0, q1):
            ln = np.int64(offsets[q + 1]) - np.int64(offsets[q])
            if ln > max_row:
                max_row = ln
    local_d2 = np.empty(max_row, dtype=np.float32)
    for q in range(q0, q1):
        s0 = np.int64(offsets[q])
        s1 = np.int64(offsets[q + 1])
        if s0 < s1:
            _fill_one(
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
                radii[q],
                s0,
                s1,
                s_node,
                s_lvl,
                local_d2,
                out_ids,
                out_d2,
                write_d2,
                order,
                dim_tag,
            )


@njit(cache=True, inline="always")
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
    """Single-pass count + collect for query ``q`` into 1-D chunk scratch ``buf_ids``.

    Returns ``(found, new_pos, overflowed)``. If ``cap`` (or ``_LOCAL_D2_CAP``
    for distance-sorted without ``write_d2``) is exceeded, stops writing to the
    chunk buffer and finishes exact counting so the chunk can be refilled later.
    """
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
        while True:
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


@njit(cache=True, inline="always")
def _collect_s_chunk(
    q0,
    q1,
    queries,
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
    r32,
    counts,
    buf_ids_row,
    buf_d2_row,
    write_d2,
    order,
    dim_tag,
):
    """Single-pass scalar-radius collect over ``[q0, q1)``; returns overflow flag."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    ld_cap = _LOCAL_D2_CAP if (not write_d2 and order == ORDER_DISTANCE) else 1
    local_d2 = np.empty(ld_cap, dtype=np.float32)
    cap = np.int64(buf_ids_row.shape[0])
    pos = np.int64(0)
    ovf = False
    for q in range(q0, q1):
        if ovf:
            counts[q] = _count_one(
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
                r32,
                s_node,
                s_lvl,
                dim_tag,
            )
        else:
            found, pos, ovf = _collect_one(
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
                r32,
                pos,
                cap,
                s_node,
                s_lvl,
                local_d2,
                buf_ids_row,
                buf_d2_row,
                write_d2,
                order,
                dim_tag,
            )
            counts[q] = found
    return np.uint8(1) if ovf else np.uint8(0)


@njit(cache=True, inline="always")
def _collect_a_chunk(
    q0,
    q1,
    queries,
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
    radii,
    counts,
    buf_ids_row,
    buf_d2_row,
    write_d2,
    order,
    dim_tag,
):
    """Single-pass array-radius collect over ``[q0, q1)``; returns overflow flag."""
    s_node = np.empty(_STACK_DEPTH, dtype=np.int32)
    s_lvl = np.empty(_STACK_DEPTH, dtype=np.int32)
    ld_cap = _LOCAL_D2_CAP if (not write_d2 and order == ORDER_DISTANCE) else 1
    local_d2 = np.empty(ld_cap, dtype=np.float32)
    cap = np.int64(buf_ids_row.shape[0])
    pos = np.int64(0)
    ovf = False
    for q in range(q0, q1):
        if ovf:
            counts[q] = _count_one(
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
                radii[q],
                s_node,
                s_lvl,
                dim_tag,
            )
        else:
            found, pos, ovf = _collect_one(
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
                radii[q],
                pos,
                cap,
                s_node,
                s_lvl,
                local_d2,
                buf_ids_row,
                buf_d2_row,
                write_d2,
                order,
                dim_tag,
            )
            counts[q] = found
    return np.uint8(1) if ovf else np.uint8(0)


@njit(parallel=True, cache=True)
def _compact_chunks_par(
    nc, n_q, offsets, overflow, buf_ids, buf_d2, out_ids, out_d2, write_d2
):
    """Copy non-overflowing chunk buffers into flat CSR outputs in parallel."""
    for c in prange(nc):
        if overflow[c] == np.uint8(0):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            dst = np.int64(offsets[q0])
            cnt = np.int64(offsets[q1]) - dst
            row_ids = buf_ids[c]
            if write_d2:
                row_d2 = buf_d2[c]
                for i in range(cnt):
                    out_ids[dst + i] = row_ids[i]
                    out_d2[dst + i] = row_d2[i]
            else:
                for i in range(cnt):
                    out_ids[dst + i] = row_ids[i]


@njit(cache=True)
def _compact_chunks_ser(
    nc, n_q, offsets, overflow, buf_ids, buf_d2, out_ids, out_d2, write_d2
):
    """Copy non-overflowing chunk buffers into flat CSR outputs serially."""
    for c in range(nc):
        if overflow[c] == np.uint8(0):
            q0 = (c * n_q) // nc
            q1 = ((c + 1) * n_q) // nc
            dst = np.int64(offsets[q0])
            cnt = np.int64(offsets[q1]) - dst
            row_ids = buf_ids[c]
            if write_d2:
                row_d2 = buf_d2[c]
                for i in range(cnt):
                    out_ids[dst + i] = row_ids[i]
                    out_d2[dst + i] = row_d2[i]
            else:
                for i in range(cnt):
                    out_ids[dst + i] = row_ids[i]


# Module-level cached parallel & serial entry points (0 closures, 0 warnings) -------


@njit(parallel=True, cache=True)
def _knn_par_3(q, pts, ids, boxes, sa, sv, k, bound, sort_rows, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _knn_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            od,
            oi,
            oc,
            3,
        )
    return od, oi, oc


@njit(cache=True)
def _knn_ser_3(q, pts, ids, boxes, sa, sv, k, bound, sort_rows):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    _knn_chunk(
        0,
        n_q,
        q,
        pts,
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
        od,
        oi,
        oc,
        3,
    )
    return od, oi, oc


@njit(parallel=True, cache=True)
def _knn_par_2(q, pts, ids, boxes, sa, sv, k, bound, sort_rows, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _knn_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            od,
            oi,
            oc,
            2,
        )
    return od, oi, oc


@njit(cache=True)
def _knn_ser_2(q, pts, ids, boxes, sa, sv, k, bound, sort_rows):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    _knn_chunk(
        0,
        n_q,
        q,
        pts,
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
        od,
        oi,
        oc,
        2,
    )
    return od, oi, oc


@njit(parallel=True, cache=True)
def _knn_par_6(q, pts, ids, boxes, sa, sv, k, bound, sort_rows, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _knn_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            od,
            oi,
            oc,
            6,
        )
    return od, oi, oc


@njit(cache=True)
def _knn_ser_6(q, pts, ids, boxes, sa, sv, k, bound, sort_rows):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    _knn_chunk(
        0,
        n_q,
        q,
        pts,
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
        od,
        oi,
        oc,
        6,
    )
    return od, oi, oc


@njit(parallel=True, cache=True)
def _knn_par_0(q, pts, ids, boxes, sa, sv, k, bound, sort_rows, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _knn_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            od,
            oi,
            oc,
            0,
        )
    return od, oi, oc


@njit(cache=True)
def _knn_ser_0(q, pts, ids, boxes, sa, sv, k, bound, sort_rows):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    od = np.empty((n_q, k), dtype=np.float32)
    oi = np.empty((n_q, k), dtype=np.int32)
    oc = np.empty(n_q, dtype=np.int32)
    _knn_chunk(
        0,
        n_q,
        q,
        pts,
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
        od,
        oi,
        oc,
        0,
    )
    return od, oi, oc


@njit(parallel=True, cache=True)
def _cnt_s_par_3(q, pts, boxes, sa, sv, radius, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            cnts,
            3,
        )
    return cnts


@njit(cache=True)
def _cnt_s_ser_3(q, pts, boxes, sa, sv, radius):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_s_chunk(
        0,
        n_q,
        q,
        pts,
        boxes,
        sa,
        sv,
        n,
        m,
        boxed,
        buckets,
        bd,
        ld,
        np.float32(radius),
        cnts,
        3,
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_s_par_2(q, pts, boxes, sa, sv, radius, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            cnts,
            2,
        )
    return cnts


@njit(cache=True)
def _cnt_s_ser_2(q, pts, boxes, sa, sv, radius):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_s_chunk(
        0,
        n_q,
        q,
        pts,
        boxes,
        sa,
        sv,
        n,
        m,
        boxed,
        buckets,
        bd,
        ld,
        np.float32(radius),
        cnts,
        2,
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_s_par_6(q, pts, boxes, sa, sv, radius, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            cnts,
            6,
        )
    return cnts


@njit(cache=True)
def _cnt_s_ser_6(q, pts, boxes, sa, sv, radius):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_s_chunk(
        0,
        n_q,
        q,
        pts,
        boxes,
        sa,
        sv,
        n,
        m,
        boxed,
        buckets,
        bd,
        ld,
        np.float32(radius),
        cnts,
        6,
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_s_par_0(q, pts, boxes, sa, sv, radius, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            cnts,
            0,
        )
    return cnts


@njit(cache=True)
def _cnt_s_ser_0(q, pts, boxes, sa, sv, radius):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_s_chunk(
        0,
        n_q,
        q,
        pts,
        boxes,
        sa,
        sv,
        n,
        m,
        boxed,
        buckets,
        bd,
        ld,
        np.float32(radius),
        cnts,
        0,
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_a_par_3(q, pts, boxes, sa, sv, radii, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
            boxes,
            sa,
            sv,
            n,
            m,
            boxed,
            buckets,
            bd,
            ld,
            radii,
            cnts,
            3,
        )
    return cnts


@njit(cache=True)
def _cnt_a_ser_3(q, pts, boxes, sa, sv, radii):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_a_chunk(
        0, n_q, q, pts, boxes, sa, sv, n, m, boxed, buckets, bd, ld, radii, cnts, 3
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_a_par_2(q, pts, boxes, sa, sv, radii, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
            boxes,
            sa,
            sv,
            n,
            m,
            boxed,
            buckets,
            bd,
            ld,
            radii,
            cnts,
            2,
        )
    return cnts


@njit(cache=True)
def _cnt_a_ser_2(q, pts, boxes, sa, sv, radii):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_a_chunk(
        0, n_q, q, pts, boxes, sa, sv, n, m, boxed, buckets, bd, ld, radii, cnts, 2
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_a_par_6(q, pts, boxes, sa, sv, radii, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
            boxes,
            sa,
            sv,
            n,
            m,
            boxed,
            buckets,
            bd,
            ld,
            radii,
            cnts,
            6,
        )
    return cnts


@njit(cache=True)
def _cnt_a_ser_6(q, pts, boxes, sa, sv, radii):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_a_chunk(
        0, n_q, q, pts, boxes, sa, sv, n, m, boxed, buckets, bd, ld, radii, cnts, 6
    )
    return cnts


@njit(parallel=True, cache=True)
def _cnt_a_par_0(q, pts, boxes, sa, sv, radii, nc):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    for c in prange(nc):
        _cnt_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
            boxes,
            sa,
            sv,
            n,
            m,
            boxed,
            buckets,
            bd,
            ld,
            radii,
            cnts,
            0,
        )
    return cnts


@njit(cache=True)
def _cnt_a_ser_0(q, pts, boxes, sa, sv, radii):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    cnts = np.empty(n_q, dtype=np.int32)
    _cnt_a_chunk(
        0, n_q, q, pts, boxes, sa, sv, n, m, boxed, buckets, bd, ld, radii, cnts, 0
    )
    return cnts


@njit(parallel=True, cache=True)
def _fill_s_par_3(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_s_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                3,
            )


@njit(cache=True)
def _fill_s_ser_3(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    if mask.shape[0] == 0:
        _fill_s_chunk(
            0,
            n_q,
            q,
            pts,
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
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            3,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_s_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    3,
                )


@njit(parallel=True, cache=True)
def _fill_s_par_2(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_s_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                2,
            )


@njit(cache=True)
def _fill_s_ser_2(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    if mask.shape[0] == 0:
        _fill_s_chunk(
            0,
            n_q,
            q,
            pts,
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
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            2,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_s_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    2,
                )


@njit(parallel=True, cache=True)
def _fill_s_par_6(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_s_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                6,
            )


@njit(cache=True)
def _fill_s_ser_6(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    if mask.shape[0] == 0:
        _fill_s_chunk(
            0,
            n_q,
            q,
            pts,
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
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            6,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_s_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    6,
                )


@njit(parallel=True, cache=True)
def _fill_s_par_0(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_s_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                0,
            )


@njit(cache=True)
def _fill_s_ser_0(
    q, pts, ids, boxes, sa, sv, radius, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    if mask.shape[0] == 0:
        _fill_s_chunk(
            0,
            n_q,
            q,
            pts,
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
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            0,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_s_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    0,
                )


@njit(parallel=True, cache=True)
def _fill_a_par_3(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_a_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                radii,
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                3,
            )


@njit(cache=True)
def _fill_a_ser_3(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    if mask.shape[0] == 0:
        _fill_a_chunk(
            0,
            n_q,
            q,
            pts,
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
            radii,
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            3,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_a_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    radii,
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    3,
                )


@njit(parallel=True, cache=True)
def _fill_a_par_2(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_a_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                radii,
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                2,
            )


@njit(cache=True)
def _fill_a_ser_2(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    if mask.shape[0] == 0:
        _fill_a_chunk(
            0,
            n_q,
            q,
            pts,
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
            radii,
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            2,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_a_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    radii,
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    2,
                )


@njit(parallel=True, cache=True)
def _fill_a_par_6(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_a_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                radii,
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                6,
            )


@njit(cache=True)
def _fill_a_ser_6(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    if mask.shape[0] == 0:
        _fill_a_chunk(
            0,
            n_q,
            q,
            pts,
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
            radii,
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            6,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_a_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    radii,
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    6,
                )


@njit(parallel=True, cache=True)
def _fill_a_par_0(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    use_mask = mask.shape[0] > 0
    for c in prange(nc):
        if not use_mask or mask[c] != np.uint8(0):
            _fill_a_chunk(
                (c * n_q) // nc,
                ((c + 1) * n_q) // nc,
                q,
                pts,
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
                radii,
                offsets,
                out_ids,
                out_d2,
                wd2,
                order,
                0,
            )


@njit(cache=True)
def _fill_a_ser_0(
    q, pts, ids, boxes, sa, sv, radii, offsets, out_ids, out_d2, wd2, order, nc, mask
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    if mask.shape[0] == 0:
        _fill_a_chunk(
            0,
            n_q,
            q,
            pts,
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
            radii,
            offsets,
            out_ids,
            out_d2,
            wd2,
            order,
            0,
        )
    else:
        for c in range(nc):
            if mask[c] != np.uint8(0):
                _fill_a_chunk(
                    (c * n_q) // nc,
                    ((c + 1) * n_q) // nc,
                    q,
                    pts,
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
                    radii,
                    offsets,
                    out_ids,
                    out_d2,
                    wd2,
                    order,
                    0,
                )


# One-pass chunked radius collectors -----------------------------------------------


@njit(parallel=True, cache=True)
def _collect_s_par_3(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            3,
        )
    return overflow


@njit(cache=True)
def _collect_s_ser_3(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            3,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_s_par_2(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            2,
        )
    return overflow


@njit(cache=True)
def _collect_s_ser_2(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            2,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_s_par_6(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            6,
        )
    return overflow


@njit(cache=True)
def _collect_s_ser_6(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            6,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_s_par_0(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            0,
        )
    return overflow


@njit(cache=True)
def _collect_s_ser_0(
    q, pts, ids, boxes, sa, sv, radius, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    r32 = np.float32(radius)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_s_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            0,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_a_par_3(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            3,
        )
    return overflow


@njit(cache=True)
def _collect_a_ser_3(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            3,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_a_par_2(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            2,
        )
    return overflow


@njit(cache=True)
def _collect_a_ser_2(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            2,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_a_par_6(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            6,
        )
    return overflow


@njit(cache=True)
def _collect_a_ser_6(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            6,
        )
    return overflow


@njit(parallel=True, cache=True)
def _collect_a_par_0(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in prange(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            0,
        )
    return overflow


@njit(cache=True)
def _collect_a_ser_0(
    q, pts, ids, boxes, sa, sv, radii, counts, buf_ids, buf_d2, wd2, order, nc
):
    n_q, n, m = q.shape[0], pts.shape[0], pts.shape[1]
    ld, bd = leaf_depth(n), bucket_depth(n)
    boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
    overflow = np.zeros(nc, dtype=np.uint8)
    for c in range(nc):
        overflow[c] = _collect_a_chunk(
            (c * n_q) // nc,
            ((c + 1) * n_q) // nc,
            q,
            pts,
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
            radii,
            counts,
            buf_ids[c],
            buf_d2[np.int64(c) if wd2 else np.int64(0)],
            wd2,
            order,
            0,
        )
    return overflow


_KNN_RUNNERS = {
    3: (_knn_par_3, _knn_ser_3),
    2: (_knn_par_2, _knn_ser_2),
    6: (_knn_par_6, _knn_ser_6),
    0: (_knn_par_0, _knn_ser_0),
}
_CNT_S_RUNNERS = {
    3: (_cnt_s_par_3, _cnt_s_ser_3),
    2: (_cnt_s_par_2, _cnt_s_ser_2),
    6: (_cnt_s_par_6, _cnt_s_ser_6),
    0: (_cnt_s_par_0, _cnt_s_ser_0),
}
_CNT_A_RUNNERS = {
    3: (_cnt_a_par_3, _cnt_a_ser_3),
    2: (_cnt_a_par_2, _cnt_a_ser_2),
    6: (_cnt_a_par_6, _cnt_a_ser_6),
    0: (_cnt_a_par_0, _cnt_a_ser_0),
}
_FILL_S_RUNNERS = {
    3: (_fill_s_par_3, _fill_s_ser_3),
    2: (_fill_s_par_2, _fill_s_ser_2),
    6: (_fill_s_par_6, _fill_s_ser_6),
    0: (_fill_s_par_0, _fill_s_ser_0),
}
_FILL_A_RUNNERS = {
    3: (_fill_a_par_3, _fill_a_ser_3),
    2: (_fill_a_par_2, _fill_a_ser_2),
    6: (_fill_a_par_6, _fill_a_ser_6),
    0: (_fill_a_par_0, _fill_a_ser_0),
}
_COLLECT_S_RUNNERS = {
    3: (_collect_s_par_3, _collect_s_ser_3),
    2: (_collect_s_par_2, _collect_s_ser_2),
    6: (_collect_s_par_6, _collect_s_ser_6),
    0: (_collect_s_par_0, _collect_s_ser_0),
}
_COLLECT_A_RUNNERS = {
    3: (_collect_a_par_3, _collect_a_ser_3),
    2: (_collect_a_par_2, _collect_a_ser_2),
    6: (_collect_a_par_6, _collect_a_ser_6),
    0: (_collect_a_par_0, _collect_a_ser_0),
}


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


_EMPTY_MASK = np.empty(0, dtype=np.uint8)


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


_NJIT_MAX_CHUNKS = 256
_NJIT_ONEPASS_CHUNKS = 96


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
    par, ser = _KNN_RUNNERS[_dim_key(points.shape[1])]
    n_threads = get_num_threads()
    if n_q >= _SERIAL_MAX_QUERIES and n_threads > 1:
        nc = min(n_q, n_threads * 16)
        return par(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            int(k),
            float(bound),
            bool(sort),
            nc,
        )
    return ser(
        queries,
        points,
        ids,
        boxes,
        split_axes,
        split_values,
        int(k),
        float(bound),
        bool(sort),
    )


def radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii):
    """Run radius match counting on CPU and return int32 ``counts``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    dk = _dim_key(points.shape[1])
    n_threads = get_num_threads()
    parallel = n_q >= _SERIAL_MAX_QUERIES and n_threads > 1
    if isinstance(radii, float):
        par, ser = _CNT_S_RUNNERS[dk]
        if parallel:
            return par(
                queries,
                points,
                boxes,
                split_axes,
                split_values,
                radii,
                min(n_q, n_threads * 16),
            )
        return ser(queries, points, boxes, split_axes, split_values, radii)
    par, ser = _CNT_A_RUNNERS[dk]
    if parallel:
        return par(
            queries,
            points,
            boxes,
            split_axes,
            split_values,
            radii,
            min(n_q, n_threads * 16),
        )
    return ser(queries, points, boxes, split_axes, split_values, radii)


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

    Uses a sample-sized optimistic 1-pass chunked collector for typical batch
    sizes (avoiding a second full tree traversal) with automatic exact refill
    for any chunk that overflows its preallocated slice, falling back cleanly
    to two-pass count+fill for tiny batches or very large outputs.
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
    n_threads = get_num_threads()
    parallel = n_q >= _SERIAL_MAX_QUERIES and n_threads > 1
    code = _order_code(order)
    wd2 = bool(distances)
    is_scalar = isinstance(radii, float)

    # Sample-sized optimistic 1-pass path for batches >= 256 queries
    if n_q >= _ONEPASS_MIN_QUERIES and points.shape[0] > 0:
        step = max(1, n_q // 128)
        sample_q = np.ascontiguousarray(queries[::step])
        if is_scalar:
            sample_cnt = _CNT_S_RUNNERS[dk][1](
                sample_q, points, boxes, split_axes, split_values, radii
            )
        else:
            sample_r = np.ascontiguousarray(radii[::step])
            sample_cnt = _CNT_A_RUNNERS[dk][1](
                sample_q, points, boxes, split_axes, split_values, sample_r
            )
        mean_hits = float(sample_cnt.sum()) / float(sample_cnt.shape[0])
        max_est = _ONEPASS_MAX_ESTIMATE // 2 if wd2 else _ONEPASS_MAX_ESTIMATE
        if mean_hits * n_q <= max_est:
            nc = min(n_q, n_threads * 4) if parallel else min(n_q, 16)
            chunk_q = (n_q + nc - 1) // nc
            cap = max(512, int(chunk_q * max(mean_hits * 1.25 + 2.0, 2.0)))
            counts = np.empty(n_q, dtype=np.int32)
            buf_ids = np.empty((nc, cap), dtype=np.int32)
            buf_d2 = (
                np.empty((nc, cap), dtype=np.float32)
                if wd2
                else np.empty((1, 1), dtype=np.float32)
            )
            if is_scalar:
                c_par, c_ser = _COLLECT_S_RUNNERS[dk]
                f_par, f_ser = _FILL_S_RUNNERS[dk]
            else:
                c_par, c_ser = _COLLECT_A_RUNNERS[dk]
                f_par, f_ser = _FILL_A_RUNNERS[dk]
            overflow = (c_par if parallel else c_ser)(
                queries,
                points,
                ids,
                boxes,
                split_axes,
                split_values,
                radii,
                counts,
                buf_ids,
                buf_d2,
                wd2,
                code,
                nc,
            )
            offsets, total = _prefix_sum_offsets(counts)
            if total < 0:
                raise OverflowError(
                    f"radius search returned more than {_OFFSET_MAX - 1} matches"
                )
            out_ids = np.empty(int(total), dtype=np.int32)
            out_d2 = (
                np.empty(int(total), dtype=np.float32)
                if wd2
                else np.empty(0, dtype=np.float32)
            )
            if total > 0:
                (_compact_chunks_par if parallel else _compact_chunks_ser)(
                    nc, n_q, offsets, overflow, buf_ids, buf_d2, out_ids, out_d2, wd2
                )
                if _any_overflow(overflow):
                    (f_par if parallel else f_ser)(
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
                        wd2,
                        code,
                        nc,
                        overflow,
                    )
            return offsets, out_ids, (out_d2 if wd2 else None), counts

    # Two-pass fallback for tiny batches or very dense outputs
    counts = radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii)
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        raise OverflowError(
            f"radius search returned more than {_OFFSET_MAX - 1} matches"
        )
    out_ids = np.empty(int(total), dtype=np.int32)
    out_d2 = (
        np.empty(int(total), dtype=np.float32) if wd2 else np.empty(0, dtype=np.float32)
    )
    if total > 0:
        nc = min(n_q, n_threads * 16) if parallel else 1
        f_par, f_ser = _FILL_S_RUNNERS[dk] if is_scalar else _FILL_A_RUNNERS[dk]
        (f_par if parallel else f_ser)(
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
            wd2,
            code,
            nc,
            _EMPTY_MASK,
        )
    return offsets, out_ids, (out_d2 if wd2 else None), counts


# Nopython @njit entry points (zero-objmode support for cpuKDTree inside @njit) -----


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
    m = points.shape[1]
    par = n_q >= _SERIAL_MAX_QUERIES
    nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
    if m == 3:
        if par:
            return _knn_par_3(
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
            )
        return _knn_ser_3(
            queries, points, ids, boxes, split_axes, split_values, k, bound, sort_rows
        )
    if m == 2:
        if par:
            return _knn_par_2(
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
            )
        return _knn_ser_2(
            queries, points, ids, boxes, split_axes, split_values, k, bound, sort_rows
        )
    if m == 6:
        if par:
            return _knn_par_6(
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
            )
        return _knn_ser_6(
            queries, points, ids, boxes, split_axes, split_values, k, bound, sort_rows
        )
    if par:
        return _knn_par_0(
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
        )
    return _knn_ser_0(
        queries, points, ids, boxes, split_axes, split_values, k, bound, sort_rows
    )


@njit(cache=True)
def radius_counts_scalar_njit(points, boxes, split_axes, split_values, queries, radius):
    """Nopython ``@njit`` entry point for scalar-radius ``cpuKDTree.query_length``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    m = points.shape[1]
    par = n_q >= _SERIAL_MAX_QUERIES
    nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
    if m == 3:
        if par:
            return _cnt_s_par_3(
                queries, points, boxes, split_axes, split_values, radius, nc
            )
        return _cnt_s_ser_3(queries, points, boxes, split_axes, split_values, radius)
    if m == 2:
        if par:
            return _cnt_s_par_2(
                queries, points, boxes, split_axes, split_values, radius, nc
            )
        return _cnt_s_ser_2(queries, points, boxes, split_axes, split_values, radius)
    if m == 6:
        if par:
            return _cnt_s_par_6(
                queries, points, boxes, split_axes, split_values, radius, nc
            )
        return _cnt_s_ser_6(queries, points, boxes, split_axes, split_values, radius)
    if par:
        return _cnt_s_par_0(
            queries, points, boxes, split_axes, split_values, radius, nc
        )
    return _cnt_s_ser_0(queries, points, boxes, split_axes, split_values, radius)


@njit(cache=True)
def radius_counts_array_njit(points, boxes, split_axes, split_values, queries, radii):
    """Nopython ``@njit`` entry point for array-radius ``cpuKDTree.query_length``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    m = points.shape[1]
    par = n_q >= _SERIAL_MAX_QUERIES
    nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
    if m == 3:
        if par:
            return _cnt_a_par_3(
                queries, points, boxes, split_axes, split_values, radii, nc
            )
        return _cnt_a_ser_3(queries, points, boxes, split_axes, split_values, radii)
    if m == 2:
        if par:
            return _cnt_a_par_2(
                queries, points, boxes, split_axes, split_values, radii, nc
            )
        return _cnt_a_ser_2(queries, points, boxes, split_axes, split_values, radii)
    if m == 6:
        if par:
            return _cnt_a_par_6(
                queries, points, boxes, split_axes, split_values, radii, nc
            )
        return _cnt_a_ser_6(queries, points, boxes, split_axes, split_values, radii)
    if par:
        return _cnt_a_par_0(queries, points, boxes, split_axes, split_values, radii, nc)
    return _cnt_a_ser_0(queries, points, boxes, split_axes, split_values, radii)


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
    m = points.shape[1]
    empty_mask = np.empty(0, dtype=np.uint8)
    if n_q >= _ONEPASS_MIN_QUERIES and points.shape[0] > 0:
        step = n_q // 128
        if step < 1:
            step = 1
        n_samp = (n_q + step - 1) // step
        sample_q = np.empty((n_samp, m), dtype=np.float32)
        for si in range(n_samp):
            src_i = si * step
            for d in range(m):
                sample_q[si, d] = queries[src_i, d]
        if m == 3:
            sample_cnt = _cnt_s_ser_3(
                sample_q, points, boxes, split_axes, split_values, radius
            )
        elif m == 2:
            sample_cnt = _cnt_s_ser_2(
                sample_q, points, boxes, split_axes, split_values, radius
            )
        elif m == 6:
            sample_cnt = _cnt_s_ser_6(
                sample_q, points, boxes, split_axes, split_values, radius
            )
        else:
            sample_cnt = _cnt_s_ser_0(
                sample_q, points, boxes, split_axes, split_values, radius
            )
        s_sum = np.int64(0)
        for si in range(n_samp):
            s_sum += np.int64(sample_cnt[si])
        mean_hits = float(s_sum) / float(n_samp)
        max_est = _ONEPASS_MAX_ESTIMATE // 2 if write_d2 else _ONEPASS_MAX_ESTIMATE
        if mean_hits * float(n_q) <= float(max_est):
            nc = n_q if n_q < _NJIT_ONEPASS_CHUNKS else _NJIT_ONEPASS_CHUNKS
            chunk_q = (n_q + nc - 1) // nc
            rate = mean_hits * 1.25 + 2.0
            if rate < 2.0:
                rate = 2.0
            cap = int(chunk_q * rate)
            if cap < 512:
                cap = 512
            counts = np.empty(n_q, dtype=np.int32)
            buf_ids = np.empty((nc, cap), dtype=np.int32)
            buf_d2 = np.empty((nc, cap) if write_d2 else (1, 1), dtype=np.float32)
            if m == 3:
                overflow = _collect_s_par_3(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radius,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            elif m == 2:
                overflow = _collect_s_par_2(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radius,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            elif m == 6:
                overflow = _collect_s_par_6(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radius,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            else:
                overflow = _collect_s_par_0(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radius,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            offsets, total = _prefix_sum_offsets(counts)
            if total < 0:
                raise OverflowError(
                    "radius search returned more than 2**63 - 2 matches"
                )
            out_ids = np.empty(total, dtype=np.int32)
            out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
            if total > 0:
                _compact_chunks_par(
                    nc,
                    n_q,
                    offsets,
                    overflow,
                    buf_ids,
                    buf_d2,
                    out_ids,
                    out_d2,
                    write_d2,
                )
                if _any_overflow(overflow):
                    if m == 3:
                        _fill_s_par_3(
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
                            overflow,
                        )
                    elif m == 2:
                        _fill_s_par_2(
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
                            overflow,
                        )
                    elif m == 6:
                        _fill_s_par_6(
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
                            overflow,
                        )
                    else:
                        _fill_s_par_0(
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
                            overflow,
                        )
            return offsets, out_ids, out_d2, counts

    counts = radius_counts_scalar_njit(
        points, boxes, split_axes, split_values, queries, radius
    )
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        raise OverflowError("radius search returned more than 2**63 - 2 matches")
    out_ids = np.empty(total, dtype=np.int32)
    out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
    if total > 0:
        par = n_q >= _SERIAL_MAX_QUERIES
        nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
        if m == 3:
            if par:
                _fill_s_par_3(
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
                    empty_mask,
                )
            else:
                _fill_s_ser_3(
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
                    1,
                    empty_mask,
                )
        elif m == 2:
            if par:
                _fill_s_par_2(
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
                    empty_mask,
                )
            else:
                _fill_s_ser_2(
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
                    1,
                    empty_mask,
                )
        elif m == 6:
            if par:
                _fill_s_par_6(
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
                    empty_mask,
                )
            else:
                _fill_s_ser_6(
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
                    1,
                    empty_mask,
                )
        elif par:
            _fill_s_par_0(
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
                empty_mask,
            )
        else:
            _fill_s_ser_0(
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
                1,
                empty_mask,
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
    m = points.shape[1]
    empty_mask = np.empty(0, dtype=np.uint8)
    if n_q >= _ONEPASS_MIN_QUERIES and points.shape[0] > 0:
        step = n_q // 128
        if step < 1:
            step = 1
        n_samp = (n_q + step - 1) // step
        sample_q = np.empty((n_samp, m), dtype=np.float32)
        sample_r = np.empty(n_samp, dtype=np.float32)
        for si in range(n_samp):
            src_i = si * step
            sample_r[si] = radii[src_i]
            for d in range(m):
                sample_q[si, d] = queries[src_i, d]
        if m == 3:
            sample_cnt = _cnt_a_ser_3(
                sample_q, points, boxes, split_axes, split_values, sample_r
            )
        elif m == 2:
            sample_cnt = _cnt_a_ser_2(
                sample_q, points, boxes, split_axes, split_values, sample_r
            )
        elif m == 6:
            sample_cnt = _cnt_a_ser_6(
                sample_q, points, boxes, split_axes, split_values, sample_r
            )
        else:
            sample_cnt = _cnt_a_ser_0(
                sample_q, points, boxes, split_axes, split_values, sample_r
            )
        s_sum = np.int64(0)
        for si in range(n_samp):
            s_sum += np.int64(sample_cnt[si])
        mean_hits = float(s_sum) / float(n_samp)
        max_est = _ONEPASS_MAX_ESTIMATE // 2 if write_d2 else _ONEPASS_MAX_ESTIMATE
        if mean_hits * float(n_q) <= float(max_est):
            nc = n_q if n_q < _NJIT_ONEPASS_CHUNKS else _NJIT_ONEPASS_CHUNKS
            chunk_q = (n_q + nc - 1) // nc
            rate = mean_hits * 1.25 + 2.0
            if rate < 2.0:
                rate = 2.0
            cap = int(chunk_q * rate)
            if cap < 512:
                cap = 512
            counts = np.empty(n_q, dtype=np.int32)
            buf_ids = np.empty((nc, cap), dtype=np.int32)
            buf_d2 = np.empty((nc, cap) if write_d2 else (1, 1), dtype=np.float32)
            if m == 3:
                overflow = _collect_a_par_3(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radii,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            elif m == 2:
                overflow = _collect_a_par_2(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radii,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            elif m == 6:
                overflow = _collect_a_par_6(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radii,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            else:
                overflow = _collect_a_par_0(
                    queries,
                    points,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    radii,
                    counts,
                    buf_ids,
                    buf_d2,
                    write_d2,
                    order,
                    nc,
                )
            offsets, total = _prefix_sum_offsets(counts)
            if total < 0:
                raise OverflowError(
                    "radius search returned more than 2**63 - 2 matches"
                )
            out_ids = np.empty(total, dtype=np.int32)
            out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
            if total > 0:
                _compact_chunks_par(
                    nc,
                    n_q,
                    offsets,
                    overflow,
                    buf_ids,
                    buf_d2,
                    out_ids,
                    out_d2,
                    write_d2,
                )
                if _any_overflow(overflow):
                    if m == 3:
                        _fill_a_par_3(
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
                            overflow,
                        )
                    elif m == 2:
                        _fill_a_par_2(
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
                            overflow,
                        )
                    elif m == 6:
                        _fill_a_par_6(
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
                            overflow,
                        )
                    else:
                        _fill_a_par_0(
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
                            overflow,
                        )
            return offsets, out_ids, out_d2, counts

    counts = radius_counts_array_njit(
        points, boxes, split_axes, split_values, queries, radii
    )
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        raise OverflowError("radius search returned more than 2**63 - 2 matches")
    out_ids = np.empty(total, dtype=np.int32)
    out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
    if total > 0:
        par = n_q >= _SERIAL_MAX_QUERIES
        nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
        if m == 3:
            if par:
                _fill_a_par_3(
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
                    empty_mask,
                )
            else:
                _fill_a_ser_3(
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
                    1,
                    empty_mask,
                )
        elif m == 2:
            if par:
                _fill_a_par_2(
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
                    empty_mask,
                )
            else:
                _fill_a_ser_2(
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
                    1,
                    empty_mask,
                )
        elif m == 6:
            if par:
                _fill_a_par_6(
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
                    empty_mask,
                )
            else:
                _fill_a_ser_6(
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
                    1,
                    empty_mask,
                )
        elif par:
            _fill_a_par_0(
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
                empty_mask,
            )
        else:
            _fill_a_ser_0(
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
                1,
                empty_mask,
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
