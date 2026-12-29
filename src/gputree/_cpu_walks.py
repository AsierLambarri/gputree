"""Generic stack-walk CPU searches and nopython ``@njit`` tree kernels.

Provides dimension-agnostic branch-and-bound traversals (``k``-NN, radius
count, radius fill), CSR prefix-sum utilities, cached serial/parallel stack
runners for small batches / large ``k`` / high ``D`` / OOD blocks, and the
``@njit`` entry kernels consumed by :mod:`gputree._numba_support`.
"""

import math
from functools import cache

import numpy as np
from numba import njit, prange

from ._box_tree import bucket_depth, leaf_depth, leaf_start
from ._cpu_build import _atomic_add_i32, _compile_cached
from ._cpu_sort import (
    _PACK_SORT_CAP,
    _SORT_STACK_CAP,
    ORDER_DISTANCE,
    ORDER_INDEX,
    ORDER_NONE,
    _decode_row,
    _decode_squared,
    _encode_key,
    _heapsort_i64,
    _sift_down_i64,
    _sort_row,
)
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

__all__ = [
    "_F32_PAD",
    "_KEY_PAD",
    "_OFFSET_MAX",
    "_STACK_DEPTH",
    "_STACK_STRIDE",
    "_box_max_d2",
    "_box_min_d2",
    "_closest_one",
    "_count_one",
    "_fill_one",
    "_knn_one",
    "_make_count_runner",
    "_make_fill_runner",
    "_make_knn_runner",
    "_max_row_len",
    "_point_d2",
    "_prefix_sum_offsets",
    "njit_knn_kernel",
    "njit_radius_counts_kernel",
    "njit_radius_fill_kernel",
]

_STACK_DEPTH = 32
# 512-byte per-thread stride avoids 128B spatial-prefetcher false sharing.
_STACK_STRIDE = 128
_KEY_PAD = 64
_F32_PAD = 128
_SERIAL_MAX_QUERIES = 64
_NJIT_MAX_CHUNKS = 256
_OFFSET_MAX = np.int64(9_223_372_036_854_775_807)


# Generic m-axis geometry helpers (internal uncached) ------------------------------


@njit(inline="always")
def _point_d2(points, row, queries, q, m):
    """Squared float32 Euclidean distance from ``points[row]`` to ``queries[q]``."""
    total = np.float32(0.0)
    for ax in range(m):
        diff = points[row, ax] - queries[q, ax]
        total = np.float32(total + diff * diff)
    return total


@njit(inline="always")
def _box_min_d2(boxes, node, queries, q, m):
    """Squared float32 distance from ``queries[q]`` to ``boxes[node]``."""
    z = np.float32(0.0)
    total = z
    for ax in range(m):
        qd = queries[q, ax]
        g = max(z, max(boxes[node, 0, ax] - qd, qd - boxes[node, 1, ax]))
        total = np.float32(total + g * g)
    return total


@njit(inline="always")
def _box_max_d2(boxes, node, queries, q, m):
    """Squared float32 distance from ``queries[q]`` to farthest corner of box."""
    total = np.float32(0.0)
    for ax in range(m):
        qd = queries[q, ax]
        f = max(abs(boxes[node, 0, ax] - qd), abs(qd - boxes[node, 1, ax]))
        total = np.float32(total + f * f)
    return total


# Generic single-query stack walks (internal uncached) -----------------------------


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
            qv = queries[q, ax]
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            if far < boxed:
                fd2 = _box_min_d2(boxes, far, queries, q, m)
            else:
                off = qv - sv
                fd2 = off * off
            if (fd2 < best_d2 or (is_inf and fd2 == best_d2)) and top < _STACK_DEPTH:
                stack_node[top] = far
                stack_dist[top] = fd2
                top += 1
            if near < boxed and not (is_inf and best_row < 0):
                nd2 = _box_min_d2(boxes, near, queries, q, m)
                if nd2 > best_d2 or (not is_inf and nd2 == best_d2):
                    node = np.int32(-1)
                    break
            node = near
        if node < 0:
            continue
        leaf = np.int64(node - buckets)
        s0 = leaf_start(leaf, n, bdepth)
        s1 = leaf_start(leaf + np.int64(1), n, bdepth)
        for row in range(s0, s1):
            d2 = _point_d2(points, row, queries, q, m)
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
            qv = queries[q, ax]
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            if far < boxed:
                fd2 = _box_min_d2(boxes, far, queries, q, m)
            else:
                off = qv - sv
                fd2 = off * off
            if (
                fd2 < cull or (fd2 == cull and (is_inf or fd2 < cutoff))
            ) and top < _STACK_DEPTH:
                stack_node[top] = far
                stack_dist[top] = fd2
                top += 1
            if near < boxed and not (is_inf and cull == cutoff):
                nd2 = _box_min_d2(boxes, near, queries, q, m)
                if nd2 > cull or (not is_inf and nd2 >= cutoff):
                    node = np.int32(-1)
                    break
            node = near
        if node < 0:
            continue
        leaf = np.int64(node - buckets)
        s0 = leaf_start(leaf, n, bdepth)
        s1 = leaf_start(leaf + np.int64(1), n, bdepth)
        for row in range(s0, s1):
            d2 = _point_d2(points, row, queries, q, m)
            if d2 > cull or (not is_inf and d2 >= cutoff):
                continue
            key = _encode_key(d2, np.int32(row))
            if key < keys[0]:
                _sift_down_i64(keys, np.int64(0), k64, key)
                cull = _decode_squared(keys[0])

    if sort_rows:
        _heapsort_i64(keys, np.int64(0), k)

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
):
    """Count matches within ``radius`` for query ``q``."""
    if n <= 0 or not (radius >= np.float32(0.0)):
        return np.int32(0)
    r2 = np.float32(radius) * np.float32(radius)
    if _box_min_d2(boxes, np.int32(1), queries, q, m) > r2:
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
                node < boxed
                and (node == np.int32(1) or node >= bmax_min)
                and _box_max_d2(boxes, node, queries, q, m) <= r2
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
                s0 = leaf_start(leaf, n, bdepth)
                s1 = leaf_start(leaf + np.int64(1), n, bdepth)
                for row in range(s0, s1):
                    if _point_d2(points, row, queries, q, m) <= r2:
                        found += np.int32(1)
                break
            ax = split_axes[node]
            sv = split_values[node]
            qv = queries[q, ax]
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            next_level = level + np.int32(1)
            if far < boxed:
                if _box_min_d2(boxes, far, queries, q, m) <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            else:
                off = qv - sv
                if off * off <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            if near < boxed and _box_min_d2(boxes, near, queries, q, m) > r2:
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
    need_local,
):
    """Write unsorted radius matches of query ``q`` into ``[start_out, stop_out)``.

    Returns the final write cursor (callers sort via :func:`_sort_row`).
    """
    if start_out >= stop_out or n <= 0 or not (radius >= np.float32(0.0)):
        return start_out
    r2 = np.float32(radius) * np.float32(radius)
    if _box_min_d2(boxes, np.int32(1), queries, q, m) > r2:
        return start_out
    cursor = start_out
    need_d2 = write_d2 or need_local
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
                node < boxed
                and (node == np.int32(1) or node >= bmax_min)
                and _box_max_d2(boxes, node, queries, q, m) <= r2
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
                            out_d2[cursor] = _point_d2(points, row, queries, q, m)
                            cursor += 1
                else:
                    for row in range(s0, s1):
                        if cursor < stop_out:
                            out_ids[cursor] = ids[row]
                            local_d2[cursor - start_out] = _point_d2(
                                points, row, queries, q, m
                            )
                            cursor += 1
                break
            if node >= buckets:
                leaf = np.int64(node - buckets)
                s0 = leaf_start(leaf, n, bdepth)
                s1 = leaf_start(leaf + np.int64(1), n, bdepth)
                for row in range(s0, s1):
                    d2 = _point_d2(points, row, queries, q, m)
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
            qv = queries[q, ax]
            left = node << np.int32(1)
            if qv < sv:
                near = left
                far = left + np.int32(1)
            else:
                near = left + np.int32(1)
                far = left
            next_level = level + np.int32(1)
            if far < boxed:
                if _box_min_d2(boxes, far, queries, q, m) <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            else:
                off = qv - sv
                if off * off <= r2 and top < _STACK_DEPTH:
                    stack_node[top] = far
                    stack_level[top] = next_level
                    top += 1
            if near < boxed and _box_min_d2(boxes, near, queries, q, m) > r2:
                break
            node = near
            level = next_level
    return cursor


# CSR offset utilities (cached standalone entry kernels) ---------------------------


@njit(cache=True)
def _prefix_sum_offsets(counts):
    """Return ``(int64 offsets, total)`` or ``total = -1`` on int64 overflow."""
    n = counts.shape[0]
    offsets = np.empty(n + 1, dtype=np.int64)
    acc = np.int64(0)
    offsets[0] = acc
    for i in range(n):
        c = np.int64(counts[i])
        if c > _OFFSET_MAX - acc:
            return offsets, np.int64(-1)
        acc += c
        offsets[i + 1] = acc
    return offsets, acc


@njit(cache=True)
def _max_row_len(offsets):
    """Return the maximum row length ``max(offsets[q + 1] - offsets[q])``."""
    best = np.int64(0)
    for i in range(offsets.shape[0] - 1):
        length = offsets[i + 1] - offsets[i]
        if length > best:
            best = length
    return best


# Cached stack-walk runners (small batches, k > 32, m > 128, bound < inf) ----------


@cache
def _make_knn_runner(is_k1: bool, sort_rows: bool, parallel: bool):
    """Return cached stack-walk k-NN kernel specialized on scalar flags."""
    suffix = f"k{int(is_k1)}_s{int(sort_rows)}_p{int(parallel)}"
    if parallel:

        def _run_par(queries, points, ids, boxes, sa, sv, k, bound, nc, n_threads):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            out_dist = np.empty((n_q, 1 if is_k1 else k), dtype=np.float32)
            out_idx = np.empty((n_q, 1 if is_k1 else k), dtype=np.int32)
            out_cnt = np.empty(n_q, dtype=np.int32)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_dists = np.empty((n_threads, _STACK_STRIDE), dtype=np.float32)
            t_keys = np.empty((n_threads, 1 if is_k1 else k + _KEY_PAD), dtype=np.int64)
            cursor = np.zeros(1, dtype=np.int32)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sd = s_dists[tid]
                tk = t_keys[tid]
                for _ in range(nc):
                    c = _atomic_add_i32(cursor, np.int32(1))
                    if c >= nc:
                        break
                    q0 = (np.int64(c) * n_q) // nc
                    q1 = ((np.int64(c) + 1) * n_q) // nc
                    for q in range(q0, q1):
                        if is_k1:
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
                            )
                        else:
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
                            )
            return out_dist, out_idx, out_cnt

        return _compile_cached(_run_par, suffix, parallel=True)

    def _run_ser(queries, points, ids, boxes, sa, sv, k, bound, nc, n_threads):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        out_dist = np.empty((n_q, 1 if is_k1 else k), dtype=np.float32)
        out_idx = np.empty((n_q, 1 if is_k1 else k), dtype=np.int32)
        out_cnt = np.empty(n_q, dtype=np.int32)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sd = np.empty(_STACK_DEPTH, dtype=np.float32)
        tk = np.empty(1 if is_k1 else k, dtype=np.int64)
        for q in range(n_q):
            if is_k1:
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
                )
            else:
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
                )
        return out_dist, out_idx, out_cnt

    return _compile_cached(_run_ser, suffix, nogil=True)


@cache
def _make_count_runner(is_scalar: bool, parallel: bool):
    """Return cached stack-walk radius-count kernel specialized on scalar flags."""
    suffix = f"s{int(is_scalar)}_p{int(parallel)}"
    if parallel:

        def _run_par(queries, points, boxes, sa, sv, radii, nc, n_threads):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            counts = np.empty(n_q, dtype=np.int32)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            cursor = np.zeros(1, dtype=np.int32)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                for _ in range(nc):
                    c = _atomic_add_i32(cursor, np.int32(1))
                    if c >= nc:
                        break
                    q0 = (np.int64(c) * n_q) // nc
                    q1 = ((np.int64(c) + 1) * n_q) // nc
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
                        )
            return counts

        return _compile_cached(_run_par, suffix, parallel=True)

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
            )
        return counts

    return _compile_cached(_run_ser, suffix, nogil=True)


@cache
def _make_fill_runner(is_scalar: bool, order: int, write_d2: bool, parallel: bool):
    """Return cached stack-walk radius-fill kernel specialized on scalar flags."""
    need_sort = order != ORDER_NONE
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = (order == ORDER_DISTANCE) or (order == ORDER_INDEX and write_d2)
    suffix = f"s{int(is_scalar)}_o{order}_w{int(write_d2)}_p{int(parallel)}"

    if parallel:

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
            max_row,
        ):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            t_local = np.empty(
                (n_threads, max_row + _F32_PAD if need_local else _F32_PAD),
                dtype=np.float32,
            )
            st_lo_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_sort else 1), dtype=np.int64
            )
            st_hi_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_sort else 1), dtype=np.int64
            )
            st_dp_all = np.empty(
                (n_threads, _STACK_STRIDE if need_sort else 1), dtype=np.int32
            )
            kbuf_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1),
                dtype=np.int64,
            )
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            cursor = np.zeros(1, dtype=np.int32)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                ld2 = t_local[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                for _ in range(nc):
                    c = _atomic_add_i32(cursor, np.int32(1))
                    if c >= nc:
                        break
                    q0 = (np.int64(c) * n_q) // nc
                    q1 = ((np.int64(c) + 1) * n_q) // nc
                    for q in range(q0, q1):
                        s0 = offsets[q]
                        s1 = offsets[q + 1]
                        if s0 >= s1:
                            continue
                        rq = r32 if is_scalar else radii[q]
                        cur = _fill_one(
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
                            need_local,
                        )
                        if need_sort:
                            d2_arr = out_d2 if write_d2 else ld2
                            d2_off = s0 if write_d2 else np.int64(0)
                            _sort_row(
                                out_ids,
                                d2_arr,
                                s0,
                                d2_off,
                                cur - s0,
                                order,
                                write_d2,
                                kbuf,
                                slo,
                                shi,
                                sdp,
                            )

        return _compile_cached(_run_par, suffix, parallel=True)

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
        max_row,
    ):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        ld2 = np.empty(max_row if need_local else 1, dtype=np.float32)
        slo = np.empty(_SORT_STACK_CAP if need_sort else 1, dtype=np.int64)
        shi = np.empty(_SORT_STACK_CAP if need_sort else 1, dtype=np.int64)
        sdp = np.empty(_SORT_STACK_CAP if need_sort else 1, dtype=np.int32)
        kbuf = np.empty(_PACK_SORT_CAP if need_pack else 1, dtype=np.int64)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 >= s1:
                continue
            rq = r32 if is_scalar else radii[q]
            cur = _fill_one(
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
                need_local,
            )
            if need_sort:
                d2_arr = out_d2 if write_d2 else ld2
                d2_off = s0 if write_d2 else np.int64(0)
                _sort_row(
                    out_ids,
                    d2_arr,
                    s0,
                    d2_off,
                    cur - s0,
                    order,
                    write_d2,
                    kbuf,
                    slo,
                    shi,
                    sdp,
                )

    return _compile_cached(_run_ser, suffix, nogil=True)


# Nopython @njit entry kernels (zero-objmode support for cpuKDTree in @njit) -------


@cache
def njit_knn_kernel(k_mode: int):
    """Return cached nopython k-NN kernel specialized on ``k_mode``.

    ``k_mode`` is ``1`` for compile-time ``k == 1``, ``2`` for ``k > 1``, or
    ``0`` for dynamic runtime ``k``.
    """
    is_k1 = k_mode == 1
    is_kgt1 = k_mode == 2

    def _knn(
        points, ids, boxes, split_axes, split_values, queries, k, bound, sort_rows
    ):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        if n_q == 0:
            return (
                np.empty((0, k), dtype=np.float32),
                np.empty((0, k), dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        out_dist = np.empty((n_q, k), dtype=np.float32)
        out_idx = np.empty((n_q, k), dtype=np.int32)
        out_cnt = np.empty(n_q, dtype=np.int32)
        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            s_nodes = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            s_dists = np.empty((nc, _STACK_STRIDE), dtype=np.float32)
            t_keys = np.empty((nc, 1 if is_k1 else k + _KEY_PAD), dtype=np.int64)
            for c in prange(nc):
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[c]
                sd = s_dists[c]
                tk = t_keys[c]
                for q in range(q0, q1):
                    if is_k1 or (not is_kgt1 and k == 1):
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
                            bd,
                            bound,
                            sn,
                            sd,
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    else:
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
                        )
            return out_dist, out_idx, out_cnt

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sd = np.empty(_STACK_DEPTH, dtype=np.float32)
        tk = np.empty(1 if is_k1 else max(k, 1), dtype=np.int64)
        for q in range(n_q):
            if is_k1 or (not is_kgt1 and k == 1):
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
                    bd,
                    bound,
                    sn,
                    sd,
                    out_dist,
                    out_idx,
                    out_cnt,
                )
            else:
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
                )
        return out_dist, out_idx, out_cnt

    return _compile_cached(_knn, f"m{k_mode}", parallel=True)


@cache
def njit_radius_counts_kernel(is_scalar: bool):
    """Return cached nopython radius-count kernel for scalar or array radii."""

    def _counts(points, boxes, split_axes, split_values, queries, radii):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        if n_q == 0:
            return np.empty(0, dtype=np.int32)
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        counts = np.empty(n_q, dtype=np.int32)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            s_nodes = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            for c in prange(nc):
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[c]
                sl = s_lvls[c]
                for q in range(q0, q1):
                    rq = r32 if is_scalar else radii[q]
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
                        bd,
                        ld,
                        rq,
                        sn,
                        sl,
                    )
            return counts

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        for q in range(n_q):
            rq = r32 if is_scalar else radii[q]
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
                bd,
                ld,
                rq,
                sn,
                sl,
            )
        return counts

    return _compile_cached(_counts, f"s{int(is_scalar)}", parallel=True)


@cache
def njit_radius_fill_kernel(is_scalar: bool, order_code: int, write_d2: bool):
    """Return cached nopython radius-fill kernel specialized on sort & distance.

    When ``order_code >= 0``, dead sort routines and unused distance paths are
    pruned at compile time; ``order_code == -1`` uses runtime ``order_dyn``.
    """
    use_const_order = order_code >= 0
    const_sort = order_code != ORDER_NONE if use_const_order else True
    const_pack = (
        ((order_code == ORDER_DISTANCE) or (order_code == ORDER_INDEX and write_d2))
        if use_const_order
        else True
    )

    def _fill(
        points,
        ids,
        boxes,
        split_axes,
        split_values,
        queries,
        radii,
        counts,
        order_dyn,
    ):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        if n_q == 0:
            return (
                np.zeros(1, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
            )
        offsets, total = _prefix_sum_offsets(counts)
        if total < 0:
            raise OverflowError("radius search returned more than 2**63 - 2 matches")
        out_ids = np.empty(total, dtype=np.int32)
        out_d2 = np.empty(total if write_d2 else 0, dtype=np.float32)
        if total == 0:
            return offsets, out_ids, out_d2

        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        ord_eff = order_code if use_const_order else order_dyn
        need_local = not write_d2 and ord_eff == ORDER_DISTANCE
        max_row = _max_row_len(offsets) if need_local else np.int64(1)

        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            s_nodes = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            t_local = np.empty((nc, max_row + _F32_PAD), dtype=np.float32)
            st_lo_all = np.empty(
                (nc, _SORT_STACK_CAP if const_sort else 1), dtype=np.int64
            )
            st_hi_all = np.empty(
                (nc, _SORT_STACK_CAP if const_sort else 1), dtype=np.int64
            )
            st_dp_all = np.empty(
                (nc, _STACK_STRIDE if const_sort else 1), dtype=np.int32
            )
            kbuf_all = np.empty(
                (nc, _PACK_SORT_CAP + 64 if const_pack else 1), dtype=np.int64
            )
            for c in prange(nc):
                q0 = (c * n_q) // nc
                q1 = ((c + 1) * n_q) // nc
                sn = s_nodes[c]
                sl = s_lvls[c]
                ld2 = t_local[c]
                slo = st_lo_all[c]
                shi = st_hi_all[c]
                sdp = st_dp_all[c]
                kbuf = kbuf_all[c]
                for q in range(q0, q1):
                    s0 = offsets[q]
                    s1 = offsets[q + 1]
                    if s0 >= s1:
                        continue
                    rq = r32 if is_scalar else radii[q]
                    cur = _fill_one(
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
                        need_local,
                    )
                    if const_sort and ord_eff != ORDER_NONE:
                        d2_arr = out_d2 if write_d2 else ld2
                        d2_off = s0 if write_d2 else np.int64(0)
                        _sort_row(
                            out_ids,
                            d2_arr,
                            s0,
                            d2_off,
                            cur - s0,
                            ord_eff,
                            write_d2,
                            kbuf,
                            slo,
                            shi,
                            sdp,
                        )
            return offsets, out_ids, out_d2

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        ld2 = np.empty(max_row, dtype=np.float32)
        slo = np.empty(_SORT_STACK_CAP if const_sort else 1, dtype=np.int64)
        shi = np.empty(_SORT_STACK_CAP if const_sort else 1, dtype=np.int64)
        sdp = np.empty(_SORT_STACK_CAP if const_sort else 1, dtype=np.int32)
        kbuf = np.empty(_PACK_SORT_CAP if const_pack else 1, dtype=np.int64)
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 >= s1:
                continue
            rq = r32 if is_scalar else radii[q]
            cur = _fill_one(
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
                need_local,
            )
            if const_sort and ord_eff != ORDER_NONE:
                d2_arr = out_d2 if write_d2 else ld2
                d2_off = s0 if write_d2 else np.int64(0)
                _sort_row(
                    out_ids,
                    d2_arr,
                    s0,
                    d2_off,
                    cur - s0,
                    ord_eff,
                    write_d2,
                    kbuf,
                    slo,
                    shi,
                    sdp,
                )
        return offsets, out_ids, out_d2

    tag = "dyn" if order_code < 0 else str(order_code)
    return _compile_cached(
        _fill, f"s{int(is_scalar)}_o{tag}_w{int(write_d2)}", parallel=True
    )
