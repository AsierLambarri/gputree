"""Generic 2-level L2-local cell-batched SIMD CPU search engine.

Routes large query batches in bounded tiles through the tree's top levels into
leaf-sized spatial cells so each core processes co-located query blocks
together, amortizing tree walks across 32–64 queries with 4-axis-blocked L1
SoA SIMD leaf scans and whole-subtree ``box_cell_max_d2`` acceptance across all
dimensions (zero compile-time dimension specialization, exact ``1.0x`` output
RSS via 2-pass radius).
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
from ._cpu_walks import (
    _F32_PAD,
    _STACK_DEPTH,
    _STACK_STRIDE,
    _closest_one,
    _count_one,
    _fill_one,
    _knn_one,
)
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

__all__ = [
    "_CELL_KNN_MAX_K",
    "_CELL_MAX_DIM",
    "_CELL_MIN_QUERIES",
    "_CELL_TILE_COUNT",
    "_CELL_TILE_FILL",
    "_make_cell_count_runner",
    "_make_cell_fill_runner",
    "_make_cell_knn_runner",
]

_CELL_MIN_QUERIES = 4096
_CELL_MAX_DIM = 128
_CELL_KNN_MAX_K = 32
_CELL_BLOCK_RAD = 64
_CELL_BLOCK_KNN = 32
_CELL_MAX_TOP_CAP = 4096
_CELL_TILE_COUNT = 524_288
_CELL_TILE_FILL = 1_048_576
_CELL_BLK_D2_CAP = 16384
_LEAF_SOA_STRIDE = 64


# Generic cell geometry & 4-axis-blocked SoA leaf SIMD helpers (uncached) ----------


@njit(inline="always")
def _route_steps(node, queries, q, sa, sv, steps):
    """Route query ``q`` down ``steps`` split levels from ``node``."""
    for _ in range(steps):
        qv = queries[q, sa[node]]
        left = node << np.int32(1)
        node = left if qv < sv[node] else left + np.int32(1)
    return node


@njit(inline="always")
def _box_cell_min_d2(boxes, node, b_lo, b_hi, m):
    """Squared min distance between ``boxes[node]`` and query cell ``[b_lo, b_hi]``."""
    z = np.float32(0.0)
    total = z
    for ax in range(m):
        g = max(z, max(boxes[node, 0, ax] - b_hi[ax], b_lo[ax] - boxes[node, 1, ax]))
        total = np.float32(total + g * g)
    return total


@njit(inline="always")
def _box_cell_max_d2(boxes, node, b_lo, b_hi, m):
    """Squared max distance between ``boxes[node]`` and query cell ``[b_lo, b_hi]``."""
    total = np.float32(0.0)
    for ax in range(m):
        f = max(
            abs(boxes[node, 0, ax] - b_hi[ax]),
            abs(boxes[node, 1, ax] - b_lo[ax]),
        )
        total = np.float32(total + f * f)
    return total


@njit(inline="always")
def _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, m):
    """Vectorized squared distances from ``m_blk`` block queries to ``boxes[node]``."""
    z = np.float32(0.0)
    lo0 = boxes[node, 0, 0]
    hi0 = boxes[node, 1, 0]
    for j in range(m_blk):
        qv = b_q[0, j]
        g = max(z, max(lo0 - qv, qv - hi0))
        qb_d2[j] = g * g
    for ax in range(1, m):
        loa = boxes[node, 0, ax]
        hia = boxes[node, 1, ax]
        for j in range(m_blk):
            qv = b_q[ax, j]
            g = max(z, max(loa - qv, qv - hia))
            qb_d2[j] = qb_d2[j] + g * g


@njit(inline="always")
def _load_leaf_soa(points, s0, llen, lp, m):
    """Copy ``llen`` points from ``points[s0:s0+llen]`` into L1 SoA ``lp``."""
    for u in range(llen):
        row = s0 + u
        for ax in range(m):
            lp[ax, u] = points[row, ax]


@njit(inline="always")
def _eval_leaf_d2_first(lp, llen, b_q, j, cull, d2t, m):
    """Initialize ``d2t[0:llen]`` with the leading ``m & 3`` (or 4) axes."""
    rem = m & 3
    any_h = np.int32(0)
    if rem == 0:
        q0, q1, q2, q3 = b_q[0, j], b_q[1, j], b_q[2, j], b_q[3, j]
        for u in range(llen):
            x0 = lp[0, u] - q0
            x1 = lp[1, u] - q1
            x2 = lp[2, u] - q2
            x3 = lp[3, u] - q3
            dv = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
            d2t[u] = dv
            any_h |= np.int32(dv <= cull)
        return any_h, 4
    if rem == 3:
        q0, q1, q2 = b_q[0, j], b_q[1, j], b_q[2, j]
        for u in range(llen):
            x0 = lp[0, u] - q0
            x1 = lp[1, u] - q1
            x2 = lp[2, u] - q2
            dv = x0 * x0 + x1 * x1 + x2 * x2
            d2t[u] = dv
            any_h |= np.int32(dv <= cull)
        return any_h, 3
    if rem == 2:
        q0, q1 = b_q[0, j], b_q[1, j]
        for u in range(llen):
            x0 = lp[0, u] - q0
            x1 = lp[1, u] - q1
            dv = x0 * x0 + x1 * x1
            d2t[u] = dv
            any_h |= np.int32(dv <= cull)
        return any_h, 2
    q0 = b_q[0, j]
    for u in range(llen):
        x0 = lp[0, u] - q0
        dv = x0 * x0
        d2t[u] = dv
        any_h |= np.int32(dv <= cull)
    return any_h, 1


@njit(inline="always")
def _eval_leaf_d2_step4(lp, llen, b_q, j, ax, cull, d2t):
    """Accumulate 4 axes starting at ``ax`` into ``d2t``; return any ``<= cull``."""
    q0, q1, q2, q3 = b_q[ax, j], b_q[ax + 1, j], b_q[ax + 2, j], b_q[ax + 3, j]
    any_h = np.int32(0)
    for u in range(llen):
        x0 = lp[ax, u] - q0
        x1 = lp[ax + 1, u] - q1
        x2 = lp[ax + 2, u] - q2
        x3 = lp[ax + 3, u] - q3
        dv = d2t[u] + x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
        d2t[u] = dv
        any_h |= np.int32(dv <= cull)
    return any_h


@njit(inline="always")
def _eval_leaf_d2(lp, llen, b_q, j, cull, d2t, m):
    """4-axis-blocked generic SoA distance eval (exact left-to-right float32).

    Evaluates ``d2t[0:llen]`` for query ``b_q[:, j]`` against ``llen`` leaf
    points, early-exiting every 4 axes once no point can stay ``<= cull``.
    Returns non-zero iff at least one leaf point satisfies ``d2 <= cull``.
    """
    any_h, ax = _eval_leaf_d2_first(lp, llen, b_q, j, cull, d2t, m)
    if any_h == 0 or ax >= m:
        return any_h
    while ax < m:
        any_h = _eval_leaf_d2_step4(lp, llen, b_q, j, ax, cull, d2t)
        if any_h == 0:
            return np.int32(0)
        ax += 4
    return any_h


@njit(inline="always")
def _count_leaf_query(lp, llen, b_q, j, rq2, d2t, m):
    """4-axis-blocked generic SoA radius count with fused final-pass reduction."""
    if m <= 4:
        acc = np.int32(0)
        if m == 3:
            q0, q1, q2 = b_q[0, j], b_q[1, j], b_q[2, j]
            for u in range(llen):
                x0 = lp[0, u] - q0
                x1 = lp[1, u] - q1
                x2 = lp[2, u] - q2
                acc += np.int32(x0 * x0 + x1 * x1 + x2 * x2 <= rq2)
        elif m == 2:
            q0, q1 = b_q[0, j], b_q[1, j]
            for u in range(llen):
                x0 = lp[0, u] - q0
                x1 = lp[1, u] - q1
                acc += np.int32(x0 * x0 + x1 * x1 <= rq2)
        elif m == 4:
            q0, q1, q2, q3 = b_q[0, j], b_q[1, j], b_q[2, j], b_q[3, j]
            for u in range(llen):
                x0 = lp[0, u] - q0
                x1 = lp[1, u] - q1
                x2 = lp[2, u] - q2
                x3 = lp[3, u] - q3
                acc += np.int32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 <= rq2)
        else:
            q0 = b_q[0, j]
            for u in range(llen):
                x0 = lp[0, u] - q0
                acc += np.int32(x0 * x0 <= rq2)
        return acc

    any_h, ax = _eval_leaf_d2_first(lp, llen, b_q, j, rq2, d2t, m)
    if any_h == 0:
        return np.int32(0)
    while ax + 4 < m:
        if _eval_leaf_d2_step4(lp, llen, b_q, j, ax, rq2, d2t) == 0:
            return np.int32(0)
        ax += 4

    q0, q1, q2, q3 = b_q[ax, j], b_q[ax + 1, j], b_q[ax + 2, j], b_q[ax + 3, j]
    acc = np.int32(0)
    for u in range(llen):
        x0 = lp[ax, u] - q0
        x1 = lp[ax + 1, u] - q1
        x2 = lp[ax + 2, u] - q2
        x3 = lp[ax + 3, u] - q3
        acc += np.int32(d2t[u] + x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 <= rq2)
    return acc


# Tile routing, LCA anchoring & task-splitting helpers (uncached) ------------------


@njit
def _choose_tile_cell_depths(rem_d, t_len, require_leaf):
    """Choose ``(top_d, sub_d)`` for remaining tree depth ``rem_d`` and tile length."""
    if require_leaf:
        total_d = rem_d
    else:
        target_cells = t_len >> 5
        if target_cells < 32:
            target_cells = 32
        target_d = 0
        while (1 << target_d) < target_cells:
            target_d += 1
        total_d = rem_d if rem_d < target_d else target_d
    if total_d <= 0:
        return 0, 0
    if total_d <= 6:
        return total_d, 0
    top_d = 7 if total_d >= 13 else (6 if total_d >= 10 else 5)
    sub_d = total_d - top_d
    if sub_d > 8:
        top_d = total_d - 8
        sub_d = 8
    return top_d, sub_d


@njit
def _bbox_scan_plain(queries, start, stop, d, lo, hi):
    """Compute per-axis ``[lo, hi]`` bounding box of ``queries[start:stop]``."""
    for ax in range(d):
        lo[ax] = np.float32(np.inf)
        hi[ax] = np.float32(-np.inf)
    for q in range(start, stop):
        for ax in range(d):
            v = queries[q, ax]
            if v < lo[ax]:
                lo[ax] = v
            if v > hi[ax]:
                hi[ax] = v


@njit(inline="always")
def _bbox_scan_radii(
    queries, radii, counts, tile_start, s, e, d, lo, hi, is_scalar, r_init
):
    """Scan ``[tile_start + s, tile_start + e)`` bbox + max radius, flagging NaNs."""
    for ax in range(d):
        lo[ax] = np.float32(np.inf)
        hi[ax] = np.float32(-np.inf)
    rm = r_init
    for i in range(s, e):
        q = tile_start + i
        if not is_scalar:
            rq = radii[q]
            if not (rq >= np.float32(0.0)):
                counts[q] = np.int32(-1)
                continue
            if rq > rm:
                rm = rq
        for ax in range(d):
            v = queries[q, ax]
            if v < lo[ax]:
                lo[ax] = v
            if v > hi[ax]:
                hi[ax] = v
    return rm


@njit(inline="always")
def _bbox_scan_offsets(
    queries, radii, offsets, tile_start, s, e, d, lo, hi, is_scalar, r_init
):
    """Scan bbox + max radius of non-empty rows in ``tile_start + [s, e)``."""
    for ax in range(d):
        lo[ax] = np.float32(np.inf)
        hi[ax] = np.float32(-np.inf)
    rm = r_init
    for i in range(s, e):
        q = tile_start + i
        if offsets[q] < offsets[q + 1]:
            if not is_scalar:
                rq = radii[q]
                if rq > rm:
                    rm = rq
            for ax in range(d):
                v = queries[q, ax]
                if v < lo[ax]:
                    lo[ax] = v
                if v > hi[ax]:
                    hi[ax] = v
    return rm


@njit
def _merge_thread_bboxes(b_lo_all, b_hi_all, q_lo, q_hi, n_threads, d):
    """Reduce per-thread ``(b_lo_all, b_hi_all)`` into ``(q_lo, q_hi)``."""
    for ax in range(d):
        q_lo[ax] = np.float32(np.inf)
        q_hi[ax] = np.float32(-np.inf)
    for t in range(n_threads):
        for ax in range(d):
            if b_lo_all[t, ax] < q_lo[ax]:
                q_lo[ax] = b_lo_all[t, ax]
            if b_hi_all[t, ax] > q_hi[ax]:
                q_hi[ax] = b_hi_all[t, ax]


@njit(inline="always")
def _cell_is_outlier(boxes, own_node, b_lo, b_hi, r_max, d):
    """Return True when query block ``[b_lo, b_hi]`` stretches far past its cell."""
    z0 = np.float32(0.0)
    two = np.float32(2.0)
    for ax in range(d):
        olo = boxes[own_node, 0, ax]
        ohi = boxes[own_node, 1, ax]
        lim = two * (ohi - olo + r_max)
        if b_hi[ax] - b_lo[ax] > lim:
            return True
        g = max(z0, max(olo - b_hi[ax], b_lo[ax] - ohi))
        if g > lim:
            return True
    return False


@njit
def _find_lca_from_bbox(q_lo, q_hi, boxes, sa, sv, ld, d, r_lim):
    """Return ``(anchor, anchor_d)`` LCA of ``[q_lo, q_hi]``, or ``(-1, 0)`` OOD."""
    anchor = np.int32(1)
    anchor_d = 0
    while anchor_d < ld:
        ax = sa[anchor]
        val = sv[anchor]
        if q_hi[ax] < val:
            anchor = anchor << np.int32(1)
            anchor_d += 1
        elif q_lo[ax] >= val:
            anchor = (anchor << np.int32(1)) | np.int32(1)
            anchor_d += 1
        else:
            break
    if anchor_d == ld and _cell_is_outlier(boxes, anchor, q_lo, q_hi, r_lim, d):
        return np.int32(-1), 0
    return anchor, anchor_d


@njit
def _prefix_sum_top_cells(t_hist, t_write, top_off, n_threads, n_top):
    """Exclusive prefix-sum per-thread top-cell histograms and return ``max_tc``."""
    acc = np.int32(0)
    top_off[0] = np.int32(0)
    max_tc = np.int32(0)
    for c in range(n_top):
        c_start = acc
        for t in range(n_threads):
            t_write[t, c] = acc
            acc += t_hist[t, c]
        top_off[c + 1] = acc
        c_len = acc - c_start
        if c_len > max_tc:
            max_tc = c_len
    return max_tc


@njit(inline="always")
def _route_sub_cells(
    queries, t_order, seg_s, seg_len, base_node, t_sub_d, sa, sv, sh, so, ls, lo
):
    """Bucket ``t_order[seg_s : seg_s + seg_len]`` into ``2**t_sub_d`` sub-cells."""
    if t_sub_d == 0:
        so[0] = np.int32(0)
        so[1] = np.int32(seg_len)
        for i in range(seg_len):
            lo[i] = t_order[seg_s + i]
        return np.int32(1), base_node
    n_sub = np.int32(1 << t_sub_d)
    for sc in range(n_sub):
        sh[sc] = np.int32(0)
    sub_base = base_node << np.int32(t_sub_d)
    for i in range(seg_len):
        q = t_order[seg_s + i]
        sc = _route_steps(base_node, queries, q, sa, sv, t_sub_d) - sub_base
        ls[i] = np.uint8(sc)
        sh[sc] += np.int32(1)
    sacc = np.int32(0)
    so[0] = np.int32(0)
    for sc in range(n_sub):
        cnt_sc = sh[sc]
        sh[sc] = sacc
        sacc += cnt_sc
        so[sc + 1] = sacc
    for i in range(seg_len):
        sc = int(ls[i])
        pos = sh[sc]
        sh[sc] = pos + np.int32(1)
        lo[pos] = t_order[seg_s + i]
    return n_sub, sub_base


@njit
def _build_cell_tasks(
    queries,
    t_order,
    top_off,
    top_base,
    n_top,
    sub_d,
    sa,
    sv,
    chunk_cap,
    max_tc,
    task_node,
    task_sub_d,
    task_s,
    task_e,
):
    """Build balanced work-stealing tasks from top-level cells, splitting heavy ones."""
    n_tasks = np.int32(0)
    if max_tc <= chunk_cap:
        for c in range(n_top):
            tc0 = top_off[c]
            tc1 = top_off[c + 1]
            if tc0 < tc1:
                task_node[n_tasks] = top_base + np.int32(c)
                task_sub_d[n_tasks] = np.int8(sub_d)
                task_s[n_tasks] = tc0
                task_e[n_tasks] = tc1
                n_tasks += np.int32(1)
        return n_tasks

    t_aux = np.empty(max_tc, dtype=np.int32)
    ch_tag = np.empty(max_tc, dtype=np.uint8)
    ch_hist = np.empty(16, dtype=np.int32)
    ch_off = np.empty(17, dtype=np.int32)
    for c in range(n_top):
        tc0 = top_off[c]
        tc1 = top_off[c + 1]
        c_len = tc1 - tc0
        if c_len <= 0:
            continue
        node_c = top_base + np.int32(c)
        if c_len <= chunk_cap:
            task_node[n_tasks] = node_c
            task_sub_d[n_tasks] = np.int8(sub_d)
            task_s[n_tasks] = tc0
            task_e[n_tasks] = tc1
            n_tasks += np.int32(1)
        elif sub_d > 0:
            split_d = 4 if sub_d >= 4 else sub_d
            n_ch = np.int32(1 << split_d)
            ch_base = node_c << np.int32(split_d)
            rem_sub = np.int8(sub_d - split_d)
            for ch in range(n_ch):
                ch_hist[ch] = np.int32(0)
            for i in range(c_len):
                q = t_order[tc0 + i]
                ch = _route_steps(node_c, queries, q, sa, sv, split_d) - ch_base
                ch_tag[i] = np.uint8(ch)
                ch_hist[ch] += np.int32(1)
            cacc = np.int32(0)
            ch_off[0] = np.int32(0)
            for ch in range(n_ch):
                cnt_ch = ch_hist[ch]
                ch_hist[ch] = cacc
                cacc += cnt_ch
                ch_off[ch + 1] = cacc
            for i in range(c_len):
                ch = int(ch_tag[i])
                pos = ch_hist[ch]
                ch_hist[ch] = pos + np.int32(1)
                t_aux[pos] = t_order[tc0 + i]
            for i in range(c_len):
                t_order[tc0 + i] = t_aux[i]
            for ch in range(n_ch):
                cs0 = tc0 + ch_off[ch]
                cs1 = tc0 + ch_off[ch + 1]
                if cs0 >= cs1:
                    continue
                ch_node = ch_base + np.int32(ch)
                s = cs0
                while s < cs1:
                    e = min(s + chunk_cap, cs1)
                    task_node[n_tasks] = ch_node
                    task_sub_d[n_tasks] = rem_sub
                    task_s[n_tasks] = s
                    task_e[n_tasks] = e
                    n_tasks += np.int32(1)
                    s = e
        else:
            s = tc0
            while s < tc1:
                e = min(s + chunk_cap, tc1)
                task_node[n_tasks] = node_c
                task_sub_d[n_tasks] = np.int8(0)
                task_s[n_tasks] = s
                task_e[n_tasks] = e
                n_tasks += np.int32(1)
                s = e
    return n_tasks


@njit
def _cell_tile_params(n, tile_size, n_threads, min_chunk):
    """Return ``(ld, bd, boxed, leaves, buckets, max_n_top, chunk_cap, max_tasks)``."""
    ld = leaf_depth(n)
    bd = bucket_depth(n)
    boxed = np.int32(2 << ld)
    leaves = np.int32(1 << ld)
    buckets = np.int32(1 << bd)
    max_top_d = 7 if ld - 8 < 7 else ld - 8
    max_n_top = np.int32(1 << max_top_d)
    chunk_cap = tile_size // max(n_threads * 2, 16)
    if chunk_cap < min_chunk:
        chunk_cap = min_chunk
    if chunk_cap > _CELL_MAX_TOP_CAP:
        chunk_cap = _CELL_MAX_TOP_CAP
    max_tasks = int(max_n_top) + 17 * ((tile_size + chunk_cap - 1) // chunk_cap) + 32
    return ld, bd, boxed, leaves, buckets, max_n_top, chunk_cap, max_tasks


# Per-block cell traversal cores (inlined into specialized cached runners) ---------


@njit(inline="always")
def _cell_count_block(
    m_blk,
    b_q,
    b_r2,
    is_scalar,
    r2_s,
    r2_max,
    r2_min,
    b_lo,
    b_hi,
    cnt_b,
    points,
    boxes,
    n,
    d,
    ld,
    leaves,
    sn,
    sl,
    lp,
    d2t,
    qb_d2,
):
    """Count radius matches for one cell query block via generic SIMD leaf scans."""
    sn[0] = np.int32(1)
    sl[0] = np.int32(0)
    top = 1
    while top > 0:
        top -= 1
        node = sn[top]
        level = sl[top]
        if _box_cell_min_d2(boxes, node, b_lo, b_hi, d) > r2_max:
            continue
        if _box_cell_max_d2(boxes, node, b_lo, b_hi, d) <= r2_min:
            first_leaf = np.int64(node - (np.int32(1) << level)) << np.int64(ld - level)
            span_leaves = np.int64(1) << np.int64(ld - level)
            sub_n = np.int32(
                leaf_start(first_leaf + span_leaves, n, ld)
                - leaf_start(first_leaf, n, ld)
            )
            for j in range(m_blk):
                cnt_b[j] += sub_n
            continue
        if node >= leaves:
            leaf = np.int64(node - leaves)
            s0 = leaf_start(leaf, n, ld)
            s1 = leaf_start(leaf + np.int64(1), n, ld)
            llen = int(s1 - s0)
            _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, d)
            loaded = False
            for j in range(m_blk):
                rq2 = r2_s if is_scalar else b_r2[j]
                if qb_d2[j] <= rq2:
                    if not loaded:
                        _load_leaf_soa(points, s0, llen, lp, d)
                        loaded = True
                    cnt_b[j] += _count_leaf_query(lp, llen, b_q, j, rq2, d2t, d)
        else:
            left = node << np.int32(1)
            nl = level + np.int32(1)
            sn[top] = left + np.int32(1)
            sl[top] = nl
            top += 1
            sn[top] = left
            sl[top] = nl
            top += 1


@njit(inline="always")
def _cell_fill_block(
    meta,
    b_q,
    b_r2,
    b_lo,
    b_hi,
    cur_b,
    end_b,
    roff_b,
    loff_b,
    points,
    ids,
    boxes,
    sn,
    sl,
    lp,
    d2t,
    qb_d2,
    out_ids,
    out_d2,
    ld2,
    kbuf,
    slo,
    shi,
    sdp,
):
    """Fill and sort radius matches for one cell query block."""
    (
        m_blk,
        is_scalar,
        r2_s,
        r2_max,
        r2_min,
        n,
        d,
        ld,
        leaves,
        order,
        write_d2,
        need_local,
    ) = meta
    need_d2 = write_d2 or need_local
    sn[0] = np.int32(1)
    sl[0] = np.int32(0)
    top = 1
    while top > 0:
        top -= 1
        node = sn[top]
        level = sl[top]
        if _box_cell_min_d2(boxes, node, b_lo, b_hi, d) > r2_max:
            continue
        if not need_d2 and _box_cell_max_d2(boxes, node, b_lo, b_hi, d) <= r2_min:
            first_leaf = np.int64(node - (np.int32(1) << level)) << np.int64(ld - level)
            span_leaves = np.int64(1) << np.int64(ld - level)
            s0 = leaf_start(first_leaf, n, ld)
            s1 = leaf_start(first_leaf + span_leaves, n, ld)
            for j in range(m_blk):
                cur = cur_b[j]
                e_j = end_b[j]
                for row in range(s0, s1):
                    if cur >= e_j:
                        break
                    out_ids[cur] = ids[row]
                    cur += 1
                cur_b[j] = cur
            continue
        if node >= leaves:
            leaf = np.int64(node - leaves)
            s0 = leaf_start(leaf, n, ld)
            s1 = leaf_start(leaf + np.int64(1), n, ld)
            llen = int(s1 - s0)
            _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, d)
            loaded = False
            for j in range(m_blk):
                cur = cur_b[j]
                e_j = end_b[j]
                if cur >= e_j:
                    continue
                rq2 = r2_s if is_scalar else b_r2[j]
                if qb_d2[j] > rq2:
                    continue
                if not loaded:
                    _load_leaf_soa(points, s0, llen, lp, d)
                    loaded = True
                if _eval_leaf_d2(lp, llen, b_q, j, rq2, d2t, d) != 0:
                    r0 = roff_b[j]
                    l0 = loff_b[j]
                    for u in range(llen):
                        dv = d2t[u]
                        if dv <= rq2:
                            out_ids[cur] = ids[s0 + u]
                            if write_d2:
                                out_d2[cur] = dv
                            elif need_local:
                                ld2[l0 + (cur - r0)] = dv
                            cur += 1
                            if cur >= e_j:
                                break
                    cur_b[j] = cur
        else:
            left = node << np.int32(1)
            nl = level + np.int32(1)
            sn[top] = left + np.int32(1)
            sl[top] = nl
            top += 1
            sn[top] = left
            sl[top] = nl
            top += 1

    if order != ORDER_NONE:
        for j in range(m_blk):
            r0 = roff_b[j]
            n_row = cur_b[j] - r0
            if n_row > 1:
                d2_arr = out_d2 if write_d2 else ld2
                d2_off = r0 if write_d2 else loff_b[j]
                _sort_row(
                    out_ids,
                    d2_arr,
                    r0,
                    d2_off,
                    n_row,
                    order,
                    write_d2,
                    kbuf,
                    slo,
                    shi,
                    sdp,
                )


@njit(inline="always")
def _cell_knn_block(
    meta,
    lo,
    b_q,
    b_lo,
    b_hi,
    cull_b,
    row_b,
    keys_b,
    points,
    ids,
    boxes,
    sn,
    sd,
    lp,
    d2t,
    qb_d2,
    out_dist,
    out_idx,
    out_cnt,
):
    """Answer k-NN for one cell query block via own-leaf seed + near-first walk."""
    m_blk, p, own_node, os0, olen, n, d, ld, leaves, k, is_k1, sort_rows = meta
    z0 = np.float32(0.0)
    k64 = np.int64(k)
    empty = _encode_key(np.float32(math.inf), np.int32(-1))

    # Step 1: Scan own leaf in L1 SoA to seed tight finite per-query culls.
    _load_leaf_soa(points, os0, olen, lp, d)
    cell_cull = z0
    if is_k1:
        for j in range(m_blk):
            _eval_leaf_d2(lp, olen, b_q, j, np.float32(math.inf), d2t, d)
            bd2 = np.float32(math.inf)
            brow = np.int32(-1)
            for u in range(olen):
                dv = d2t[u]
                if dv < bd2:
                    bd2 = dv
                    brow = np.int32(os0 + u)
            cull_b[j] = bd2
            row_b[j] = brow
            if bd2 > cell_cull:
                cell_cull = bd2
    else:
        for j in range(m_blk):
            koff = np.int64(j) * k64
            for slot in range(k):
                keys_b[koff + slot] = empty
            _eval_leaf_d2(lp, olen, b_q, j, np.float32(math.inf), d2t, d)
            cull = np.float32(math.inf)
            for u in range(olen):
                dv = d2t[u]
                if dv <= cull:
                    key = _encode_key(dv, np.int32(os0 + u))
                    if key < keys_b[koff]:
                        _sift_down_i64(keys_b, koff, k64, key)
                        cull = _decode_squared(keys_b[koff])
            cull_b[j] = cull
            if cull > cell_cull:
                cell_cull = cull

    # Step 2: Single near-first tree walk skipping own_node.
    sn[0] = np.int32(1)
    sd[0] = z0
    top = 1
    while top > 0:
        top -= 1
        if sd[top] > cell_cull:
            continue
        node = sn[top]
        while node < leaves:
            left = node << np.int32(1)
            right = left + np.int32(1)
            ld2 = _box_cell_min_d2(boxes, left, b_lo, b_hi, d)
            rd2 = _box_cell_min_d2(boxes, right, b_lo, b_hi, d)
            if ld2 <= rd2:
                near, nd2, far, fd2 = left, ld2, right, rd2
            else:
                near, nd2, far, fd2 = right, rd2, left, ld2
            if fd2 <= cell_cull and top < _STACK_DEPTH:
                sn[top] = far
                sd[top] = fd2
                top += 1
            if nd2 > cell_cull:
                node = np.int32(-1)
                break
            node = near
        if node < 0 or node == own_node:
            continue
        leaf = np.int64(node - leaves)
        ls0 = leaf_start(leaf, n, ld)
        ls1 = leaf_start(leaf + np.int64(1), n, ld)
        llen = int(ls1 - ls0)
        _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, d)
        loaded = False
        new_cc = z0
        for j in range(m_blk):
            cull = cull_b[j]
            if qb_d2[j] <= cull:
                if not loaded:
                    _load_leaf_soa(points, ls0, llen, lp, d)
                    loaded = True
                if _eval_leaf_d2(lp, llen, b_q, j, cull, d2t, d) != 0:
                    if is_k1:
                        brow = row_b[j]
                        for u in range(llen):
                            dv = d2t[u]
                            row_i = np.int32(ls0 + u)
                            if dv < cull or (dv == cull and row_i < brow):
                                cull = dv
                                brow = row_i
                        cull_b[j] = cull
                        row_b[j] = brow
                    else:
                        koff = np.int64(j) * k64
                        for u in range(llen):
                            dv = d2t[u]
                            if dv <= cull:
                                key = _encode_key(dv, np.int32(ls0 + u))
                                if key < keys_b[koff]:
                                    _sift_down_i64(keys_b, koff, k64, key)
                                    cull = _decode_squared(keys_b[koff])
                        cull_b[j] = cull
            if cull > new_cc:
                new_cc = cull
        cell_cull = new_cc

    # Step 3: Emit results.
    if is_k1:
        for j in range(m_blk):
            q = lo[p + j]
            out_dist[q, 0] = cull_b[j]
            out_idx[q, 0] = ids[row_b[j]]
            out_cnt[q] = np.int32(1)
    else:
        for j in range(m_blk):
            q = lo[p + j]
            koff = np.int64(j) * k64
            if sort_rows:
                _heapsort_i64(keys_b, koff, k)
            found = np.int32(0)
            for slot in range(k):
                key = keys_b[koff + slot]
                r_idx = _decode_row(key)
                if r_idx >= 0:
                    out_dist[q, slot] = _decode_squared(key)
                    out_idx[q, slot] = ids[r_idx]
                    found += np.int32(1)
                else:
                    out_dist[q, slot] = np.float32(math.inf)
                    out_idx[q, slot] = np.int32(-1)
            out_cnt[q] = found


# Cached cell-batched runners (scalar-only factories; zero dim_tag) ----------------


@cache
def _make_cell_count_runner(is_scalar: bool):
    """Return cached generic 2-level L2-local cell-batched radius-count kernel."""

    def _run_cell_count(queries, points, boxes, sa, sv, radii, n_threads, tile_size):
        n_q = queries.shape[0]
        n, d = points.shape
        pad_m = (d + 15) & ~15
        ld, bd, boxed, leaves, buckets, max_n_top, chunk_cap, max_tasks = (
            _cell_tile_params(n, tile_size, n_threads, _CELL_BLOCK_RAD * 4)
        )
        max_n_sub = np.int32(256)
        loc_cap = chunk_cap

        counts = np.zeros(n_q, dtype=np.int32)
        if is_scalar and not (radii >= np.float32(0.0)):
            return counts
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        r2_s = r32_s * r32_s

        t_order = np.empty(tile_size, dtype=np.int32)
        t_hist = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        top_off = np.empty(max_n_top + 1, dtype=np.int32)
        t_write = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        task_node = np.empty(max_tasks, dtype=np.int32)
        task_sub_d = np.empty(max_tasks, dtype=np.int8)
        task_s = np.empty(max_tasks, dtype=np.int32)
        task_e = np.empty(max_tasks, dtype=np.int32)
        q_lo = np.empty(pad_m, dtype=np.float32)
        q_hi = np.empty(pad_m, dtype=np.float32)
        r_max_t = np.empty(n_threads, dtype=np.float32)

        s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        sub_hist = np.empty((n_threads, max_n_sub + 32), dtype=np.int32)
        sub_off = np.empty((n_threads, max_n_sub + 33), dtype=np.int32)
        loc_sub = np.empty((n_threads, loc_cap), dtype=np.uint8)
        loc_ord = np.empty((n_threads, loc_cap), dtype=np.int32)

        b_q_all = np.empty((n_threads, d, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        b_r2_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        b_cnt_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int32)
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty((n_threads, d, _LEAF_SOA_STRIDE), dtype=np.float32)
        d2t_all = np.empty((n_threads, 128), dtype=np.float32)
        qb_d2_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        tc_cursor = np.zeros(1, dtype=np.int32)

        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            r_lim = r32_s if is_scalar else np.float32(0.0)
            if t_len * d <= 65536:
                r_lim = _bbox_scan_radii(
                    queries,
                    radii,
                    counts,
                    tile_start,
                    0,
                    t_len,
                    d,
                    q_lo,
                    q_hi,
                    is_scalar,
                    r_lim,
                )
            else:
                for t in prange(n_threads):
                    s = t * chunk
                    e = min(s + chunk, t_len)
                    r_max_t[t] = _bbox_scan_radii(
                        queries,
                        radii,
                        counts,
                        tile_start,
                        s,
                        e,
                        d,
                        b_lo_all[t],
                        b_hi_all[t],
                        is_scalar,
                        r32_s if is_scalar else np.float32(0.0),
                    )
                _merge_thread_bboxes(b_lo_all, b_hi_all, q_lo, q_hi, n_threads, d)
                if not is_scalar:
                    for t in range(n_threads):
                        if r_max_t[t] > r_lim:
                            r_lim = r_max_t[t]
            if q_lo[0] > q_hi[0]:
                for i in range(t_len):
                    counts[tile_start + i] = np.int32(0)
                continue

            anchor, anchor_d = _find_lca_from_bbox(
                q_lo, q_hi, boxes, sa, sv, ld, d, r_lim
            )
            if anchor < 0:
                n_blk = (t_len + _CELL_BLOCK_RAD - 1) // _CELL_BLOCK_RAD
                tc_cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sl = s_lvls[tid]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + int(b) * _CELL_BLOCK_RAD
                        b1 = min(b0 + _CELL_BLOCK_RAD, tile_start + t_len)
                        for q in range(b0, b1):
                            if counts[q] < 0:
                                counts[q] = np.int32(0)
                                continue
                            rq = r32_s if is_scalar else radii[q]
                            counts[q] = _count_one(
                                queries,
                                q,
                                points,
                                boxes,
                                sa,
                                sv,
                                n,
                                d,
                                boxed,
                                buckets,
                                bd,
                                ld,
                                rq,
                                sn,
                                sl,
                            )
                continue

            top_d, tile_sub_d = _choose_tile_cell_depths(ld - anchor_d, t_len, False)
            n_top = np.int32(1 << top_d)
            top_base = anchor << np.int32(top_d)
            for t in prange(n_threads):
                for c in range(n_top):
                    t_hist[t, c] = np.int32(0)
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    if not is_scalar and counts[q] < 0:
                        continue
                    cid = _route_steps(anchor, queries, q, sa, sv, top_d) - top_base
                    counts[q] = cid
                    t_hist[t, cid] += np.int32(1)
            max_tc = _prefix_sum_top_cells(t_hist, t_write, top_off, n_threads, n_top)
            for t in prange(n_threads):
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    cid = counts[q]
                    if cid >= 0:
                        pos = t_write[t, cid]
                        t_write[t, cid] = pos + np.int32(1)
                        t_order[pos] = np.int32(q)
                    counts[q] = np.int32(0)
            n_tasks = _build_cell_tasks(
                queries,
                t_order,
                top_off,
                top_base,
                n_top,
                tile_sub_d,
                sa,
                sv,
                chunk_cap,
                max_tc,
                task_node,
                task_sub_d,
                task_s,
                task_e,
            )

            tc_cursor[0] = np.int32(0)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                b_q = b_q_all[tid]
                b_r2 = b_r2_all[tid]
                cnt_b = b_cnt_all[tid]
                b_lo = b_lo_all[tid]
                b_hi = b_hi_all[tid]
                lp = lp_all[tid]
                d2t = d2t_all[tid]
                qb_d2 = qb_d2_all[tid]
                sh = sub_hist[tid]
                so = sub_off[tid]
                ls = loc_sub[tid]
                lo = loc_ord[tid]
                for _ in range(n_tasks):
                    ti = _atomic_add_i32(tc_cursor, np.int32(1))
                    if ti >= n_tasks:
                        break
                    base_node = task_node[ti]
                    t_sub_d = int(task_sub_d[ti])
                    tc0 = task_s[ti]
                    tc1 = task_e[ti]
                    seg_s = tc0
                    while seg_s < tc1:
                        seg_e = min(seg_s + loc_cap, tc1)
                        n_sub, sub_base = _route_sub_cells(
                            queries,
                            t_order,
                            seg_s,
                            seg_e - seg_s,
                            base_node,
                            t_sub_d,
                            sa,
                            sv,
                            sh,
                            so,
                            ls,
                            lo,
                        )
                        for sc in range(n_sub):
                            c0 = so[sc]
                            c1 = so[sc + 1]
                            if c0 >= c1:
                                continue
                            own_node = sub_base + np.int32(sc)
                            p = c0
                            while p < c1:
                                p_end = min(p + _CELL_BLOCK_RAD, c1)
                                m_blk = p_end - p
                                for ax in range(d):
                                    b_lo[ax] = np.float32(np.inf)
                                    b_hi[ax] = np.float32(-np.inf)
                                r_max = r32_s if is_scalar else np.float32(0.0)
                                r_min = r32_s if is_scalar else np.float32(np.inf)
                                for j in range(m_blk):
                                    q = lo[p + j]
                                    cnt_b[j] = np.int32(0)
                                    for ax in range(d):
                                        v = queries[q, ax]
                                        b_q[ax, j] = v
                                        if v < b_lo[ax]:
                                            b_lo[ax] = v
                                        if v > b_hi[ax]:
                                            b_hi[ax] = v
                                    if not is_scalar:
                                        rq = np.float32(radii[q])
                                        b_r2[j] = rq * rq
                                        if rq > r_max:
                                            r_max = rq
                                        if rq < r_min:
                                            r_min = rq

                                if (
                                    not is_scalar and r_max > np.float32(2.0) * r_min
                                ) or _cell_is_outlier(
                                    boxes, own_node, b_lo, b_hi, r_max, d
                                ):
                                    for j in range(m_blk):
                                        q = lo[p + j]
                                        rq = r32_s if is_scalar else radii[q]
                                        counts[q] = _count_one(
                                            queries,
                                            q,
                                            points,
                                            boxes,
                                            sa,
                                            sv,
                                            n,
                                            d,
                                            boxed,
                                            buckets,
                                            bd,
                                            ld,
                                            rq,
                                            sn,
                                            sl,
                                        )
                                    p = p_end
                                    continue

                                r2_max = r2_s if is_scalar else (r_max * r_max)
                                r2_min = r2_s if is_scalar else (r_min * r_min)
                                _cell_count_block(
                                    m_blk,
                                    b_q,
                                    b_r2,
                                    is_scalar,
                                    r2_s,
                                    r2_max,
                                    r2_min,
                                    b_lo,
                                    b_hi,
                                    cnt_b,
                                    points,
                                    boxes,
                                    n,
                                    d,
                                    ld,
                                    leaves,
                                    sn,
                                    sl,
                                    lp,
                                    d2t,
                                    qb_d2,
                                )
                                for j in range(m_blk):
                                    counts[lo[p + j]] = cnt_b[j]
                                p = p_end
                        seg_s = seg_e
        return counts

    return _compile_cached(_run_cell_count, f"s{int(is_scalar)}", parallel=True)


@cache
def _make_cell_fill_runner(is_scalar: bool, order: int, write_d2: bool):
    """Return cached generic 2-level L2-local cell-batched radius-fill kernel."""
    need_sort = order != ORDER_NONE
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = (order == ORDER_DISTANCE) or (order == ORDER_INDEX and write_d2)
    suffix = f"s{int(is_scalar)}_o{order}_w{int(write_d2)}"

    def _run_cell_fill(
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
        n_threads,
        tile_size,
        max_row,
    ):
        n_q = queries.shape[0]
        n, d = points.shape
        pad_m = (d + 15) & ~15
        ld, bd, boxed, leaves, buckets, max_n_top, chunk_cap, max_tasks = (
            _cell_tile_params(n, tile_size, n_threads, _CELL_BLOCK_RAD * 4)
        )
        max_n_sub = np.int32(256)
        loc_cap = chunk_cap

        if is_scalar and not (radii >= np.float32(0.0)):
            return
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        r2_s = r32_s * r32_s

        t_order = np.empty(tile_size, dtype=np.int32)
        t_tag = np.empty(tile_size, dtype=np.int32)
        t_hist = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        top_off = np.empty(max_n_top + 1, dtype=np.int32)
        t_write = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        task_node = np.empty(max_tasks, dtype=np.int32)
        task_sub_d = np.empty(max_tasks, dtype=np.int8)
        task_s = np.empty(max_tasks, dtype=np.int32)
        task_e = np.empty(max_tasks, dtype=np.int32)
        q_lo = np.empty(pad_m, dtype=np.float32)
        q_hi = np.empty(pad_m, dtype=np.float32)
        r_max_t = np.empty(n_threads, dtype=np.float32)

        s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        sub_hist = np.empty((n_threads, max_n_sub + 32), dtype=np.int32)
        sub_off = np.empty((n_threads, max_n_sub + 33), dtype=np.int32)
        loc_sub = np.empty((n_threads, loc_cap), dtype=np.uint8)
        loc_ord = np.empty((n_threads, loc_cap), dtype=np.int32)

        b_q_all = np.empty((n_threads, d, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        b_r2_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        b_cur_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_end_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_roff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_loff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty((n_threads, d, _LEAF_SOA_STRIDE), dtype=np.float32)
        d2t_all = np.empty((n_threads, 128), dtype=np.float32)
        qb_d2_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.float32)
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
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        blk_d2_cap = max(max_row, _CELL_BLK_D2_CAP) if need_local else 0
        t_local = np.empty(
            (n_threads, blk_d2_cap + _F32_PAD if need_local else _F32_PAD),
            dtype=np.float32,
        )
        tc_cursor = np.zeros(1, dtype=np.int32)

        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            r_lim = r32_s if is_scalar else np.float32(0.0)
            if t_len * d <= 65536:
                r_lim = _bbox_scan_offsets(
                    queries,
                    radii,
                    offsets,
                    tile_start,
                    0,
                    t_len,
                    d,
                    q_lo,
                    q_hi,
                    is_scalar,
                    r_lim,
                )
            else:
                for t in prange(n_threads):
                    s = t * chunk
                    e = min(s + chunk, t_len)
                    r_max_t[t] = _bbox_scan_offsets(
                        queries,
                        radii,
                        offsets,
                        tile_start,
                        s,
                        e,
                        d,
                        b_lo_all[t],
                        b_hi_all[t],
                        is_scalar,
                        r32_s if is_scalar else np.float32(0.0),
                    )
                _merge_thread_bboxes(b_lo_all, b_hi_all, q_lo, q_hi, n_threads, d)
                if not is_scalar:
                    for t in range(n_threads):
                        if r_max_t[t] > r_lim:
                            r_lim = r_max_t[t]
            if q_lo[0] > q_hi[0]:
                continue

            anchor, anchor_d = _find_lca_from_bbox(
                q_lo, q_hi, boxes, sa, sv, ld, d, r_lim
            )
            if anchor < 0:
                n_blk = (t_len + _CELL_BLOCK_RAD - 1) // _CELL_BLOCK_RAD
                tc_cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sl = s_lvls[tid]
                    ld2 = t_local[tid]
                    slo = st_lo_all[tid]
                    shi = st_hi_all[tid]
                    sdp = st_dp_all[tid]
                    kbuf = kbuf_all[tid]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + int(b) * _CELL_BLOCK_RAD
                        b1 = min(b0 + _CELL_BLOCK_RAD, tile_start + t_len)
                        for q in range(b0, b1):
                            r0 = offsets[q]
                            r1 = offsets[q + 1]
                            if r0 >= r1:
                                continue
                            rq = r32_s if is_scalar else radii[q]
                            cur = _fill_one(
                                queries,
                                q,
                                points,
                                ids,
                                boxes,
                                sa,
                                sv,
                                n,
                                d,
                                boxed,
                                buckets,
                                bd,
                                ld,
                                rq,
                                r0,
                                r1,
                                sn,
                                sl,
                                ld2,
                                out_ids,
                                out_d2,
                                write_d2,
                                need_local,
                            )
                            if need_sort:
                                d2_a = out_d2 if write_d2 else ld2
                                d2_o = r0 if write_d2 else np.int64(0)
                                _sort_row(
                                    out_ids,
                                    d2_a,
                                    r0,
                                    d2_o,
                                    cur - r0,
                                    order,
                                    write_d2,
                                    kbuf,
                                    slo,
                                    shi,
                                    sdp,
                                )
                continue

            top_d, tile_sub_d = _choose_tile_cell_depths(ld - anchor_d, t_len, False)
            n_top = np.int32(1 << top_d)
            top_base = anchor << np.int32(top_d)
            for t in prange(n_threads):
                for c in range(n_top):
                    t_hist[t, c] = np.int32(0)
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    if offsets[q] >= offsets[q + 1]:
                        t_tag[i] = np.int32(-1)
                        continue
                    cid = _route_steps(anchor, queries, q, sa, sv, top_d) - top_base
                    t_tag[i] = cid
                    t_hist[t, cid] += np.int32(1)
            max_tc = _prefix_sum_top_cells(t_hist, t_write, top_off, n_threads, n_top)
            for t in prange(n_threads):
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    cid = t_tag[i]
                    if cid >= 0:
                        pos = t_write[t, cid]
                        t_write[t, cid] = pos + np.int32(1)
                        t_order[pos] = np.int32(tile_start + i)
            n_tasks = _build_cell_tasks(
                queries,
                t_order,
                top_off,
                top_base,
                n_top,
                tile_sub_d,
                sa,
                sv,
                chunk_cap,
                max_tc,
                task_node,
                task_sub_d,
                task_s,
                task_e,
            )

            tc_cursor[0] = np.int32(0)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                b_q = b_q_all[tid]
                b_r2 = b_r2_all[tid]
                cur_b = b_cur_all[tid]
                end_b = b_end_all[tid]
                roff_b = b_roff_all[tid]
                loff_b = b_loff_all[tid]
                b_lo = b_lo_all[tid]
                b_hi = b_hi_all[tid]
                lp = lp_all[tid]
                d2t = d2t_all[tid]
                qb_d2 = qb_d2_all[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                ld2 = t_local[tid]
                sh = sub_hist[tid]
                so = sub_off[tid]
                ls = loc_sub[tid]
                lo = loc_ord[tid]
                for _ in range(n_tasks):
                    ti = _atomic_add_i32(tc_cursor, np.int32(1))
                    if ti >= n_tasks:
                        break
                    base_node = task_node[ti]
                    t_sub_d = int(task_sub_d[ti])
                    tc0 = task_s[ti]
                    tc1 = task_e[ti]
                    seg_s = tc0
                    while seg_s < tc1:
                        seg_e = min(seg_s + loc_cap, tc1)
                        n_sub, sub_base = _route_sub_cells(
                            queries,
                            t_order,
                            seg_s,
                            seg_e - seg_s,
                            base_node,
                            t_sub_d,
                            sa,
                            sv,
                            sh,
                            so,
                            ls,
                            lo,
                        )
                        for sc in range(n_sub):
                            c0 = so[sc]
                            c1 = so[sc + 1]
                            if c0 >= c1:
                                continue
                            own_node = sub_base + np.int32(sc)
                            p = c0
                            while p < c1:
                                p_end = min(p + _CELL_BLOCK_RAD, c1)
                                m_blk = p_end - p
                                for ax in range(d):
                                    b_lo[ax] = np.float32(np.inf)
                                    b_hi[ax] = np.float32(-np.inf)
                                r_max = r32_s if is_scalar else np.float32(0.0)
                                r_min = r32_s if is_scalar else np.float32(np.inf)
                                blk_edges = np.int64(0)
                                for j in range(m_blk):
                                    q = lo[p + j]
                                    r0 = offsets[q]
                                    r1 = offsets[q + 1]
                                    cur_b[j] = r0
                                    end_b[j] = r1
                                    roff_b[j] = r0
                                    loff_b[j] = blk_edges
                                    blk_edges += r1 - r0
                                    for ax in range(d):
                                        v = queries[q, ax]
                                        b_q[ax, j] = v
                                        if v < b_lo[ax]:
                                            b_lo[ax] = v
                                        if v > b_hi[ax]:
                                            b_hi[ax] = v
                                    if not is_scalar:
                                        rq = np.float32(radii[q])
                                        b_r2[j] = rq * rq
                                        if rq > r_max:
                                            r_max = rq
                                        if rq < r_min:
                                            r_min = rq

                                fallback = (
                                    (not is_scalar and r_max > np.float32(2.0) * r_min)
                                    or _cell_is_outlier(
                                        boxes, own_node, b_lo, b_hi, r_max, d
                                    )
                                    or (need_local and blk_edges > blk_d2_cap)
                                )
                                if fallback:
                                    for j in range(m_blk):
                                        q = lo[p + j]
                                        r0 = roff_b[j]
                                        r1 = end_b[j]
                                        rq = r32_s if is_scalar else radii[q]
                                        cur = _fill_one(
                                            queries,
                                            q,
                                            points,
                                            ids,
                                            boxes,
                                            sa,
                                            sv,
                                            n,
                                            d,
                                            boxed,
                                            buckets,
                                            bd,
                                            ld,
                                            rq,
                                            r0,
                                            r1,
                                            sn,
                                            sl,
                                            ld2,
                                            out_ids,
                                            out_d2,
                                            write_d2,
                                            need_local,
                                        )
                                        if need_sort:
                                            d2_a = out_d2 if write_d2 else ld2
                                            d2_o = r0 if write_d2 else np.int64(0)
                                            _sort_row(
                                                out_ids,
                                                d2_a,
                                                r0,
                                                d2_o,
                                                cur - r0,
                                                order,
                                                write_d2,
                                                kbuf,
                                                slo,
                                                shi,
                                                sdp,
                                            )
                                    p = p_end
                                    continue

                                r2_max = r2_s if is_scalar else (r_max * r_max)
                                r2_min = r2_s if is_scalar else (r_min * r_min)
                                _cell_fill_block(
                                    (
                                        m_blk,
                                        is_scalar,
                                        r2_s,
                                        r2_max,
                                        r2_min,
                                        n,
                                        d,
                                        ld,
                                        leaves,
                                        order,
                                        write_d2,
                                        need_local,
                                    ),
                                    b_q,
                                    b_r2,
                                    b_lo,
                                    b_hi,
                                    cur_b,
                                    end_b,
                                    roff_b,
                                    loff_b,
                                    points,
                                    ids,
                                    boxes,
                                    sn,
                                    sl,
                                    lp,
                                    d2t,
                                    qb_d2,
                                    out_ids,
                                    out_d2,
                                    ld2,
                                    kbuf,
                                    slo,
                                    shi,
                                    sdp,
                                )
                                p = p_end
                        seg_s = seg_e

    return _compile_cached(_run_cell_fill, suffix, parallel=True)


@cache
def _make_cell_knn_runner(is_k1: bool, sort_rows: bool):
    """Return cached generic 2-level L2-local cell-batched k-NN kernel."""
    suffix = f"k{int(is_k1)}_s{int(sort_rows)}"

    def _run_cell_knn(queries, points, ids, boxes, sa, sv, k, n_threads, tile_size):
        n_q = queries.shape[0]
        n, d = points.shape
        pad_m = (d + 15) & ~15
        ld, bd, boxed, leaves, buckets, max_n_top, chunk_cap, max_tasks = (
            _cell_tile_params(n, tile_size, n_threads, _CELL_BLOCK_KNN * 8)
        )
        max_n_sub = np.int32(256)
        loc_cap = chunk_cap
        z0 = np.float32(0.0)

        out_dist = np.empty((n_q, 1 if is_k1 else k), dtype=np.float32)
        out_idx = np.empty((n_q, 1 if is_k1 else k), dtype=np.int32)
        out_cnt = np.empty(n_q, dtype=np.int32)

        t_order = np.empty(tile_size, dtype=np.int32)
        t_hist = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        top_off = np.empty(max_n_top + 1, dtype=np.int32)
        t_write = np.empty((n_threads, max_n_top + 32), dtype=np.int32)
        task_node = np.empty(max_tasks, dtype=np.int32)
        task_sub_d = np.empty(max_tasks, dtype=np.int8)
        task_s = np.empty(max_tasks, dtype=np.int32)
        task_e = np.empty(max_tasks, dtype=np.int32)
        q_lo = np.empty(pad_m, dtype=np.float32)
        q_hi = np.empty(pad_m, dtype=np.float32)

        s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        s_dists = np.empty((n_threads, _STACK_STRIDE), dtype=np.float32)
        sub_hist = np.empty((n_threads, max_n_sub + 32), dtype=np.int32)
        sub_off = np.empty((n_threads, max_n_sub + 33), dtype=np.int32)
        loc_sub = np.empty((n_threads, loc_cap), dtype=np.uint8)
        loc_ord = np.empty((n_threads, loc_cap), dtype=np.int32)

        b_q_all = np.empty((n_threads, d, _CELL_BLOCK_KNN + 64), dtype=np.float32)
        b_cull_all = np.empty((n_threads, _CELL_BLOCK_KNN + 64), dtype=np.float32)
        b_row_all = np.empty((n_threads, _CELL_BLOCK_KNN + 64), dtype=np.int32)
        b_keys_all = np.empty(
            (n_threads, 64 if is_k1 else (_CELL_BLOCK_KNN * k + 64)), dtype=np.int64
        )
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty((n_threads, d, _LEAF_SOA_STRIDE), dtype=np.float32)
        d2t_all = np.empty((n_threads, 128), dtype=np.float32)
        qb_d2_all = np.empty((n_threads, _CELL_BLOCK_KNN + 64), dtype=np.float32)
        tc_cursor = np.zeros(1, dtype=np.int32)

        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            if t_len * d <= 65536:
                _bbox_scan_plain(queries, tile_start, tile_start + t_len, d, q_lo, q_hi)
            else:
                for t in prange(n_threads):
                    s = tile_start + t * chunk
                    e = min(s + chunk, tile_start + t_len)
                    _bbox_scan_plain(queries, s, e, d, b_lo_all[t], b_hi_all[t])
                _merge_thread_bboxes(b_lo_all, b_hi_all, q_lo, q_hi, n_threads, d)

            anchor, anchor_d = _find_lca_from_bbox(q_lo, q_hi, boxes, sa, sv, ld, d, z0)
            if anchor < 0:
                n_blk = (t_len + _CELL_BLOCK_KNN - 1) // _CELL_BLOCK_KNN
                tc_cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sd = s_dists[tid]
                    tk = b_keys_all[tid]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + int(b) * _CELL_BLOCK_KNN
                        b1 = min(b0 + _CELL_BLOCK_KNN, tile_start + t_len)
                        for q in range(b0, b1):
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
                                    d,
                                    boxed,
                                    buckets,
                                    bd,
                                    math.inf,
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
                                    d,
                                    boxed,
                                    buckets,
                                    bd,
                                    k,
                                    math.inf,
                                    sort_rows,
                                    sn,
                                    sd,
                                    tk,
                                    out_dist,
                                    out_idx,
                                    out_cnt,
                                )
                continue

            top_d, tile_sub_d = _choose_tile_cell_depths(ld - anchor_d, t_len, True)
            n_top = np.int32(1 << top_d)
            top_base = anchor << np.int32(top_d)
            for t in prange(n_threads):
                for c in range(n_top):
                    t_hist[t, c] = np.int32(0)
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    cid = _route_steps(anchor, queries, q, sa, sv, top_d) - top_base
                    out_cnt[q] = cid
                    t_hist[t, cid] += np.int32(1)
            max_tc = _prefix_sum_top_cells(t_hist, t_write, top_off, n_threads, n_top)
            for t in prange(n_threads):
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    cid = out_cnt[q]
                    pos = t_write[t, cid]
                    t_write[t, cid] = pos + np.int32(1)
                    t_order[pos] = np.int32(q)
            n_tasks = _build_cell_tasks(
                queries,
                t_order,
                top_off,
                top_base,
                n_top,
                tile_sub_d,
                sa,
                sv,
                chunk_cap,
                max_tc,
                task_node,
                task_sub_d,
                task_s,
                task_e,
            )

            tc_cursor[0] = np.int32(0)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sd = s_dists[tid]
                b_q = b_q_all[tid]
                cull_b = b_cull_all[tid]
                row_b = b_row_all[tid]
                keys_b = b_keys_all[tid]
                b_lo = b_lo_all[tid]
                b_hi = b_hi_all[tid]
                lp = lp_all[tid]
                d2t = d2t_all[tid]
                qb_d2 = qb_d2_all[tid]
                sh = sub_hist[tid]
                so = sub_off[tid]
                ls = loc_sub[tid]
                lo = loc_ord[tid]
                for _ in range(n_tasks):
                    ti = _atomic_add_i32(tc_cursor, np.int32(1))
                    if ti >= n_tasks:
                        break
                    base_node = task_node[ti]
                    t_sub_d = int(task_sub_d[ti])
                    tc0 = task_s[ti]
                    tc1 = task_e[ti]
                    seg_s = tc0
                    while seg_s < tc1:
                        seg_e = min(seg_s + loc_cap, tc1)
                        n_sub, sub_base = _route_sub_cells(
                            queries,
                            t_order,
                            seg_s,
                            seg_e - seg_s,
                            base_node,
                            t_sub_d,
                            sa,
                            sv,
                            sh,
                            so,
                            ls,
                            lo,
                        )
                        for sc in range(n_sub):
                            c0 = so[sc]
                            c1 = so[sc + 1]
                            if c0 >= c1:
                                continue
                            own_node = sub_base + np.int32(sc)
                            own_leaf = np.int64(own_node - leaves)
                            os0 = leaf_start(own_leaf, n, ld)
                            os1 = leaf_start(own_leaf + np.int64(1), n, ld)
                            olen = int(os1 - os0)
                            p = c0
                            while p < c1:
                                p_end = min(p + _CELL_BLOCK_KNN, c1)
                                m_blk = p_end - p
                                for ax in range(d):
                                    b_lo[ax] = np.float32(np.inf)
                                    b_hi[ax] = np.float32(-np.inf)
                                for j in range(m_blk):
                                    q = lo[p + j]
                                    for ax in range(d):
                                        v = queries[q, ax]
                                        b_q[ax, j] = v
                                        if v < b_lo[ax]:
                                            b_lo[ax] = v
                                        if v > b_hi[ax]:
                                            b_hi[ax] = v

                                if _cell_is_outlier(boxes, own_node, b_lo, b_hi, z0, d):
                                    for j in range(m_blk):
                                        q = lo[p + j]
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
                                                d,
                                                boxed,
                                                buckets,
                                                bd,
                                                math.inf,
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
                                                d,
                                                boxed,
                                                buckets,
                                                bd,
                                                k,
                                                math.inf,
                                                sort_rows,
                                                sn,
                                                sd,
                                                keys_b,
                                                out_dist,
                                                out_idx,
                                                out_cnt,
                                            )
                                    p = p_end
                                    continue

                                _cell_knn_block(
                                    (
                                        m_blk,
                                        p,
                                        own_node,
                                        os0,
                                        olen,
                                        n,
                                        d,
                                        ld,
                                        leaves,
                                        k,
                                        is_k1,
                                        sort_rows,
                                    ),
                                    lo,
                                    b_q,
                                    b_lo,
                                    b_hi,
                                    cull_b,
                                    row_b,
                                    keys_b,
                                    points,
                                    ids,
                                    boxes,
                                    sn,
                                    sd,
                                    lp,
                                    d2t,
                                    qb_d2,
                                    out_dist,
                                    out_idx,
                                    out_cnt,
                                )
                                p = p_end
                        seg_s = seg_e
        return out_dist, out_idx, out_cnt

    return _compile_cached(_run_cell_knn, suffix, parallel=True)
