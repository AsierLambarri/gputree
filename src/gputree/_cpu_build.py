"""Parallel cache-aware CPU builder for the box tree.

Builds the exact same balanced box-tree layout as :mod:`gputree._build`,
storing bounding boxes directly in AoS layout ``boxes`` of shape
``(2 * leaves, 2, m)`` so each node's bounding box sits in a single CPU cache
line during traversal with zero duplicate SoA ``lower``/``upper`` storage.
``pack_boxes`` and ``unpack_boxes`` convert to/from SoA ``(lower, upper)`` on
demand for :meth:`~gputree.cpuKDTree.to_gpu`, :meth:`~gputree.gpuKDTree.to_cpu`
and pickle compatibility.

Algorithm
---------
* **Top levels** (``level < top_depth``, creating 32 or 64 independent
  subtrees for large ``n``): parallel 11-bit/8-bit radix histogram across all
  active Numba threads (``numba.get_num_threads()``). On typical continuous
  data, 1 histogram pass narrows the median to a tiny bucket (<= 8,192 items)
  that is resolved directly without scanning the full array again; degenerate
  / all-equal data seamlessly falls back to passes 2 and 3 (all 32 bits).
  A single parallel ping-pong scatter then partitions the level and reduces
  child bounding boxes directly into ``boxes``.
* **Subtree levels** (``level >= top_depth``): ``prange`` over independent
  L2-resident subtrees. Each thread partitions an indirect 4-byte index array
  with fast 2-way Hoare / 3-way Dutch National Flag introselect on direct
  ``float32`` comparisons, gathers ``pts``/``ids`` once at the end, and sorts
  each 4-7 point bucket by ascending original index.
"""

import math

import numpy as np
from numba import get_num_threads, njit, prange
from numba.core import types as nb_types
from numba.core.extending import intrinsic

from ._box_tree import (
    bucket_depth,
    leaf_depth,
    node_rows,
)

# Below this point count, a single-threaded build avoids parallel launch overhead.
_PARALLEL_MIN_N = 16_384

_RADIX_SHIFT_0 = 21
_RADIX_BINS_0 = 2048
_RADIX_MASK_0 = _RADIX_BINS_0 - 1

_RADIX_SHIFT_1 = 10
_RADIX_BINS_1 = 2048
_RADIX_MASK_1 = _RADIX_BINS_1 - 1

_RADIX_BINS_2 = 1024
_RADIX_MASK_2 = _RADIX_BINS_2 - 1

_SMALL_BINS = 256
_SMALL_SHIFT_0 = 24
_SMALL_MASK_0 = 255

_DIRECT_REFINE_CAP = 8192


@intrinsic
def _f32_bits(typingctx, val):
    """Bitcast a ``float32`` scalar to ``uint32``."""
    sig = nb_types.uint32(nb_types.float32)

    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], context.get_value_type(nb_types.uint32))

    return sig, codegen


@intrinsic
def _u32_to_f32(typingctx, val):
    """Bitcast a ``uint32`` scalar back to ``float32``."""
    sig = nb_types.float32(nb_types.uint32)

    def codegen(context, builder, signature, args):
        return builder.bitcast(args[0], context.get_value_type(nb_types.float32))

    return sig, codegen


@njit(inline="always")
def _ordered_key_f32(value):
    """Map finite ``float32`` monotonically to ``uint32`` (with ``-0.0 == 0.0``)."""
    bits = _f32_bits(np.float32(value))
    if bits == np.uint32(0x80000000):
        bits = np.uint32(0)
    if bits & np.uint32(0x80000000):
        return ~bits
    return bits ^ np.uint32(0x80000000)


@njit(inline="always")
def _key_to_f32(key):
    """Invert :func:`_ordered_key_f32` back to ``float32``."""
    bits = key ^ np.uint32(0x80000000) if key & np.uint32(0x80000000) else ~key
    return _u32_to_f32(bits)


@njit(inline="always")
def _widest_axis_box(boxes, node):
    """Return the axis of widest extent of AoS ``boxes[node]`` (first on ties)."""
    m = boxes.shape[2]
    best = np.int32(0)
    best_extent = np.float64(boxes[node, 1, 0]) - np.float64(boxes[node, 0, 0])
    for axis in range(1, m):
        extent = np.float64(boxes[node, 1, axis]) - np.float64(boxes[node, 0, axis])
        if extent > best_extent:
            best = np.int32(axis)
            best_extent = extent
    return best


@njit(inline="always")
def _select_u32_kth(arr, length, k):
    """Return the ``k``-th smallest ``uint32`` in ``arr[0:length]`` (in place)."""
    lo = 0
    hi = length - 1
    for _ in range(2 * length + 4):
        if lo >= hi:
            break
        mid = lo + ((hi - lo) >> 1)
        a = arr[lo]
        b = arr[mid]
        c = arr[hi]
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
            if a > b:
                a, b = b, a
        pivot = b
        lt = lo
        i = lo
        gt = hi
        while i <= gt:
            v = arr[i]
            if v < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif v > pivot:
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return pivot
    return arr[k]


@njit
def _select_indirect(vals, slots, start, stop, middle):
    """Partition ``(vals, slots)[start:stop]`` around ``middle`` by ``vals``.

    Uses fast 2-way Hoare partitioning for distinct floats and falls back to
    3-way Dutch National Flag partitioning whenever equal values cluster around
    the pivot, guaranteeing ``O(length)`` even on all-equal arrays.
    Returns ``min(vals[start + middle : stop])`` (with ``-0.0`` normalized to
    ``0.0``).
    """
    target = start + middle
    lo = start
    hi = stop - 1
    max_iters = 2 * (stop - start) + 4
    for _ in range(max_iters):
        if lo >= hi:
            break
        mid = lo + ((hi - lo) >> 1)
        a = vals[lo]
        b = vals[mid]
        c = vals[hi]
        if a > b:
            vals[lo], vals[mid] = vals[mid], vals[lo]
            slots[lo], slots[mid] = slots[mid], slots[lo]
            a, b = b, a
        if b > c:
            vals[mid], vals[hi] = vals[hi], vals[mid]
            slots[mid], slots[hi] = slots[hi], slots[mid]
            b, c = c, b
            if a > b:
                vals[lo], vals[mid] = vals[mid], vals[lo]
                slots[lo], slots[mid] = slots[mid], slots[lo]
                a, b = b, a
        if hi - lo <= 2:
            break
        pivot = b
        # Fast 2-way Hoare when endpoints differ; 3-way when equal-value band detected.
        if a < pivot < c:
            # Place pivot at hi - 1 as sentinel.
            vals[mid], vals[hi - 1] = vals[hi - 1], vals[mid]
            slots[mid], slots[hi - 1] = slots[hi - 1], slots[mid]
            i = lo
            j = hi - 1
            while True:
                i += 1
                while vals[i] < pivot:
                    i += 1
                j -= 1
                while vals[j] > pivot:
                    j -= 1
                if i >= j:
                    break
                vals[i], vals[j] = vals[j], vals[i]
                slots[i], slots[j] = slots[j], slots[i]
            vals[i], vals[hi - 1] = vals[hi - 1], vals[i]
            slots[i], slots[hi - 1] = slots[hi - 1], slots[i]
            if target < i:
                hi = i - 1
            elif target > i:
                lo = i + 1
            else:
                break
        else:
            lt = lo
            i = lo
            gt = hi
            while i <= gt:
                vi = vals[i]
                if vi < pivot:
                    vals[lt], vals[i] = vals[i], vals[lt]
                    slots[lt], slots[i] = slots[i], slots[lt]
                    lt += 1
                    i += 1
                elif vi > pivot:
                    vals[i], vals[gt] = vals[gt], vals[i]
                    slots[i], slots[gt] = slots[gt], slots[i]
                    gt -= 1
                else:
                    i += 1
            if target < lt:
                hi = lt - 1
            elif target > gt:
                lo = gt + 1
            else:
                break
    best = vals[target]
    for idx in range(target + 1, stop):
        v = vals[idx]
        if v < best:
            best = v
    if best == np.float32(0.0):
        best = np.float32(0.0)
    return best


@njit(inline="always")
def _sort_bucket_slots(slots, orig_ids, start, stop):
    """Insertion-sort ``slots[start:stop]`` by ascending ``orig_ids[slot]``."""
    for i in range(start + 1, stop):
        s_cur = slots[i]
        id_cur = orig_ids[s_cur]
        j = i - 1
        if orig_ids[slots[j]] <= id_cur:
            continue
        while j >= start and orig_ids[slots[j]] > id_cur:
            slots[j + 1] = slots[j]
            j -= 1
        slots[j + 1] = s_cur


@njit
def _compute_bbox_indirect(src_pts, slots, start, stop, m, boxes, node):
    """Compute per-axis min/max of ``src_pts[slots[start:stop]]`` into ``boxes``."""
    if start >= stop:
        return
    s0 = slots[start]
    for d in range(m):
        lo = src_pts[s0, d]
        hi = lo
        for i in range(start + 1, stop):
            v = src_pts[slots[i], d]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        boxes[node, 0, d] = lo
        boxes[node, 1, d] = hi


@njit
def _widest_axis_indirect(src_pts, slots, start, stop, m):
    """Return widest axis of ``src_pts[slots[start:stop]]`` without storing a box."""
    best = np.int32(0)
    best_extent = -1.0
    s0 = slots[start]
    for d in range(m):
        lo = src_pts[s0, d]
        hi = lo
        for i in range(start + 1, stop):
            v = src_pts[slots[i], d]
            if v < lo:
                lo = v
            if v > hi:
                hi = v
        extent = np.float64(hi) - np.float64(lo)
        if extent > best_extent:
            best_extent = extent
            best = np.int32(d)
    return best


@njit
def _build_subtree_indirect(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    root_node,
    root_level,
    bdepth,
    ldepth,
    n,
    m,
):
    """Finish subtree rooted at ``root_node`` using L2-resident indirect indexing.

    Copies the subtree slice once into local ``src_pts``/``src_ids``, partitions
    only 4-byte ``slots`` + 4-byte ``vals`` across all subtree levels, and writes
    the final leaf-ordered rows back into ``pts``/``ids`` in one linear gather.
    """
    sub_start, sub_stop = node_rows(root_node, root_level, bdepth, n)
    sub_len = int(sub_stop - sub_start)
    if sub_len <= 0:
        return

    src_pts = pts[sub_start:sub_stop].copy()
    src_ids = ids[sub_start:sub_stop].copy()
    slots = np.arange(sub_len, dtype=np.int32)
    vals = np.empty(sub_len, dtype=np.float32)

    buckets = np.int64(1) << bdepth
    boxed = np.int64(2) << ldepth
    stack_node = np.empty(32, dtype=np.int64)
    stack_level = np.empty(32, dtype=np.int64)
    stack_node[0] = root_node
    stack_level[0] = root_level
    top = 1
    while top > 0:
        top -= 1
        node = stack_node[top]
        level = stack_level[top]
        g_start, g_stop = node_rows(node, level, bdepth, n)
        start = int(g_start - sub_start)
        stop = int(g_stop - sub_start)
        if node >= buckets:
            _sort_bucket_slots(slots, src_ids, start, stop)
            continue
        if node < boxed:
            axis = _widest_axis_box(boxes, node)
        else:
            axis = _widest_axis_indirect(src_pts, slots, start, stop, m)
        split_axes[node] = axis
        for i in range(start, stop):
            vals[i] = src_pts[slots[i], axis]
        left_node = node << 1
        right_node = left_node + 1
        next_level = level + 1
        left_g_stop = node_rows(left_node, next_level, bdepth, n)[1]
        left_stop = int(left_g_stop - sub_start)
        middle = left_stop - start
        split_values[node] = _select_indirect(vals, slots, start, stop, middle)
        if left_node < boxed:
            _compute_bbox_indirect(
                src_pts, slots, start, left_stop, m, boxes, left_node
            )
            _compute_bbox_indirect(
                src_pts, slots, left_stop, stop, m, boxes, right_node
            )
        stack_node[top] = right_node
        stack_level[top] = next_level
        top += 1
        stack_node[top] = left_node
        stack_level[top] = next_level
        top += 1

    # Single linear gather back to pts/ids.
    for i in range(sub_len):
        s = slots[i]
        dst = sub_start + i
        ids[dst] = src_ids[s]
        for d in range(m):
            pts[dst, d] = src_pts[s, d]


@njit(cache=True)
def _build_subtree_serial(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    bdepth,
    ldepth,
    n,
    m,
):
    """Cached single-threaded entry point for small-tree construction."""
    _build_subtree_indirect(
        pts,
        ids,
        boxes,
        split_axes,
        split_values,
        np.int64(1),
        np.int64(0),
        bdepth,
        ldepth,
        n,
        m,
    )


@njit(parallel=True, cache=True)
def _root_bbox_and_init(source, pts_out, ids_out, n, m, n_threads):
    """Copy ``source`` to ``pts_out``, init ``ids_out``, check finite & root bbox."""
    t_lo = np.full((n_threads, m), np.float32(np.inf), dtype=np.float32)
    t_hi = np.full((n_threads, m), np.float32(-np.inf), dtype=np.float32)
    t_bad = np.zeros(n_threads, dtype=np.int32)
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        bad = np.int32(0)
        for d in range(m):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for i in range(s, e):
                v = source[i, d]
                pts_out[i, d] = v
                if not math.isfinite(v):
                    bad = np.int32(1)
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            t_lo[t, d] = lo
            t_hi[t, d] = hi
        for i in range(s, e):
            ids_out[i] = np.int32(i)
        t_bad[t] = bad
    finite = True
    for t in range(n_threads):
        if t_bad[t] != 0:
            finite = False
    root_lo = np.full(m, np.float32(np.inf), dtype=np.float32)
    root_hi = np.full(m, np.float32(-np.inf), dtype=np.float32)
    for d in range(m):
        lo = np.float32(np.inf)
        hi = np.float32(-np.inf)
        for t in range(n_threads):
            if t_lo[t, d] < lo:
                lo = t_lo[t, d]
            if t_hi[t, d] > hi:
                hi = t_hi[t, d]
        root_lo[d] = lo
        root_hi[d] = hi
    return root_lo, root_hi, finite


@njit(cache=True)
def _root_bbox_and_init_serial(source, pts_out, ids_out, n, m):
    """Single-threaded copy, finiteness check, id init, and root bounding box."""
    root_lo = np.full(m, np.float32(np.inf), dtype=np.float32)
    root_hi = np.full(m, np.float32(-np.inf), dtype=np.float32)
    finite = True
    for i in range(n):
        ids_out[i] = np.int32(i)
        for d in range(m):
            v = source[i, d]
            pts_out[i, d] = v
            if not math.isfinite(v):
                finite = False
            if v < root_lo[d]:
                root_lo[d] = v
            if v > root_hi[d]:
                root_hi[d] = v
    return root_lo, root_hi, finite


@njit(parallel=True, cache=True)
def _radix_hist_pass(
    pts,
    starts,
    stops,
    axes,
    prefix_vals,
    prefix_mask,
    shift,
    mask,
    n_bins,
    n_nodes,
    n_threads,
):
    """Parallel radix histogram across all nodes at one top level."""
    n = pts.shape[0]
    hist = np.zeros((n_threads, n_nodes, n_bins), dtype=np.int32)
    chunk = (n + n_threads - 1) // n_threads
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        lo_n = 0
        hi_n = n_nodes - 1
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) >> 1
            if stops[mid_n] <= s:
                lo_n = mid_n + 1
            else:
                hi_n = mid_n
        node_idx = lo_n
        while node_idx < n_nodes and starts[node_idx] < e:
            seg_s = max(s, starts[node_idx])
            seg_e = min(e, stops[node_idx])
            ax = axes[node_idx]
            pval = prefix_vals[node_idx]
            pmask = prefix_mask
            if pmask == np.uint32(0):
                for i in range(seg_s, seg_e):
                    k = _ordered_key_f32(pts[i, ax])
                    b = (k >> shift) & mask
                    hist[t, node_idx, b] += np.int32(1)
            else:
                for i in range(seg_s, seg_e):
                    k = _ordered_key_f32(pts[i, ax])
                    if (k & pmask) == pval:
                        b = (k >> shift) & mask
                        hist[t, node_idx, b] += np.int32(1)
            node_idx += 1
    totals = np.zeros((n_nodes, n_bins), dtype=np.int32)
    for node_idx in prange(n_nodes):
        for t in range(n_threads):
            for b in range(n_bins):
                totals[node_idx, b] += hist[t, node_idx, b]
    return totals


@njit
def _select_radix_bucket(
    totals, n_nodes, n_bins, remaining, shift, prefix_vals, bucket_counts
):
    """Find the target radix bin for each node and record its count."""
    max_cnt = np.int32(0)
    for node_idx in range(n_nodes):
        rem = remaining[node_idx]
        acc = np.int64(0)
        chosen = np.int64(n_bins - 1)
        chosen_cnt = np.int32(0)
        for b in range(n_bins):
            cnt = np.int64(totals[node_idx, b])
            if acc + cnt > rem:
                chosen = np.int64(b)
                chosen_cnt = np.int32(cnt)
                break
            acc += cnt
        remaining[node_idx] = rem - acc
        prefix_vals[node_idx] = prefix_vals[node_idx] | (np.uint32(chosen) << shift)
        bucket_counts[node_idx] = chosen_cnt
        if chosen_cnt > max_cnt:
            max_cnt = chosen_cnt
    return max_cnt


@njit(parallel=True, cache=True)
def _direct_refine_pivots(
    pts,
    starts,
    stops,
    axes,
    prefix_vals,
    prefix_mask,
    remaining,
    bucket_counts,
    n_nodes,
    n_threads,
):
    """Directly gather and select exact median keys when winning buckets are small."""
    n = pts.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    # Count matching items per (thread, node) so each thread writes disjointly.
    t_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        lo_n = 0
        hi_n = n_nodes - 1
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) >> 1
            if stops[mid_n] <= s:
                lo_n = mid_n + 1
            else:
                hi_n = mid_n
        node_idx = lo_n
        while node_idx < n_nodes and starts[node_idx] < e:
            seg_s = max(s, starts[node_idx])
            seg_e = min(e, stops[node_idx])
            ax = axes[node_idx]
            pval = prefix_vals[node_idx]
            c = np.int32(0)
            for i in range(seg_s, seg_e):
                k = _ordered_key_f32(pts[i, ax])
                if (k & prefix_mask) == pval:
                    c += np.int32(1)
            t_cnt[t, node_idx] = c
            node_idx += 1

    node_off = np.empty(n_nodes + 1, dtype=np.int64)
    node_off[0] = 0
    for node_idx in range(n_nodes):
        node_off[node_idx + 1] = node_off[node_idx] + np.int64(bucket_counts[node_idx])
    total_cands = int(node_off[n_nodes])
    t_off = np.zeros((n_threads, n_nodes), dtype=np.int64)
    for node_idx in range(n_nodes):
        run = node_off[node_idx]
        for t in range(n_threads):
            t_off[t, node_idx] = run
            run += np.int64(t_cnt[t, node_idx])

    cands = np.empty(total_cands, dtype=np.uint32)
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        lo_n = 0
        hi_n = n_nodes - 1
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) >> 1
            if stops[mid_n] <= s:
                lo_n = mid_n + 1
            else:
                hi_n = mid_n
        node_idx = lo_n
        while node_idx < n_nodes and starts[node_idx] < e:
            if t_cnt[t, node_idx] > 0:
                seg_s = max(s, starts[node_idx])
                seg_e = min(e, stops[node_idx])
                ax = axes[node_idx]
                pval = prefix_vals[node_idx]
                dst = t_off[t, node_idx]
                for i in range(seg_s, seg_e):
                    k = _ordered_key_f32(pts[i, ax])
                    if (k & prefix_mask) == pval:
                        cands[dst] = k
                        dst += 1
            node_idx += 1

    pivots = np.empty(n_nodes, dtype=np.uint32)
    for node_idx in prange(n_nodes):
        s0 = node_off[node_idx]
        cnt = int(bucket_counts[node_idx])
        if cnt > 0:
            sub = cands[s0 : s0 + cnt]
            pivots[node_idx] = _select_u32_kth(sub, cnt, int(remaining[node_idx]))
        else:
            pivots[node_idx] = prefix_vals[node_idx]
    return pivots


@njit
def _select_top_level_pivots(pts, starts, stops, middles, axes, n_nodes, n_threads):
    """Find exact median ``uint32`` keys for every node at a top level."""
    prefix_vals = np.zeros(n_nodes, dtype=np.uint32)
    remaining = middles.copy()
    bucket_counts = np.zeros(n_nodes, dtype=np.int32)

    # Use 11-bit (2048 bins) for small node counts and 8-bit (256 bins) for larger
    # levels so the per-thread histogram table always fits comfortably in L2.
    if n_nodes <= 8:
        t0 = _radix_hist_pass(
            pts,
            starts,
            stops,
            axes,
            prefix_vals,
            np.uint32(0),
            np.uint32(_RADIX_SHIFT_0),
            np.uint32(_RADIX_MASK_0),
            _RADIX_BINS_0,
            n_nodes,
            n_threads,
        )
        max_cnt = _select_radix_bucket(
            t0,
            n_nodes,
            _RADIX_BINS_0,
            remaining,
            np.uint32(_RADIX_SHIFT_0),
            prefix_vals,
            bucket_counts,
        )
        pmask = np.uint32(0xFFE00000)
        if max_cnt <= _DIRECT_REFINE_CAP:
            return _direct_refine_pivots(
                pts,
                starts,
                stops,
                axes,
                prefix_vals,
                pmask,
                remaining,
                bucket_counts,
                n_nodes,
                n_threads,
            )
        # Fallback passes 1 and 2 for heavily clustered/all-equal data.
        t1 = _radix_hist_pass(
            pts,
            starts,
            stops,
            axes,
            prefix_vals,
            pmask,
            np.uint32(_RADIX_SHIFT_1),
            np.uint32(_RADIX_MASK_1),
            _RADIX_BINS_1,
            n_nodes,
            n_threads,
        )
        max_cnt = _select_radix_bucket(
            t1,
            n_nodes,
            _RADIX_BINS_1,
            remaining,
            np.uint32(_RADIX_SHIFT_1),
            prefix_vals,
            bucket_counts,
        )
        pmask2 = np.uint32(0xFFFFFC00)
        if max_cnt <= _DIRECT_REFINE_CAP:
            return _direct_refine_pivots(
                pts,
                starts,
                stops,
                axes,
                prefix_vals,
                pmask2,
                remaining,
                bucket_counts,
                n_nodes,
                n_threads,
            )
        t2 = _radix_hist_pass(
            pts,
            starts,
            stops,
            axes,
            prefix_vals,
            pmask2,
            np.uint32(0),
            np.uint32(_RADIX_MASK_2),
            _RADIX_BINS_2,
            n_nodes,
            n_threads,
        )
        _select_radix_bucket(
            t2,
            n_nodes,
            _RADIX_BINS_2,
            remaining,
            np.uint32(0),
            prefix_vals,
            bucket_counts,
        )
        return prefix_vals

    # n_nodes > 8: 8-bit passes keep histogram tables small in cache.
    pmask = np.uint32(0)
    for p in range(4):
        shift = np.uint32(24 - 8 * p)
        tp = _radix_hist_pass(
            pts,
            starts,
            stops,
            axes,
            prefix_vals,
            pmask,
            shift,
            np.uint32(255),
            256,
            n_nodes,
            n_threads,
        )
        max_cnt = _select_radix_bucket(
            tp, n_nodes, 256, remaining, shift, prefix_vals, bucket_counts
        )
        pmask = pmask | (np.uint32(255) << shift)
        if p < 3 and max_cnt <= _DIRECT_REFINE_CAP:
            return _direct_refine_pivots(
                pts,
                starts,
                stops,
                axes,
                prefix_vals,
                pmask,
                remaining,
                bucket_counts,
                n_nodes,
                n_threads,
            )
    return prefix_vals


@njit(parallel=True, cache=True)
def _parallel_partition_level(
    pts_in,
    ids_in,
    pts_out,
    ids_out,
    starts,
    stops,
    middles,
    axes,
    pivots,
    n_nodes,
    m,
    n_threads,
):
    """Partition every node at a top level around ``pivots`` and reduce bboxes."""
    n = pts_in.shape[0]
    lt_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    eq_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    gt_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    chunk = (n + n_threads - 1) // n_threads

    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        lo_n = 0
        hi_n = n_nodes - 1
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) >> 1
            if stops[mid_n] <= s:
                lo_n = mid_n + 1
            else:
                hi_n = mid_n
        node_idx = lo_n
        while node_idx < n_nodes and starts[node_idx] < e:
            seg_s = max(s, starts[node_idx])
            seg_e = min(e, stops[node_idx])
            ax = axes[node_idx]
            pv = _key_to_f32(pivots[node_idx])
            c_lt = np.int32(0)
            c_eq = np.int32(0)
            c_gt = np.int32(0)
            for i in range(seg_s, seg_e):
                v = pts_in[i, ax]
                if v < pv:
                    c_lt += np.int32(1)
                elif v > pv:
                    c_gt += np.int32(1)
                else:
                    c_eq += np.int32(1)
            lt_cnt[t, node_idx] = c_lt
            eq_cnt[t, node_idx] = c_eq
            gt_cnt[t, node_idx] = c_gt
            node_idx += 1

    lt_off = np.zeros((n_threads, n_nodes), dtype=np.int64)
    eq_l_off = np.zeros((n_threads, n_nodes), dtype=np.int64)
    eq_l_cap = np.zeros((n_threads, n_nodes), dtype=np.int32)
    eq_r_off = np.zeros((n_threads, n_nodes), dtype=np.int64)
    gt_off = np.zeros((n_threads, n_nodes), dtype=np.int64)

    for node_idx in range(n_nodes):
        s0 = starts[node_idx]
        mid = middles[node_idx]
        total_lt = np.int64(0)
        for t in range(n_threads):
            total_lt += lt_cnt[t, node_idx]
        eq_need_left = mid - total_lt
        if eq_need_left < 0:
            eq_need_left = np.int64(0)

        run_lt = s0
        run_eq_l = s0 + total_lt
        rem_eq_l = eq_need_left
        run_eq_r = s0 + mid
        total_eq_r = np.int64(0)
        for t in range(n_threads):
            lt_off[t, node_idx] = run_lt
            run_lt += lt_cnt[t, node_idx]
            c_eq = eq_cnt[t, node_idx]
            take_l = c_eq if c_eq <= rem_eq_l else np.int32(rem_eq_l)
            eq_l_off[t, node_idx] = run_eq_l
            eq_l_cap[t, node_idx] = take_l
            run_eq_l += take_l
            rem_eq_l -= take_l
            take_r = c_eq - take_l
            eq_r_off[t, node_idx] = run_eq_r
            run_eq_r += take_r
            total_eq_r += take_r
        run_gt = s0 + mid + total_eq_r
        for t in range(n_threads):
            gt_off[t, node_idx] = run_gt
            run_gt += gt_cnt[t, node_idx]

    child_lo = np.full(
        (n_threads, 2 * n_nodes, m), np.float32(np.inf), dtype=np.float32
    )
    child_hi = np.full(
        (n_threads, 2 * n_nodes, m), np.float32(-np.inf), dtype=np.float32
    )
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        lo_n = 0
        hi_n = n_nodes - 1
        while lo_n < hi_n:
            mid_n = (lo_n + hi_n) >> 1
            if stops[mid_n] <= s:
                lo_n = mid_n + 1
            else:
                hi_n = mid_n
        node_idx = lo_n
        while node_idx < n_nodes and starts[node_idx] < e:
            seg_s = max(s, starts[node_idx])
            seg_e = min(e, stops[node_idx])
            ax = axes[node_idx]
            pv = _key_to_f32(pivots[node_idx])
            p_lt = lt_off[t, node_idx]
            p_eql = eq_l_off[t, node_idx]
            rem_eql = eq_l_cap[t, node_idx]
            p_eqr = eq_r_off[t, node_idx]
            p_gt = gt_off[t, node_idx]
            c_left = 2 * node_idx
            c_right = c_left + 1
            for i in range(seg_s, seg_e):
                v_ax = pts_in[i, ax]
                if v_ax < pv:
                    dst = p_lt
                    p_lt += 1
                    child = c_left
                elif v_ax > pv:
                    dst = p_gt
                    p_gt += 1
                    child = c_right
                elif rem_eql > 0:
                    dst = p_eql
                    p_eql += 1
                    rem_eql -= np.int32(1)
                    child = c_left
                else:
                    dst = p_eqr
                    p_eqr += 1
                    child = c_right
                ids_out[dst] = ids_in[i]
                for d in range(m):
                    v = pts_in[i, d]
                    pts_out[dst, d] = v
                    if v < child_lo[t, child, d]:
                        child_lo[t, child, d] = v
                    if v > child_hi[t, child, d]:
                        child_hi[t, child, d] = v
            node_idx += 1

    out_lo = np.full((2 * n_nodes, m), np.float32(np.inf), dtype=np.float32)
    out_hi = np.full((2 * n_nodes, m), np.float32(-np.inf), dtype=np.float32)
    for c in range(2 * n_nodes):
        for d in range(m):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for t in range(n_threads):
                if child_lo[t, c, d] < lo:
                    lo = child_lo[t, c, d]
                if child_hi[t, c, d] > hi:
                    hi = child_hi[t, c, d]
            out_lo[c, d] = lo
            out_hi[c, d] = hi
    return out_lo, out_hi


@njit(parallel=True, cache=True)
def _build_subtrees_parallel(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    top_depth,
    bdepth,
    ldepth,
    n,
    m,
):
    """Finish all ``2**top_depth`` independent subtrees in parallel."""
    first_node = np.int64(1) << top_depth
    n_subtrees = first_node
    for sub in prange(n_subtrees):
        _build_subtree_indirect(
            pts,
            ids,
            boxes,
            split_axes,
            split_values,
            first_node + sub,
            top_depth,
            bdepth,
            ldepth,
            n,
            m,
        )


@njit(parallel=True, cache=True)
def _pack_boxes_parallel(lower, upper):
    """Pack SoA ``lower``/``upper`` ``(m, boxed)`` into AoS ``(boxed, 2, m)``."""
    m, boxed = lower.shape
    boxes = np.empty((boxed, 2, m), dtype=np.float32)
    for node in prange(boxed):
        for d in range(m):
            boxes[node, 0, d] = lower[d, node]
            boxes[node, 1, d] = upper[d, node]
    return boxes


@njit(cache=True)
def _pack_boxes_serial(lower, upper):
    """Pack SoA ``lower``/``upper`` ``(m, boxed)`` into AoS ``(boxed, 2, m)``."""
    m, boxed = lower.shape
    boxes = np.empty((boxed, 2, m), dtype=np.float32)
    for node in range(boxed):
        for d in range(m):
            boxes[node, 0, d] = lower[d, node]
            boxes[node, 1, d] = upper[d, node]
    return boxes


@njit(parallel=True, cache=True)
def _unpack_boxes_parallel(boxes):
    """Unpack AoS ``(boxed, 2, m)`` into SoA ``lower``/``upper`` ``(m, boxed)``."""
    boxed, _, m = boxes.shape
    lower = np.empty((m, boxed), dtype=np.float32)
    upper = np.empty((m, boxed), dtype=np.float32)
    for node in prange(boxed):
        for d in range(m):
            lower[d, node] = boxes[node, 0, d]
            upper[d, node] = boxes[node, 1, d]
    return lower, upper


@njit(cache=True)
def _unpack_boxes_serial(boxes):
    """Unpack AoS ``(boxed, 2, m)`` into SoA ``lower``/``upper`` ``(m, boxed)``."""
    boxed, _, m = boxes.shape
    lower = np.empty((m, boxed), dtype=np.float32)
    upper = np.empty((m, boxed), dtype=np.float32)
    for node in range(boxed):
        for d in range(m):
            lower[d, node] = boxes[node, 0, d]
            upper[d, node] = boxes[node, 1, d]
    return lower, upper


def pack_boxes(lower, upper):
    """Return AoS ``(2 * leaves, 2, m)`` float32 boxes from ``lower`` and ``upper``."""
    if lower.shape[1] >= 1024 and get_num_threads() > 1:
        return _pack_boxes_parallel(lower, upper)
    return _pack_boxes_serial(lower, upper)


def unpack_boxes(boxes):
    """Return SoA ``(lower, upper)`` of shape ``(m, 2 * leaves)`` from AoS ``boxes``."""
    if boxes.shape[0] >= 1024 and get_num_threads() > 1:
        return _unpack_boxes_parallel(boxes)
    return _unpack_boxes_serial(boxes)


@njit(cache=True)
def _build_top_levels(
    pts_a,
    ids_a,
    pts_b,
    ids_b,
    boxes,
    split_axes,
    split_values,
    top_depth,
    bdepth,
    ldepth,
    n,
    m,
    n_threads,
):
    """Run ``top_depth`` parallel radix-partitioning levels with ping-pong buffers."""
    boxed = np.int64(2) << ldepth
    cur_pts = pts_a
    cur_ids = ids_a
    nxt_pts = pts_b
    nxt_ids = ids_b
    for level in range(top_depth):
        first = np.int64(1) << level
        n_nodes = int(first)
        starts = np.empty(n_nodes, dtype=np.int64)
        stops = np.empty(n_nodes, dtype=np.int64)
        middles = np.empty(n_nodes, dtype=np.int64)
        axes = np.empty(n_nodes, dtype=np.int32)
        for idx in range(n_nodes):
            node = first + idx
            s, e = node_rows(node, level, bdepth, n)
            starts[idx] = s
            stops[idx] = e
            left_stop = node_rows(node << 1, level + 1, bdepth, n)[1]
            middles[idx] = left_stop - s
            ax = _widest_axis_box(boxes, node)
            axes[idx] = ax
            split_axes[node] = ax
        pivots = _select_top_level_pivots(
            cur_pts, starts, stops, middles, axes, n_nodes, n_threads
        )
        for idx in range(n_nodes):
            split_values[first + idx] = _key_to_f32(pivots[idx])
        c_lo, c_hi = _parallel_partition_level(
            cur_pts,
            cur_ids,
            nxt_pts,
            nxt_ids,
            starts,
            stops,
            middles,
            axes,
            pivots,
            n_nodes,
            m,
            n_threads,
        )
        child_first = first << 1
        if child_first < boxed:
            for c in range(2 * n_nodes):
                node_c = child_first + c
                for d in range(m):
                    boxes[node_c, 0, d] = c_lo[c, d]
                    boxes[node_c, 1, d] = c_hi[c, d]
        cur_pts, nxt_pts = nxt_pts, cur_pts
        cur_ids, nxt_ids = nxt_ids, cur_ids
    return cur_pts, cur_ids


def _choose_top_depth(n, ldepth):
    """Choose number of top parallel levels based on ``n`` and leaf depth."""
    target = 5 if n < 262_144 else 6
    return ldepth if ldepth < target else target


def build_tree_cpu(points):
    """Build the box tree of C-contiguous float32 ``points`` on the CPU."""
    n, m = points.shape
    ldepth = leaf_depth(n)
    bdepth = bucket_depth(n)
    boxed = 2 << ldepth
    buckets = 1 << bdepth

    boxes = np.empty((boxed, 2, m), dtype=np.float32)
    boxes[0, 0, :] = np.float32(np.inf)
    boxes[0, 1, :] = np.float32(-np.inf)
    split_axes = np.zeros(buckets, dtype=np.int32)
    split_values = np.zeros(buckets, dtype=np.float32)

    if n == 0:
        boxes[:, 0, :] = np.float32(np.inf)
        boxes[:, 1, :] = np.float32(-np.inf)
        packed = np.empty((0, m), dtype=np.float32)
        ids = np.empty(0, dtype=np.int32)
        return packed, ids, split_axes, split_values, boxes

    n_threads = get_num_threads()
    pts_a = np.empty((n, m), dtype=np.float32)
    ids_a = np.empty(n, dtype=np.int32)

    if n >= _PARALLEL_MIN_N and n_threads > 1:
        root_lo, root_hi, finite = _root_bbox_and_init(
            points, pts_a, ids_a, n, m, n_threads
        )
    else:
        root_lo, root_hi, finite = _root_bbox_and_init_serial(
            points, pts_a, ids_a, n, m
        )
    if not finite:
        raise ValueError("data must contain only finite coordinates")
    boxes[1, 0, :] = root_lo
    boxes[1, 1, :] = root_hi

    if n >= _PARALLEL_MIN_N and n_threads > 1 and ldepth >= 4:
        top_depth = _choose_top_depth(n, ldepth)
        pts_b = np.empty((n, m), dtype=np.float32)
        ids_b = np.empty(n, dtype=np.int32)
        packed, ids = _build_top_levels(
            pts_a,
            ids_a,
            pts_b,
            ids_b,
            boxes,
            split_axes,
            split_values,
            top_depth,
            bdepth,
            ldepth,
            n,
            m,
            n_threads,
        )
        del pts_a, ids_a, pts_b, ids_b
        _build_subtrees_parallel(
            packed,
            ids,
            boxes,
            split_axes,
            split_values,
            top_depth,
            bdepth,
            ldepth,
            n,
            m,
        )
    else:
        packed, ids = pts_a, ids_a
        _build_subtree_serial(
            packed,
            ids,
            boxes,
            split_axes,
            split_values,
            bdepth,
            ldepth,
            n,
            m,
        )

    return packed, ids, split_axes, split_values, boxes


@njit(cache=True)
def build_tree_cpu_njit(points):
    """Single-function ``@njit`` entry point for building ``cpuKDTree``."""
    n, m = points.shape
    ldepth = leaf_depth(n)
    bdepth = bucket_depth(n)
    boxed = 2 << ldepth
    buckets = 1 << bdepth

    boxes = np.empty((boxed, 2, m), dtype=np.float32)
    for d in range(m):
        boxes[0, 0, d] = np.float32(np.inf)
        boxes[0, 1, d] = np.float32(-np.inf)
    split_axes = np.zeros(buckets, dtype=np.int32)
    split_values = np.zeros(buckets, dtype=np.float32)

    if n == 0:
        for node in range(boxed):
            for d in range(m):
                boxes[node, 0, d] = np.float32(np.inf)
                boxes[node, 1, d] = np.float32(-np.inf)
        packed = np.empty((0, m), dtype=np.float32)
        ids = np.empty(0, dtype=np.int32)
        return packed, ids, split_axes, split_values, boxes

    pts_a = np.empty((n, m), dtype=np.float32)
    ids_a = np.empty(n, dtype=np.int32)
    if n >= _PARALLEL_MIN_N:
        n_parts = 32
        root_lo, root_hi, finite = _root_bbox_and_init(
            points, pts_a, ids_a, n, m, n_parts
        )
    else:
        n_parts = 1
        root_lo, root_hi, finite = _root_bbox_and_init_serial(
            points, pts_a, ids_a, n, m
        )
    if not finite:
        raise ValueError("data must contain only finite coordinates")
    for d in range(m):
        boxes[1, 0, d] = root_lo[d]
        boxes[1, 1, d] = root_hi[d]

    if n >= _PARALLEL_MIN_N and ldepth >= 4:
        target = 5 if n < 262_144 else 6
        top_depth = ldepth if ldepth < target else target
        pts_b = np.empty((n, m), dtype=np.float32)
        ids_b = np.empty(n, dtype=np.int32)
        packed, ids = _build_top_levels(
            pts_a,
            ids_a,
            pts_b,
            ids_b,
            boxes,
            split_axes,
            split_values,
            top_depth,
            bdepth,
            ldepth,
            n,
            m,
            n_parts,
        )
        _build_subtrees_parallel(
            packed,
            ids,
            boxes,
            split_axes,
            split_values,
            top_depth,
            bdepth,
            ldepth,
            n,
            m,
        )
    else:
        packed, ids = pts_a, ids_a
        _build_subtree_indirect(
            packed,
            ids,
            boxes,
            split_axes,
            split_values,
            np.int64(1),
            np.int64(0),
            bdepth,
            ldepth,
            n,
            m,
        )

    return packed, ids, split_axes, split_values, boxes


@njit(parallel=True, cache=True)
def scatter_original_points(packed, ids):
    """Reconstruct ``data[ids[i]] = packed[i]`` in original order."""
    n, m = packed.shape
    out = np.empty((n, m), dtype=np.float32)
    for i in prange(n):
        dst = ids[i]
        for d in range(m):
            out[dst, d] = packed[i, d]
    return out


__all__ = [
    "build_tree_cpu",
    "build_tree_cpu_njit",
    "pack_boxes",
    "scatter_original_points",
    "unpack_boxes",
]
