"""Parallel in-place cache-aware CPU builder for the box tree.

Builds the exact same balanced box-tree layout as :mod:`gputree._build`,
storing bounding boxes directly in AoS layout ``boxes`` of shape
``(2 * leaves, 2, m)`` so each node's bounding box sits in a single CPU cache
line during traversal with zero duplicate SoA ``lower``/``upper`` storage.
``pack_boxes`` and ``unpack_boxes`` convert to/from SoA ``(lower, upper)`` on
demand for :meth:`~gputree.cpuKDTree.to_gpu`, :meth:`~gputree.gpuKDTree.to_cpu`
and pickle compatibility.

Algorithm
---------
* **Root & Level 0**: Scans read-only ``source`` in parallel to validate
  finiteness and compute the root box, finds the exact median via a 1-pass
  sample-bracketed selector (with exact 32-bit radix fallback for heavily
  duplicated/all-equal data), and scatters ``source`` directly into the single
  final ``(packed, ids)`` output arrays while reducing the two child boxes.
  No ping-pong copy is ever allocated.
* **Top levels** (``1 <= level < top_depth``): Exact-median parallel in-place
  block-swap partitioning directly on ``(packed, ids)``, using the exact
  identity that the count of misplaced elements in the left half equals the
  count in the right half for any exact median (including duplicates).
* **Subtree levels** (``level >= top_depth``): ``prange`` over independent
  subtrees using zero-allocation in-place branchless BlockQuickSelect with
  3-way Dutch National Flag fallback on duplicate bands, fused child bounding
  boxes, and in-place bucket sorting by ascending original index.
"""

import math
from functools import cache

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.core import types as nb_types
from numba.core.extending import intrinsic
from numba.extending import overload

from ._box_tree import (
    bucket_depth,
    leaf_depth,
    node_rows,
)
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

# Below this point count, a single-threaded build avoids parallel launch overhead.
_PARALLEL_MIN_N = 16_384
_BLOCK_SIZE = 64
_BLOCK_STRIDE = 128
_STACK_CAP = 64
_SAMPLE_SIZE = 512
_SAMPLE_RADIUS = 32


def _compile_cached(fn, suffix, *, parallel=False, nogil=False):
    """Compile ``fn`` with a specialization-unique symbol and cache filename.

    Numba mangles closures produced by ``@cache`` factories using the inner
    function's ``__name__`` and ``__qualname__``. Assigning distinct names per
    specialization prevents cross-process LLVM symbol collisions when two
    specializations compiled in separate processes are later loaded into one
    ``ExecutionEngine``.
    """
    unique = f"{fn.__name__}_{suffix}"
    fn.__name__ = unique
    prefix, sep, _ = fn.__qualname__.rpartition(".")
    fn.__qualname__ = f"{prefix}{sep}{unique}" if sep else unique
    return njit(parallel=parallel, nogil=nogil, cache=True)(fn)


_RADIX_BINS = 256


# Bitcast intrinsics & ordered float32 keys -----------------------------------------


@intrinsic
def _atomic_add_i32(typingctx, arr_ty, val_ty):
    """Atomically add ``val`` to ``arr[0]`` and return the previous ``int32`` value."""
    sig = nb_types.int32(arr_ty, nb_types.int32)

    def codegen(context, builder, signature, args):
        arr = context.make_helper(builder, arr_ty, value=args[0])
        return builder.atomic_rmw("add", arr.data, args[1], ordering="monotonic")

    return sig, codegen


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
    val = _u32_to_f32(bits)
    if val == np.float32(0.0):
        return np.float32(0.0)
    return val


# Dimension-specialized low-level row & box helpers (uncached) ----------------------


def _swap_row(pts, ids, i, j, m, dim_tag):
    """Swap row ``i`` and row ``j`` of ``(pts, ids)`` in place."""
    raise NotImplementedError


def _compute_bbox_inplace(pts, start, stop, m, boxes, node, dim_tag):
    """Compute tight per-axis bounds of ``pts[start:stop]`` into ``boxes[node]``."""
    raise NotImplementedError


def _widest_axis_inplace(pts, start, stop, m, dim_tag):
    """Return widest axis of ``pts[start:stop]`` without writing a box."""
    raise NotImplementedError


@overload(_swap_row, prefer_literal=True)
def _ol_swap_row(pts, ids, i, j, m, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(pts, ids, i, j, m, dim_tag):
            ti = ids[i]
            ids[i] = ids[j]
            ids[j] = ti
            p0 = pts[i, 0]
            p1 = pts[i, 1]
            p2 = pts[i, 2]
            pts[i, 0] = pts[j, 0]
            pts[i, 1] = pts[j, 1]
            pts[i, 2] = pts[j, 2]
            pts[j, 0] = p0
            pts[j, 1] = p1
            pts[j, 2] = p2

        return impl3
    if d == 2:

        def impl2(pts, ids, i, j, m, dim_tag):
            ti = ids[i]
            ids[i] = ids[j]
            ids[j] = ti
            p0 = pts[i, 0]
            p1 = pts[i, 1]
            pts[i, 0] = pts[j, 0]
            pts[i, 1] = pts[j, 1]
            pts[j, 0] = p0
            pts[j, 1] = p1

        return impl2
    if d == 6:

        def impl6(pts, ids, i, j, m, dim_tag):
            ti = ids[i]
            ids[i] = ids[j]
            ids[j] = ti
            p0 = pts[i, 0]
            p1 = pts[i, 1]
            p2 = pts[i, 2]
            p3 = pts[i, 3]
            p4 = pts[i, 4]
            p5 = pts[i, 5]
            pts[i, 0] = pts[j, 0]
            pts[i, 1] = pts[j, 1]
            pts[i, 2] = pts[j, 2]
            pts[i, 3] = pts[j, 3]
            pts[i, 4] = pts[j, 4]
            pts[i, 5] = pts[j, 5]
            pts[j, 0] = p0
            pts[j, 1] = p1
            pts[j, 2] = p2
            pts[j, 3] = p3
            pts[j, 4] = p4
            pts[j, 5] = p5

        return impl6

    def implg(pts, ids, i, j, m, dim_tag):
        ti = ids[i]
        ids[i] = ids[j]
        ids[j] = ti
        for ax in range(m):
            tv = pts[i, ax]
            pts[i, ax] = pts[j, ax]
            pts[j, ax] = tv

    return implg


@overload(_compute_bbox_inplace, prefer_literal=True)
def _ol_compute_bbox_inplace(pts, start, stop, m, boxes, node, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(pts, start, stop, m, boxes, node, dim_tag):
            if start >= stop:
                return
            lo0 = hi0 = pts[start, 0]
            lo1 = hi1 = pts[start, 1]
            lo2 = hi2 = pts[start, 2]
            for i in range(start + 1, stop):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                v2 = pts[i, 2]
                lo0 = v0 if v0 < lo0 else lo0
                hi0 = v0 if v0 > hi0 else hi0
                lo1 = v1 if v1 < lo1 else lo1
                hi1 = v1 if v1 > hi1 else hi1
                lo2 = v2 if v2 < lo2 else lo2
                hi2 = v2 if v2 > hi2 else hi2
            boxes[node, 0, 0] = lo0
            boxes[node, 1, 0] = hi0
            boxes[node, 0, 1] = lo1
            boxes[node, 1, 1] = hi1
            boxes[node, 0, 2] = lo2
            boxes[node, 1, 2] = hi2

        return impl3
    if d == 2:

        def impl2(pts, start, stop, m, boxes, node, dim_tag):
            if start >= stop:
                return
            lo0 = hi0 = pts[start, 0]
            lo1 = hi1 = pts[start, 1]
            for i in range(start + 1, stop):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                lo0 = v0 if v0 < lo0 else lo0
                hi0 = v0 if v0 > hi0 else hi0
                lo1 = v1 if v1 < lo1 else lo1
                hi1 = v1 if v1 > hi1 else hi1
            boxes[node, 0, 0] = lo0
            boxes[node, 1, 0] = hi0
            boxes[node, 0, 1] = lo1
            boxes[node, 1, 1] = hi1

        return impl2
    if d == 6:

        def impl6(pts, start, stop, m, boxes, node, dim_tag):
            if start >= stop:
                return
            lo0 = hi0 = pts[start, 0]
            lo1 = hi1 = pts[start, 1]
            lo2 = hi2 = pts[start, 2]
            lo3 = hi3 = pts[start, 3]
            lo4 = hi4 = pts[start, 4]
            lo5 = hi5 = pts[start, 5]
            for i in range(start + 1, stop):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                v2 = pts[i, 2]
                v3 = pts[i, 3]
                v4 = pts[i, 4]
                v5 = pts[i, 5]
                if v0 < lo0:
                    lo0 = v0
                elif v0 > hi0:
                    hi0 = v0
                if v1 < lo1:
                    lo1 = v1
                elif v1 > hi1:
                    hi1 = v1
                if v2 < lo2:
                    lo2 = v2
                elif v2 > hi2:
                    hi2 = v2
                if v3 < lo3:
                    lo3 = v3
                elif v3 > hi3:
                    hi3 = v3
                if v4 < lo4:
                    lo4 = v4
                elif v4 > hi4:
                    hi4 = v4
                if v5 < lo5:
                    lo5 = v5
                elif v5 > hi5:
                    hi5 = v5
            boxes[node, 0, 0] = lo0
            boxes[node, 1, 0] = hi0
            boxes[node, 0, 1] = lo1
            boxes[node, 1, 1] = hi1
            boxes[node, 0, 2] = lo2
            boxes[node, 1, 2] = hi2
            boxes[node, 0, 3] = lo3
            boxes[node, 1, 3] = hi3
            boxes[node, 0, 4] = lo4
            boxes[node, 1, 4] = hi4
            boxes[node, 0, 5] = lo5
            boxes[node, 1, 5] = hi5

        return impl6

    def implg(pts, start, stop, m, boxes, node, dim_tag):
        if start >= stop:
            return
        for ax in range(m):
            lo = pts[start, ax]
            hi = lo
            for i in range(start + 1, stop):
                v = pts[i, ax]
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            boxes[node, 0, ax] = lo
            boxes[node, 1, ax] = hi

    return implg


@overload(_widest_axis_inplace, prefer_literal=True)
def _ol_widest_axis_inplace(pts, start, stop, m, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(pts, start, stop, m, dim_tag):
            lo0 = hi0 = pts[start, 0]
            lo1 = hi1 = pts[start, 1]
            lo2 = hi2 = pts[start, 2]
            for i in range(start + 1, stop):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                v2 = pts[i, 2]
                lo0 = v0 if v0 < lo0 else lo0
                hi0 = v0 if v0 > hi0 else hi0
                lo1 = v1 if v1 < lo1 else lo1
                hi1 = v1 if v1 > hi1 else hi1
                lo2 = v2 if v2 < lo2 else lo2
                hi2 = v2 if v2 > hi2 else hi2
            e0 = np.float64(hi0) - np.float64(lo0)
            e1 = np.float64(hi1) - np.float64(lo1)
            e2 = np.float64(hi2) - np.float64(lo2)
            best = np.int32(0)
            be = e0
            if e1 > be:
                best = np.int32(1)
                be = e1
            if e2 > be:
                best = np.int32(2)
            return best

        return impl3
    if d == 2:

        def impl2(pts, start, stop, m, dim_tag):
            lo0 = hi0 = pts[start, 0]
            lo1 = hi1 = pts[start, 1]
            for i in range(start + 1, stop):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                lo0 = v0 if v0 < lo0 else lo0
                hi0 = v0 if v0 > hi0 else hi0
                lo1 = v1 if v1 < lo1 else lo1
                hi1 = v1 if v1 > hi1 else hi1
            e0 = np.float64(hi0) - np.float64(lo0)
            e1 = np.float64(hi1) - np.float64(lo1)
            return np.int32(1) if e1 > e0 else np.int32(0)

        return impl2

    def implg(pts, start, stop, m, dim_tag):
        best = np.int32(0)
        best_extent = -1.0
        for ax in range(m):
            lo = pts[start, ax]
            hi = lo
            for i in range(start + 1, stop):
                v = pts[i, ax]
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            extent = np.float64(hi) - np.float64(lo)
            if extent > best_extent:
                best_extent = extent
                best = np.int32(ax)
        return best

    return implg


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


@njit
def _select_f32_kth(arr, length, k):
    """Return the ``k``-th smallest ``float32`` in ``arr[0:length]`` (in place)."""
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


# In-place branchless BlockQuickSelect subtree builder (zero allocations) -----------


@njit(inline="always")
def _sort_bucket_inplace(pts, ids, start, stop, m, dim_tag):
    """Insertion-sort ``(pts, ids)[start:stop]`` by ascending ``ids``."""
    for i in range(start + 1, stop):
        id_cur = ids[i]
        j = i - 1
        if ids[j] <= id_cur:
            continue
        # Move element i left by swapping with neighbor (4-7 elements in L1).
        while j >= start and ids[j] > id_cur:
            _swap_row(pts, ids, j, j + 1, m, dim_tag)
            j -= 1


@njit(inline="always")
def _partition_block_inplace(pts, ids, lo, hi, axis, pivot, m, off_l, off_r, dim_tag):
    """Branchless BlockQuickSelect partition of ``[lo, hi]`` around ``pivot``.

    Returns index ``i`` such that ``pts[lo:i, axis] <= pivot`` and
    ``pts[i:hi+1, axis] >= pivot`` with strict bounds ``lo <= i <= hi``.
    """
    l_pos = lo
    r_pos = hi + 1
    num_l = 0
    num_r = 0
    start_l = 0
    start_r = 0
    bs = _BLOCK_SIZE
    max_steps = (hi - lo + 2) * 2
    for _ in range(max_steps):
        if r_pos - l_pos < 2 * bs:
            break
        if num_l == 0:
            start_l = 0
            for k in range(bs):
                off_l[num_l] = np.int32(k)
                num_l += 1 if pts[l_pos + k, axis] >= pivot else 0
        if num_r == 0:
            start_r = 0
            r_base = r_pos - 1
            for k in range(bs):
                off_r[num_r] = np.int32(k)
                num_r += 1 if pts[r_base - k, axis] <= pivot else 0
        num = num_l if num_l < num_r else num_r
        r_base = r_pos - 1
        for k in range(num):
            _swap_row(
                pts,
                ids,
                l_pos + int(off_l[start_l + k]),
                r_base - int(off_r[start_r + k]),
                m,
                dim_tag,
            )
        num_l -= num
        num_r -= num
        start_l += num
        start_r += num
        if num_l == 0:
            l_pos += bs
        if num_r == 0:
            r_pos -= bs

    # Drain remaining < 2*bs segment with exact 2-pointer Hoare scan.
    i = l_pos
    j = r_pos - 1
    while i <= j:
        while i <= j and pts[i, axis] < pivot:
            i += 1
        while i <= j and pts[j, axis] > pivot:
            j -= 1
        if i <= j:
            if i < j:
                _swap_row(pts, ids, i, j, m, dim_tag)
            i += 1
            j -= 1
    return i


@njit(inline="always")
def _select_inplace(pts, ids, start, stop, middle, axis, m, off_l, off_r, dim_tag):
    """Partition ``(pts, ids)[start:stop]`` in place around ``start + middle``."""
    target = start + middle
    lo = start
    hi = stop - 1
    max_iters = 2 * (stop - start) + 4
    for _ in range(max_iters):
        if lo >= hi:
            break
        mid = lo + ((hi - lo) >> 1)
        a = pts[lo, axis]
        b = pts[mid, axis]
        c = pts[hi, axis]
        if a > b:
            _swap_row(pts, ids, lo, mid, m, dim_tag)
            a, b = b, a
        if b > c:
            _swap_row(pts, ids, mid, hi, m, dim_tag)
            b, c = c, b
            if a > b:
                _swap_row(pts, ids, lo, mid, m, dim_tag)
                a, b = b, a
        if hi - lo <= 2:
            break
        pivot = b
        if a < pivot < c:
            if hi - lo >= 2 * _BLOCK_SIZE:
                # Partition interior [lo + 1, hi - 1] with branchless blocks.
                cut = _partition_block_inplace(
                    pts, ids, lo + 1, hi - 1, axis, pivot, m, off_l, off_r, dim_tag
                )
                if cut <= lo or cut > hi:
                    # Fallback to 3-way if skewed equal cluster prevented progress.
                    pass
                else:
                    if target < cut:
                        hi = cut - 1
                    else:
                        lo = cut
                    continue
            # Fast 2-way Hoare for small/medium segments with strict sentinels.
            _swap_row(pts, ids, mid, hi - 1, m, dim_tag)
            i = lo
            j = hi - 1
            for _ in range(hi - lo + 2):
                i += 1
                while i < hi - 1 and pts[i, axis] < pivot:
                    i += 1
                j -= 1
                while j > lo and pts[j, axis] > pivot:
                    j -= 1
                if i >= j:
                    break
                _swap_row(pts, ids, i, j, m, dim_tag)
            _swap_row(pts, ids, i, hi - 1, m, dim_tag)
            if target < i:
                hi = i - 1
            elif target > i:
                lo = i + 1
            else:
                break
        else:
            # 3-way Dutch National Flag partition handles duplicate/all-equal bands.
            lt = lo
            i = lo
            gt = hi
            while i <= gt:
                vi = pts[i, axis]
                if vi < pivot:
                    if lt != i:
                        _swap_row(pts, ids, lt, i, m, dim_tag)
                    lt += 1
                    i += 1
                elif vi > pivot:
                    _swap_row(pts, ids, i, gt, m, dim_tag)
                    gt -= 1
                else:
                    i += 1
            if target < lt:
                hi = lt - 1
            elif target > gt:
                lo = gt + 1
            else:
                break


@njit(inline="always")
def _split_one_node_inplace(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    node,
    level,
    bdepth,
    boxed,
    n,
    m,
    off_l,
    off_r,
    dim_tag,
):
    """Split a single inner ``node`` in place and update children boxes/splits."""
    start, stop = node_rows(node, level, bdepth, n)
    if node < boxed:
        axis = _widest_axis_box(boxes, node)
    else:
        axis = _widest_axis_inplace(pts, start, stop, m, dim_tag)
    split_axes[node] = axis
    left_node = node << np.int64(1)
    right_node = left_node + np.int64(1)
    next_level = level + np.int64(1)
    left_stop = node_rows(left_node, next_level, bdepth, n)[1]
    middle = left_stop - start
    _select_inplace(pts, ids, start, stop, middle, axis, m, off_l, off_r, dim_tag)
    if left_node < boxed:
        _compute_bbox_inplace(pts, start, left_stop, m, boxes, left_node, dim_tag)
        _compute_bbox_inplace(pts, left_stop, stop, m, boxes, right_node, dim_tag)
        sv = boxes[right_node, 0, axis]
    else:
        sv = pts[left_stop, axis]
        for idx in range(left_stop + 1, stop):
            v = pts[idx, axis]
            if v < sv:
                sv = v
    if sv == np.float32(0.0):
        sv = np.float32(0.0)
    split_values[node] = sv


@njit(inline="always")
def _build_subtree_bounded(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    root_node,
    root_level,
    stop_level,
    bdepth,
    ldepth,
    n,
    m,
    st_node,
    st_lvl,
    off_l,
    off_r,
    dim_tag,
):
    """Split subtree rooted at ``root_node`` down to ``stop_level`` (exclusive)."""
    sub_start, sub_stop = node_rows(root_node, root_level, bdepth, n)
    if sub_stop <= sub_start:
        return
    buckets = np.int64(1) << bdepth
    boxed = np.int64(2) << ldepth
    st_node[0] = root_node
    st_lvl[0] = root_level
    top = 1
    while top > 0:
        top -= 1
        node = st_node[top]
        level = st_lvl[top]
        if node >= buckets:
            start, stop = node_rows(node, level, bdepth, n)
            _sort_bucket_inplace(pts, ids, start, stop, m, dim_tag)
            continue
        _split_one_node_inplace(
            pts,
            ids,
            boxes,
            split_axes,
            split_values,
            node,
            level,
            bdepth,
            boxed,
            n,
            m,
            off_l,
            off_r,
            dim_tag,
        )
        next_level = level + np.int64(1)
        if next_level < stop_level:
            left_node = node << np.int64(1)
            st_node[top] = left_node + np.int64(1)
            st_lvl[top] = next_level
            top += 1
            st_node[top] = left_node
            st_lvl[top] = next_level
            top += 1


# Root & Top-Level Zero-Ping-Pong Parallel Builders ---------------------------------


@njit(parallel=True, cache=True)
def _root_bbox_readonly(source, n, m, n_threads):
    """Validate finiteness and compute root bbox directly on read-only ``source``."""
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
                if not math.isfinite(v):
                    bad = np.int32(1)
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            t_lo[t, d] = lo
            t_hi[t, d] = hi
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


@njit
def _select_radix_pivots_f32(pts, starts, stops, middles, axes, resolved, n_nodes):
    """Exact 32-bit radix median fallback for any unresolved top-level nodes."""
    pivots = np.empty(n_nodes, dtype=np.float32)
    hist = np.empty(_RADIX_BINS, dtype=np.int64)
    for ni in range(n_nodes):
        if resolved[ni] != np.uint8(0):
            pivots[ni] = np.float32(0.0)
            continue
        s0 = starts[ni]
        s1 = stops[ni]
        ax = axes[ni]
        rem = middles[ni]
        pval = np.uint32(0)
        pmask = np.uint32(0)
        for p in range(4):
            shift = np.uint32(24 - 8 * p)
            for b in range(_RADIX_BINS):
                hist[b] = np.int64(0)
            if pmask == np.uint32(0):
                for i in range(s0, s1):
                    b = (_ordered_key_f32(pts[i, ax]) >> shift) & np.uint32(255)
                    hist[b] += np.int64(1)
            else:
                for i in range(s0, s1):
                    k = _ordered_key_f32(pts[i, ax])
                    if (k & pmask) == pval:
                        b = (k >> shift) & np.uint32(255)
                        hist[b] += np.int64(1)
            acc = np.int64(0)
            chosen = np.int64(_RADIX_BINS - 1)
            for b in range(_RADIX_BINS):
                cnt = hist[b]
                if acc + cnt > rem:
                    chosen = np.int64(b)
                    break
                acc += cnt
            rem -= acc
            pval = pval | (np.uint32(chosen) << shift)
            pmask = pmask | (np.uint32(255) << shift)
        pivots[ni] = _key_to_f32(pval)
    return pivots


@njit(parallel=True, cache=True)
def _select_top_pivots(pts, starts, stops, middles, axes, n_nodes, n_threads):
    """Return exact float32 medians for every node at a top level.

    Uses a 1-pass deterministic sample-bracketed selector that succeeds on
    >99.999% of inputs in a single pass, falling back seamlessly to exact
    32-bit radix selection if any node's bracket overflows or misses.
    """
    lo_b = np.empty(n_nodes, dtype=np.float32)
    hi_b = np.empty(n_nodes, dtype=np.float32)
    pivots = np.empty(n_nodes, dtype=np.float32)
    resolved = np.zeros(n_nodes, dtype=np.uint8)
    sample = np.empty(_SAMPLE_SIZE, dtype=np.float32)

    for idx in range(n_nodes):
        s0 = starts[idx]
        s1 = stops[idx]
        ln = s1 - s0
        ax = axes[idx]
        if ln <= _SAMPLE_SIZE:
            for j in range(ln):
                sample[j] = pts[s0 + j, ax]
            pv = _select_f32_kth(sample, int(ln), int(middles[idx]))
            if pv == np.float32(0.0):
                pv = np.float32(0.0)
            pivots[idx] = pv
            resolved[idx] = np.uint8(1)
            lo_b[idx] = pv
            hi_b[idx] = pv
            continue
        step = ln // _SAMPLE_SIZE
        for j in range(_SAMPLE_SIZE):
            sample[j] = pts[s0 + j * step, ax]
        for i in range(1, _SAMPLE_SIZE):
            v = sample[i]
            j = i - 1
            while j >= 0 and sample[j] > v:
                sample[j + 1] = sample[j]
                j -= 1
            sample[j + 1] = v
        pos_m = int((float(middles[idx]) / float(ln)) * _SAMPLE_SIZE)
        i_lo = max(0, pos_m - _SAMPLE_RADIUS)
        i_hi = min(_SAMPLE_SIZE - 1, pos_m + _SAMPLE_RADIUS)
        lo_b[idx] = sample[i_lo]
        hi_b[idx] = sample[i_hi]

    n = pts.shape[0]
    chunk = (n + n_threads - 1) // n_threads
    lt_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    in_cnt = np.zeros((n_threads, n_nodes), dtype=np.int32)
    use_hist = np.zeros(n_nodes, dtype=np.uint8)
    h_scale = np.zeros(n_nodes, dtype=np.float64)
    for ni in range(n_nodes):
        if resolved[ni] == np.uint8(0):
            span = np.float64(hi_b[ni]) - np.float64(lo_b[ni])
            if span > 0.0 and math.isfinite(span):
                sc = np.float64(255.999) / span
                if sc > 0.0 and math.isfinite(sc):
                    use_hist[ni] = np.uint8(1)
                    h_scale[ni] = sc
    b_hist = np.zeros((n_threads, n_nodes, _RADIX_BINS), dtype=np.int32)
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        for ni in range(n_nodes):
            if resolved[ni] != np.uint8(0):
                continue
            ss = max(s, starts[ni])
            se = min(e, stops[ni])
            if ss >= se:
                continue
            ax = axes[ni]
            lb = lo_b[ni]
            hb = hi_b[ni]
            c_lt = np.int32(0)
            c_in = np.int32(0)
            if use_hist[ni] != np.uint8(0):
                lo64 = np.float64(lb)
                sc = h_scale[ni]
                hb_row = b_hist[t, ni]
                for i in range(ss, se):
                    v = pts[i, ax]
                    if v < lb:
                        c_lt += np.int32(1)
                    elif v <= hb:
                        b = np.int32((np.float64(v) - lo64) * sc)
                        if b < np.int32(0):
                            b = np.int32(0)
                        elif b > np.int32(255):
                            b = np.int32(255)
                        hb_row[b] += np.int32(1)
                        c_in += np.int32(1)
            else:
                for i in range(ss, se):
                    v = pts[i, ax]
                    if v < lb:
                        c_lt += np.int32(1)
                    elif v <= hb:
                        c_in += np.int32(1)
            lt_cnt[t, ni] = c_lt
            in_cnt[t, ni] = c_in

    cap_total = max(65_536, n // 4)
    node_lt = np.zeros(n_nodes, dtype=np.int64)
    node_in = np.zeros(n_nodes, dtype=np.int64)
    node_off = np.zeros(n_nodes + 1, dtype=np.int64)
    t_off = np.zeros((n_threads, n_nodes), dtype=np.int64)
    t_take = np.zeros((n_threads, n_nodes), dtype=np.int32)
    target_bin = np.full(n_nodes, -1, dtype=np.int32)
    gather_flag = np.zeros(n_nodes, dtype=np.uint8)
    total_gather = np.int64(0)
    any_unresolved = False

    for ni in range(n_nodes):
        node_off[ni] = total_gather
        if resolved[ni] != np.uint8(0):
            continue
        tot_lt = np.int64(0)
        tot_in = np.int64(0)
        for t in range(n_threads):
            tot_lt += lt_cnt[t, ni]
            tot_in += in_cnt[t, ni]
        mid = middles[ni]
        if lo_b[ni] == hi_b[ni] and tot_lt <= mid < tot_lt + tot_in:
            pv = lo_b[ni]
            if pv == np.float32(0.0):
                pv = np.float32(0.0)
            pivots[ni] = pv
            resolved[ni] = np.uint8(1)
        elif tot_lt <= mid < tot_lt + tot_in:
            if use_hist[ni] != np.uint8(0):
                rem = mid - tot_lt
                acc = np.int64(0)
                chosen = np.int32(255)
                chosen_cnt = np.int64(0)
                for b in range(_RADIX_BINS):
                    bc = np.int64(0)
                    for t in range(n_threads):
                        bc += b_hist[t, ni, b]
                    if acc + bc > rem:
                        chosen = np.int32(b)
                        chosen_cnt = bc
                        break
                    acc += bc
                if chosen_cnt > 0 and total_gather + chosen_cnt <= cap_total:
                    target_bin[ni] = chosen
                    node_lt[ni] = tot_lt + acc
                    node_in[ni] = chosen_cnt
                    gather_flag[ni] = np.uint8(1)
                    run = total_gather
                    for t in range(n_threads):
                        tc = b_hist[t, ni, chosen]
                        t_off[t, ni] = run
                        t_take[t, ni] = tc
                        run += tc
                    total_gather = run
                else:
                    any_unresolved = True
            elif total_gather + tot_in <= cap_total:
                node_lt[ni] = tot_lt
                node_in[ni] = tot_in
                gather_flag[ni] = np.uint8(1)
                run = total_gather
                for t in range(n_threads):
                    tc = in_cnt[t, ni]
                    t_off[t, ni] = run
                    t_take[t, ni] = tc
                    run += tc
                total_gather = run
            else:
                any_unresolved = True
        else:
            any_unresolved = True
    node_off[n_nodes] = total_gather

    if total_gather > 0:
        cands = np.empty(total_gather, dtype=np.float32)
        for t in prange(n_threads):
            s = t * chunk
            e = min(s + chunk, n)
            if s >= e:
                continue
            for ni in range(n_nodes):
                if gather_flag[ni] == np.uint8(0) or t_take[t, ni] <= 0:
                    continue
                ss = max(s, starts[ni])
                se = min(e, stops[ni])
                if ss >= se:
                    continue
                ax = axes[ni]
                lb = lo_b[ni]
                hb = hi_b[ni]
                dst = t_off[t, ni]
                tb = target_bin[ni]
                if tb >= 0:
                    lo64 = np.float64(lb)
                    sc = h_scale[ni]
                    for i in range(ss, se):
                        v = pts[i, ax]
                        if lb <= v <= hb:
                            b = np.int32((np.float64(v) - lo64) * sc)
                            if b < np.int32(0):
                                b = np.int32(0)
                            elif b > np.int32(255):
                                b = np.int32(255)
                            if b == tb:
                                cands[dst] = v
                                dst += 1
                else:
                    for i in range(ss, se):
                        v = pts[i, ax]
                        if lb <= v <= hb:
                            cands[dst] = v
                            dst += 1
        for ni in prange(n_nodes):
            if gather_flag[ni] != np.uint8(0):
                s0 = node_off[ni]
                cnt = int(node_in[ni])
                pv = _select_f32_kth(
                    cands[s0 : s0 + cnt], cnt, int(middles[ni] - node_lt[ni])
                )
                if pv == np.float32(0.0):
                    pv = np.float32(0.0)
                pivots[ni] = pv
                resolved[ni] = np.uint8(1)

    if any_unresolved:
        fallback = _select_radix_pivots_f32(
            pts, starts, stops, middles, axes, resolved, n_nodes
        )
        for ni in range(n_nodes):
            if resolved[ni] == np.uint8(0):
                pivots[ni] = fallback[ni]
    return pivots


@njit(parallel=True, cache=True)
def _level0_scatter_direct(source, packed, ids, middle, axis, pivot, n, m, n_threads):
    """Scatter read-only ``source`` directly into ``(packed, ids)`` at level 0."""
    chunk = (n + n_threads - 1) // n_threads
    lt_cnt = np.zeros(n_threads, dtype=np.int64)
    eq_cnt = np.zeros(n_threads, dtype=np.int64)
    gt_cnt = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        c_lt = np.int64(0)
        c_eq = np.int64(0)
        c_gt = np.int64(0)
        for i in range(s, e):
            v = source[i, axis]
            if v < pivot:
                c_lt += 1
            elif v > pivot:
                c_gt += 1
            else:
                c_eq += 1
        lt_cnt[t] = c_lt
        eq_cnt[t] = c_eq
        gt_cnt[t] = c_gt

    total_lt = np.int64(0)
    for t in range(n_threads):
        total_lt += lt_cnt[t]
    eq_need_l = middle - total_lt
    if eq_need_l < 0:
        eq_need_l = np.int64(0)

    lt_off = np.zeros(n_threads, dtype=np.int64)
    eql_off = np.zeros(n_threads, dtype=np.int64)
    eql_cap = np.zeros(n_threads, dtype=np.int64)
    eqr_off = np.zeros(n_threads, dtype=np.int64)
    gt_off = np.zeros(n_threads, dtype=np.int64)
    r_lt = np.int64(0)
    r_eql = total_lt
    rem = eq_need_l
    r_eqr = middle
    tot_eqr = np.int64(0)
    for t in range(n_threads):
        lt_off[t] = r_lt
        r_lt += lt_cnt[t]
        ce = eq_cnt[t]
        tl = ce if ce <= rem else rem
        eql_off[t] = r_eql
        eql_cap[t] = tl
        r_eql += tl
        rem -= tl
        tr = ce - tl
        eqr_off[t] = r_eqr
        r_eqr += tr
        tot_eqr += tr
    r_gt = middle + tot_eqr
    for t in range(n_threads):
        gt_off[t] = r_gt
        r_gt += gt_cnt[t]

    c_lo = np.full((n_threads, 2, m), np.float32(np.inf), dtype=np.float32)
    c_hi = np.full((n_threads, 2, m), np.float32(-np.inf), dtype=np.float32)
    for t in prange(n_threads):
        s = t * chunk
        e = min(s + chunk, n)
        if s >= e:
            continue
        p_lt = lt_off[t]
        p_eql = eql_off[t]
        cap_l = eql_cap[t]
        p_eqr = eqr_off[t]
        p_gt = gt_off[t]
        if m == 3:
            l00 = l01 = l02 = l10 = l11 = l12 = np.float32(np.inf)
            h00 = h01 = h02 = h10 = h11 = h12 = np.float32(-np.inf)
            for i in range(s, e):
                v0 = source[i, 0]
                v1 = source[i, 1]
                v2 = source[i, 2]
                va = v0 if axis == 0 else (v1 if axis == 1 else v2)
                if va < pivot:
                    dst = p_lt
                    p_lt += 1
                    is_l = True
                elif va > pivot:
                    dst = p_gt
                    p_gt += 1
                    is_l = False
                elif cap_l > 0:
                    dst = p_eql
                    p_eql += 1
                    cap_l -= 1
                    is_l = True
                else:
                    dst = p_eqr
                    p_eqr += 1
                    is_l = False
                ids[dst] = np.int32(i)
                packed[dst, 0] = v0
                packed[dst, 1] = v1
                packed[dst, 2] = v2
                if is_l:
                    l00 = v0 if v0 < l00 else l00
                    h00 = v0 if v0 > h00 else h00
                    l01 = v1 if v1 < l01 else l01
                    h01 = v1 if v1 > h01 else h01
                    l02 = v2 if v2 < l02 else l02
                    h02 = v2 if v2 > h02 else h02
                else:
                    l10 = v0 if v0 < l10 else l10
                    h10 = v0 if v0 > h10 else h10
                    l11 = v1 if v1 < l11 else l11
                    h11 = v1 if v1 > h11 else h11
                    l12 = v2 if v2 < l12 else l12
                    h12 = v2 if v2 > h12 else h12
            c_lo[t, 0, 0] = l00
            c_lo[t, 0, 1] = l01
            c_lo[t, 0, 2] = l02
            c_hi[t, 0, 0] = h00
            c_hi[t, 0, 1] = h01
            c_hi[t, 0, 2] = h02
            c_lo[t, 1, 0] = l10
            c_lo[t, 1, 1] = l11
            c_lo[t, 1, 2] = l12
            c_hi[t, 1, 0] = h10
            c_hi[t, 1, 1] = h11
            c_hi[t, 1, 2] = h12
        else:
            for i in range(s, e):
                va = source[i, axis]
                if va < pivot:
                    dst = p_lt
                    p_lt += 1
                    ch = 0
                elif va > pivot:
                    dst = p_gt
                    p_gt += 1
                    ch = 1
                elif cap_l > 0:
                    dst = p_eql
                    p_eql += 1
                    cap_l -= 1
                    ch = 0
                else:
                    dst = p_eqr
                    p_eqr += 1
                    ch = 1
                ids[dst] = np.int32(i)
                for d in range(m):
                    v = source[i, d]
                    packed[dst, d] = v
                    if v < c_lo[t, ch, d]:
                        c_lo[t, ch, d] = v
                    if v > c_hi[t, ch, d]:
                        c_hi[t, ch, d] = v

    out_lo = np.full((2, m), np.float32(np.inf), dtype=np.float32)
    out_hi = np.full((2, m), np.float32(-np.inf), dtype=np.float32)
    for ch in range(2):
        for d in range(m):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for t in range(n_threads):
                if c_lo[t, ch, d] < lo:
                    lo = c_lo[t, ch, d]
                if c_hi[t, ch, d] > hi:
                    hi = c_hi[t, ch, d]
            out_lo[ch, d] = lo
            out_hi[ch, d] = hi
    return out_lo, out_hi


@njit(parallel=True, cache=True)
def _parallel_partition_inplace(
    pts, ids, starts, stops, middles, axes, pivots, n_nodes, m, n_threads
):
    """Partition every node at a top level in place and reduce child bboxes."""
    n_parts = max(1, (n_threads * 2 + n_nodes - 1) // n_nodes)
    l_gt = np.zeros((n_nodes, n_parts), dtype=np.int64)
    l_eq = np.zeros((n_nodes, n_parts), dtype=np.int64)
    r_lt = np.zeros((n_nodes, n_parts), dtype=np.int64)
    r_eq = np.zeros((n_nodes, n_parts), dtype=np.int64)
    total_tasks = n_nodes * n_parts

    for task in prange(total_tasks):
        ni = task // n_parts
        p = task - ni * n_parts
        s0 = starts[ni]
        sp = s0 + middles[ni]
        s1 = stops[ni]
        ax = axes[ni]
        pv = pivots[ni]
        l_len = sp - s0
        ls = s0 + (p * l_len) // n_parts
        le = s0 + ((p + 1) * l_len) // n_parts
        cg = np.int64(0)
        ce = np.int64(0)
        for i in range(ls, le):
            v = pts[i, ax]
            if v > pv:
                cg += 1
            elif v == pv:
                ce += 1
        l_gt[ni, p] = cg
        l_eq[ni, p] = ce
        r_len = s1 - sp
        rs = sp + (p * r_len) // n_parts
        re = sp + ((p + 1) * r_len) // n_parts
        cl = np.int64(0)
        cre = np.int64(0)
        for i in range(rs, re):
            v = pts[i, ax]
            if v < pv:
                cl += 1
            elif v == pv:
                cre += 1
        r_lt[ni, p] = cl
        r_eq[ni, p] = cre

    l_eq_send = np.zeros((n_nodes, n_parts), dtype=np.int64)
    r_eq_send = np.zeros((n_nodes, n_parts), dtype=np.int64)
    l_mis_off = np.zeros((n_nodes, n_parts + 1), dtype=np.int64)
    r_mis_off = np.zeros((n_nodes, n_parts + 1), dtype=np.int64)
    node_mis = np.zeros(n_nodes, dtype=np.int64)

    for ni in range(n_nodes):
        tot_lg = np.int64(0)
        tot_rl = np.int64(0)
        for p in range(n_parts):
            tot_lg += l_gt[ni, p]
            tot_rl += r_lt[ni, p]
        eq_l_extra = tot_rl - tot_lg if tot_rl > tot_lg else np.int64(0)
        eq_r_extra = tot_lg - tot_rl if tot_lg > tot_rl else np.int64(0)
        acc_l = np.int64(0)
        acc_r = np.int64(0)
        rem_l = eq_l_extra
        rem_r = eq_r_extra
        for p in range(n_parts):
            l_mis_off[ni, p] = acc_l
            take_l = l_eq[ni, p] if l_eq[ni, p] <= rem_l else rem_l
            l_eq_send[ni, p] = take_l
            rem_l -= take_l
            acc_l += l_gt[ni, p] + take_l

            r_mis_off[ni, p] = acc_r
            take_r = r_eq[ni, p] if r_eq[ni, p] <= rem_r else rem_r
            r_eq_send[ni, p] = take_r
            rem_r -= take_r
            acc_r += r_lt[ni, p] + take_r
        l_mis_off[ni, n_parts] = acc_l
        r_mis_off[ni, n_parts] = acc_r
        node_mis[ni] = acc_l

    max_pairs = 2 * n_parts + 2
    pair_ni = np.empty(n_nodes * max_pairs, dtype=np.int32)
    pair_lp = np.empty(n_nodes * max_pairs, dtype=np.int32)
    pair_lskip = np.empty(n_nodes * max_pairs, dtype=np.int64)
    pair_rp = np.empty(n_nodes * max_pairs, dtype=np.int32)
    pair_rskip = np.empty(n_nodes * max_pairs, dtype=np.int64)
    pair_cnt = np.empty(n_nodes * max_pairs, dtype=np.int64)
    n_pairs = 0
    for ni in range(n_nodes):
        pl = 0
        pr = 0
        cur = np.int64(0)
        tot = node_mis[ni]
        while cur < tot:
            while pl < n_parts and l_mis_off[ni, pl + 1] <= cur:
                pl += 1
            while pr < n_parts and r_mis_off[ni, pr + 1] <= cur:
                pr += 1
            nxt = min(l_mis_off[ni, pl + 1], r_mis_off[ni, pr + 1])
            pair_ni[n_pairs] = np.int32(ni)
            pair_lp[n_pairs] = np.int32(pl)
            pair_lskip[n_pairs] = cur - l_mis_off[ni, pl]
            pair_rp[n_pairs] = np.int32(pr)
            pair_rskip[n_pairs] = cur - r_mis_off[ni, pr]
            pair_cnt[n_pairs] = nxt - cur
            n_pairs += 1
            cur = nxt

    if n_pairs > 0:
        pair_lidx = np.empty(n_pairs, dtype=np.int64)
        pair_leq = np.empty(n_pairs, dtype=np.int64)
        pair_ridx = np.empty(n_pairs, dtype=np.int64)
        pair_req = np.empty(n_pairs, dtype=np.int64)

        for task in prange(total_tasks):
            ni = task // n_parts
            p = task - ni * n_parts
            s0 = starts[ni]
            sp = s0 + middles[ni]
            s1 = stops[ni]
            ax = axes[ni]
            pv = pivots[ni]
            l_len = sp - s0
            ls = s0 + (p * l_len) // n_parts
            le = s0 + ((p + 1) * l_len) // n_parts
            eq_rem = l_eq_send[ni, p]
            seen = np.int64(0)
            pos = ls
            for k in range(n_pairs):
                if pair_ni[k] == ni and pair_lp[k] == p:
                    target = pair_lskip[k]
                    while seen < target and pos < le:
                        v = pts[pos, ax]
                        if v > pv:
                            seen += 1
                        elif v == pv and eq_rem > 0:
                            seen += 1
                            eq_rem -= 1
                        pos += 1
                    pair_lidx[k] = pos
                    pair_leq[k] = eq_rem
            r_len = s1 - sp
            rs = sp + (p * r_len) // n_parts
            re = sp + ((p + 1) * r_len) // n_parts
            eq_rem = r_eq_send[ni, p]
            seen = np.int64(0)
            pos = rs
            for k in range(n_pairs):
                if pair_ni[k] == ni and pair_rp[k] == p:
                    target = pair_rskip[k]
                    while seen < target and pos < re:
                        v = pts[pos, ax]
                        if v < pv:
                            seen += 1
                        elif v == pv and eq_rem > 0:
                            seen += 1
                            eq_rem -= 1
                        pos += 1
                    pair_ridx[k] = pos
                    pair_req[k] = eq_rem

        for k in prange(n_pairs):
            ni = pair_ni[k]
            sp = starts[ni] + middles[ni]
            s1 = stops[ni]
            ax = axes[ni]
            pv = pivots[ni]
            cnt = pair_cnt[k]
            li = pair_lidx[k]
            leq = pair_leq[k]
            ri = pair_ridx[k]
            req = pair_req[k]
            for _ in range(cnt):
                while li < sp:
                    vl = pts[li, ax]
                    if vl > pv:
                        break
                    if vl == pv and leq > 0:
                        leq -= 1
                        break
                    li += 1
                while ri < s1:
                    vr = pts[ri, ax]
                    if vr < pv:
                        break
                    if vr == pv and req > 0:
                        req -= 1
                        break
                    ri += 1
                if li < sp and ri < s1:
                    ti = ids[li]
                    ids[li] = ids[ri]
                    ids[ri] = ti
                    if m == 3:
                        p0 = pts[li, 0]
                        p1 = pts[li, 1]
                        p2 = pts[li, 2]
                        pts[li, 0] = pts[ri, 0]
                        pts[li, 1] = pts[ri, 1]
                        pts[li, 2] = pts[ri, 2]
                        pts[ri, 0] = p0
                        pts[ri, 1] = p1
                        pts[ri, 2] = p2
                    else:
                        for d in range(m):
                            tmp = pts[li, d]
                            pts[li, d] = pts[ri, d]
                            pts[ri, d] = tmp
                    li += 1
                    ri += 1

    c_lo = np.full((total_tasks, 2, m), np.float32(np.inf), dtype=np.float32)
    c_hi = np.full((total_tasks, 2, m), np.float32(-np.inf), dtype=np.float32)
    for task in prange(total_tasks):
        ni = task // n_parts
        p = task - ni * n_parts
        s0 = starts[ni]
        sp = s0 + middles[ni]
        s1 = stops[ni]
        l_len = sp - s0
        ls = s0 + (p * l_len) // n_parts
        le = s0 + ((p + 1) * l_len) // n_parts
        r_len = s1 - sp
        rs = sp + (p * r_len) // n_parts
        re = sp + ((p + 1) * r_len) // n_parts
        if m == 3:
            l0 = l1 = l2 = np.float32(np.inf)
            h0 = h1 = h2 = np.float32(-np.inf)
            for i in range(ls, le):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                v2 = pts[i, 2]
                if v0 < l0:
                    l0 = v0
                if v0 > h0:
                    h0 = v0
                if v1 < l1:
                    l1 = v1
                if v1 > h1:
                    h1 = v1
                if v2 < l2:
                    l2 = v2
                if v2 > h2:
                    h2 = v2
            c_lo[task, 0, 0] = l0
            c_lo[task, 0, 1] = l1
            c_lo[task, 0, 2] = l2
            c_hi[task, 0, 0] = h0
            c_hi[task, 0, 1] = h1
            c_hi[task, 0, 2] = h2
            l0 = l1 = l2 = np.float32(np.inf)
            h0 = h1 = h2 = np.float32(-np.inf)
            for i in range(rs, re):
                v0 = pts[i, 0]
                v1 = pts[i, 1]
                v2 = pts[i, 2]
                if v0 < l0:
                    l0 = v0
                if v0 > h0:
                    h0 = v0
                if v1 < l1:
                    l1 = v1
                if v1 > h1:
                    h1 = v1
                if v2 < l2:
                    l2 = v2
                if v2 > h2:
                    h2 = v2
            c_lo[task, 1, 0] = l0
            c_lo[task, 1, 1] = l1
            c_lo[task, 1, 2] = l2
            c_hi[task, 1, 0] = h0
            c_hi[task, 1, 1] = h1
            c_hi[task, 1, 2] = h2
        else:
            for i in range(ls, le):
                for d in range(m):
                    v = pts[i, d]
                    if v < c_lo[task, 0, d]:
                        c_lo[task, 0, d] = v
                    if v > c_hi[task, 0, d]:
                        c_hi[task, 0, d] = v
            for i in range(rs, re):
                for d in range(m):
                    v = pts[i, d]
                    if v < c_lo[task, 1, d]:
                        c_lo[task, 1, d] = v
                    if v > c_hi[task, 1, d]:
                        c_hi[task, 1, d] = v

    out_lo = np.full((2 * n_nodes, m), np.float32(np.inf), dtype=np.float32)
    out_hi = np.full((2 * n_nodes, m), np.float32(-np.inf), dtype=np.float32)
    for ni in range(n_nodes):
        for ch in range(2):
            for d in range(m):
                lo = np.float32(np.inf)
                hi = np.float32(-np.inf)
                for p in range(n_parts):
                    task = ni * n_parts + p
                    if c_lo[task, ch, d] < lo:
                        lo = c_lo[task, ch, d]
                    if c_hi[task, ch, d] > hi:
                        hi = c_hi[task, ch, d]
                out_lo[2 * ni + ch, d] = lo
                out_hi[2 * ni + ch, d] = hi
    return out_lo, out_hi


def _build_top_levels_py(
    source,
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
    n_threads,
):
    """Python orchestrator for top levels calling independently cached kernels."""
    boxed = 2 << ldepth
    ext0 = boxes[1, 1].astype(np.float64) - boxes[1, 0].astype(np.float64)
    ax0 = np.int32(int(np.argmax(ext0)))
    split_axes[1] = ax0
    mid0 = np.int64(node_rows(2, 1, bdepth, n)[1])
    starts0 = np.array([0], dtype=np.int64)
    stops0 = np.array([n], dtype=np.int64)
    mids0 = np.array([mid0], dtype=np.int64)
    axes0 = np.array([ax0], dtype=np.int32)
    pv0 = _select_top_pivots(
        source, starts0, stops0, mids0, axes0, np.int64(1), np.int64(n_threads)
    )[0]
    split_values[1] = pv0
    c_lo0, c_hi0 = _level0_scatter_direct(
        source,
        packed,
        ids,
        mid0,
        ax0,
        pv0,
        np.int64(n),
        np.int64(m),
        np.int64(n_threads),
    )
    if boxed > 2:
        boxes[2:4, 0, :] = c_lo0
        boxes[2:4, 1, :] = c_hi0

    for level in range(1, top_depth):
        first = 1 << level
        n_nodes = first
        nodes = np.arange(first, first + n_nodes, dtype=np.int64)
        shift = bdepth - level
        left_shift = bdepth - (level + 1)
        starts = ((nodes - first) << shift) * n >> bdepth
        stops = ((nodes - first + 1) << shift) * n >> bdepth
        left_stops = (((nodes << 1) - (first << 1) + 1) << left_shift) * n >> bdepth
        middles = left_stops - starts
        ext = boxes[first : first + n_nodes, 1].astype(np.float64) - boxes[
            first : first + n_nodes, 0
        ].astype(np.float64)
        axes = np.argmax(ext, axis=1).astype(np.int32)
        split_axes[first : first + n_nodes] = axes
        pivots = _select_top_pivots(
            packed, starts, stops, middles, axes, np.int64(n_nodes), np.int64(n_threads)
        )
        split_values[first : first + n_nodes] = pivots
        c_lo, c_hi = _parallel_partition_inplace(
            packed,
            ids,
            starts,
            stops,
            middles,
            axes,
            pivots,
            np.int64(n_nodes),
            np.int64(m),
            np.int64(n_threads),
        )
        child_first = first << 1
        if child_first < boxed:
            boxes[child_first : child_first + 2 * n_nodes, 0, :] = c_lo
            boxes[child_first : child_first + 2 * n_nodes, 1, :] = c_hi


# Out-of-line generic subtree worker shared by parallel & serial @njit paths --------


@njit
def _build_subtree_d0(
    pts,
    ids,
    boxes,
    split_axes,
    split_values,
    root_node,
    root_level,
    stop_level,
    bdepth,
    ldepth,
    n,
    m,
    st_node,
    st_lvl,
    off_l,
    off_r,
):
    """Build generic-m subtree down to ``stop_level`` (shared by parallel & serial)."""
    _build_subtree_bounded(
        pts,
        ids,
        boxes,
        split_axes,
        split_values,
        root_node,
        root_level,
        stop_level,
        bdepth,
        ldepth,
        n,
        m,
        st_node,
        st_lvl,
        off_l,
        off_r,
        0,
    )


# Scalar-only @functools.cache factories for dimension-specialized subtrees ---------


@cache
def _make_subtree_runner(dim_tag: int, parallel: bool):
    """Return cached in-place BlockQuickSelect subtree builder for ``dim_tag``."""
    suffix = f"d{dim_tag}_p{int(parallel)}"
    if parallel:

        def _run_par(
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
            n_threads,
        ):
            # Hoist all per-thread scratch outside prange (0 NRT_MemInfo_alloc!).
            t_st_node = np.empty((n_threads, _STACK_CAP), dtype=np.int64)
            t_st_lvl = np.empty((n_threads, _STACK_CAP), dtype=np.int64)
            t_off_l = np.empty((n_threads, _BLOCK_STRIDE), dtype=np.int32)
            t_off_r = np.empty((n_threads, _BLOCK_STRIDE), dtype=np.int32)

            # Split intermediate levels one level at a time, then dynamically
            # work-steal L2-local subtrees so heterogeneous cores and skewed
            # spatial distributions stay balanced.
            target_depth = top_depth
            if target_depth < 5 and ldepth >= 5 and n >= 65_536:
                target_depth = 5
            if target_depth < 6 and ldepth >= 6 and n >= 262_144:
                target_depth = 6
            if target_depth < 7 and ldepth >= 7 and n >= 524_288:
                target_depth = 7
            if target_depth < 8 and ldepth >= 8 and n >= 2_097_152:
                target_depth = 8

            n_passes = (target_depth - top_depth) + 1
            cursor = np.zeros(1, dtype=np.int32)
            for pass_idx in range(n_passes):
                cur_level = top_depth + pass_idx
                stop_level = (
                    np.int64(cur_level + 1)
                    if pass_idx < n_passes - 1
                    else bdepth + np.int64(1)
                )
                first_node = np.int64(1) << cur_level
                n_tasks = int(first_node)
                cursor[0] = np.int32(0)
                n_workers = n_threads if n_threads < n_tasks else n_tasks
                for tid in prange(n_workers):
                    st_n = t_st_node[tid]
                    st_l = t_st_lvl[tid]
                    ol = t_off_l[tid]
                    or_ = t_off_r[tid]
                    for _ in range(n_tasks):
                        sub = _atomic_add_i32(cursor, np.int32(1))
                        if sub >= n_tasks:
                            break
                        _build_subtree_bounded(
                            pts,
                            ids,
                            boxes,
                            split_axes,
                            split_values,
                            first_node + np.int64(sub),
                            np.int64(cur_level),
                            stop_level,
                            bdepth,
                            ldepth,
                            n,
                            m,
                            st_n,
                            st_l,
                            ol,
                            or_,
                            dim_tag,
                        )

        return _compile_cached(_run_par, suffix, parallel=True)

    def _run_ser(pts, ids, boxes, split_axes, split_values, bdepth, ldepth, n, m):
        st_node = np.empty(_STACK_CAP, dtype=np.int64)
        st_lvl = np.empty(_STACK_CAP, dtype=np.int64)
        off_l = np.empty(_BLOCK_SIZE, dtype=np.int32)
        off_r = np.empty(_BLOCK_SIZE, dtype=np.int32)
        _build_subtree_bounded(
            pts,
            ids,
            boxes,
            split_axes,
            split_values,
            np.int64(1),
            np.int64(0),
            bdepth + np.int64(1),
            bdepth,
            ldepth,
            n,
            m,
            st_node,
            st_lvl,
            off_l,
            off_r,
            dim_tag,
        )

    return _compile_cached(_run_ser, suffix, nogil=True)


# Box AoS/SoA packing helpers -------------------------------------------------------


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


# Public CPU tree builder & @njit entry point ---------------------------------------


def _dim_key(m):
    """Return specialized dimension key (2, 3, 6) or 0 for generic."""
    return m if m in (2, 3, 6) else 0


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

    n_threads = max(int(get_num_threads()), 1)
    dk = _dim_key(m)

    if n >= _PARALLEL_MIN_N and n_threads > 1 and ldepth >= 4:
        root_lo, root_hi, finite = _root_bbox_readonly(points, n, m, n_threads)
        if not finite:
            msg = "data must contain only finite coordinates"
            raise ValueError(msg)
        boxes[1, 0, :] = root_lo
        boxes[1, 1, :] = root_hi
        packed = np.empty((n, m), dtype=np.float32)
        ids = np.empty(n, dtype=np.int32)
        top_depth = min(4, max(1, (n_threads - 1).bit_length()))
        _build_top_levels_py(
            points,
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
            n_threads,
        )
        runner = _make_subtree_runner(dk, True)
        runner(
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
            n_threads,
        )
        return packed, ids, split_axes, split_values, boxes

    packed = np.empty((n, m), dtype=np.float32)
    ids = np.empty(n, dtype=np.int32)
    root_lo, root_hi, finite = _root_bbox_and_init_serial(points, packed, ids, n, m)
    if not finite:
        msg = "data must contain only finite coordinates"
        raise ValueError(msg)
    boxes[1, 0, :] = root_lo
    boxes[1, 1, :] = root_hi
    runner = _make_subtree_runner(dk, False)
    runner(packed, ids, boxes, split_axes, split_values, bdepth, ldepth, n, m)
    return packed, ids, split_axes, split_values, boxes


@njit(parallel=True, cache=True)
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

    packed = np.empty((n, m), dtype=np.float32)
    ids = np.empty(n, dtype=np.int32)

    if n >= _PARALLEL_MIN_N and ldepth >= 4:
        n_parts = 32
        t_lo = np.full((n_parts, m), np.float32(np.inf), dtype=np.float32)
        t_hi = np.full((n_parts, m), np.float32(-np.inf), dtype=np.float32)
        t_bad = np.zeros(n_parts, dtype=np.int32)
        chunk = (n + n_parts - 1) // n_parts
        for t in prange(n_parts):
            s = t * chunk
            e = min(s + chunk, n)
            if s >= e:
                continue
            bad = np.int32(0)
            for i in range(s, e):
                ids[i] = np.int32(i)
                for d in range(m):
                    v = points[i, d]
                    packed[i, d] = v
                    if not math.isfinite(v):
                        bad = np.int32(1)
                    if v < t_lo[t, d]:
                        t_lo[t, d] = v
                    if v > t_hi[t, d]:
                        t_hi[t, d] = v
            t_bad[t] = bad
        for t in range(n_parts):
            if t_bad[t] != 0:
                raise ValueError("data must contain only finite coordinates")
        for d in range(m):
            lo = np.float32(np.inf)
            hi = np.float32(-np.inf)
            for t in range(n_parts):
                if t_lo[t, d] < lo:
                    lo = t_lo[t, d]
                if t_hi[t, d] > hi:
                    hi = t_hi[t, d]
            boxes[1, 0, d] = lo
            boxes[1, 1, d] = hi

        target_depth = 4
        if ldepth >= 5 and n >= 65_536:
            target_depth = 5
        if ldepth >= 6 and n >= 262_144:
            target_depth = 6
        if ldepth >= 7 and n >= 1_048_576:
            target_depth = 7

        max_tasks = 1 << target_depth
        t_st_node = np.empty((max_tasks, _STACK_CAP), dtype=np.int64)
        t_st_lvl = np.empty((max_tasks, _STACK_CAP), dtype=np.int64)
        t_off_l = np.empty((max_tasks, _BLOCK_STRIDE), dtype=np.int32)
        t_off_r = np.empty((max_tasks, _BLOCK_STRIDE), dtype=np.int32)

        for pass_idx in range(target_depth + 1):
            stop_level = (
                np.int64(pass_idx + 1)
                if pass_idx < target_depth
                else bdepth + np.int64(1)
            )
            first_node = np.int64(1) << pass_idx
            n_tasks = int(first_node)
            for sub in prange(n_tasks):
                _build_subtree_d0(
                    packed,
                    ids,
                    boxes,
                    split_axes,
                    split_values,
                    first_node + sub,
                    np.int64(pass_idx),
                    stop_level,
                    bdepth,
                    ldepth,
                    n,
                    m,
                    t_st_node[sub],
                    t_st_lvl[sub],
                    t_off_l[sub],
                    t_off_r[sub],
                )
        return packed, ids, split_axes, split_values, boxes

    root_lo, root_hi, finite = _root_bbox_and_init_serial(points, packed, ids, n, m)
    if not finite:
        raise ValueError("data must contain only finite coordinates")
    for d in range(m):
        boxes[1, 0, d] = root_lo[d]
        boxes[1, 1, d] = root_hi[d]
    st_node = np.empty(_STACK_CAP, dtype=np.int64)
    st_lvl = np.empty(_STACK_CAP, dtype=np.int64)
    off_l = np.empty(_BLOCK_SIZE, dtype=np.int32)
    off_r = np.empty(_BLOCK_SIZE, dtype=np.int32)
    _build_subtree_d0(
        packed,
        ids,
        boxes,
        split_axes,
        split_values,
        np.int64(1),
        np.int64(0),
        bdepth + np.int64(1),
        bdepth,
        ldepth,
        n,
        m,
        st_node,
        st_lvl,
        off_l,
        off_r,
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
