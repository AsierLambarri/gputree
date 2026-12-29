"""Parallel cache-aware CPU searches over the box tree.

Implements exact ``k``-NN, radius count, and radius list searches (returning
flat CSR buffers for :class:`~gputree.Rows`) using ``@numba.njit(parallel=True)``.

Key design choices for CPU speed, memory efficiency, disk caching, and safety
-----------------------------------------------------------------------------
* **Zero per-query / in-``prange`` heap allocations**: per-thread traversal
  stacks, sort stacks, and L1/L2 candidate buffers are hoisted once before
  ``prange`` with 512-byte strides and indexed by :func:`numba.get_thread_id`.
* **2-level L2-local cell-batched traversal** (all dimensions up to 128):
  queries are routed in bounded macro-tiles through the tree's top levels into
  leaf-sized spatial cells so every core operates on L1/L2-hot subtrees,
  amortizing tree walks across up to 64 co-located queries with SIMD-vectorized
  SoA leaf scans (register-unrolled candidate buffering in 2D/3D and unified
  4-axis-blocked box-pruned SoA scans for 1D and 4D+). Outlier or
  heterogeneous-radius cells fall back automatically per block to single-query
  traversal.
* **Scalar-only ``@functools.cache`` kernel factories**: compile-time
  specialization across dimension (``2``, ``3``, generic ``0``), ``k == 1`` vs
  general ``k``, radius scalar/array, sort order, and distance output eliminates
  dead branches and achieves 100% warm disk-cache hit rates with zero
  ``NumbaWarning``.
* **Exact 1.0x output RSS** on cell-batched 2-pass radius searches and
  in-place 1-pass compaction + ``resize`` (``mremap``) on generic dimensions.
* **Automatic serial fast path** for tiny batches (``< 64`` queries) or single
  thread, honoring ``numba.set_num_threads()``.
"""

import math
from functools import cache

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.extending import overload

from ._box_tree import bucket_depth, leaf_depth, leaf_start
from ._cpu_build import _atomic_add_i32, _compile_cached, _f32_bits, _u32_to_f32
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

_STACK_DEPTH = 32
# 512-byte per-thread stride eliminates Intel 128B spatial-prefetcher false sharing.
_STACK_STRIDE = 128
_KEY_PAD = 64
_F32_PAD = 128
_SORT_STACK_CAP = 64
_SERIAL_MAX_QUERIES = 64
_CELL_MIN_QUERIES = 4096
_CELL_MIN_QUERIES_HIGH_D = 1024
_CELL_MAX_DIM = 128
_LEAF_SOA_STRIDE = 64
_CELL_TILE_COUNT = 524_288
_CELL_TILE_FILL = 1_048_576
_CELL_MAX_TOP_CAP = 4096
_CELL_BLOCK_RAD = 64
_CELL_BLOCK_KNN = 32
_CELL_CAND_CAP = 4096
_CELL_KNN_MAX_K = 32
_ONEPASS_MIN_QUERIES = 256
_ONEPASS_MAX_ESTIMATE = 48_000_000
_LOCAL_D2_CAP = 4096
_PACK_SORT_CAP = 4096
_CELL_BLK_D2_CAP = 16384
_CELL_BLK_STAGE_CAP = 16384
_CELL_1PASS_TILE_EDGES = 8_000_000
_OFFSET_MAX = np.int64(9_223_372_036_854_775_807)

ORDER_NONE = 0
ORDER_INDEX = 1
ORDER_DISTANCE = 2
ORDER_DISTANCE_UNSORTED = 3

_EMPTY_MASK = np.empty(0, dtype=np.uint8)
_EMPTY_F32_1D = np.empty(0, dtype=np.float32)
_EMPTY_F32_2D = np.empty((1, 1), dtype=np.float32)
_NJIT_MAX_CHUNKS = 256


# Key packing & zero-allocation per-row sorting (internal uncached helpers) ---------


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
def _heapsort_indices(out_ids, start, stop):
    """Heapsort ``out_ids[start:stop]`` ascending (worst-case ``O(n log n)``)."""
    length = stop - start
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
def _introsort_indices(out_ids, start, stop, st_lo, st_hi, st_dp):
    """Zero-allocation iterative introsort on ``out_ids[start:stop]`` ascending."""
    length = stop - start
    if length <= 1:
        return
    if length <= 24:
        for i in range(start + 1, stop):
            val = out_ids[i]
            j = i - 1
            while j >= start and out_ids[j] > val:
                out_ids[j + 1] = out_ids[j]
                j -= 1
            out_ids[j + 1] = val
        return
    st_lo[0] = start
    st_hi[0] = stop
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24:
            for i in range(lo + 1, hi):
                val = out_ids[i]
                j = i - 1
                while j >= lo and out_ids[j] > val:
                    out_ids[j + 1] = out_ids[j]
                    j -= 1
                out_ids[j + 1] = val
            continue
        if dp <= 0:
            _heapsort_indices(out_ids, lo, hi)
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        a = out_ids[lo]
        b = out_ids[mid]
        c = out_ids[last]
        if a > b:
            out_ids[lo] = b
            out_ids[mid] = a
            a, b = b, a
        if b > c:
            out_ids[mid] = c
            out_ids[last] = b
            b, c = c, b
            if a > b:
                out_ids[lo] = b
                out_ids[mid] = a
                a, b = b, a
        pivot = b
        p1 = last - 1
        out_ids[mid] = out_ids[p1]
        out_ids[p1] = pivot
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and out_ids[i] < pivot:
                i += 1
            j -= 1
            while j > lo and out_ids[j] > pivot:
                j -= 1
            if i >= j:
                break
            tmp = out_ids[i]
            out_ids[i] = out_ids[j]
            out_ids[j] = tmp
        out_ids[p1] = out_ids[i]
        out_ids[i] = pivot
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1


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
    _heapsort_indices(out_ids, start, stop)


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
def _introsort_by_index_with_dist(out_ids, out_d2, start, stop, st_lo, st_hi, st_dp):
    """Zero-allocation introsort of ``(out_ids, out_d2)[start:stop]`` by ``out_ids``."""
    length = stop - start
    if length <= 1:
        return
    if length <= 24:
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
    st_lo[0] = start
    st_hi[0] = stop
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24:
            for i in range(lo + 1, hi):
                vi = out_ids[i]
                vd = out_d2[i]
                j = i - 1
                while j >= lo and out_ids[j] > vi:
                    out_ids[j + 1] = out_ids[j]
                    out_d2[j + 1] = out_d2[j]
                    j -= 1
                out_ids[j + 1] = vi
                out_d2[j + 1] = vd
            continue
        if dp <= 0:
            _sort_row_by_index_with_dist(out_ids, out_d2, lo, hi)
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        if out_ids[lo] > out_ids[mid]:
            out_ids[lo], out_ids[mid] = out_ids[mid], out_ids[lo]
            out_d2[lo], out_d2[mid] = out_d2[mid], out_d2[lo]
        if out_ids[mid] > out_ids[last]:
            out_ids[mid], out_ids[last] = out_ids[last], out_ids[mid]
            out_d2[mid], out_d2[last] = out_d2[last], out_d2[mid]
            if out_ids[lo] > out_ids[mid]:
                out_ids[lo], out_ids[mid] = out_ids[mid], out_ids[lo]
                out_d2[lo], out_d2[mid] = out_d2[mid], out_d2[lo]
        pivot = out_ids[mid]
        p1 = last - 1
        out_ids[mid], out_ids[p1] = out_ids[p1], out_ids[mid]
        out_d2[mid], out_d2[p1] = out_d2[p1], out_d2[mid]
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and out_ids[i] < pivot:
                i += 1
            j -= 1
            while j > lo and out_ids[j] > pivot:
                j -= 1
            if i >= j:
                break
            out_ids[i], out_ids[j] = out_ids[j], out_ids[i]
            out_d2[i], out_d2[j] = out_d2[j], out_d2[i]
        out_ids[p1], out_ids[i] = out_ids[i], out_ids[p1]
        out_d2[p1], out_d2[i] = out_d2[i], out_d2[p1]
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1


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
def _introsort_by_distance(out_ids, out_d2, start, stop, st_lo, st_hi, st_dp):
    """Zero-allocation introsort of ``[start:stop)`` by ``(out_d2, out_ids)``."""
    length = stop - start
    if length <= 1:
        return
    if length <= 24:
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
    st_lo[0] = start
    st_hi[0] = stop
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24:
            for i in range(lo + 1, hi):
                vd = out_d2[i]
                vi = out_ids[i]
                j = i - 1
                while j >= lo and (
                    out_d2[j] > vd or (out_d2[j] == vd and out_ids[j] > vi)
                ):
                    out_d2[j + 1] = out_d2[j]
                    out_ids[j + 1] = out_ids[j]
                    j -= 1
                out_d2[j + 1] = vd
                out_ids[j + 1] = vi
            continue
        if dp <= 0:
            _sort_row_by_distance(out_ids, out_d2, lo, hi)
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        if out_d2[lo] > out_d2[mid] or (
            out_d2[lo] == out_d2[mid] and out_ids[lo] > out_ids[mid]
        ):
            out_d2[lo], out_d2[mid] = out_d2[mid], out_d2[lo]
            out_ids[lo], out_ids[mid] = out_ids[mid], out_ids[lo]
        if out_d2[mid] > out_d2[last] or (
            out_d2[mid] == out_d2[last] and out_ids[mid] > out_ids[last]
        ):
            out_d2[mid], out_d2[last] = out_d2[last], out_d2[mid]
            out_ids[mid], out_ids[last] = out_ids[last], out_ids[mid]
            if out_d2[lo] > out_d2[mid] or (
                out_d2[lo] == out_d2[mid] and out_ids[lo] > out_ids[mid]
            ):
                out_d2[lo], out_d2[mid] = out_d2[mid], out_d2[lo]
                out_ids[lo], out_ids[mid] = out_ids[mid], out_ids[lo]
        pd = out_d2[mid]
        pi = out_ids[mid]
        p1 = last - 1
        out_d2[mid], out_d2[p1] = out_d2[p1], out_d2[mid]
        out_ids[mid], out_ids[p1] = out_ids[p1], out_ids[mid]
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and (out_d2[i] < pd or (out_d2[i] == pd and out_ids[i] < pi)):
                i += 1
            j -= 1
            while j > lo and (out_d2[j] > pd or (out_d2[j] == pd and out_ids[j] > pi)):
                j -= 1
            if i >= j:
                break
            out_d2[i], out_d2[j] = out_d2[j], out_d2[i]
            out_ids[i], out_ids[j] = out_ids[j], out_ids[i]
        out_d2[p1], out_d2[i] = out_d2[i], out_d2[p1]
        out_ids[p1], out_ids[i] = out_ids[i], out_ids[p1]
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1


@njit(inline="always")
def _bit_length_u64(x):
    """Return bit length of positive ``uint64`` ``x`` (1..64)."""
    b = np.int32(0)
    if x >> np.uint64(32):
        x >>= np.uint64(32)
        b += np.int32(32)
    if x >> np.uint64(16):
        x >>= np.uint64(16)
        b += np.int32(16)
    if x >> np.uint64(8):
        x >>= np.uint64(8)
        b += np.int32(8)
    if x >> np.uint64(4):
        x >>= np.uint64(4)
        b += np.int32(4)
    if x >> np.uint64(2):
        x >>= np.uint64(2)
        b += np.int32(2)
    if x >> np.uint64(1):
        b += np.int32(1)
    return b + np.int32(1)


@njit
def _heapsort_i64_range(keys, start, stop):
    """Sort ``keys[start:stop]`` ascending in place via heapsort."""
    length = stop - start
    for root in range((length >> 1) - 1, -1, -1):
        slot = root
        val = keys[start + slot]
        child = (slot << 1) + 1
        while child < length:
            cv = keys[start + child]
            if child + 1 < length and keys[start + child + 1] > cv:
                child += 1
                cv = keys[start + child]
            if cv <= val:
                break
            keys[start + slot] = cv
            slot = child
            child = (slot << 1) + 1
        keys[start + slot] = val
    for end in range(length - 1, 0, -1):
        val = keys[start + end]
        keys[start + end] = keys[start]
        slot = 0
        child = 1
        while child < end:
            cv = keys[start + child]
            if child + 1 < end and keys[start + child + 1] > cv:
                child += 1
                cv = keys[start + child]
            if cv <= val:
                break
            keys[start + slot] = cv
            slot = child
            child = (slot << 1) + 1
        keys[start + slot] = val


@njit
def _introsort_i64_range(keys, start, stop, st_lo, st_hi, st_dp):
    """Zero-allocation introsort of ``int64`` ``keys[start:stop]`` ascending."""
    n_row = stop - start
    if n_row <= 1:
        return
    if n_row <= 24:
        for i in range(start + 1, stop):
            v = keys[i]
            j = i - 1
            while j >= start and keys[j] > v:
                keys[j + 1] = keys[j]
                j -= 1
            keys[j + 1] = v
        return
    st_lo[0] = np.int64(start)
    st_hi[0] = np.int64(stop)
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24:
            for i in range(lo + 1, hi):
                v = keys[i]
                j = i - 1
                while j >= lo and keys[j] > v:
                    keys[j + 1] = keys[j]
                    j -= 1
                keys[j + 1] = v
            continue
        if dp <= 0:
            _heapsort_i64_range(keys, lo, hi)
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        if keys[lo] > keys[mid]:
            keys[lo], keys[mid] = keys[mid], keys[lo]
        if keys[mid] > keys[last]:
            keys[mid], keys[last] = keys[last], keys[mid]
            if keys[lo] > keys[mid]:
                keys[lo], keys[mid] = keys[mid], keys[lo]
        pv = keys[mid]
        p1 = last - 1
        keys[mid], keys[p1] = keys[p1], keys[mid]
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and keys[i] < pv:
                i += 1
            j -= 1
            while j > lo and keys[j] > pv:
                j -= 1
            if i >= j:
                break
            keys[i], keys[j] = keys[j], keys[i]
        keys[p1], keys[i] = keys[i], keys[p1]
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1


@njit
def _sort_packed_dist_buckets(
    kbuf,
    aux,
    bbuf,
    hist,
    off,
    d2_arr,
    d2_off,
    n_row,
    min_d2,
    max_d2,
    min_k,
    max_k,
    st_lo,
    st_hi,
    st_dp,
):
    """Sort packed ``(f32_bits(d2) << 32) | id`` keys via 64-bucket radix + introsort.

    Returns True when the sorted keys live in ``aux``, False when in ``kbuf``.
    """
    if min_k == max_k:
        return False
    if n_row < 48:
        _introsort_i64_range(kbuf, np.int64(0), np.int64(n_row), st_lo, st_hi, st_dp)
        return False
    for b in range(64):
        hist[b] = np.int32(0)
    span_d = np.float64(max_d2) - np.float64(min_d2)
    if span_d > 0.0 and math.isfinite(span_d):
        scale = np.float64(63.999) / span_d
        lo_d = np.float64(min_d2)
        for i in range(n_row):
            b = np.int32((np.float64(d2_arr[d2_off + i]) - lo_d) * scale)
            if b < np.int32(0):
                b = np.int32(0)
            elif b > np.int32(63):
                b = np.int32(63)
            bbuf[i] = np.uint8(b)
            hist[b] += np.int32(1)
    else:
        span_k = np.uint64(max_k - min_k)
        bl = _bit_length_u64(span_k)
        shift = np.uint64(bl - 6) if bl > 6 else np.uint64(0)
        for i in range(n_row):
            b = np.int32((np.uint64(kbuf[i] - min_k) >> shift) & np.uint64(63))
            bbuf[i] = np.uint8(b)
            hist[b] += np.int32(1)
    acc = np.int32(0)
    for b in range(64):
        off[b] = acc
        acc += hist[b]
        hist[b] = off[b]
    off[64] = acc
    for i in range(n_row):
        b = np.int32(bbuf[i])
        pos = hist[b]
        hist[b] = pos + np.int32(1)
        aux[pos] = kbuf[i]
    for b in range(64):
        b0 = np.int64(off[b])
        b1 = np.int64(off[b + 1])
        blen = b1 - b0
        if blen > 1:
            if blen <= 24:
                for i in range(b0 + 1, b1):
                    v = aux[i]
                    j = i - 1
                    while j >= b0 and aux[j] > v:
                        aux[j + 1] = aux[j]
                        j -= 1
                    aux[j + 1] = v
            else:
                _introsort_i64_range(aux, b0, b1, st_lo, st_hi, st_dp)
    return True


@njit
def _introsort_by_local_d2(
    out_ids, local_d2, start, d2_off, n_row, st_lo, st_hi, st_dp
):
    """Zero-allocation introsort of ``out_ids[start:start+n_row]`` by ``local_d2``."""
    if n_row <= 1:
        return
    if n_row <= 24:
        for i in range(1, n_row):
            vd = local_d2[d2_off + i]
            vi = out_ids[start + i]
            j = i - 1
            while j >= 0 and (
                local_d2[d2_off + j] > vd
                or (local_d2[d2_off + j] == vd and out_ids[start + j] > vi)
            ):
                local_d2[d2_off + j + 1] = local_d2[d2_off + j]
                out_ids[start + j + 1] = out_ids[start + j]
                j -= 1
            local_d2[d2_off + j + 1] = vd
            out_ids[start + j + 1] = vi
        return
    st_lo[0] = np.int64(0)
    st_hi[0] = np.int64(n_row)
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24:
            for i in range(lo + 1, hi):
                vd = local_d2[d2_off + i]
                vi = out_ids[start + i]
                j = i - 1
                while j >= lo and (
                    local_d2[d2_off + j] > vd
                    or (local_d2[d2_off + j] == vd and out_ids[start + j] > vi)
                ):
                    local_d2[d2_off + j + 1] = local_d2[d2_off + j]
                    out_ids[start + j + 1] = out_ids[start + j]
                    j -= 1
                local_d2[d2_off + j + 1] = vd
                out_ids[start + j + 1] = vi
            continue
        if dp <= 0:
            _sort_row_by_local_d2(
                out_ids, local_d2[d2_off + lo : d2_off + hi], start + lo, ln
            )
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        if local_d2[d2_off + lo] > local_d2[d2_off + mid] or (
            local_d2[d2_off + lo] == local_d2[d2_off + mid]
            and out_ids[start + lo] > out_ids[start + mid]
        ):
            local_d2[d2_off + lo], local_d2[d2_off + mid] = (
                local_d2[d2_off + mid],
                local_d2[d2_off + lo],
            )
            out_ids[start + lo], out_ids[start + mid] = (
                out_ids[start + mid],
                out_ids[start + lo],
            )
        if local_d2[d2_off + mid] > local_d2[d2_off + last] or (
            local_d2[d2_off + mid] == local_d2[d2_off + last]
            and out_ids[start + mid] > out_ids[start + last]
        ):
            local_d2[d2_off + mid], local_d2[d2_off + last] = (
                local_d2[d2_off + last],
                local_d2[d2_off + mid],
            )
            out_ids[start + mid], out_ids[start + last] = (
                out_ids[start + last],
                out_ids[start + mid],
            )
            if local_d2[d2_off + lo] > local_d2[d2_off + mid] or (
                local_d2[d2_off + lo] == local_d2[d2_off + mid]
                and out_ids[start + lo] > out_ids[start + mid]
            ):
                local_d2[d2_off + lo], local_d2[d2_off + mid] = (
                    local_d2[d2_off + mid],
                    local_d2[d2_off + lo],
                )
                out_ids[start + lo], out_ids[start + mid] = (
                    out_ids[start + mid],
                    out_ids[start + lo],
                )
        pd = local_d2[d2_off + mid]
        pi = out_ids[start + mid]
        p1 = last - 1
        local_d2[d2_off + mid], local_d2[d2_off + p1] = (
            local_d2[d2_off + p1],
            local_d2[d2_off + mid],
        )
        out_ids[start + mid], out_ids[start + p1] = (
            out_ids[start + p1],
            out_ids[start + mid],
        )
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and (
                local_d2[d2_off + i] < pd
                or (local_d2[d2_off + i] == pd and out_ids[start + i] < pi)
            ):
                i += 1
            j -= 1
            while j > lo and (
                local_d2[d2_off + j] > pd
                or (local_d2[d2_off + j] == pd and out_ids[start + j] > pi)
            ):
                j -= 1
            if i >= j:
                break
            local_d2[d2_off + i], local_d2[d2_off + j] = (
                local_d2[d2_off + j],
                local_d2[d2_off + i],
            )
            out_ids[start + i], out_ids[start + j] = (
                out_ids[start + j],
                out_ids[start + i],
            )
        local_d2[d2_off + p1], local_d2[d2_off + i] = (
            local_d2[d2_off + i],
            local_d2[d2_off + p1],
        )
        out_ids[start + p1], out_ids[start + i] = (
            out_ids[start + i],
            out_ids[start + p1],
        )
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = i + 1
                st_hi[sp] = hi
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = lo
                st_hi[sp] = i
                st_dp[sp] = ndp
                sp += 1


@njit
def _sort_row_dist_fast(
    out_ids,
    d2_arr,
    start,
    d2_off,
    n_row,
    write_d2,
    kbuf,
    aux,
    bbuf,
    hist,
    off,
    slo,
    shi,
    sdp,
):
    """Sort ``out_ids[start:start+n_row]`` by ``(d2_arr[d2_off:], out_ids)``."""
    if n_row <= 1:
        return
    if n_row <= 24:
        for i in range(1, n_row):
            vd = d2_arr[d2_off + i]
            vi = out_ids[start + i]
            j = i - 1
            while j >= 0 and (
                d2_arr[d2_off + j] > vd
                or (d2_arr[d2_off + j] == vd and out_ids[start + j] > vi)
            ):
                d2_arr[d2_off + j + 1] = d2_arr[d2_off + j]
                out_ids[start + j + 1] = out_ids[start + j]
                j -= 1
            d2_arr[d2_off + j + 1] = vd
            out_ids[start + j + 1] = vi
        return
    if n_row <= _PACK_SORT_CAP:
        min_d2 = np.float32(np.inf)
        max_d2 = np.float32(0.0)
        min_k = np.int64(0x7FFFFFFFFFFFFFFF)
        max_k = np.int64(0)
        for i in range(n_row):
            dv = d2_arr[d2_off + i]
            db = np.int64(_f32_bits(dv))
            ib = np.int64(np.uint32(out_ids[start + i]))
            k = (db << np.int64(32)) | ib
            kbuf[i] = k
            if dv < min_d2:
                min_d2 = dv
            if dv > max_d2:
                max_d2 = dv
            if k < min_k:
                min_k = k
            if k > max_k:
                max_k = k
        in_aux = _sort_packed_dist_buckets(
            kbuf,
            aux,
            bbuf,
            hist,
            off,
            d2_arr,
            d2_off,
            n_row,
            min_d2,
            max_d2,
            min_k,
            max_k,
            slo,
            shi,
            sdp,
        )
        src = aux if in_aux else kbuf
        if write_d2:
            for i in range(n_row):
                k = src[i]
                out_ids[start + i] = np.int32(k & np.int64(0xFFFFFFFF))
                d2_arr[d2_off + i] = _u32_to_f32(np.uint32(k >> np.int64(32)))
        else:
            for i in range(n_row):
                out_ids[start + i] = np.int32(src[i] & np.int64(0xFFFFFFFF))
        return
    if write_d2:
        _introsort_by_distance(out_ids, d2_arr, start, start + n_row, slo, shi, sdp)
    else:
        _introsort_by_local_d2(out_ids, d2_arr, start, d2_off, n_row, slo, shi, sdp)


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


@njit
def _sort_cand_by_id(cid, cand_p, n, st_lo, st_hi, st_dp, d):
    """Zero-allocation introsort of SoA cell candidates ``(cid, cand_p)`` by ``cid``."""
    if n <= 1:
        return
    st_lo[0] = np.int64(0)
    st_hi[0] = np.int64(n)
    st_dp[0] = np.int32(32)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = int(st_lo[sp])
        hi = int(st_hi[sp])
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= 24 or dp <= 0:
            for i in range(lo + 1, hi):
                vi = cid[i]
                j = i - 1
                if cid[j] <= vi:
                    continue
                while j >= lo and cid[j] > vi:
                    cid[j + 1] = cid[j]
                    for ax in range(d):
                        tmp = cand_p[ax, j]
                        cand_p[ax, j] = cand_p[ax, j + 1]
                        cand_p[ax, j + 1] = tmp
                    j -= 1
                cid[j + 1] = vi
            continue
        mid = lo + (ln >> 1)
        last = hi - 1
        if cid[lo] > cid[mid]:
            cid[lo], cid[mid] = cid[mid], cid[lo]
            for ax in range(d):
                cand_p[ax, lo], cand_p[ax, mid] = cand_p[ax, mid], cand_p[ax, lo]
        if cid[mid] > cid[last]:
            cid[mid], cid[last] = cid[last], cid[mid]
            for ax in range(d):
                cand_p[ax, mid], cand_p[ax, last] = cand_p[ax, last], cand_p[ax, mid]
            if cid[lo] > cid[mid]:
                cid[lo], cid[mid] = cid[mid], cid[lo]
                for ax in range(d):
                    cand_p[ax, lo], cand_p[ax, mid] = cand_p[ax, mid], cand_p[ax, lo]
        pivot = cid[mid]
        p1 = last - 1
        cid[mid], cid[p1] = cid[p1], cid[mid]
        for ax in range(d):
            cand_p[ax, mid], cand_p[ax, p1] = cand_p[ax, p1], cand_p[ax, mid]
        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and cid[i] < pivot:
                i += 1
            j -= 1
            while j > lo and cid[j] > pivot:
                j -= 1
            if i >= j:
                break
            cid[i], cid[j] = cid[j], cid[i]
            for ax in range(d):
                cand_p[ax, i], cand_p[ax, j] = cand_p[ax, j], cand_p[ax, i]
        cid[p1], cid[i] = cid[i], cid[p1]
        for ax in range(d):
            cand_p[ax, p1], cand_p[ax, i] = cand_p[ax, i], cand_p[ax, p1]
        ll = i - lo
        rl = hi - (i + 1)
        ndp = dp - np.int32(1)
        if ll > rl:
            if ll > 1:
                st_lo[sp] = np.int64(lo)
                st_hi[sp] = np.int64(i)
                st_dp[sp] = ndp
                sp += 1
            if rl > 1:
                st_lo[sp] = np.int64(i + 1)
                st_hi[sp] = np.int64(hi)
                st_dp[sp] = ndp
                sp += 1
        else:
            if rl > 1:
                st_lo[sp] = np.int64(i + 1)
                st_hi[sp] = np.int64(hi)
                st_dp[sp] = ndp
                sp += 1
            if ll > 1:
                st_lo[sp] = np.int64(lo)
                st_hi[sp] = np.int64(i)
                st_dp[sp] = ndp
                sp += 1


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


def _route_steps(node, queries, q, sa, sv, steps, dim_tag):
    """Route query ``q`` down ``steps`` split levels from ``node``."""
    raise NotImplementedError


def _box_cell_min_d2(boxes, node, b_lo, b_hi, dim_tag):
    """Squared min distance between ``boxes[node]`` and query cell ``[b_lo, b_hi]``."""
    raise NotImplementedError


def _box_cell_max_d2(boxes, node, b_lo, b_hi, dim_tag):
    """Squared max distance between ``boxes[node]`` and query cell ``[b_lo, b_hi]``."""
    raise NotImplementedError


def _q_box_min_d2(boxes, node, b_q, j, dim_tag):
    """Squared min distance from cell query ``b_q[:, j]`` to ``boxes[node]``."""
    raise NotImplementedError


def _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, dim_tag):
    """Vectorized squared distances from ``m_blk`` block queries to ``boxes[node]``."""
    raise NotImplementedError


def _count_leaf_query_avx2(lp, llen, b_q, j, rq2, d2t, dim_tag):
    """Return radius match count for query ``j`` against SoA leaf ``lp``."""
    raise NotImplementedError


def _count_leaf_soa(
    points, s0, s1, b_q, b_r2, is_scalar, r2, e_lo, e_hi, m_blk, cnt_b, dim_tag
):
    """Count radius matches in leaf ``[s0, s1)`` across ``m_blk`` SoA queries."""
    raise NotImplementedError


def _append_leaf_cand(
    points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag
):
    """Append points of leaf ``[s0, s1)`` inside ``[e_lo, e_hi]`` to SoA buffer."""
    raise NotImplementedError


def _flush_cand_block(
    m_blk,
    b_q,
    b_r2,
    is_scalar,
    r2,
    cur_b,
    end_b,
    row_off_b,
    loff_b,
    n_cand,
    cand_p,
    cand_id,
    out_ids,
    out_d2,
    local_d2,
    write_d2,
    need_local,
    dim_tag,
):
    """Evaluate SoA candidates sequentially for each query in the cell block."""
    raise NotImplementedError


def _load_leaf_soa(points, s0, llen, lp, dim_tag):
    """Copy ``llen`` points from ``points[s0:s0+llen]`` into L1 SoA ``lp``."""
    raise NotImplementedError


def _eval_leaf_d2_avx2(lp, llen, b_q, j, cull, d2t, dim_tag):
    """Vectorized distance evaluation of ``b_q[:, j]`` against SoA leaf ``lp``."""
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
    if d > 0:

        def impl_d(points, row, qp, queries, q, m, dim_tag):
            total = np.float32(0.0)
            for ax in range(d):
                diff = points[row, ax] - queries[q, ax]
                total = np.float32(total + diff * diff)
            return total

        return impl_d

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
    if d > 0:

        def impl_d(boxes, node, qp, queries, q, m, dim_tag):
            z = np.float32(0.0)
            total = z
            for ax in range(d):
                qd = queries[q, ax]
                g = max(z, max(boxes[node, 0, ax] - qd, qd - boxes[node, 1, ax]))
                total = np.float32(total + g * g)
            return total

        return impl_d

    def implg(boxes, node, qp, queries, q, m, dim_tag):
        z = np.float32(0.0)
        total = z
        for ax in range(m):
            qd = queries[q, ax]
            g = max(z, max(boxes[node, 0, ax] - qd, qd - boxes[node, 1, ax]))
            total = np.float32(total + g * g)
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


@overload(_route_steps, prefer_literal=True)
def _ol_route_steps(node, queries, q, sa, sv, steps, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(node, queries, q, sa, sv, steps, dim_tag):
            q0 = queries[q, 0]
            q1 = queries[q, 1]
            q2 = queries[q, 2]
            for _ in range(steps):
                ax = sa[node]
                qv = q0 if ax == 0 else (q1 if ax == 1 else q2)
                left = node << np.int32(1)
                node = left if qv < sv[node] else left + np.int32(1)
            return node

        return impl3
    if d == 2:

        def impl2(node, queries, q, sa, sv, steps, dim_tag):
            q0 = queries[q, 0]
            q1 = queries[q, 1]
            for _ in range(steps):
                qv = q0 if sa[node] == 0 else q1
                left = node << np.int32(1)
                node = left if qv < sv[node] else left + np.int32(1)
            return node

        return impl2

    def implg(node, queries, q, sa, sv, steps, dim_tag):
        for _ in range(steps):
            qv = queries[q, sa[node]]
            left = node << np.int32(1)
            node = left if qv < sv[node] else left + np.int32(1)
        return node

    return implg


@overload(_box_cell_min_d2, prefer_literal=True)
def _ol_box_cell_min_d2(boxes, node, b_lo, b_hi, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d > 0:

        def impl_d(boxes, node, b_lo, b_hi, dim_tag):
            z = np.float32(0.0)
            total = z
            for ax in range(d):
                g = max(
                    z,
                    max(boxes[node, 0, ax] - b_hi[ax], b_lo[ax] - boxes[node, 1, ax]),
                )
                total = np.float32(total + g * g)
            return total

        return impl_d

    def implg(boxes, node, b_lo, b_hi, dim_tag):
        m = boxes.shape[2]
        z = np.float32(0.0)
        total = z
        for ax in range(m):
            g = max(
                z,
                max(boxes[node, 0, ax] - b_hi[ax], b_lo[ax] - boxes[node, 1, ax]),
            )
            total = np.float32(total + g * g)
        return total

    return implg


@overload(_box_cell_max_d2, prefer_literal=True)
def _ol_box_cell_max_d2(boxes, node, b_lo, b_hi, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(boxes, node, b_lo, b_hi, dim_tag):
            f0 = max(abs(boxes[node, 0, 0] - b_hi[0]), abs(boxes[node, 1, 0] - b_lo[0]))
            f1 = max(abs(boxes[node, 0, 1] - b_hi[1]), abs(boxes[node, 1, 1] - b_lo[1]))
            f2 = max(abs(boxes[node, 0, 2] - b_hi[2]), abs(boxes[node, 1, 2] - b_lo[2]))
            return f0 * f0 + f1 * f1 + f2 * f2

        return impl3
    if d == 2:

        def impl2(boxes, node, b_lo, b_hi, dim_tag):
            f0 = max(abs(boxes[node, 0, 0] - b_hi[0]), abs(boxes[node, 1, 0] - b_lo[0]))
            f1 = max(abs(boxes[node, 0, 1] - b_hi[1]), abs(boxes[node, 1, 1] - b_lo[1]))
            return f0 * f0 + f1 * f1

        return impl2
    return lambda boxes, node, b_lo, b_hi, dim_tag: np.float32(math.inf)


@overload(_q_box_min_d2, prefer_literal=True)
def _ol_q_box_min_d2(boxes, node, b_q, j, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d > 0:

        def impl_d(boxes, node, b_q, j, dim_tag):
            z = np.float32(0.0)
            total = z
            for ax in range(d):
                qv = b_q[ax, j]
                g = max(z, max(boxes[node, 0, ax] - qv, qv - boxes[node, 1, ax]))
                total = np.float32(total + g * g)
            return total

        return impl_d

    def implg(boxes, node, b_q, j, dim_tag):
        m = boxes.shape[2]
        z = np.float32(0.0)
        total = z
        for ax in range(m):
            qv = b_q[ax, j]
            g = max(z, max(boxes[node, 0, ax] - qv, qv - boxes[node, 1, ax]))
            total = np.float32(total + g * g)
        return total

    return implg


@overload(_q_box_min_d2_block, prefer_literal=True)
def _ol_q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d > 0:

        def impl_d(boxes, node, b_q, m_blk, qb_d2, dim_tag):
            z = np.float32(0.0)
            lo0 = boxes[node, 0, 0]
            hi0 = boxes[node, 1, 0]
            q0 = b_q[0]
            for j in range(m_blk):
                qv = q0[j]
                g = max(z, max(lo0 - qv, qv - hi0))
                qb_d2[j] = g * g
            for ax in range(1, d):
                loa = boxes[node, 0, ax]
                hia = boxes[node, 1, ax]
                qa = b_q[ax]
                for j in range(m_blk):
                    qv = qa[j]
                    g = max(z, max(loa - qv, qv - hia))
                    qb_d2[j] = qb_d2[j] + g * g

        return impl_d

    def implg(boxes, node, b_q, m_blk, qb_d2, dim_tag):
        m = boxes.shape[2]
        z = np.float32(0.0)
        lo0 = boxes[node, 0, 0]
        hi0 = boxes[node, 1, 0]
        q0 = b_q[0]
        for j in range(m_blk):
            qv = q0[j]
            g = max(z, max(lo0 - qv, qv - hi0))
            qb_d2[j] = g * g
        for ax in range(1, m):
            loa = boxes[node, 0, ax]
            hia = boxes[node, 1, ax]
            qa = b_q[ax]
            for j in range(m_blk):
                qv = qa[j]
                g = max(z, max(loa - qv, qv - hia))
                qb_d2[j] = qb_d2[j] + g * g

    return implg


@overload(_count_leaf_soa, prefer_literal=True)
def _ol_count_leaf_soa(
    points, s0, s1, b_q, b_r2, is_scalar, r2, e_lo, e_hi, m_blk, cnt_b, dim_tag
):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(
            points, s0, s1, b_q, b_r2, is_scalar, r2, e_lo, e_hi, m_blk, cnt_b, dim_tag
        ):
            elo0 = e_lo[0]
            ehi0 = e_hi[0]
            elo1 = e_lo[1]
            ehi1 = e_hi[1]
            elo2 = e_lo[2]
            ehi2 = e_hi[2]
            q0b = b_q[0]
            q1b = b_q[1]
            q2b = b_q[2]
            for row in range(s0, s1):
                p0 = points[row, 0]
                p1 = points[row, 1]
                p2 = points[row, 2]
                if (
                    p0 < elo0
                    or p0 > ehi0
                    or p1 < elo1
                    or p1 > ehi1
                    or p2 < elo2
                    or p2 > ehi2
                ):
                    continue
                if is_scalar:
                    for j in range(m_blk):
                        d0 = p0 - q0b[j]
                        d1 = p1 - q1b[j]
                        d2 = p2 - q2b[j]
                        cnt_b[j] += np.int32(d0 * d0 + d1 * d1 + d2 * d2 <= r2)
                else:
                    for j in range(m_blk):
                        d0 = p0 - q0b[j]
                        d1 = p1 - q1b[j]
                        d2 = p2 - q2b[j]
                        cnt_b[j] += np.int32(d0 * d0 + d1 * d1 + d2 * d2 <= b_r2[j])

        return impl3
    if d == 2:

        def impl2(
            points, s0, s1, b_q, b_r2, is_scalar, r2, e_lo, e_hi, m_blk, cnt_b, dim_tag
        ):
            elo0 = e_lo[0]
            ehi0 = e_hi[0]
            elo1 = e_lo[1]
            ehi1 = e_hi[1]
            q0b = b_q[0]
            q1b = b_q[1]
            for row in range(s0, s1):
                p0 = points[row, 0]
                p1 = points[row, 1]
                if p0 < elo0 or p0 > ehi0 or p1 < elo1 or p1 > ehi1:
                    continue
                if is_scalar:
                    for j in range(m_blk):
                        d0 = p0 - q0b[j]
                        d1 = p1 - q1b[j]
                        cnt_b[j] += np.int32(d0 * d0 + d1 * d1 <= r2)
                else:
                    for j in range(m_blk):
                        d0 = p0 - q0b[j]
                        d1 = p1 - q1b[j]
                        cnt_b[j] += np.int32(d0 * d0 + d1 * d1 <= b_r2[j])

        return impl2

    def implg(
        points, s0, s1, b_q, b_r2, is_scalar, r2, e_lo, e_hi, m_blk, cnt_b, dim_tag
    ):
        m = points.shape[1]
        for row in range(s0, s1):
            inside = True
            for ax in range(m):
                v = points[row, ax]
                if v < e_lo[ax] or v > e_hi[ax]:
                    inside = False
                    break
            if not inside:
                continue
            for j in range(m_blk):
                rq2 = r2 if is_scalar else b_r2[j]
                acc = np.float32(0.0)
                for ax in range(m):
                    da = points[row, ax] - b_q[ax, j]
                    acc = np.float32(acc + da * da)
                cnt_b[j] += np.int32(acc <= rq2)

    return implg


@overload(_append_leaf_cand, prefer_literal=True)
def _ol_append_leaf_cand(
    points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag
):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag):
            elo0 = e_lo[0]
            ehi0 = e_hi[0]
            elo1 = e_lo[1]
            ehi1 = e_hi[1]
            elo2 = e_lo[2]
            ehi2 = e_hi[2]
            for row in range(s0, s1):
                p0 = points[row, 0]
                p1 = points[row, 1]
                p2 = points[row, 2]
                if elo0 <= p0 <= ehi0 and elo1 <= p1 <= ehi1 and elo2 <= p2 <= ehi2:
                    cand_p[0, n_cand] = p0
                    cand_p[1, n_cand] = p1
                    cand_p[2, n_cand] = p2
                    cand_id[n_cand] = ids[row]
                    n_cand += np.int32(1)
            return n_cand

        return impl3
    if d == 2:

        def impl2(points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag):
            elo0 = e_lo[0]
            ehi0 = e_hi[0]
            elo1 = e_lo[1]
            ehi1 = e_hi[1]
            for row in range(s0, s1):
                p0 = points[row, 0]
                p1 = points[row, 1]
                if elo0 <= p0 <= ehi0 and elo1 <= p1 <= ehi1:
                    cand_p[0, n_cand] = p0
                    cand_p[1, n_cand] = p1
                    cand_id[n_cand] = ids[row]
                    n_cand += np.int32(1)
            return n_cand

        return impl2

    def implg(points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag):
        m = points.shape[1]
        for row in range(s0, s1):
            inside = True
            for ax in range(m):
                v = points[row, ax]
                if v < e_lo[ax] or v > e_hi[ax]:
                    inside = False
                    break
            if inside:
                for ax in range(m):
                    cand_p[ax, n_cand] = points[row, ax]
                cand_id[n_cand] = ids[row]
                n_cand += np.int32(1)
        return n_cand

    return implg


@overload(_flush_cand_block, prefer_literal=True)
def _ol_flush_cand_block(
    m_blk,
    b_q,
    b_r2,
    is_scalar,
    r2,
    cur_b,
    end_b,
    row_off_b,
    loff_b,
    n_cand,
    cand_p,
    cand_id,
    out_ids,
    out_d2,
    local_d2,
    write_d2,
    need_local,
    dim_tag,
):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d == 3:

        def impl3(
            m_blk,
            b_q,
            b_r2,
            is_scalar,
            r2,
            cur_b,
            end_b,
            row_off_b,
            loff_b,
            n_cand,
            cand_p,
            cand_id,
            out_ids,
            out_d2,
            local_d2,
            write_d2,
            need_local,
            dim_tag,
        ):
            c0 = cand_p[0]
            c1 = cand_p[1]
            c2 = cand_p[2]
            for j in range(m_blk):
                cur = cur_b[j]
                e_j = end_b[j]
                if cur >= e_j:
                    continue
                q0 = b_q[0, j]
                q1 = b_q[1, j]
                q2 = b_q[2, j]
                rq2 = r2 if is_scalar else b_r2[j]
                r0 = row_off_b[j]
                l0 = loff_b[j]
                for k in range(n_cand):
                    d0 = c0[k] - q0
                    d1 = c1[k] - q1
                    d2 = c2[k] - q2
                    dv = d0 * d0 + d1 * d1 + d2 * d2
                    if dv <= rq2:
                        out_ids[cur] = cand_id[k]
                        if write_d2:
                            out_d2[cur] = dv
                        elif need_local:
                            local_d2[l0 + (cur - r0)] = dv
                        cur += 1
                        if cur >= e_j:
                            break
                cur_b[j] = cur

        return impl3
    if d == 2:

        def impl2(
            m_blk,
            b_q,
            b_r2,
            is_scalar,
            r2,
            cur_b,
            end_b,
            row_off_b,
            loff_b,
            n_cand,
            cand_p,
            cand_id,
            out_ids,
            out_d2,
            local_d2,
            write_d2,
            need_local,
            dim_tag,
        ):
            c0 = cand_p[0]
            c1 = cand_p[1]
            for j in range(m_blk):
                cur = cur_b[j]
                e_j = end_b[j]
                if cur >= e_j:
                    continue
                q0 = b_q[0, j]
                q1 = b_q[1, j]
                rq2 = r2 if is_scalar else b_r2[j]
                r0 = row_off_b[j]
                l0 = loff_b[j]
                for k in range(n_cand):
                    d0 = c0[k] - q0
                    d1 = c1[k] - q1
                    dv = d0 * d0 + d1 * d1
                    if dv <= rq2:
                        out_ids[cur] = cand_id[k]
                        if write_d2:
                            out_d2[cur] = dv
                        elif need_local:
                            local_d2[l0 + (cur - r0)] = dv
                        cur += 1
                        if cur >= e_j:
                            break
                cur_b[j] = cur

        return impl2

    def implg(
        m_blk,
        b_q,
        b_r2,
        is_scalar,
        r2,
        cur_b,
        end_b,
        row_off_b,
        loff_b,
        n_cand,
        cand_p,
        cand_id,
        out_ids,
        out_d2,
        local_d2,
        write_d2,
        need_local,
        dim_tag,
    ):
        m = b_q.shape[0]
        for j in range(m_blk):
            cur = cur_b[j]
            e_j = end_b[j]
            if cur >= e_j:
                continue
            rq2 = r2 if is_scalar else b_r2[j]
            r0 = row_off_b[j]
            l0 = loff_b[j]
            for k in range(n_cand):
                dv = np.float32(0.0)
                for ax in range(m):
                    da = cand_p[ax, k] - b_q[ax, j]
                    dv = np.float32(dv + da * da)
                if dv <= rq2:
                    out_ids[cur] = cand_id[k]
                    if write_d2:
                        out_d2[cur] = dv
                    elif need_local:
                        local_d2[l0 + (cur - r0)] = dv
                    cur += 1
                    if cur >= e_j:
                        break
            cur_b[j] = cur

    return implg


@overload(_load_leaf_soa, prefer_literal=True)
def _ol_load_leaf_soa(points, s0, llen, lp, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if d > 0:

        def impl_d(points, s0, llen, lp, dim_tag):
            for u in range(llen):
                row = s0 + u
                for ax in range(d):
                    lp[ax, u] = points[row, ax]

        return impl_d

    def implg(points, s0, llen, lp, dim_tag):
        m = points.shape[1]
        for u in range(llen):
            row = s0 + u
            for ax in range(m):
                lp[ax, u] = points[row, ax]

    return implg


@overload(_eval_leaf_d2_avx2, prefer_literal=True)
def _ol_eval_leaf_d2_avx2(lp, llen, b_q, j, cull, d2t, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if 1 <= d <= 7:

        def impl_small(lp, llen, b_q, j, cull, d2t, dim_tag):
            any_h = np.int32(0)
            for u in range(llen):
                dv = np.float32(0.0)
                for ax in range(d):
                    da = lp[ax, u] - b_q[ax, j]
                    dv = np.float32(dv + da * da)
                d2t[u] = dv
                any_h |= np.int32(dv <= cull)
            return any_h

        return impl_small
    if d > 0:

        def impl_d(lp, llen, b_q, j, cull, d2t, dim_tag):
            q0 = b_q[0, j]
            l0 = lp[0]
            for u in range(llen):
                da = l0[u] - q0
                d2t[u] = da * da
            for ax in range(1, d):
                qa = b_q[ax, j]
                la = lp[ax]
                for u in range(llen):
                    da = la[u] - qa
                    d2t[u] = d2t[u] + da * da
                if (ax & 3) == 3 and ax + 1 < d:
                    alive = np.int32(0)
                    for u in range(llen):
                        alive |= np.int32(d2t[u] <= cull)
                    if alive == 0:
                        return np.int32(0)
            any_h = np.int32(0)
            for u in range(llen):
                any_h |= np.int32(d2t[u] <= cull)
            return any_h

        return impl_d

    def implg(lp, llen, b_q, j, cull, d2t, dim_tag):
        m = b_q.shape[0]
        q0 = b_q[0, j]
        l0 = lp[0]
        for u in range(llen):
            da = l0[u] - q0
            d2t[u] = da * da
        for ax in range(1, m):
            qa = b_q[ax, j]
            la = lp[ax]
            for u in range(llen):
                da = la[u] - qa
                d2t[u] = d2t[u] + da * da
            if (ax & 3) == 3 and ax + 1 < m:
                alive = np.int32(0)
                for u in range(llen):
                    alive |= np.int32(d2t[u] <= cull)
                if alive == 0:
                    return np.int32(0)
        any_h = np.int32(0)
        for u in range(llen):
            any_h |= np.int32(d2t[u] <= cull)
        return any_h

    return implg


@overload(_count_leaf_query_avx2, prefer_literal=True)
def _ol_count_leaf_query_avx2(lp, llen, b_q, j, rq2, d2t, dim_tag):
    d = dim_tag.literal_value if isinstance(dim_tag, types.IntegerLiteral) else 0
    if 1 <= d <= 7:

        def impl_small(lp, llen, b_q, j, rq2, d2t, dim_tag):
            acc = np.int32(0)
            for u in range(llen):
                dv = np.float32(0.0)
                for ax in range(d):
                    da = lp[ax, u] - b_q[ax, j]
                    dv = np.float32(dv + da * da)
                acc += np.int32(dv <= rq2)
            return acc

        return impl_small

    def impl_wide(lp, llen, b_q, j, rq2, d2t, dim_tag):
        any_h = _eval_leaf_d2_avx2(lp, llen, b_q, j, rq2, d2t, dim_tag)
        if any_h == 0:
            return np.int32(0)
        acc = np.int32(0)
        for u in range(llen):
            acc += np.int32(d2t[u] <= rq2)
        return acc

    return impl_wide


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
            if near < boxed and not (is_inf and cull == cutoff):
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
    need_d2 = write_d2 or order >= ORDER_DISTANCE
    need_local = not write_d2 and order >= ORDER_DISTANCE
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
    need_d2 = write_d2 or order >= ORDER_DISTANCE
    need_local = not write_d2 and order >= ORDER_DISTANCE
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


# 2-Level L2-Local Cell-Batched Factories (2D / 3D / general 1D & 4D+) --------------


@njit(inline="always")
def _choose_cell_depths(ld):
    """Split leaf depth ``ld >= 6`` into ``(top_d, sub_d)`` with ``sub_d <= 8``."""
    top_d = 7 if ld >= 13 else (6 if ld >= 10 else 5)
    sub_d = ld - top_d
    if sub_d > 8:
        top_d = ld - 8
        sub_d = 8
    return top_d, sub_d


@njit(inline="always")
def _choose_tile_cell_depths(rem_d, t_len, require_leaf):
    """Choose ``(top_d, sub_d)`` for remaining tree depth ``rem_d`` and tile ``t_len``.

    When ``require_leaf`` is True (k-NN), ``top_d + sub_d == rem_d`` so every
    sub-cell ends on a tree leaf. For radius searches, caps total depth so
    cells average ~32 queries (preventing 4K-cell over-splitting on 8K tiles).
    """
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


@njit(inline="always")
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
    dim_tag,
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
                ch = (
                    _route_steps(node_c, queries, q, sa, sv, split_d, dim_tag) - ch_base
                )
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
                    e = s + chunk_cap
                    if e > cs1:
                        e = cs1
                    task_node[n_tasks] = ch_node
                    task_sub_d[n_tasks] = rem_sub
                    task_s[n_tasks] = s
                    task_e[n_tasks] = e
                    n_tasks += np.int32(1)
                    s = e
        else:
            s = tc0
            while s < tc1:
                e = s + chunk_cap
                if e > tc1:
                    e = tc1
                task_node[n_tasks] = node_c
                task_sub_d[n_tasks] = np.int8(0)
                task_s[n_tasks] = s
                task_e[n_tasks] = e
                n_tasks += np.int32(1)
                s = e
    return n_tasks


@njit(inline="always")
def _cell_is_outlier(boxes, own_node, b_lo, b_hi, r_lim, d):
    """Return True if query block box is far wider than or overhangs ``own_node``."""
    cell_ext = np.float32(0.0)
    own_ext = np.float32(0.0)
    gap_ext = np.float32(0.0)
    for ax in range(d):
        olo = boxes[own_node, 0, ax]
        ohi = boxes[own_node, 1, ax]
        ce = b_hi[ax] - b_lo[ax]
        oe = ohi - olo
        if ce > cell_ext:
            cell_ext = ce
        if oe > own_ext:
            own_ext = oe
        ov = max(olo - b_lo[ax], b_hi[ax] - ohi)
        if ov > gap_ext:
            gap_ext = ov
    lim = max(np.float32(4.0) * r_lim, np.float32(2.0) * own_ext)
    gap_lim = max(np.float32(2.0) * own_ext, r_lim)
    return own_ext >= np.float32(0.0) and (cell_ext > lim or gap_ext > gap_lim)


@njit(inline="always")
def _count_leaf_boxed(
    boxes,
    node,
    points,
    s0,
    s1,
    b_q,
    b_r2,
    is_scalar,
    r2_s,
    m_blk,
    cnt_b,
    lp,
    d2t,
    qb_d2,
    dim_tag,
):
    """Per-query box-pruned SIMD leaf count for non-2D/3D dimensions."""
    llen = int(s1 - s0)
    _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, dim_tag)
    loaded = False
    for j in range(m_blk):
        rq2 = r2_s if is_scalar else b_r2[j]
        if qb_d2[j] > rq2:
            continue
        if not loaded:
            _load_leaf_soa(points, s0, llen, lp, dim_tag)
            loaded = True
        cnt_b[j] += _count_leaf_query_avx2(lp, llen, b_q, j, rq2, d2t, dim_tag)


@cache
def _make_cell_count_runner(dim_tag: int, is_scalar: bool):
    """Return cached 2-level L2-local cell-batched radius-count kernel."""
    use_cand = dim_tag in (2, 3)

    def _run_cell_count(queries, points, boxes, sa, sv, radii, n_threads, tile_size):
        n_q = queries.shape[0]
        n = points.shape[0]
        d = dim_tag if dim_tag != 0 else points.shape[1]
        pad_m = (d + 15) & ~15
        ld = leaf_depth(n)
        bd = bucket_depth(n)
        boxed = np.int32(2 << ld)
        leaves = np.int32(1 << ld)
        buckets = np.int32(1 << bd)
        max_top_d = 7 if ld - 8 < 7 else ld - 8
        max_n_top = np.int32(1 << max_top_d)
        max_n_sub = np.int32(256)
        chunk_cap = tile_size // max(n_threads * 2, 16)
        if chunk_cap < _CELL_BLOCK_RAD * 4:
            chunk_cap = _CELL_BLOCK_RAD * 4
        if chunk_cap > _CELL_MAX_TOP_CAP:
            chunk_cap = _CELL_MAX_TOP_CAP
        loc_cap = chunk_cap
        max_tasks = (
            int(max_n_top) + 17 * ((tile_size + chunk_cap - 1) // chunk_cap) + 32
        )

        counts = np.zeros(n_q, dtype=np.int32)
        if is_scalar and not (radii >= np.float32(0.0)):
            return counts
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        r2_s = r32_s * r32_s

        # Reuse ``counts`` as temporary top-cell tag during tile scatter (0 extra MB).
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
        e_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        e_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty(
            (n_threads, d, 1 if use_cand else _LEAF_SOA_STRIDE), dtype=np.float32
        )
        d2t_all = np.empty((n_threads, 1 if use_cand else 128), dtype=np.float32)
        qb_d2_all = np.empty(
            (n_threads, 1 if use_cand else (_CELL_BLOCK_RAD + 64)), dtype=np.float32
        )

        tc_cursor = np.empty(1, dtype=np.int32)
        tc_cursor[0] = np.int32(0)
        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            r_lim = r32_s if is_scalar else np.float32(0.0)
            for ax in range(d):
                q_lo[ax] = np.float32(np.inf)
                q_hi[ax] = np.float32(-np.inf)
            if t_len * d <= 65536:
                for i in range(t_len):
                    q = tile_start + i
                    if not is_scalar:
                        rq = radii[q]
                        if not (rq >= np.float32(0.0)):
                            counts[q] = np.int32(-1)
                            continue
                        if rq > r_lim:
                            r_lim = rq
                    for ax in range(d):
                        v = queries[q, ax]
                        if v < q_lo[ax]:
                            q_lo[ax] = v
                        if v > q_hi[ax]:
                            q_hi[ax] = v
            else:
                for t in prange(n_threads):
                    tlo = b_lo_all[t]
                    thi = b_hi_all[t]
                    for ax in range(d):
                        tlo[ax] = np.float32(np.inf)
                        thi[ax] = np.float32(-np.inf)
                    rm = r32_s if is_scalar else np.float32(0.0)
                    s = t * chunk
                    e = min(s + chunk, t_len)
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
                            if v < tlo[ax]:
                                tlo[ax] = v
                            if v > thi[ax]:
                                thi[ax] = v
                    r_max_t[t] = rm
                for t in range(n_threads):
                    if not is_scalar and r_max_t[t] > r_lim:
                        r_lim = r_max_t[t]
                    for ax in range(d):
                        if b_lo_all[t, ax] < q_lo[ax]:
                            q_lo[ax] = b_lo_all[t, ax]
                        if b_hi_all[t, ax] > q_hi[ax]:
                            q_hi[ax] = b_hi_all[t, ax]
            if q_lo[0] > q_hi[0]:
                for i in range(t_len):
                    counts[tile_start + i] = np.int32(0)
                continue
            anchor, anchor_d = _find_lca_from_bbox(
                q_lo, q_hi, boxes, sa, sv, ld, d, r_lim
            )
            if anchor < 0:
                # True OOD pile-up outside tree box: balanced per-query traversal.
                n_blk = (t_len + _CELL_BLOCK_RAD - 1) // _CELL_BLOCK_RAD
                tc_cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sl = s_lvls[tid]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + b * _CELL_BLOCK_RAD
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
                                dim_tag,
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
                    cid = (
                        _route_steps(anchor, queries, q, sa, sv, top_d, dim_tag)
                        - top_base
                    )
                    counts[q] = cid
                    t_hist[t, cid] += np.int32(1)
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
                dim_tag,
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
                e_lo = e_lo_all[tid]
                e_hi = e_hi_all[tid]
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
                        seg_len = seg_e - seg_s
                        if t_sub_d == 0:
                            n_sub = np.int32(1)
                            sub_base = base_node
                            so[0] = np.int32(0)
                            so[1] = np.int32(seg_len)
                            for i in range(seg_len):
                                lo[i] = t_order[seg_s + i]
                        else:
                            n_sub = np.int32(1 << t_sub_d)
                            for sc in range(n_sub):
                                sh[sc] = np.int32(0)
                            sub_base = base_node << np.int32(t_sub_d)
                            for i in range(seg_len):
                                q = t_order[seg_s + i]
                                sc = (
                                    _route_steps(
                                        base_node, queries, q, sa, sv, t_sub_d, dim_tag
                                    )
                                    - sub_base
                                )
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

                                # Fallback on heterogeneous radii or outlier box.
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
                                            dim_tag,
                                        )
                                    p = p_end
                                    continue

                                r2_max = r2_s if is_scalar else (r_max * r_max)
                                r2_min = r2_s if is_scalar else (r_min * r_min)
                                for ax in range(d):
                                    e_lo[ax] = b_lo[ax] - r_max
                                    e_hi[ax] = b_hi[ax] + r_max

                                sn[0] = np.int32(1)
                                sl[0] = np.int32(0)
                                top = 1
                                while top > 0:
                                    top -= 1
                                    node = sn[top]
                                    level = sl[top]
                                    if (
                                        _box_cell_min_d2(
                                            boxes, node, b_lo, b_hi, dim_tag
                                        )
                                        > r2_max
                                    ):
                                        continue
                                    if (
                                        _use_bmax(dim_tag)
                                        and _box_cell_max_d2(
                                            boxes, node, b_lo, b_hi, dim_tag
                                        )
                                        <= r2_min
                                    ):
                                        first_leaf = np.int64(
                                            node - (np.int32(1) << level)
                                        ) << np.int64(ld - level)
                                        span_leaves = np.int64(1) << np.int64(
                                            ld - level
                                        )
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
                                        if not use_cand:
                                            _count_leaf_boxed(
                                                boxes,
                                                node,
                                                points,
                                                s0,
                                                s1,
                                                b_q,
                                                b_r2,
                                                is_scalar,
                                                r2_s,
                                                m_blk,
                                                cnt_b,
                                                lp,
                                                d2t,
                                                qb_d2,
                                                dim_tag,
                                            )
                                        else:
                                            _count_leaf_soa(
                                                points,
                                                s0,
                                                s1,
                                                b_q,
                                                b_r2,
                                                is_scalar,
                                                r2_s,
                                                e_lo,
                                                e_hi,
                                                m_blk,
                                                cnt_b,
                                                dim_tag,
                                            )
                                    else:
                                        left = node << np.int32(1)
                                        nl = level + np.int32(1)
                                        sn[top] = left + np.int32(1)
                                        sl[top] = nl
                                        top += 1
                                        sn[top] = left
                                        sl[top] = nl
                                        top += 1

                                for j in range(m_blk):
                                    counts[lo[p + j]] = cnt_b[j]
                                p = p_end
                        seg_s = seg_e
        return counts

    return _compile_cached(
        _run_cell_count, f"d{dim_tag}_s{int(is_scalar)}", parallel=True
    )


@njit(inline="always")
def _cell_fill_sort_rows(
    m_blk,
    roff_b,
    cur_b,
    loff_b,
    out_ids,
    out_d2,
    ld2,
    kbuf,
    aux,
    bbuf,
    hist,
    off,
    slo,
    shi,
    sdp,
    order,
    write_d2,
):
    """Sort completed rows of a cell block in place using hoisted sort scratch."""
    if order == ORDER_INDEX:
        if write_d2:
            for j in range(m_blk):
                _introsort_by_index_with_dist(
                    out_ids, out_d2, roff_b[j], cur_b[j], slo, shi, sdp
                )
        else:
            for j in range(m_blk):
                _introsort_indices(out_ids, roff_b[j], cur_b[j], slo, shi, sdp)
    elif order == ORDER_DISTANCE:
        if write_d2:
            for j in range(m_blk):
                r0 = roff_b[j]
                _sort_row_dist_fast(
                    out_ids,
                    out_d2,
                    r0,
                    r0,
                    cur_b[j] - r0,
                    True,
                    kbuf,
                    aux,
                    bbuf,
                    hist,
                    off,
                    slo,
                    shi,
                    sdp,
                )
        else:
            for j in range(m_blk):
                r0 = roff_b[j]
                _sort_row_dist_fast(
                    out_ids,
                    ld2,
                    r0,
                    loff_b[j],
                    cur_b[j] - r0,
                    False,
                    kbuf,
                    aux,
                    bbuf,
                    hist,
                    off,
                    slo,
                    shi,
                    sdp,
                )


@njit
def _cell_fill_block_leaf(
    m_blk,
    b_q,
    b_r2,
    is_scalar,
    r2_s,
    r2_max,
    b_lo,
    b_hi,
    cur_b,
    end_b,
    roff_b,
    loff_b,
    points,
    ids,
    boxes,
    n,
    ld,
    leaves,
    sn,
    lp,
    d2t,
    qb_d2,
    out_ids,
    out_d2,
    ld2,
    kbuf,
    aux,
    bbuf,
    hist,
    off,
    slo,
    shi,
    sdp,
    order,
    write_d2,
    need_local,
    dim_tag,
):
    """Fill a general-dimension query block via per-leaf box pruning + SIMD scan."""
    sn[0] = np.int32(1)
    top = 1
    while top > 0:
        top -= 1
        node = sn[top]
        if _box_cell_min_d2(boxes, node, b_lo, b_hi, dim_tag) > r2_max:
            continue
        if node >= leaves:
            leaf = np.int64(node - leaves)
            s0 = leaf_start(leaf, n, ld)
            s1 = leaf_start(leaf + np.int64(1), n, ld)
            llen = int(s1 - s0)
            _q_box_min_d2_block(boxes, node, b_q, m_blk, qb_d2, dim_tag)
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
                    _load_leaf_soa(points, s0, llen, lp, dim_tag)
                    loaded = True
                any_h = _eval_leaf_d2_avx2(lp, llen, b_q, j, rq2, d2t, dim_tag)
                if any_h != 0:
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
            sn[top] = left + np.int32(1)
            top += 1
            sn[top] = left
            top += 1
    _cell_fill_sort_rows(
        m_blk,
        roff_b,
        cur_b,
        loff_b,
        out_ids,
        out_d2,
        ld2,
        kbuf,
        aux,
        bbuf,
        hist,
        off,
        slo,
        shi,
        sdp,
        order,
        write_d2,
    )


@njit
def _cell_fill_block_cand(
    m_blk,
    blk_edges,
    b_q,
    b_r2,
    is_scalar,
    r2_s,
    r_max,
    r2_max,
    b_lo,
    b_hi,
    e_lo,
    e_hi,
    cur_b,
    end_b,
    roff_b,
    loff_b,
    points,
    ids,
    boxes,
    n,
    ld,
    leaves,
    sn,
    cand_p,
    cand_id,
    out_ids,
    out_d2,
    ld2,
    kbuf,
    aux,
    bbuf,
    hist,
    off,
    slo,
    shi,
    sdp,
    order,
    write_d2,
    need_local,
    dim_tag,
):
    """Fill a 2D/3D query block via L1 SoA candidate buffering."""
    for ax in range(dim_tag):
        e_lo[ax] = b_lo[ax] - r_max
        e_hi[ax] = b_hi[ax] + r_max
    n_cand = np.int32(0)
    flushed = False
    sn[0] = np.int32(1)
    top = 1
    while top > 0:
        top -= 1
        node = sn[top]
        if _box_cell_min_d2(boxes, node, b_lo, b_hi, dim_tag) > r2_max:
            continue
        if node >= leaves:
            leaf = np.int64(node - leaves)
            s0 = leaf_start(leaf, n, ld)
            s1 = leaf_start(leaf + np.int64(1), n, ld)
            if n_cand + (s1 - s0) > _CELL_CAND_CAP:
                _flush_cand_block(
                    m_blk,
                    b_q,
                    b_r2,
                    is_scalar,
                    r2_s,
                    cur_b,
                    end_b,
                    roff_b,
                    loff_b,
                    n_cand,
                    cand_p,
                    cand_id,
                    out_ids,
                    out_d2,
                    ld2,
                    write_d2,
                    need_local,
                    dim_tag,
                )
                n_cand = np.int32(0)
                flushed = True
            n_cand = _append_leaf_cand(
                points, ids, s0, s1, e_lo, e_hi, cand_p, cand_id, n_cand, dim_tag
            )
        else:
            left = node << np.int32(1)
            sn[top] = left + np.int32(1)
            top += 1
            sn[top] = left
            top += 1

    presorted = False
    if (
        order == ORDER_INDEX
        and not flushed
        and n_cand > 0
        and m_blk >= 16
        and blk_edges >= np.int64(48) * np.int64(m_blk)
    ):
        _sort_cand_by_id(cand_id, cand_p, n_cand, slo, shi, sdp, dim_tag)
        presorted = True

    if n_cand > 0:
        _flush_cand_block(
            m_blk,
            b_q,
            b_r2,
            is_scalar,
            r2_s,
            cur_b,
            end_b,
            roff_b,
            loff_b,
            n_cand,
            cand_p,
            cand_id,
            out_ids,
            out_d2,
            ld2,
            write_d2,
            need_local,
            dim_tag,
        )
    if not presorted:
        _cell_fill_sort_rows(
            m_blk,
            roff_b,
            cur_b,
            loff_b,
            out_ids,
            out_d2,
            ld2,
            kbuf,
            aux,
            bbuf,
            hist,
            off,
            slo,
            shi,
            sdp,
            order,
            write_d2,
        )


@cache
def _make_cell_fill_runner(dim_tag: int, is_scalar: bool, order: int, write_d2: bool):
    """Return cached 2-level L2-local candidate-buffered radius-fill kernel."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = order == ORDER_DISTANCE
    use_cand = dim_tag in (2, 3)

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
        n = points.shape[0]
        d = dim_tag if dim_tag != 0 else points.shape[1]
        pad_m = (d + 15) & ~15
        ld = leaf_depth(n)
        bd = bucket_depth(n)
        boxed = np.int32(2 << ld)
        leaves = np.int32(1 << ld)
        buckets = np.int32(1 << bd)
        max_top_d = 7 if ld - 8 < 7 else ld - 8
        max_n_top = np.int32(1 << max_top_d)
        max_n_sub = np.int32(256)
        chunk_cap = tile_size // max(n_threads * 2, 16)
        if chunk_cap < _CELL_BLOCK_RAD * 4:
            chunk_cap = _CELL_BLOCK_RAD * 4
        if chunk_cap > _CELL_MAX_TOP_CAP:
            chunk_cap = _CELL_MAX_TOP_CAP
        loc_cap = chunk_cap
        max_tasks = (
            int(max_n_top) + 17 * ((tile_size + chunk_cap - 1) // chunk_cap) + 32
        )

        if is_scalar and not (radii >= np.float32(0.0)):
            return
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        r2_s = r32_s * r32_s
        fill_ord = ORDER_DISTANCE_UNSORTED if need_pack else order

        t_top = np.empty(tile_size, dtype=np.int16)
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
        b_cur_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_end_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_roff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_loff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        e_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        e_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        cand_p_all = np.empty(
            (n_threads, d, (_CELL_CAND_CAP + 64) if use_cand else 1),
            dtype=np.float32,
        )
        cand_id_all = np.empty(
            (n_threads, (_CELL_CAND_CAP + 64) if use_cand else 1), dtype=np.int32
        )
        lp_all = np.empty(
            (n_threads, d, 1 if use_cand else _LEAF_SOA_STRIDE), dtype=np.float32
        )
        d2t_all = np.empty((n_threads, 1 if use_cand else 128), dtype=np.float32)
        qb_d2_all = np.empty(
            (n_threads, 1 if use_cand else (_CELL_BLOCK_RAD + 64)), dtype=np.float32
        )
        st_lo_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_hi_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_dp_all = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        kbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        aux_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        bbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.uint8
        )
        hist_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
        off_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
        blk_d2_cap = max(max_row, _CELL_BLK_D2_CAP) if need_local else 0
        t_local = np.empty(
            (n_threads, blk_d2_cap + _F32_PAD if need_local else _F32_PAD),
            dtype=np.float32,
        )

        tc_cursor = np.empty(1, dtype=np.int32)
        tc_cursor[0] = np.int32(0)
        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            r_lim = r32_s if is_scalar else np.float32(0.0)
            for ax in range(d):
                q_lo[ax] = np.float32(np.inf)
                q_hi[ax] = np.float32(-np.inf)
            if t_len * d <= 65536:
                for i in range(t_len):
                    q = tile_start + i
                    if offsets[q] < offsets[q + 1]:
                        if not is_scalar:
                            rq = radii[q]
                            if rq > r_lim:
                                r_lim = rq
                        for ax in range(d):
                            v = queries[q, ax]
                            if v < q_lo[ax]:
                                q_lo[ax] = v
                            if v > q_hi[ax]:
                                q_hi[ax] = v
            else:
                for t in prange(n_threads):
                    tlo = b_lo_all[t]
                    thi = b_hi_all[t]
                    for ax in range(d):
                        tlo[ax] = np.float32(np.inf)
                        thi[ax] = np.float32(-np.inf)
                    rm = r32_s if is_scalar else np.float32(0.0)
                    s = t * chunk
                    e = min(s + chunk, t_len)
                    for i in range(s, e):
                        q = tile_start + i
                        if offsets[q] < offsets[q + 1]:
                            if not is_scalar:
                                rq = radii[q]
                                if rq > rm:
                                    rm = rq
                            for ax in range(d):
                                v = queries[q, ax]
                                if v < tlo[ax]:
                                    tlo[ax] = v
                                if v > thi[ax]:
                                    thi[ax] = v
                    r_max_t[t] = rm
                for t in range(n_threads):
                    if not is_scalar and r_max_t[t] > r_lim:
                        r_lim = r_max_t[t]
                    for ax in range(d):
                        if b_lo_all[t, ax] < q_lo[ax]:
                            q_lo[ax] = b_lo_all[t, ax]
                        if b_hi_all[t, ax] > q_hi[ax]:
                            q_hi[ax] = b_hi_all[t, ax]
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
                    aux = aux_all[tid]
                    bbuf = bbuf_all[tid]
                    hist = hist_all[tid]
                    off = off_all[tid]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + b * _CELL_BLOCK_RAD
                        b1 = min(b0 + _CELL_BLOCK_RAD, tile_start + t_len)
                        for q in range(b0, b1):
                            r0 = offsets[q]
                            r1 = offsets[q + 1]
                            if r0 >= r1:
                                continue
                            rq = r32_s if is_scalar else radii[q]
                            _fill_one(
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
                                fill_ord,
                                dim_tag,
                            )
                            if need_pack and r1 - r0 > 1 and rq >= np.float32(0.0):
                                if write_d2:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        out_d2,
                                        r0,
                                        r0,
                                        r1 - r0,
                                        True,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                                else:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        ld2,
                                        r0,
                                        np.int64(0),
                                        r1 - r0,
                                        False,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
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
                    if offsets[q] < offsets[q + 1]:
                        cid_t = (
                            _route_steps(anchor, queries, q, sa, sv, top_d, dim_tag)
                            - top_base
                        )
                        t_top[i] = np.int16(cid_t)
                        t_hist[t, cid_t] += np.int32(1)
                    else:
                        t_top[i] = np.int16(-1)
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
            for t in prange(n_threads):
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    cid_t = int(t_top[i])
                    if cid_t >= 0:
                        pos = t_write[t, cid_t]
                        t_write[t, cid_t] = pos + np.int32(1)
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
                dim_tag,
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
                e_lo = e_lo_all[tid]
                e_hi = e_hi_all[tid]
                cand_p = cand_p_all[tid]
                cand_id = cand_id_all[tid]
                lp = lp_all[tid]
                d2t = d2t_all[tid]
                qb_d2 = qb_d2_all[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                aux = aux_all[tid]
                bbuf = bbuf_all[tid]
                hist = hist_all[tid]
                off = off_all[tid]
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
                        seg_len = seg_e - seg_s
                        if t_sub_d == 0:
                            n_sub = np.int32(1)
                            sub_base = base_node
                            so[0] = np.int32(0)
                            so[1] = np.int32(seg_len)
                            for i in range(seg_len):
                                lo[i] = t_order[seg_s + i]
                        else:
                            n_sub = np.int32(1 << t_sub_d)
                            for sc in range(n_sub):
                                sh[sc] = np.int32(0)
                            sub_base = base_node << np.int32(t_sub_d)
                            for i in range(seg_len):
                                q = t_order[seg_s + i]
                                sc = (
                                    _route_steps(
                                        base_node, queries, q, sa, sv, t_sub_d, dim_tag
                                    )
                                    - sub_base
                                )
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

                        for sc in range(n_sub):
                            c0 = so[sc]
                            c1 = so[sc + 1]
                            if c0 >= c1:
                                continue
                            own_node = sub_base + np.int32(sc)
                            p = c0
                            while p < c1:
                                max_m = min(_CELL_BLOCK_RAD, c1 - p)
                                for ax in range(d):
                                    b_lo[ax] = np.float32(np.inf)
                                    b_hi[ax] = np.float32(-np.inf)
                                r_max = r32_s if is_scalar else np.float32(0.0)
                                r_min = r32_s if is_scalar else np.float32(np.inf)
                                blk_edges = np.int64(0)
                                m_blk = 0
                                for j in range(max_m):
                                    q = lo[p + j]
                                    r0 = offsets[q]
                                    r1 = offsets[q + 1]
                                    row_len = r1 - r0
                                    if (
                                        need_local
                                        and m_blk > 0
                                        and blk_edges + row_len > blk_d2_cap
                                    ):
                                        break
                                    cur_b[j] = r0
                                    end_b[j] = r1
                                    roff_b[j] = r0
                                    loff_b[j] = blk_edges
                                    blk_edges += row_len
                                    m_blk += 1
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
                                p_end = p + m_blk

                                fallback = (
                                    not is_scalar and r_max > np.float32(2.0) * r_min
                                ) or _cell_is_outlier(
                                    boxes, own_node, b_lo, b_hi, r_max, d
                                )
                                r2_max = r2_s if is_scalar else (r_max * r_max)
                                if not fallback:
                                    if not use_cand:
                                        _cell_fill_block_leaf(
                                            m_blk,
                                            b_q,
                                            b_r2,
                                            is_scalar,
                                            r2_s,
                                            r2_max,
                                            b_lo,
                                            b_hi,
                                            cur_b,
                                            end_b,
                                            roff_b,
                                            loff_b,
                                            points,
                                            ids,
                                            boxes,
                                            n,
                                            ld,
                                            leaves,
                                            sn,
                                            lp,
                                            d2t,
                                            qb_d2,
                                            out_ids,
                                            out_d2,
                                            ld2,
                                            kbuf,
                                            aux,
                                            bbuf,
                                            hist,
                                            off,
                                            slo,
                                            shi,
                                            sdp,
                                            order,
                                            write_d2,
                                            need_local,
                                            dim_tag,
                                        )
                                    else:
                                        _cell_fill_block_cand(
                                            m_blk,
                                            blk_edges,
                                            b_q,
                                            b_r2,
                                            is_scalar,
                                            r2_s,
                                            r_max,
                                            r2_max,
                                            b_lo,
                                            b_hi,
                                            e_lo,
                                            e_hi,
                                            cur_b,
                                            end_b,
                                            roff_b,
                                            loff_b,
                                            points,
                                            ids,
                                            boxes,
                                            n,
                                            ld,
                                            leaves,
                                            sn,
                                            cand_p,
                                            cand_id,
                                            out_ids,
                                            out_d2,
                                            ld2,
                                            kbuf,
                                            aux,
                                            bbuf,
                                            hist,
                                            off,
                                            slo,
                                            shi,
                                            sdp,
                                            order,
                                            write_d2,
                                            need_local,
                                            dim_tag,
                                        )

                                if fallback:
                                    fill_ord = (
                                        ORDER_DISTANCE_UNSORTED
                                        if order == ORDER_DISTANCE
                                        else order
                                    )
                                    for j in range(m_blk):
                                        q = lo[p + j]
                                        rq = r32_s if is_scalar else radii[q]
                                        s0 = offsets[q]
                                        s1 = offsets[q + 1]
                                        _fill_one(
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
                                            s0,
                                            s1,
                                            sn,
                                            sl,
                                            ld2,
                                            out_ids,
                                            out_d2,
                                            write_d2,
                                            fill_ord,
                                            dim_tag,
                                        )
                                        if (
                                            order == ORDER_DISTANCE
                                            and s1 - s0 > 1
                                            and rq >= np.float32(0.0)
                                        ):
                                            if write_d2:
                                                _sort_row_dist_fast(
                                                    out_ids,
                                                    out_d2,
                                                    s0,
                                                    s0,
                                                    s1 - s0,
                                                    True,
                                                    kbuf,
                                                    aux,
                                                    bbuf,
                                                    hist,
                                                    off,
                                                    slo,
                                                    shi,
                                                    sdp,
                                                )
                                            else:
                                                _sort_row_dist_fast(
                                                    out_ids,
                                                    ld2,
                                                    s0,
                                                    np.int64(0),
                                                    s1 - s0,
                                                    False,
                                                    kbuf,
                                                    aux,
                                                    bbuf,
                                                    hist,
                                                    off,
                                                    slo,
                                                    shi,
                                                    sdp,
                                                )
                                p = p_end
                        seg_s = seg_e

    return _compile_cached(
        _run_cell_fill,
        f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}",
        parallel=True,
    )


@njit(cache=True)
def _prefix_sum_tile_offsets(counts, offsets, tile_start, t_len, base_total):
    """Extend CSR ``offsets`` over ``[tile_start, tile_start + t_len)``."""
    total = np.int64(base_total)
    for i in range(t_len):
        q = tile_start + i
        c = np.int64(counts[q])
        if c > _OFFSET_MAX - total:
            return np.int64(-1)
        total += c
        offsets[q + 1] = total
    return total


@njit(parallel=True, cache=True)
def _copy_tile_collected_par(
    tile_start,
    t_len,
    counts,
    offsets,
    q_tid,
    q_off,
    t_buf_ids,
    t_buf_d2,
    out_ids,
    out_d2,
    write_d2,
):
    """Scatter non-overflowed collected rows of one tile into final CSR outputs."""
    for i in prange(t_len):
        tid = int(q_tid[i])
        if tid < 0:
            continue
        q = tile_start + i
        c = int(counts[q])
        if c <= 0:
            continue
        src = q_off[i]
        dst = offsets[q]
        if write_d2:
            for k in range(c):
                out_ids[dst + k] = t_buf_ids[tid, src + k]
                out_d2[dst + k] = t_buf_d2[tid, src + k]
        else:
            for k in range(c):
                out_ids[dst + k] = t_buf_ids[tid, src + k]


@cache
def _make_cell_overflow_refill_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool
):
    """Return cached lazy refill kernel for queries that overflowed 1-pass staging."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = order == ORDER_DISTANCE

    def _run_cell_ovf_refill(
        queries,
        points,
        ids,
        boxes,
        sa,
        sv,
        radii,
        offsets,
        overflow_q,
        out_ids,
        out_d2,
        n_threads,
        max_row,
    ):
        n_q = queries.shape[0]
        n = points.shape[0]
        d = dim_tag if dim_tag != 0 else points.shape[1]
        ld = leaf_depth(n)
        bd = bucket_depth(n)
        boxed = np.int32(2 << ld)
        buckets = np.int32(1 << bd)
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        fill_ord = ORDER_DISTANCE_UNSORTED if order == ORDER_DISTANCE else order

        s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        st_lo_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_hi_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_dp_all = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        kbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        aux_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        bbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.uint8
        )
        hist_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
        off_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
        t_local = np.empty(
            (n_threads, max_row + _F32_PAD if need_local else _F32_PAD),
            dtype=np.float32,
        )

        n_blk = (n_q + _CELL_BLOCK_RAD - 1) // _CELL_BLOCK_RAD
        cursor = np.empty(1, dtype=np.int32)
        cursor[0] = np.int32(0)
        for tid in prange(n_threads):
            sn = s_nodes[tid]
            sl = s_lvls[tid]
            slo = st_lo_all[tid]
            shi = st_hi_all[tid]
            sdp = st_dp_all[tid]
            kbuf = kbuf_all[tid]
            aux = aux_all[tid]
            bbuf = bbuf_all[tid]
            hist = hist_all[tid]
            off = off_all[tid]
            ld2 = t_local[tid]
            for _ in range(n_blk):
                b = _atomic_add_i32(cursor, np.int32(1))
                if b >= n_blk:
                    break
                b0 = b * _CELL_BLOCK_RAD
                b1 = min(b0 + _CELL_BLOCK_RAD, n_q)
                for q in range(b0, b1):
                    if overflow_q[q] == np.uint8(0):
                        continue
                    rq = r32_s if is_scalar else radii[q]
                    s0 = offsets[q]
                    s1 = offsets[q + 1]
                    _fill_one(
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
                        s0,
                        s1,
                        sn,
                        sl,
                        ld2,
                        out_ids,
                        out_d2,
                        write_d2,
                        fill_ord,
                        dim_tag,
                    )
                    if (
                        order == ORDER_DISTANCE
                        and s1 - s0 > 1
                        and rq >= np.float32(0.0)
                    ):
                        if write_d2:
                            _sort_row_dist_fast(
                                out_ids,
                                out_d2,
                                s0,
                                s0,
                                s1 - s0,
                                True,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
                        else:
                            _sort_row_dist_fast(
                                out_ids,
                                ld2,
                                s0,
                                np.int64(0),
                                s1 - s0,
                                False,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )

    return _compile_cached(
        _run_cell_ovf_refill,
        f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}",
        parallel=True,
    )


@cache
def _make_cell_collect_tile_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool
):
    """Return cached 1-pass cell-batched radius collector for one query tile."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_d2 = write_d2 or need_local
    need_pack = order == ORDER_DISTANCE

    def _run_cell_collect_tile(
        queries,
        points,
        ids,
        boxes,
        sa,
        sv,
        radii,
        tile_start,
        t_len,
        counts,
        q_tid,
        q_off,
        overflow_q,
        t_buf_ids,
        t_buf_d2,
        n_threads,
    ):
        n = points.shape[0]
        d = dim_tag if dim_tag != 0 else points.shape[1]
        pad_m = (d + 15) & ~15
        ld = leaf_depth(n)
        bd = bucket_depth(n)
        boxed = np.int32(2 << ld)
        leaves = np.int32(1 << ld)
        buckets = np.int32(1 << bd)
        max_top_d = 7 if ld - 8 < 7 else ld - 8
        max_n_top = np.int32(1 << max_top_d)
        max_n_sub = np.int32(256)
        chunk_cap = t_len // max(n_threads * 2, 16)
        if chunk_cap < _CELL_BLOCK_RAD * 4:
            chunk_cap = _CELL_BLOCK_RAD * 4
        if chunk_cap > _CELL_MAX_TOP_CAP:
            chunk_cap = _CELL_MAX_TOP_CAP
        loc_cap = chunk_cap
        max_tasks = int(max_n_top) + 17 * ((t_len + chunk_cap - 1) // chunk_cap) + 32
        t_cap = np.int64(t_buf_ids.shape[1])

        if is_scalar and not (radii >= np.float32(0.0)):
            for i in range(t_len):
                counts[tile_start + i] = np.int32(0)
                q_tid[i] = np.int16(-1)
            return
        r32_s = np.float32(radii) if is_scalar else np.float32(0.0)
        r2_s = r32_s * r32_s
        fill_ord = ORDER_DISTANCE_UNSORTED if order == ORDER_DISTANCE else order

        t_order = np.empty(t_len, dtype=np.int32)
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
        b_roff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_cur_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_loff_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.int64)
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty((n_threads, d, _LEAF_SOA_STRIDE), dtype=np.float32)
        d2t_all = np.empty((n_threads, 128), dtype=np.float32)
        qb_d2_all = np.empty((n_threads, _CELL_BLOCK_RAD + 64), dtype=np.float32)
        blk_j_all = np.empty((n_threads, _CELL_BLK_STAGE_CAP), dtype=np.uint8)
        blk_id_all = np.empty((n_threads, _CELL_BLK_STAGE_CAP), dtype=np.int32)
        blk_d2_all = np.empty(
            (n_threads, _CELL_BLK_STAGE_CAP if need_d2 else 1), dtype=np.float32
        )
        t_local = np.empty(
            (n_threads, _CELL_BLK_STAGE_CAP + _F32_PAD if need_local else _F32_PAD),
            dtype=np.float32,
        )
        st_lo_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_hi_all = np.empty((n_threads, _SORT_STACK_CAP), dtype=np.int64)
        st_dp_all = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
        kbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        aux_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
        )
        bbuf_all = np.empty(
            (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.uint8
        )
        hist_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
        off_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)

        chunk = (t_len + n_threads - 1) // n_threads
        r_lim = r32_s if is_scalar else np.float32(0.0)
        for ax in range(d):
            q_lo[ax] = np.float32(np.inf)
            q_hi[ax] = np.float32(-np.inf)
        if t_len * d <= 65536:
            for i in range(t_len):
                q = tile_start + i
                q_tid[i] = np.int16(-1)
                if not is_scalar:
                    rq = radii[q]
                    if not (rq >= np.float32(0.0)):
                        counts[q] = np.int32(-1)
                        continue
                    if rq > r_lim:
                        r_lim = rq
                for ax in range(d):
                    v = queries[q, ax]
                    if v < q_lo[ax]:
                        q_lo[ax] = v
                    if v > q_hi[ax]:
                        q_hi[ax] = v
        else:
            for t in prange(n_threads):
                tlo = b_lo_all[t]
                thi = b_hi_all[t]
                for ax in range(d):
                    tlo[ax] = np.float32(np.inf)
                    thi[ax] = np.float32(-np.inf)
                rm = r32_s if is_scalar else np.float32(0.0)
                s = t * chunk
                e = min(s + chunk, t_len)
                for i in range(s, e):
                    q = tile_start + i
                    q_tid[i] = np.int16(-1)
                    if not is_scalar:
                        rq = radii[q]
                        if not (rq >= np.float32(0.0)):
                            counts[q] = np.int32(-1)
                            continue
                        if rq > rm:
                            rm = rq
                    for ax in range(d):
                        v = queries[q, ax]
                        if v < tlo[ax]:
                            tlo[ax] = v
                        if v > thi[ax]:
                            thi[ax] = v
                r_max_t[t] = rm
            for t in range(n_threads):
                if not is_scalar and r_max_t[t] > r_lim:
                    r_lim = r_max_t[t]
                for ax in range(d):
                    if b_lo_all[t, ax] < q_lo[ax]:
                        q_lo[ax] = b_lo_all[t, ax]
                    if b_hi_all[t, ax] > q_hi[ax]:
                        q_hi[ax] = b_hi_all[t, ax]
        if q_lo[0] > q_hi[0]:
            for i in range(t_len):
                counts[tile_start + i] = np.int32(0)
            return
        anchor, anchor_d = _find_lca_from_bbox(q_lo, q_hi, boxes, sa, sv, ld, d, r_lim)

        tc_cursor = np.empty(1, dtype=np.int32)
        tc_cursor[0] = np.int32(0)
        if anchor < 0:
            # True OOD pile-up outside tree box: direct per-query work-stealing.
            n_blk = (t_len + _CELL_BLOCK_RAD - 1) // _CELL_BLOCK_RAD
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                t_ids = t_buf_ids[tid]
                t_d2 = t_buf_d2[tid] if write_d2 else t_buf_d2[0]
                ld2 = t_local[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                aux = aux_all[tid]
                bbuf = bbuf_all[tid]
                hist = hist_all[tid]
                off = off_all[tid]
                w = np.int64(0)
                for _ in range(n_blk):
                    b = _atomic_add_i32(tc_cursor, np.int32(1))
                    if b >= n_blk:
                        break
                    b0 = b * _CELL_BLOCK_RAD
                    b1 = min(b0 + _CELL_BLOCK_RAD, t_len)
                    for i in range(b0, b1):
                        q = tile_start + i
                        if counts[q] < 0:
                            counts[q] = np.int32(0)
                            continue
                        rq = r32_s if is_scalar else radii[q]
                        cnt_q = _count_one(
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
                            dim_tag,
                        )
                        counts[q] = cnt_q
                        c64 = np.int64(cnt_q)
                        if c64 <= 0:
                            continue
                        if w + c64 > t_cap or (
                            need_local and c64 > _CELL_BLK_STAGE_CAP
                        ):
                            overflow_q[q] = np.uint8(1)
                            continue
                        _fill_one(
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
                            w,
                            w + c64,
                            sn,
                            sl,
                            ld2,
                            t_ids,
                            t_d2,
                            write_d2,
                            fill_ord,
                            dim_tag,
                        )
                        if order == ORDER_DISTANCE and c64 > 1:
                            if write_d2:
                                _sort_row_dist_fast(
                                    t_ids,
                                    t_d2,
                                    w,
                                    w,
                                    c64,
                                    True,
                                    kbuf,
                                    aux,
                                    bbuf,
                                    hist,
                                    off,
                                    slo,
                                    shi,
                                    sdp,
                                )
                            else:
                                _sort_row_dist_fast(
                                    t_ids,
                                    ld2,
                                    w,
                                    np.int64(0),
                                    c64,
                                    False,
                                    kbuf,
                                    aux,
                                    bbuf,
                                    hist,
                                    off,
                                    slo,
                                    shi,
                                    sdp,
                                )
                        q_tid[i] = np.int16(tid)
                        q_off[i] = w
                        w += c64
            return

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
                cid = (
                    _route_steps(anchor, queries, q, sa, sv, top_d, dim_tag) - top_base
                )
                counts[q] = cid
                t_hist[t, cid] += np.int32(1)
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
            dim_tag,
            task_node,
            task_sub_d,
            task_s,
            task_e,
        )

        for tid in prange(n_threads):
            sn = s_nodes[tid]
            sl = s_lvls[tid]
            b_q = b_q_all[tid]
            b_r2 = b_r2_all[tid]
            cnt_b = b_cnt_all[tid]
            roff_b = b_roff_all[tid]
            cur_b = b_cur_all[tid]
            loff_b = b_loff_all[tid]
            b_lo = b_lo_all[tid]
            b_hi = b_hi_all[tid]
            lp = lp_all[tid]
            d2t = d2t_all[tid]
            qb_d2 = qb_d2_all[tid]
            blk_j = blk_j_all[tid]
            blk_id = blk_id_all[tid]
            blk_d2 = blk_d2_all[tid]
            ld2 = t_local[tid]
            slo = st_lo_all[tid]
            shi = st_hi_all[tid]
            sdp = st_dp_all[tid]
            kbuf = kbuf_all[tid]
            aux = aux_all[tid]
            bbuf = bbuf_all[tid]
            hist = hist_all[tid]
            off = off_all[tid]
            sh = sub_hist[tid]
            so = sub_off[tid]
            ls = loc_sub[tid]
            lo = loc_ord[tid]
            t_ids = t_buf_ids[tid]
            t_d2 = t_buf_d2[tid] if write_d2 else t_buf_d2[0]
            w = np.int64(0)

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
                    seg_len = seg_e - seg_s
                    if t_sub_d == 0:
                        n_sub = np.int32(1)
                        sub_base = base_node
                        so[0] = np.int32(0)
                        so[1] = np.int32(seg_len)
                        for i in range(seg_len):
                            lo[i] = t_order[seg_s + i]
                    else:
                        n_sub = np.int32(1 << t_sub_d)
                        for sc in range(n_sub):
                            sh[sc] = np.int32(0)
                        sub_base = base_node << np.int32(t_sub_d)
                        for i in range(seg_len):
                            q = t_order[seg_s + i]
                            sc = (
                                _route_steps(
                                    base_node, queries, q, sa, sv, t_sub_d, dim_tag
                                )
                                - sub_base
                            )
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
                                    cnt_q = _count_one(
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
                                        dim_tag,
                                    )
                                    counts[q] = cnt_q
                                    c64 = np.int64(cnt_q)
                                    if c64 <= 0:
                                        continue
                                    if w + c64 > t_cap or (
                                        need_local and c64 > _CELL_BLK_STAGE_CAP
                                    ):
                                        overflow_q[q] = np.uint8(1)
                                        continue
                                    _fill_one(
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
                                        w,
                                        w + c64,
                                        sn,
                                        sl,
                                        ld2,
                                        t_ids,
                                        t_d2,
                                        write_d2,
                                        fill_ord,
                                        dim_tag,
                                    )
                                    if order == ORDER_DISTANCE and c64 > 1:
                                        if write_d2:
                                            _sort_row_dist_fast(
                                                t_ids,
                                                t_d2,
                                                w,
                                                w,
                                                c64,
                                                True,
                                                kbuf,
                                                aux,
                                                bbuf,
                                                hist,
                                                off,
                                                slo,
                                                shi,
                                                sdp,
                                            )
                                        else:
                                            _sort_row_dist_fast(
                                                t_ids,
                                                ld2,
                                                w,
                                                np.int64(0),
                                                c64,
                                                False,
                                                kbuf,
                                                aux,
                                                bbuf,
                                                hist,
                                                off,
                                                slo,
                                                shi,
                                                sdp,
                                            )
                                    q_tid[q - tile_start] = np.int16(tid)
                                    q_off[q - tile_start] = w
                                    w += c64
                                p = p_end
                                continue

                            r2_max = r2_s if is_scalar else (r_max * r_max)
                            b_len = np.int32(0)
                            blk_ovf = False
                            sn[0] = np.int32(1)
                            top = 1
                            while top > 0:
                                top -= 1
                                node = sn[top]
                                if (
                                    _box_cell_min_d2(boxes, node, b_lo, b_hi, dim_tag)
                                    > r2_max
                                ):
                                    continue
                                if node >= leaves:
                                    leaf = np.int64(node - leaves)
                                    s0 = leaf_start(leaf, n, ld)
                                    s1 = leaf_start(leaf + np.int64(1), n, ld)
                                    llen = int(s1 - s0)
                                    _q_box_min_d2_block(
                                        boxes, node, b_q, m_blk, qb_d2, dim_tag
                                    )
                                    loaded = False
                                    for j in range(m_blk):
                                        rq2 = r2_s if is_scalar else b_r2[j]
                                        if qb_d2[j] > rq2:
                                            continue
                                        if not loaded:
                                            _load_leaf_soa(
                                                points, s0, llen, lp, dim_tag
                                            )
                                            loaded = True
                                        any_h = _eval_leaf_d2_avx2(
                                            lp, llen, b_q, j, rq2, d2t, dim_tag
                                        )
                                        if any_h != 0:
                                            for u in range(llen):
                                                dv = d2t[u]
                                                if dv <= rq2:
                                                    cnt_b[j] += np.int32(1)
                                                    if not blk_ovf:
                                                        if b_len < _CELL_BLK_STAGE_CAP:
                                                            blk_j[b_len] = np.uint8(j)
                                                            blk_id[b_len] = ids[s0 + u]
                                                            if need_d2:
                                                                blk_d2[b_len] = dv
                                                            b_len += np.int32(1)
                                                        else:
                                                            blk_ovf = True
                                else:
                                    left = node << np.int32(1)
                                    sn[top] = left + np.int32(1)
                                    top += 1
                                    sn[top] = left
                                    top += 1

                            b64 = np.int64(b_len)
                            for j in range(m_blk):
                                counts[lo[p + j]] = cnt_b[j]
                            if blk_ovf or w + b64 > t_cap:
                                for j in range(m_blk):
                                    if cnt_b[j] > 0:
                                        overflow_q[lo[p + j]] = np.uint8(1)
                            elif b64 > 0:
                                loc_acc = np.int64(0)
                                for j in range(m_blk):
                                    loff_b[j] = loc_acc
                                    roff_b[j] = w + loc_acc
                                    cur_b[j] = w + loc_acc
                                    loc_acc += np.int64(cnt_b[j])
                                for idx in range(b_len):
                                    jj = int(blk_j[idx])
                                    pos = cur_b[jj]
                                    cur_b[jj] = pos + np.int64(1)
                                    t_ids[pos] = blk_id[idx]
                                    if write_d2:
                                        t_d2[pos] = blk_d2[idx]
                                    elif need_local:
                                        ld2[pos - w] = blk_d2[idx]
                                _cell_fill_sort_rows(
                                    m_blk,
                                    roff_b,
                                    cur_b,
                                    loff_b,
                                    t_ids,
                                    t_d2,
                                    ld2,
                                    kbuf,
                                    aux,
                                    bbuf,
                                    hist,
                                    off,
                                    slo,
                                    shi,
                                    sdp,
                                    order,
                                    write_d2,
                                )
                                for j in range(m_blk):
                                    if cnt_b[j] > 0:
                                        qi = lo[p + j] - tile_start
                                        q_tid[qi] = np.int16(tid)
                                        q_off[qi] = roff_b[j]
                                w += b64
                            p = p_end
                    seg_s = seg_e

    return _compile_cached(
        _run_cell_collect_tile,
        f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}",
        parallel=True,
    )


@cache
def _make_cell_knn_runner(dim_tag: int, is_k1: bool, sort_rows: bool):
    """Return cached 2-level L2-local cell-batched exact k-NN kernel."""

    def _run_cell_knn(queries, points, ids, boxes, sa, sv, k, n_threads, tile_size):
        n_q = queries.shape[0]
        n = points.shape[0]
        d = dim_tag if dim_tag != 0 else points.shape[1]
        pad_m = (d + 15) & ~15
        ld = leaf_depth(n)
        bd = bucket_depth(n)
        boxed = np.int32(2 << ld)
        leaves = np.int32(1 << ld)
        buckets = np.int32(1 << bd)
        max_top_d = 7 if ld - 8 < 7 else ld - 8
        max_n_top = np.int32(1 << max_top_d)
        max_n_sub = np.int32(256)
        blk_sz = _CELL_BLOCK_RAD if is_k1 else _CELL_BLOCK_KNN
        chunk_cap = tile_size // max(n_threads * 2, 16)
        if chunk_cap < _CELL_BLOCK_RAD * 4:
            chunk_cap = _CELL_BLOCK_RAD * 4
        if chunk_cap > _CELL_MAX_TOP_CAP:
            chunk_cap = _CELL_MAX_TOP_CAP
        loc_cap = chunk_cap
        max_tasks = (
            int(max_n_top) + 17 * ((tile_size + chunk_cap - 1) // chunk_cap) + 32
        )

        out_dist = np.empty((n_q, 1 if is_k1 else k), dtype=np.float32)
        out_idx = np.empty((n_q, 1 if is_k1 else k), dtype=np.int32)
        out_cnt = np.empty(n_q, dtype=np.int32)

        # Reuse ``out_cnt`` as temporary top-cell tag during tile scatter.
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

        b_q_all = np.empty((n_threads, d, blk_sz + 64), dtype=np.float32)
        b_cull_all = np.empty((n_threads, blk_sz + 64), dtype=np.float32)
        b_row_all = np.empty((n_threads, blk_sz + 64), dtype=np.int32)
        b_keys_all = np.empty(
            (n_threads, 1 if is_k1 else blk_sz, 1 if is_k1 else k), dtype=np.int64
        )
        b_lo_all = np.empty((n_threads, pad_m), dtype=np.float32)
        b_hi_all = np.empty((n_threads, pad_m), dtype=np.float32)
        lp_all = np.empty((n_threads, d, _LEAF_SOA_STRIDE), dtype=np.float32)
        d2t_all = np.empty((n_threads, 128), dtype=np.float32)
        qb_d2_all = np.empty((n_threads, blk_sz + 64), dtype=np.float32)

        k64 = np.int64(k)
        empty = _encode_key(np.float32(math.inf), np.int32(-1))
        z0 = np.float32(0.0)

        tc_cursor = np.empty(1, dtype=np.int32)
        tc_cursor[0] = np.int32(0)
        for tile_start in range(0, n_q, tile_size):
            t_len = min(tile_size, n_q - tile_start)
            chunk = (t_len + n_threads - 1) // n_threads
            for ax in range(d):
                q_lo[ax] = np.float32(np.inf)
                q_hi[ax] = np.float32(-np.inf)
            if t_len * d <= 65536:
                for i in range(t_len):
                    q = tile_start + i
                    for ax in range(d):
                        v = queries[q, ax]
                        if v < q_lo[ax]:
                            q_lo[ax] = v
                        if v > q_hi[ax]:
                            q_hi[ax] = v
            else:
                for t in prange(n_threads):
                    tlo = b_lo_all[t]
                    thi = b_hi_all[t]
                    for ax in range(d):
                        tlo[ax] = np.float32(np.inf)
                        thi[ax] = np.float32(-np.inf)
                    s = t * chunk
                    e = min(s + chunk, t_len)
                    for i in range(s, e):
                        q = tile_start + i
                        for ax in range(d):
                            v = queries[q, ax]
                            if v < tlo[ax]:
                                tlo[ax] = v
                            if v > thi[ax]:
                                thi[ax] = v
                for t in range(n_threads):
                    for ax in range(d):
                        if b_lo_all[t, ax] < q_lo[ax]:
                            q_lo[ax] = b_lo_all[t, ax]
                        if b_hi_all[t, ax] > q_hi[ax]:
                            q_hi[ax] = b_hi_all[t, ax]
            anchor, anchor_d = _find_lca_from_bbox(q_lo, q_hi, boxes, sa, sv, ld, d, z0)
            if anchor < 0:
                # True OOD pile-up outside tree box: balanced per-query traversal.
                n_blk = (t_len + blk_sz - 1) // blk_sz
                tc_cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sd = s_dists[tid]
                    tk = b_keys_all[tid, 0]
                    for _ in range(n_blk):
                        b = _atomic_add_i32(tc_cursor, np.int32(1))
                        if b >= n_blk:
                            break
                        b0 = tile_start + b * blk_sz
                        b1 = min(b0 + blk_sz, tile_start + t_len)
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
                                    dim_tag,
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
                                    dim_tag,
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
                    cid = (
                        _route_steps(anchor, queries, q, sa, sv, top_d, dim_tag)
                        - top_base
                    )
                    out_cnt[q] = cid
                    t_hist[t, cid] += np.int32(1)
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
                dim_tag,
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
                        seg_len = seg_e - seg_s
                        if t_sub_d == 0:
                            n_sub = np.int32(1)
                            sub_base = base_node
                            so[0] = np.int32(0)
                            so[1] = np.int32(seg_len)
                            for i in range(seg_len):
                                lo[i] = t_order[seg_s + i]
                        else:
                            n_sub = np.int32(1 << t_sub_d)
                            for sc in range(n_sub):
                                sh[sc] = np.int32(0)
                            sub_base = base_node << np.int32(t_sub_d)
                            for i in range(seg_len):
                                q = t_order[seg_s + i]
                                sc = (
                                    _route_steps(
                                        base_node, queries, q, sa, sv, t_sub_d, dim_tag
                                    )
                                    - sub_base
                                )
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
                                p_end = min(p + blk_sz, c1)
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

                                # Guard against far outlier queries stretching B_C.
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
                                                dim_tag,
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
                                                keys_b[0],
                                                out_dist,
                                                out_idx,
                                                out_cnt,
                                                dim_tag,
                                            )
                                    p = p_end
                                    continue

                                # Step 1: Scan own leaf in L1 SoA -> tight finite culls!
                                _load_leaf_soa(points, os0, olen, lp, dim_tag)
                                cell_cull = z0
                                if is_k1:
                                    for j in range(m_blk):
                                        _eval_leaf_d2_avx2(
                                            lp,
                                            olen,
                                            b_q,
                                            j,
                                            np.float32(math.inf),
                                            d2t,
                                            dim_tag,
                                        )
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
                                        kj = keys_b[j]
                                        for slot in range(k):
                                            kj[slot] = empty
                                        _eval_leaf_d2_avx2(
                                            lp,
                                            olen,
                                            b_q,
                                            j,
                                            np.float32(math.inf),
                                            d2t,
                                            dim_tag,
                                        )
                                        cull = np.float32(math.inf)
                                        for u in range(olen):
                                            dv = d2t[u]
                                            if dv <= cull:
                                                key = _encode_key(dv, np.int32(os0 + u))
                                                if key < kj[0]:
                                                    _sift_down_i64(kj, k64, key)
                                                    cull = _decode_squared(kj[0])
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
                                        ld2 = _box_cell_min_d2(
                                            boxes, left, b_lo, b_hi, dim_tag
                                        )
                                        rd2 = _box_cell_min_d2(
                                            boxes, right, b_lo, b_hi, dim_tag
                                        )
                                        if ld2 <= rd2:
                                            near = left
                                            nd2 = ld2
                                            far = right
                                            fd2 = rd2
                                        else:
                                            near = right
                                            nd2 = rd2
                                            far = left
                                            fd2 = ld2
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
                                    _q_box_min_d2_block(
                                        boxes, node, b_q, m_blk, qb_d2, dim_tag
                                    )
                                    loaded = False
                                    new_cc = z0
                                    for j in range(m_blk):
                                        cull = cull_b[j]
                                        if qb_d2[j] <= cull:
                                            if not loaded:
                                                _load_leaf_soa(
                                                    points, ls0, llen, lp, dim_tag
                                                )
                                                loaded = True
                                            any_h = _eval_leaf_d2_avx2(
                                                lp, llen, b_q, j, cull, d2t, dim_tag
                                            )
                                            if any_h != 0:
                                                if is_k1:
                                                    brow = row_b[j]
                                                    for u in range(llen):
                                                        dv = d2t[u]
                                                        row_i = np.int32(ls0 + u)
                                                        if dv < cull or (
                                                            dv == cull and row_i < brow
                                                        ):
                                                            cull = dv
                                                            brow = row_i
                                                    cull_b[j] = cull
                                                    row_b[j] = brow
                                                else:
                                                    kj = keys_b[j]
                                                    for u in range(llen):
                                                        dv = d2t[u]
                                                        if dv <= cull:
                                                            key = _encode_key(
                                                                dv, np.int32(ls0 + u)
                                                            )
                                                            if key < kj[0]:
                                                                _sift_down_i64(
                                                                    kj, k64, key
                                                                )
                                                                cull = _decode_squared(
                                                                    kj[0]
                                                                )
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
                                        kj = keys_b[j]
                                        if sort_rows:
                                            _heapsort_i64(kj, k)
                                        found = np.int32(0)
                                        for slot in range(k):
                                            key = kj[slot]
                                            r_idx = _decode_row(key)
                                            if r_idx >= 0:
                                                out_dist[q, slot] = _decode_squared(key)
                                                out_idx[q, slot] = ids[r_idx]
                                                found += np.int32(1)
                                            else:
                                                out_dist[q, slot] = np.float32(math.inf)
                                                out_idx[q, slot] = np.int32(-1)
                                        out_cnt[q] = found
                                p = p_end
                        seg_s = seg_e
        return out_dist, out_idx, out_cnt

    return _compile_cached(
        _run_cell_knn,
        f"d{dim_tag}_k{int(is_k1)}_s{int(sort_rows)}",
        parallel=True,
    )


# Scalar-only @functools.cache single-query factories (generic / small / serial) ----


@cache
def _make_knn_runner(dim_tag: int, is_k1: bool, sort_rows: bool, parallel: bool):
    """Return cached k-NN kernel specialized on scalar compile-time flags."""
    suffix = f"d{dim_tag}_k{int(is_k1)}_s{int(sort_rows)}_p{int(parallel)}"
    if parallel:
        if is_k1:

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
                if nc <= n_threads:
                    for tid in prange(nc):
                        sn = s_nodes[tid]
                        sd = s_dists[tid]
                        q0 = (np.int64(tid) * n_q) // nc
                        q1 = ((np.int64(tid) + 1) * n_q) // nc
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
                cursor = np.empty(1, dtype=np.int32)
                cursor[0] = np.int32(0)
                for tid in prange(n_threads):
                    sn = s_nodes[tid]
                    sd = s_dists[tid]
                    for _ in range(nc):
                        c = _atomic_add_i32(cursor, np.int32(1))
                        if c >= nc:
                            break
                        q0 = (np.int64(c) * n_q) // nc
                        q1 = ((np.int64(c) + 1) * n_q) // nc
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

            return _compile_cached(_run_par_k1, suffix, parallel=True)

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
            if nc <= n_threads:
                for tid in prange(nc):
                    sn = s_nodes[tid]
                    sd = s_dists[tid]
                    tk = t_keys[tid]
                    q0 = (np.int64(tid) * n_q) // nc
                    q1 = ((np.int64(tid) + 1) * n_q) // nc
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
            cursor = np.empty(1, dtype=np.int32)
            cursor[0] = np.int32(0)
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

        return _compile_cached(_run_par, suffix, parallel=True)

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

    return _compile_cached(_run_ser, suffix, nogil=True)


@cache
def _make_count_runner(dim_tag: int, is_scalar: bool, parallel: bool):
    """Return cached radius-count kernel specialized on scalar compile-time flags."""
    suffix = f"d{dim_tag}_s{int(is_scalar)}_p{int(parallel)}"
    if parallel:

        def _run_par(queries, points, boxes, sa, sv, radii, nc, n_threads):
            n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
            ld, bd = leaf_depth(n), bucket_depth(n)
            boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
            counts = np.empty(n_q, dtype=np.int32)
            s_nodes = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((n_threads, _STACK_STRIDE), dtype=np.int32)
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            if nc <= n_threads:
                for tid in prange(nc):
                    sn = s_nodes[tid]
                    sl = s_lvls[tid]
                    q0 = (np.int64(tid) * n_q) // nc
                    q1 = ((np.int64(tid) + 1) * n_q) // nc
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
            cursor = np.empty(1, dtype=np.int32)
            cursor[0] = np.int32(0)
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
                            dim_tag,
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
                dim_tag,
            )
        return counts

    return _compile_cached(_run_ser, suffix, nogil=True)


@cache
def _make_fill_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool, parallel: bool
):
    """Return cached radius-fill kernel specialized on compile-time flags."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = order == ORDER_DISTANCE
    fill_ord = ORDER_DISTANCE_UNSORTED if need_pack else order
    suffix = f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}_p{int(parallel)}"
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
            st_lo_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_pack else 1), dtype=np.int64
            )
            st_hi_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_pack else 1), dtype=np.int64
            )
            st_dp_all = np.empty(
                (n_threads, _STACK_STRIDE if need_pack else 1), dtype=np.int32
            )
            kbuf_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
            )
            aux_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
            )
            bbuf_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.uint8
            )
            hist_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
            off_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            if nc <= n_threads:
                for tid in prange(nc):
                    if has_mask and mask[tid] == np.uint8(0):
                        continue
                    sn = s_nodes[tid]
                    sl = s_lvls[tid]
                    ld2 = t_local[tid]
                    slo = st_lo_all[tid]
                    shi = st_hi_all[tid]
                    sdp = st_dp_all[tid]
                    kbuf = kbuf_all[tid]
                    aux = aux_all[tid]
                    bbuf = bbuf_all[tid]
                    hist = hist_all[tid]
                    off = off_all[tid]
                    q0 = (np.int64(tid) * n_q) // nc
                    q1 = ((np.int64(tid) + 1) * n_q) // nc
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
                                fill_ord,
                                dim_tag,
                            )
                            if need_pack and s1 - s0 > 1 and rq >= np.float32(0.0):
                                if write_d2:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        out_d2,
                                        s0,
                                        s0,
                                        s1 - s0,
                                        True,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                                else:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        ld2,
                                        s0,
                                        np.int64(0),
                                        s1 - s0,
                                        False,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                return
            cursor = np.empty(1, dtype=np.int32)
            cursor[0] = np.int32(0)
            for tid in prange(n_threads):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                ld2 = t_local[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                aux = aux_all[tid]
                bbuf = bbuf_all[tid]
                hist = hist_all[tid]
                off = off_all[tid]
                for _ in range(nc):
                    c = _atomic_add_i32(cursor, np.int32(1))
                    if c >= nc:
                        break
                    if has_mask and mask[c] == np.uint8(0):
                        continue
                    q0 = (np.int64(c) * n_q) // nc
                    q1 = ((np.int64(c) + 1) * n_q) // nc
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
                                fill_ord,
                                dim_tag,
                            )
                            if need_pack and s1 - s0 > 1 and rq >= np.float32(0.0):
                                if write_d2:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        out_d2,
                                        s0,
                                        s0,
                                        s1 - s0,
                                        True,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                                else:
                                    _sort_row_dist_fast(
                                        out_ids,
                                        ld2,
                                        s0,
                                        np.int64(0),
                                        s1 - s0,
                                        False,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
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
        slo = np.empty(_SORT_STACK_CAP if need_pack else 1, dtype=np.int64)
        shi = np.empty(_SORT_STACK_CAP if need_pack else 1, dtype=np.int64)
        sdp = np.empty(_STACK_STRIDE if need_pack else 1, dtype=np.int32)
        kbuf = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.int64)
        aux = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.int64)
        bbuf = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.uint8)
        hist = np.empty(96 if need_pack else 1, dtype=np.int32)
        off = np.empty(96 if need_pack else 1, dtype=np.int32)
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
                        fill_ord,
                        dim_tag,
                    )
                    if need_pack and s1 - s0 > 1 and rq >= np.float32(0.0):
                        if write_d2:
                            _sort_row_dist_fast(
                                out_ids,
                                out_d2,
                                s0,
                                s0,
                                s1 - s0,
                                True,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
                        else:
                            _sort_row_dist_fast(
                                out_ids,
                                ld2,
                                s0,
                                np.int64(0),
                                s1 - s0,
                                False,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )

    return _compile_cached(_run_ser, suffix, nogil=True)


@cache
def _make_collect_runner(
    dim_tag: int, is_scalar: bool, order: int, write_d2: bool, parallel: bool
):
    """Return cached 1-pass radius collector specialized on compile-time flags."""
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = order == ORDER_DISTANCE
    fill_ord = ORDER_DISTANCE_UNSORTED if need_pack else order
    ld_cap = _LOCAL_D2_CAP if need_local else 1
    suffix = f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}_p{int(parallel)}"
    if parallel:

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
            st_lo_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_pack else 1), dtype=np.int64
            )
            st_hi_all = np.empty(
                (n_threads, _SORT_STACK_CAP if need_pack else 1), dtype=np.int64
            )
            st_dp_all = np.empty(
                (n_threads, _STACK_STRIDE if need_pack else 1), dtype=np.int32
            )
            kbuf_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
            )
            aux_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.int64
            )
            bbuf_all = np.empty(
                (n_threads, _PACK_SORT_CAP + 64 if need_pack else 1), dtype=np.uint8
            )
            hist_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
            off_all = np.empty((n_threads, 96 if need_pack else 1), dtype=np.int32)
            r32 = np.float32(radii) if is_scalar else np.float32(0.0)
            cursor = np.empty(1, dtype=np.int32)
            cursor[0] = np.int32(0)
            n_workers = n_threads if n_threads < nc else nc
            for tid in prange(n_workers):
                sn = s_nodes[tid]
                sl = s_lvls[tid]
                ld2 = t_local[tid]
                slo = st_lo_all[tid]
                shi = st_hi_all[tid]
                sdp = st_dp_all[tid]
                kbuf = kbuf_all[tid]
                aux = aux_all[tid]
                bbuf = bbuf_all[tid]
                hist = hist_all[tid]
                off = off_all[tid]
                for _ in range(nc):
                    c = _atomic_add_i32(cursor, np.int32(1))
                    if c >= nc:
                        break
                    q0 = (np.int64(c) * n_q) // nc
                    q1 = ((np.int64(c) + 1) * n_q) // nc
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
                            q_start = pos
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
                                fill_ord,
                                dim_tag,
                            )
                            if need_pack and not ovf and found > 1:
                                if write_d2:
                                    _sort_row_dist_fast(
                                        b_ids,
                                        b_d2,
                                        q_start,
                                        q_start,
                                        pos - q_start,
                                        True,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                                else:
                                    _sort_row_dist_fast(
                                        b_ids,
                                        ld2,
                                        q_start,
                                        np.int64(0),
                                        pos - q_start,
                                        False,
                                        kbuf,
                                        aux,
                                        bbuf,
                                        hist,
                                        off,
                                        slo,
                                        shi,
                                        sdp,
                                    )
                            counts[q] = found
                    overflow[c] = np.uint8(1) if ovf else np.uint8(0)
            return overflow

        return _compile_cached(_run_par, suffix, parallel=True)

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
        slo = np.empty(_SORT_STACK_CAP if need_pack else 1, dtype=np.int64)
        shi = np.empty(_SORT_STACK_CAP if need_pack else 1, dtype=np.int64)
        sdp = np.empty(_STACK_STRIDE if need_pack else 1, dtype=np.int32)
        kbuf = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.int64)
        aux = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.int64)
        bbuf = np.empty(_PACK_SORT_CAP + 64 if need_pack else 1, dtype=np.uint8)
        hist = np.empty(96 if need_pack else 1, dtype=np.int32)
        off = np.empty(96 if need_pack else 1, dtype=np.int32)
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
                    q_start = pos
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
                        fill_ord,
                        dim_tag,
                    )
                    if need_pack and not ovf and found > 1:
                        if write_d2:
                            _sort_row_dist_fast(
                                b_ids,
                                b_d2,
                                q_start,
                                q_start,
                                pos - q_start,
                                True,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
                        else:
                            _sort_row_dist_fast(
                                b_ids,
                                ld2,
                                q_start,
                                np.int64(0),
                                pos - q_start,
                                False,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
                    counts[q] = found
            overflow[c] = np.uint8(1) if ovf else np.uint8(0)
        return overflow

    return _compile_cached(_run_ser, suffix, nogil=True)


# Python-facing entry points --------------------------------------------------------


def _parallel_chunks(n_q, n_threads):
    """Return chunk count: 1/thread for small/medium batches (0 atomics), 4x large."""
    if n_q < n_threads * 128:
        return min(n_q, n_threads)
    return min(n_q, n_threads * 4)


def _knn_parallel_cutoff(k_int, m):
    """Return query-count threshold above which parallel k-NN beats serial."""
    if m >= 6:
        return 32 if k_int == 1 else (16 if k_int >= 8 else 24)
    if k_int == 1:
        return 96
    if k_int >= 32:
        return 24
    if k_int >= 8:
        return 36
    return 64


def _radius_parallel_cutoff(m, *, is_rows=False):
    """Return query-count threshold above which parallel radius beats serial."""
    if m >= 6:
        return 16 if is_rows else 24
    return 40 if is_rows else 48


def _dim_key(m):
    """Return compile-time dimension key for ``m <= 8``, or ``0`` for generic."""
    return m if 1 <= m <= 8 else 0


def _cell_min_queries(m):
    """Return query-count threshold above which cell-batched traversal runs."""
    return _CELL_MIN_QUERIES if m <= 3 else _CELL_MIN_QUERIES_HIGH_D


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
    n, m = points.shape
    dk = _dim_key(m)
    k_int = int(k)
    bound_f = float(bound)
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _knn_parallel_cutoff(k_int, m) and n_threads > 1

    if (
        m <= _CELL_MAX_DIM
        and n_q >= _cell_min_queries(m)
        and 1 <= k_int <= _CELL_KNN_MAX_K
        and bound_f == math.inf
        and leaf_depth(n) >= 6
    ):
        tile_size = min(n_q, _CELL_TILE_COUNT)
        runner = _make_cell_knn_runner(dk, k_int == 1, bool(sort))
        return runner(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            k_int,
            n_threads,
            tile_size,
        )

    nc = _parallel_chunks(n_q, n_threads) if parallel else 1
    runner = _make_knn_runner(dk, k_int == 1, bool(sort), parallel)
    return runner(
        queries,
        points,
        ids,
        boxes,
        split_axes,
        split_values,
        k_int,
        bound_f,
        nc,
        n_threads,
    )


@cache
def _make_tiny_rows_runner(dim_tag: int, is_scalar: bool, order: int, write_d2: bool):
    """Return cached fused count+fill kernel for tiny serial batches (``n_q <= 16``).

    Crosses the Numba boundary once and sizes sorting scratch to ``max_row``,
    cutting single-point radius NRT allocations from ~31 down to ~5.
    """
    need_local = not write_d2 and order == ORDER_DISTANCE
    need_pack = order == ORDER_DISTANCE
    fill_ord = ORDER_DISTANCE_UNSORTED if need_pack else order
    suffix = f"d{dim_tag}_s{int(is_scalar)}_o{order}_w{int(write_d2)}"

    def _run_tiny_rows(queries, points, ids, boxes, sa, sv, radii):
        n_q, n, m = queries.shape[0], points.shape[0], points.shape[1]
        ld, bd = leaf_depth(n), bucket_depth(n)
        boxed, buckets = np.int32(2 << ld), np.int32(1 << bd)
        counts = np.empty(n_q, dtype=np.int32)
        offsets = np.empty(n_q + 1, dtype=np.int64)
        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        r32 = np.float32(radii) if is_scalar else np.float32(0.0)
        offsets[0] = np.int64(0)
        acc = np.int64(0)
        max_row = np.int64(0)
        overflow = False
        for q in range(n_q):
            rq = r32 if is_scalar else radii[q]
            c = _count_one(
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
            counts[q] = c
            c64 = np.int64(c)
            if c64 > max_row:
                max_row = c64
            if acc > _OFFSET_MAX - 1 - c64:
                overflow = True
            else:
                acc += c64
            offsets[q + 1] = acc
        if overflow:
            return (
                offsets,
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                counts,
                np.int64(-1),
            )
        out_ids = np.empty(acc, dtype=np.int32)
        out_d2 = (
            np.empty(acc, dtype=np.float32)
            if write_d2
            else np.empty(0, dtype=np.float32)
        )
        if acc == 0:
            return offsets, out_ids, out_d2, counts, acc
        if need_pack:
            ld2 = np.empty(max_row, dtype=np.float32) if need_local else out_d2
            use_radix = max_row > 24 and max_row <= _PACK_SORT_CAP
            use_qsort = max_row > _PACK_SORT_CAP
            pack_cap = max_row if use_radix else np.int64(1)
            slo = np.empty(_SORT_STACK_CAP if use_qsort else 1, dtype=np.int64)
            shi = np.empty(_SORT_STACK_CAP if use_qsort else 1, dtype=np.int64)
            sdp = np.empty(_STACK_STRIDE if use_qsort else 1, dtype=np.int32)
            kbuf = np.empty(pack_cap, dtype=np.int64)
            aux = np.empty(pack_cap, dtype=np.int64)
            bbuf = np.empty(pack_cap, dtype=np.uint8)
            hist = np.empty(96 if use_radix else 1, dtype=np.int32)
            off = np.empty(96 if use_radix else 1, dtype=np.int32)
            for q in range(n_q):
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
                        fill_ord,
                        dim_tag,
                    )
                    if s1 - s0 > 1 and rq >= np.float32(0.0):
                        if write_d2:
                            _sort_row_dist_fast(
                                out_ids,
                                out_d2,
                                s0,
                                s0,
                                s1 - s0,
                                True,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
                        else:
                            _sort_row_dist_fast(
                                out_ids,
                                ld2,
                                s0,
                                np.int64(0),
                                s1 - s0,
                                False,
                                kbuf,
                                aux,
                                bbuf,
                                hist,
                                off,
                                slo,
                                shi,
                                sdp,
                            )
        else:
            for q in range(n_q):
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
                        out_d2,
                        out_ids,
                        out_d2,
                        write_d2,
                        fill_ord,
                        dim_tag,
                    )
        return offsets, out_ids, out_d2, counts, acc

    return _compile_cached(_run_tiny_rows, suffix, nogil=True)


def radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii):
    """Run radius match counting on CPU and return int32 ``counts``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    n, m = points.shape
    dk = _dim_key(m)
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _radius_parallel_cutoff(m, is_rows=False) and n_threads > 1
    is_scalar = isinstance(radii, float)

    if m <= _CELL_MAX_DIM and n_q >= _cell_min_queries(m) and leaf_depth(n) >= 6:
        tile_size = min(n_q, _CELL_TILE_COUNT)
        runner = _make_cell_count_runner(dk, is_scalar)
        return runner(
            queries,
            points,
            boxes,
            split_axes,
            split_values,
            radii,
            n_threads,
            tile_size,
        )

    nc = _parallel_chunks(n_q, n_threads) if parallel else 1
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

    For batches above :func:`_cell_min_queries` (``m <= 128``), uses 2-pass
    L2-local cell-batched count + SIMD leaf fill for both maximum throughput
    and exact ``1.0x`` output RSS. For very high dimensions (``m > 128``) or
    smaller batches, uses the sample-sized 1-pass in-place compaction path.
    """
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            (np.empty(0, dtype=np.float32) if distances else None),
            np.empty(0, dtype=np.int32),
        )
    n, m = points.shape
    dk = _dim_key(m)
    n_threads = max(int(get_num_threads()), 1)
    parallel = n_q >= _radius_parallel_cutoff(m, is_rows=True) and n_threads > 1
    code = _order_code(order)
    wd2 = bool(distances)
    is_scalar = isinstance(radii, float)

    # Cell-batched path for all dimensions m <= 128
    if m <= _CELL_MAX_DIM and n_q >= _cell_min_queries(m) and leaf_depth(n) >= 6:
        # For non-2D/3D (where tree traversal dominates), try tiled 1-pass
        # cell-batched collection so we walk the high-D tree once instead of twice.
        if dk not in (2, 3):
            step = max(1, n_q // 128)
            sample_q = np.ascontiguousarray(queries[::step])
            sample_r = radii if is_scalar else np.ascontiguousarray(radii[::step])
            cnt_ser = _make_count_runner(dk, is_scalar, False)
            sample_cnt = cnt_ser(
                sample_q, points, boxes, split_axes, split_values, sample_r, 1, 1
            )
            mean_hits = float(sample_cnt.sum()) / float(sample_cnt.shape[0])
            max_est = _ONEPASS_MAX_ESTIMATE // 2 if wd2 else _ONEPASS_MAX_ESTIMATE
            if mean_hits <= 256.0 and mean_hits * n_q <= max_est:
                tile_edge_cap = _CELL_1PASS_TILE_EDGES // (2 if wd2 else 1)
                est_tile = int(tile_edge_cap / max(mean_hits, 1.0))
                tile_size = min(n_q, max(65_536, min(262_144, est_tile)))
                out_cap = max(4096, int(mean_hits * n_q * 1.15 + 4.0 * n_q))
                out_ids = np.empty(out_cap, dtype=np.int32)
                out_d2 = np.empty(out_cap, dtype=np.float32) if wd2 else _EMPTY_F32_1D
                t_cap = max(
                    4096,
                    int((tile_size / n_threads) * max(mean_hits * 1.8 + 16.0, 32.0)),
                )
                t_buf_ids = np.empty((n_threads, t_cap), dtype=np.int32)
                t_buf_d2 = (
                    np.empty((n_threads, t_cap), dtype=np.float32)
                    if wd2
                    else _EMPTY_F32_2D
                )
                q_tid = np.empty(tile_size, dtype=np.int16)
                q_off = np.empty(tile_size, dtype=np.int64)
                counts = np.zeros(n_q, dtype=np.int32)
                offsets = np.zeros(n_q + 1, dtype=np.int64)
                overflow_q = np.zeros(n_q, dtype=np.uint8)
                collector = _make_cell_collect_tile_runner(dk, is_scalar, code, wd2)
                total = 0
                for tile_start in range(0, n_q, tile_size):
                    t_len = min(tile_size, n_q - tile_start)
                    collector(
                        queries,
                        points,
                        ids,
                        boxes,
                        split_axes,
                        split_values,
                        radii,
                        tile_start,
                        t_len,
                        counts,
                        q_tid,
                        q_off,
                        overflow_q,
                        t_buf_ids,
                        t_buf_d2,
                        n_threads,
                    )
                    new_total = int(
                        _prefix_sum_tile_offsets(
                            counts, offsets, tile_start, t_len, total
                        )
                    )
                    if new_total < 0:
                        msg = (
                            f"radius search returned more than "
                            f"{_OFFSET_MAX - 1} matches"
                        )
                        raise OverflowError(msg)
                    if new_total > out_ids.shape[0]:
                        new_cap = max(new_total, int(out_ids.shape[0] * 1.5) + 4096)
                        grown_ids = np.empty(new_cap, dtype=np.int32)
                        if total > 0:
                            grown_ids[:total] = out_ids[:total]
                        out_ids = grown_ids
                        if wd2:
                            grown_d2 = np.empty(new_cap, dtype=np.float32)
                            if total > 0:
                                grown_d2[:total] = out_d2[:total]
                            out_d2 = grown_d2
                    if new_total > total:
                        _copy_tile_collected_par(
                            tile_start,
                            t_len,
                            counts,
                            offsets,
                            q_tid,
                            q_off,
                            t_buf_ids,
                            t_buf_d2,
                            out_ids,
                            out_d2,
                            wd2,
                        )
                    total = new_total
                del t_buf_ids, t_buf_d2, q_tid, q_off
                out_ids.resize(total, refcheck=False)
                if wd2:
                    out_d2.resize(total, refcheck=False)
                if total > 0 and _any_overflow(overflow_q):
                    max_row = (
                        int(_max_row_len(offsets))
                        if (not wd2 and code == ORDER_DISTANCE)
                        else 1
                    )
                    refiller = _make_cell_overflow_refill_runner(
                        dk, is_scalar, code, wd2
                    )
                    refiller(
                        queries,
                        points,
                        ids,
                        boxes,
                        split_axes,
                        split_values,
                        radii,
                        offsets,
                        overflow_q,
                        out_ids,
                        out_d2,
                        n_threads,
                        max_row,
                    )
                return offsets, out_ids, (out_d2 if wd2 else None), counts

        # 2-pass L2-local cell-batched path (2D/3D and dense high-D exact 1.0x RSS)
        tile_cnt = min(n_q, _CELL_TILE_FILL)
        cnt_runner = _make_cell_count_runner(dk, is_scalar)
        counts = cnt_runner(
            queries, points, boxes, split_axes, split_values, radii, n_threads, tile_cnt
        )
        offsets, total = _prefix_sum_offsets(counts)
        if total < 0:
            msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
            raise OverflowError(msg)
        total_int = int(total)
        out_ids = np.empty(total_int, dtype=np.int32)
        out_d2 = np.empty(total_int, dtype=np.float32) if wd2 else _EMPTY_F32_1D
        if total_int > 0:
            tile_fill = min(
                n_q, _CELL_TILE_FILL if total_int >= 4 * n_q else _CELL_TILE_COUNT
            )
            max_row = (
                int(_max_row_len(offsets))
                if (not wd2 and code == ORDER_DISTANCE)
                else 1
            )
            fill_runner = _make_cell_fill_runner(dk, is_scalar, code, wd2)
            fill_runner(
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
                n_threads,
                tile_fill,
                max_row,
            )
        return offsets, out_ids, (out_d2 if wd2 else None), counts

    # 1-pass sample-sized path for generic high dimensions or serial batches
    if (dk == 0 or not parallel) and n_q >= _ONEPASS_MIN_QUERIES and n > 0:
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

    # Fused 1-call path for tiny serial batches (avoids 3 Numba crossings)
    if not parallel and n_q <= 16:
        tiny_runner = _make_tiny_rows_runner(dk, is_scalar, code, wd2)
        offsets, out_ids, out_d2, counts, total = tiny_runner(
            queries, points, ids, boxes, split_axes, split_values, radii
        )
        if int(total) < 0:
            msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
            raise OverflowError(msg)
        return offsets, out_ids, (out_d2 if wd2 else None), counts

    # Two-pass fallback for small batches or very dense generic-dim outputs
    counts = radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii)
    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
        raise OverflowError(msg)
    total_int = int(total)
    out_ids = np.empty(total_int, dtype=np.int32)
    out_d2 = np.empty(total_int, dtype=np.float32) if wd2 else _EMPTY_F32_1D
    if total_int > 0:
        nc = _parallel_chunks(n_q, n_threads) if parallel else 1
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


# Out-of-line module-level range workers for lean @njit compilation -----------------


@njit
def _njit_closest_range_d3(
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
    bd,
    bound,
    sn,
    sd,
    out_dist,
    out_idx,
    out_cnt,
):
    """Run 3D ``k=1`` search on queries ``[q0, q1)`` out-of-line from ``prange``."""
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
            bd,
            bound,
            sn,
            sd,
            out_dist,
            out_idx,
            out_cnt,
            3,
        )


@njit
def _njit_closest_range_d0(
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
    bd,
    bound,
    sn,
    sd,
    out_dist,
    out_idx,
    out_cnt,
):
    """Run generic ``k=1`` search on queries ``[q0, q1)`` (shared parallel/serial)."""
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
            bd,
            bound,
            sn,
            sd,
            out_dist,
            out_idx,
            out_cnt,
            0,
        )


@njit
def _njit_knn_range_d3(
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
):
    """Run 3D general ``k``-NN on queries ``[q0, q1)`` out-of-line from ``prange``."""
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


@njit
def _njit_knn_range_d0(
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
):
    """Run generic ``k``-NN on queries ``[q0, q1)`` (shared parallel/serial)."""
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


@njit
def _njit_count_s_range_d3(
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
    bd,
    ld,
    r32,
    sn,
    sl,
    counts,
):
    """Run 3D scalar-radius counts on ``[q0, q1)`` out-of-line from ``prange``."""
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
            bd,
            ld,
            r32,
            sn,
            sl,
            3,
        )


@njit
def _njit_count_s_range_d0(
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
    bd,
    ld,
    r32,
    sn,
    sl,
    counts,
):
    """Run generic scalar-radius counts on ``[q0, q1)`` (shared parallel/serial)."""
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
            bd,
            ld,
            r32,
            sn,
            sl,
            0,
        )


@njit
def _njit_count_a_range_d3(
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
    bd,
    ld,
    radii,
    sn,
    sl,
    counts,
):
    """Run 3D array-radius counts on ``[q0, q1)`` out-of-line from ``prange``."""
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
            bd,
            ld,
            radii[q],
            sn,
            sl,
            3,
        )


@njit
def _njit_count_a_range_d0(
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
    bd,
    ld,
    radii,
    sn,
    sl,
    counts,
):
    """Run generic array-radius counts on ``[q0, q1)`` (shared parallel/serial)."""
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
            bd,
            ld,
            radii[q],
            sn,
            sl,
            0,
        )


# Lean nopython @njit factories (zero-objmode support for cpuKDTree in @njit) -------


@cache
def njit_knn_kernel(k_mode: int):
    """Return cached nopython k-NN kernel specialized on ``k_mode``.

    ``k_mode`` is ``1`` for compile-time ``k == 1``, ``2`` for ``k > 1``, or
    ``0`` for dynamic runtime ``k``. Captures only plain scalar booleans so
    Numba's dead-branch pruning removes unused paths before type inference and
    preserves 100% warm disk-cache hit rates.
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
            if m == 3:
                for c in prange(nc):
                    q0 = (c * n_q) // nc
                    q1 = ((c + 1) * n_q) // nc
                    if is_k1:
                        _njit_closest_range_d3(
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
                            bd,
                            bound,
                            s_nodes[c],
                            s_dists[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    elif is_kgt1:
                        _njit_knn_range_d3(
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
                            bd,
                            k,
                            bound,
                            sort_rows,
                            s_nodes[c],
                            s_dists[c],
                            t_keys[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    elif k == 1:
                        _njit_closest_range_d3(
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
                            bd,
                            bound,
                            s_nodes[c],
                            s_dists[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    else:
                        _njit_knn_range_d3(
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
                            bd,
                            k,
                            bound,
                            sort_rows,
                            s_nodes[c],
                            s_dists[c],
                            t_keys[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
            else:
                for c in prange(nc):
                    q0 = (c * n_q) // nc
                    q1 = ((c + 1) * n_q) // nc
                    if is_k1:
                        _njit_closest_range_d0(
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
                            bd,
                            bound,
                            s_nodes[c],
                            s_dists[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    elif is_kgt1:
                        _njit_knn_range_d0(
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
                            bd,
                            k,
                            bound,
                            sort_rows,
                            s_nodes[c],
                            s_dists[c],
                            t_keys[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    elif k == 1:
                        _njit_closest_range_d0(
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
                            bd,
                            bound,
                            s_nodes[c],
                            s_dists[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
                    else:
                        _njit_knn_range_d0(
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
                            bd,
                            k,
                            bound,
                            sort_rows,
                            s_nodes[c],
                            s_dists[c],
                            t_keys[c],
                            out_dist,
                            out_idx,
                            out_cnt,
                        )
            return out_dist, out_idx, out_cnt

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sd = np.empty(_STACK_DEPTH, dtype=np.float32)
        if is_k1:
            _njit_closest_range_d0(
                0,
                n_q,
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
                bd,
                bound,
                sn,
                sd,
                out_dist,
                out_idx,
                out_cnt,
            )
        elif is_kgt1:
            tk = np.empty(k, dtype=np.int64)
            _njit_knn_range_d0(
                0,
                n_q,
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
        elif k == 1:
            _njit_closest_range_d0(
                0,
                n_q,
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
                bd,
                bound,
                sn,
                sd,
                out_dist,
                out_idx,
                out_cnt,
            )
        else:
            tk = np.empty(k, dtype=np.int64)
            _njit_knn_range_d0(
                0,
                n_q,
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
            if m == 3:
                for c in prange(nc):
                    q0 = (c * n_q) // nc
                    q1 = ((c + 1) * n_q) // nc
                    if is_scalar:
                        _njit_count_s_range_d3(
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
                            bd,
                            ld,
                            r32,
                            s_nodes[c],
                            s_lvls[c],
                            counts,
                        )
                    else:
                        _njit_count_a_range_d3(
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
                            bd,
                            ld,
                            radii,
                            s_nodes[c],
                            s_lvls[c],
                            counts,
                        )
            else:
                for c in prange(nc):
                    q0 = (c * n_q) // nc
                    q1 = ((c + 1) * n_q) // nc
                    if is_scalar:
                        _njit_count_s_range_d0(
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
                            bd,
                            ld,
                            r32,
                            s_nodes[c],
                            s_lvls[c],
                            counts,
                        )
                    else:
                        _njit_count_a_range_d0(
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
                            bd,
                            ld,
                            radii,
                            s_nodes[c],
                            s_lvls[c],
                            counts,
                        )
            return counts

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        if is_scalar:
            _njit_count_s_range_d0(
                0,
                n_q,
                queries,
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
                r32,
                sn,
                sl,
                counts,
            )
        else:
            _njit_count_a_range_d0(
                0,
                n_q,
                queries,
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
                radii,
                sn,
                sl,
                counts,
            )
        return counts

    return _compile_cached(_counts, f"s{int(is_scalar)}", parallel=True)


@cache
def njit_radius_fill_kernel(is_scalar: bool, order_code: int, write_d2: bool):
    """Return cached nopython radius-fill kernel specialized on sort & distance.

    When ``order_code >= 0``, dead sort routines and unused distance paths are
    pruned at compile time; ``order_code == -1`` falls back to runtime ``order``.
    """
    use_const_order = order_code >= 0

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
        need_local = (
            (not write_d2 and order_code == ORDER_DISTANCE)
            if use_const_order
            else (not write_d2 and order_dyn == ORDER_DISTANCE)
        )
        max_row = _max_row_len(offsets) if need_local else np.int64(1)
        if n_q >= _SERIAL_MAX_QUERIES:
            nc = n_q if n_q < _NJIT_MAX_CHUNKS else _NJIT_MAX_CHUNKS
            s_nodes = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            s_lvls = np.empty((nc, _STACK_STRIDE), dtype=np.int32)
            t_local = np.empty((nc, max_row + _F32_PAD), dtype=np.float32)
            if m == 3:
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
                            rq = r32 if is_scalar else radii[q]
                            if use_const_order:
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
                                    order_code,
                                    3,
                                )
                            else:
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
                                    order_dyn,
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
                            rq = r32 if is_scalar else radii[q]
                            if use_const_order:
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
                                    order_code,
                                    0,
                                )
                            else:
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
                                    order_dyn,
                                    0,
                                )
            return offsets, out_ids, out_d2

        sn = np.empty(_STACK_DEPTH, dtype=np.int32)
        sl = np.empty(_STACK_DEPTH, dtype=np.int32)
        ld2 = np.empty(max_row, dtype=np.float32)
        for q in range(n_q):
            s0 = offsets[q]
            s1 = offsets[q + 1]
            if s0 < s1:
                rq = r32 if is_scalar else radii[q]
                if use_const_order:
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
                        order_code,
                        0,
                    )
                else:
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
                        order_dyn,
                        0,
                    )
        return offsets, out_ids, out_d2

    tag = "dyn" if order_code < 0 else str(order_code)
    return _compile_cached(
        _fill, f"s{int(is_scalar)}_o{tag}_w{int(write_d2)}", parallel=True
    )


__all__ = [
    "ORDER_DISTANCE",
    "ORDER_INDEX",
    "ORDER_NONE",
    "njit_knn_kernel",
    "njit_radius_counts_kernel",
    "njit_radius_fill_kernel",
    "query_cpu",
    "radius_counts_cpu",
    "radius_rows_cpu",
]
