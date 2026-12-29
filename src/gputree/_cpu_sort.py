"""Zero-allocation CPU key packing, k-NN heaps, and unified row sorting.

All routines in this module are internal-only uncached ``@njit`` helpers
invoked inside cached parallel search kernels. A single dtype-polymorphic
1-D introsort/heapsort serves both ``int32`` index rows and packed ``int64``
``(distance, index)`` or ``(index, distance)`` key buffers, with a zero-alloc
in-place pair heapsort fallback for rows exceeding ``_PACK_SORT_CAP``.
"""

import numpy as np
from numba import njit

from ._cpu_build import _f32_bits, _u32_to_f32

__all__ = [
    "ORDER_DISTANCE",
    "ORDER_INDEX",
    "ORDER_NONE",
    "_PACK_SORT_CAP",
    "_SORT_STACK_CAP",
    "_decode_row",
    "_decode_squared",
    "_encode_key",
    "_heapsort_1d",
    "_heapsort_i64",
    "_introsort_1d",
    "_sift_down_i64",
    "_sort_row",
]

ORDER_NONE = 0
ORDER_INDEX = 1
ORDER_DISTANCE = 2

_SORT_STACK_CAP = 64
_PACK_SORT_CAP = 4096
_INSERTION_CUTOFF = 24
_INTRO_DEPTH_LIMIT = 32


# Packed (float32 squared distance, int32 row) keys & k-NN max-heap ----------------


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
def _sift_down_i64(keys, off, size, key):
    """Place ``key`` at the root of a max-heap ``keys[off : off + size]``."""
    slot = np.int64(0)
    child = (slot << np.int64(1)) + np.int64(1)
    while child < size:
        child_key = keys[off + child]
        right = child + np.int64(1)
        if right < size:
            right_key = keys[off + right]
            if right_key > child_key:
                child = right
                child_key = right_key
        if child_key <= key:
            break
        keys[off + slot] = child_key
        slot = child
        child = (slot << np.int64(1)) + np.int64(1)
    keys[off + slot] = key


@njit(inline="always")
def _heapsort_i64(keys, off, k):
    """Sort max-heap ``keys[off : off + k]`` in ascending order."""
    for end in range(k - 1, 0, -1):
        largest = keys[off]
        _sift_down_i64(keys, off, np.int64(end), keys[off + end])
        keys[off + end] = largest


# Polymorphic 1-D zero-allocation introsort / heapsort (int32 & int64) -------------


@njit
def _heapsort_1d(arr, start, stop):
    """Sort ``arr[start:stop]`` ascending in place via heapsort (``O(n log n)``)."""
    length = stop - start
    for root in range((length >> 1) - 1, -1, -1):
        slot = root
        val = arr[start + slot]
        child = (slot << 1) + 1
        while child < length:
            cval = arr[start + child]
            if child + 1 < length and arr[start + child + 1] > cval:
                child += 1
                cval = arr[start + child]
            if cval <= val:
                break
            arr[start + slot] = cval
            slot = child
            child = (slot << 1) + 1
        arr[start + slot] = val
    for end in range(length - 1, 0, -1):
        val = arr[start + end]
        arr[start + end] = arr[start]
        slot = 0
        child = 1
        while child < end:
            cval = arr[start + child]
            if child + 1 < end and arr[start + child + 1] > cval:
                child += 1
                cval = arr[start + child]
            if cval <= val:
                break
            arr[start + slot] = cval
            slot = child
            child = (slot << 1) + 1
        arr[start + slot] = val


@njit(inline="always")
def _introsort_1d(arr, start, stop, st_lo, st_hi, st_dp):
    """Zero-allocation iterative introsort of 1-D ``arr[start:stop]`` ascending."""
    length = stop - start
    if length <= 1:
        return
    if length <= _INSERTION_CUTOFF:
        for i in range(start + 1, stop):
            val = arr[i]
            j = i - 1
            while j >= start and arr[j] > val:
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = val
        return

    st_lo[0] = np.int64(start)
    st_hi[0] = np.int64(stop)
    st_dp[0] = np.int32(_INTRO_DEPTH_LIMIT)
    sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]
        hi = st_hi[sp]
        dp = st_dp[sp]
        ln = hi - lo
        if ln <= _INSERTION_CUTOFF:
            for i in range(lo + 1, hi):
                val = arr[i]
                j = i - 1
                while j >= lo and arr[j] > val:
                    arr[j + 1] = arr[j]
                    j -= 1
                arr[j + 1] = val
            continue
        if dp <= 0:
            _heapsort_1d(arr, lo, hi)
            continue

        mid = lo + (ln >> 1)
        last = hi - 1
        if arr[lo] > arr[mid]:
            arr[lo], arr[mid] = arr[mid], arr[lo]
        if arr[mid] > arr[last]:
            arr[mid], arr[last] = arr[last], arr[mid]
            if arr[lo] > arr[mid]:
                arr[lo], arr[mid] = arr[mid], arr[lo]
        pivot = arr[mid]
        p1 = last - 1
        arr[mid], arr[p1] = arr[p1], arr[mid]

        i = lo
        j = p1
        for _ in range(ln + 2):
            i += 1
            while i < p1 and arr[i] < pivot:
                i += 1
            j -= 1
            while j > lo and arr[j] > pivot:
                j -= 1
            if i >= j:
                break
            arr[i], arr[j] = arr[j], arr[i]
        arr[p1], arr[i] = arr[i], arr[p1]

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


# Zero-allocation paired fallback & unified row sort dispatcher --------------------


@njit(inline="always")
def _pair_gt(d_a, i_a, d_b, i_b, by_distance):
    """Return True iff pair ``(d_a, i_a)`` orders strictly after ``(d_b, i_b)``."""
    if by_distance:
        return d_a > d_b or (d_a == d_b and i_a > i_b)
    return i_a > i_b or (i_a == i_b and d_a > d_b)


@njit
def _heapsort_pairs(out_ids, d2_arr, start, d2_off, n_row, by_distance):
    """In-place zero-alloc heapsort of ``(out_ids, d2_arr)`` for rows > 4,096."""
    for root in range((n_row >> 1) - 1, -1, -1):
        slot = root
        vd = d2_arr[d2_off + slot]
        vi = out_ids[start + slot]
        child = (slot << 1) + 1
        while child < n_row:
            cd = d2_arr[d2_off + child]
            ci = out_ids[start + child]
            if child + 1 < n_row:
                rd = d2_arr[d2_off + child + 1]
                ri = out_ids[start + child + 1]
                if _pair_gt(rd, ri, cd, ci, by_distance):
                    child += 1
                    cd = rd
                    ci = ri
            if not _pair_gt(cd, ci, vd, vi, by_distance):
                break
            d2_arr[d2_off + slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        d2_arr[d2_off + slot] = vd
        out_ids[start + slot] = vi

    for end in range(n_row - 1, 0, -1):
        ld = d2_arr[d2_off]
        li = out_ids[start]
        vd = d2_arr[d2_off + end]
        vi = out_ids[start + end]
        d2_arr[d2_off + end] = ld
        out_ids[start + end] = li
        slot = 0
        child = 1
        while child < end:
            cd = d2_arr[d2_off + child]
            ci = out_ids[start + child]
            if child + 1 < end:
                rd = d2_arr[d2_off + child + 1]
                ri = out_ids[start + child + 1]
                if _pair_gt(rd, ri, cd, ci, by_distance):
                    child += 1
                    cd = rd
                    ci = ri
            if not _pair_gt(cd, ci, vd, vi, by_distance):
                break
            d2_arr[d2_off + slot] = cd
            out_ids[start + slot] = ci
            slot = child
            child = (slot << 1) + 1
        d2_arr[d2_off + slot] = vd
        out_ids[start + slot] = vi


@njit(inline="always")
def _sort_row(
    out_ids,
    d2_arr,
    start,
    d2_off,
    n_row,
    order,
    write_d2,
    kbuf,
    st_lo,
    st_hi,
    st_dp,
):
    """Sort one radius output row in place using hoisted thread-local scratch.

    Handles all order / distance combinations through one polymorphic 1-D
    introsort (direct ``int32`` for index-only rows, packed ``int64`` keys for
    paired rows up to ``_PACK_SORT_CAP``, and zero-alloc pair heapsort above).
    """
    if n_row <= 1 or order == ORDER_NONE:
        return
    if order == ORDER_INDEX and not write_d2:
        _introsort_1d(out_ids, start, start + n_row, st_lo, st_hi, st_dp)
        return
    if n_row > _PACK_SORT_CAP:
        _heapsort_pairs(out_ids, d2_arr, start, d2_off, n_row, order == ORDER_DISTANCE)
        return

    if order == ORDER_DISTANCE:
        for i in range(n_row):
            db = np.int64(_f32_bits(d2_arr[d2_off + i]))
            ib = np.int64(np.uint32(out_ids[start + i]))
            kbuf[i] = (db << np.int64(32)) | ib
        _introsort_1d(kbuf, np.int64(0), np.int64(n_row), st_lo, st_hi, st_dp)
        if write_d2:
            for i in range(n_row):
                key = kbuf[i]
                out_ids[start + i] = np.int32(key & np.int64(0xFFFFFFFF))
                d2_arr[d2_off + i] = _u32_to_f32(np.uint32(key >> np.int64(32)))
        else:
            for i in range(n_row):
                out_ids[start + i] = np.int32(kbuf[i] & np.int64(0xFFFFFFFF))
        return

    for i in range(n_row):
        ib = np.int64(np.uint32(out_ids[start + i]))
        db = np.int64(_f32_bits(d2_arr[d2_off + i]))
        kbuf[i] = (ib << np.int64(32)) | db
    _introsort_1d(kbuf, np.int64(0), np.int64(n_row), st_lo, st_hi, st_dp)
    for i in range(n_row):
        key = kbuf[i]
        out_ids[start + i] = np.int32(key >> np.int64(32))
        d2_arr[d2_off + i] = _u32_to_f32(np.uint32(key & np.int64(0xFFFFFFFF)))
