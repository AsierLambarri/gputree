"""Radius results: sorting CSR rows on the GPU.

Two sorting paths cover every ordered radius search without adding sort
overhead to the traversal kernels:

* :func:`sort_indices` sorts CSR rows of ``int32`` original indices **in place**
  (used whenever ``order == "index"`` and no distances are requested), avoiding
  the ``int64`` key buffer completely and doubling shared-memory row capacity.
* :func:`sort_keys` sorts ``int64`` packed ``(index, squared_distance)`` keys
  and unpacks them into ``indices`` and optional ``distances`` (used for
  ``order == "distance"`` or ``order == "index"`` with ``distances``).

Both paths use the same three-tier bitonic network:

* Up to 64 entries: one warp sorts in registers via warp shuffles.
* Up to 512 (``int32``) or 256 (``int64``) entries: one warp sorts in shared
  memory (8 KB per block).
* Longer rows: appended to a worklist and sorted by a fixed grid of blocks in
  shared memory up to 8,192 (``int32``) or 4,096 (``int64``) entries, or in
  place in global memory beyond.
"""

from functools import cache

import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import libdevice
from numba_cuda_mlir.types import int32, int64, uint32

from ._device import (
    as_numba,
    context_key,
    current_device_id,
    empty,
    release_after,
)
from ._launch import launch, launch_kernel
from ._primitives import zeros
from ._search import no_distances
from ._stack_search import MAX_OFFSETS
from ._warp_search import FULL_MASK, WARP, _warp_compare, _warp_merge_64, _warp_sort_32

KEY = np.dtype(np.int64)
"""The type of the keys that key-sorted radius fills write, one per match."""

LARGEST = 0x7FFFFFFFFFFFFFFF
"""Sentinel key above every real int64 key, used to pad warp register sorts."""

LARGEST_I32 = 0x7FFFFFFF
"""Sentinel index above every real int32 index, used to pad warp register sorts."""

REGISTER_ROW = 2 * WARP
"""Longest row sorted in the registers of one warp."""

WARP_ROW = 256
"""Longest int64 row sorted by one warp in shared memory."""

WARP_ROW_I32 = 512
"""Longest int32 row sorted by one warp in shared memory (8 KB per block)."""

WARPS_PER_BLOCK = 4
"""Warps per block of the warp sort kernels (8 KB shared memory per block)."""

WARP_BLOCK = WARPS_PER_BLOCK * WARP
"""Threads per block of the warp sort kernels."""

BLOCK_ROW = 4096
"""Longest int64 row sorted by one block in shared memory (32 KB)."""

BLOCK_ROW_I32 = 8192
"""Longest int32 row sorted by one block in shared memory (32 KB)."""

BLOCK_THREADS = 256
"""Threads per block of the long-row sort kernels."""

BLOCKS_PER_MULTIPROCESSOR = 4
"""Blocks of the long-row kernels per multiprocessor."""


# Module-level bitonic sort helpers (zero closure dispatchers -> 100% cache hit) ----


@cuda.jit(device=True, inline=True)
def _compare_exchange(values, length, half, mirrored, first, step, comparators):
    """Run one bitonic compare-exchange pass over a shared or global array."""
    mask = uint32(half - uint32(1))
    comparator = first
    while comparator < comparators:
        low = uint32(comparator & mask)
        item = uint32((uint32(comparator - low) << uint32(1)) | low)
        partner = uint32(item ^ mirrored)
        if partner < length:
            vp = values[partner]
            vi = values[item]
            if vp < vi:
                values[item] = vp
                values[partner] = vi
        comparator = uint32(comparator + step)


@cuda.jit(device=True, inline=True)
def _compare_exchange_padded(values, half, mirrored, first, step, comparators):
    """Run one padded bitonic compare-exchange pass on a power-of-two tile."""
    mask = uint32(half - uint32(1))
    comparator = first
    while comparator < comparators:
        low = uint32(comparator & mask)
        item = uint32((uint32(comparator - low) << uint32(1)) | low)
        partner = uint32(item ^ mirrored)
        vp = values[partner]
        vi = values[item]
        if vp < vi:
            values[item] = vp
            values[partner] = vi
        comparator = uint32(comparator + step)


@cuda.jit(device=True, inline=True)
def _sort_by_block(values, length, first, step):
    """Sort ``values[:length]`` ascending with one block (syncthreads barriers)."""
    if length <= int32(1) or step <= int32(0):
        return
    ulength = uint32(length)
    ufirst = uint32(first)
    ustep = uint32(step)
    padded = uint32(1)
    while padded < ulength and padded < uint32(0x80000000):
        padded = uint32(padded << uint32(1))
    comparators = uint32(padded >> uint32(1))
    stage_half = uint32(1)
    while stage_half <= comparators:
        half = stage_half
        mirrored = uint32(uint32(stage_half << uint32(1)) - uint32(1))
        _compare_exchange(values, ulength, half, mirrored, ufirst, ustep, comparators)
        cuda.syncthreads()
        half = uint32(half >> uint32(1))
        while half > uint32(0):
            _compare_exchange(values, ulength, half, half, ufirst, ustep, comparators)
            cuda.syncthreads()
            half = uint32(half >> uint32(1))
        stage_half = uint32(stage_half << uint32(1))


@cuda.jit(device=True, inline=True)
def _warp_compare_i32(val, lane, mirrored, half):
    """One 32-bit bitonic compare-exchange between ``lane`` and ``lane ^ mirrored``."""
    other = cuda.shfl_xor_sync(FULL_MASK, val, int32(mirrored))
    return cuda.selp((other < val) == ((lane & int32(half)) == int32(0)), other, val)


@cuda.jit(device=True, inline=True)
def _warp_bitonic_merge_32_i32(val, lane):
    """Finish a 32-lane ascending int32 bitonic merge (half = 16, 8, 4, 2, 1)."""
    val = _warp_compare_i32(val, lane, 16, 16)
    val = _warp_compare_i32(val, lane, 8, 8)
    val = _warp_compare_i32(val, lane, 4, 4)
    val = _warp_compare_i32(val, lane, 2, 2)
    return _warp_compare_i32(val, lane, 1, 1)


@cuda.jit(device=True, inline=True)
def _warp_bitonic_merge_32(key, lane):
    """Finish a 32-lane ascending int64 bitonic merge (half = 16, 8, 4, 2, 1)."""
    key = _warp_compare(key, lane, 16, 16)
    key = _warp_compare(key, lane, 8, 8)
    key = _warp_compare(key, lane, 4, 4)
    key = _warp_compare(key, lane, 2, 2)
    return _warp_compare(key, lane, 1, 1)


@cuda.jit(device=True, inline=True)
def _warp_sort_32_i32(val, lane):
    """Sort 32 int32 values ascending across the lanes of a warp."""
    val = _warp_compare_i32(val, lane, 1, 1)
    val = _warp_compare_i32(val, lane, 3, 2)
    val = _warp_compare_i32(val, lane, 1, 1)
    val = _warp_compare_i32(val, lane, 7, 4)
    val = _warp_compare_i32(val, lane, 2, 2)
    val = _warp_compare_i32(val, lane, 1, 1)
    val = _warp_compare_i32(val, lane, 15, 8)
    val = _warp_compare_i32(val, lane, 4, 4)
    val = _warp_compare_i32(val, lane, 2, 2)
    val = _warp_compare_i32(val, lane, 1, 1)
    val = _warp_compare_i32(val, lane, 31, 16)
    val = _warp_compare_i32(val, lane, 8, 8)
    val = _warp_compare_i32(val, lane, 4, 4)
    val = _warp_compare_i32(val, lane, 2, 2)
    return _warp_compare_i32(val, lane, 1, 1)


@cuda.jit(device=True, inline=True)
def _warp_merge_64_i32(first, second, lane):
    """Merge two sorted ascending 32-lane int32 sequences into ``(lower, upper)``."""
    first_rev = cuda.shfl_xor_sync(FULL_MASK, first, int32(WARP - 1))
    second_rev = cuda.shfl_xor_sync(FULL_MASK, second, int32(WARP - 1))
    lower = cuda.selp(first < second_rev, first, second_rev)
    upper = cuda.selp(first_rev > second, first_rev, second)
    lower = _warp_compare_i32(lower, lane, 16, 16)
    upper = _warp_compare_i32(upper, lane, 16, 16)
    lower = _warp_compare_i32(lower, lane, 8, 8)
    upper = _warp_compare_i32(upper, lane, 8, 8)
    lower = _warp_compare_i32(lower, lane, 4, 4)
    upper = _warp_compare_i32(upper, lane, 4, 4)
    lower = _warp_compare_i32(lower, lane, 2, 2)
    upper = _warp_compare_i32(upper, lane, 2, 2)
    lower = _warp_compare_i32(lower, lane, 1, 1)
    upper = _warp_compare_i32(upper, lane, 1, 1)
    return lower, upper


_sort_lanes = _warp_sort_32
_merge_lanes = _warp_merge_64


# In-place int32 index sort kernels -------------------------------------------------


@cuda.jit(cache=True, lto=True)
def _sort_short_indices(offsets, indices, long_count, long_rows):
    """Sort int32 CSR rows of up to :data:`WARP_ROW_I32` entries in place."""
    tiles = cuda.shared.array((WARPS_PER_BLOCK, WARP_ROW_I32), int32)
    n_rows = int64(offsets.size) - 1
    if n_rows <= 0:
        return
    total = offsets[n_rows]
    if total < 0 or total > indices.size or total >= int64(MAX_OFFSETS):
        return
    warp = int32(cuda.threadIdx.x >> 5)
    lane = int32(cuda.laneid)
    ulane = uint32(lane)
    tile = tiles[uint32(warp)]
    row = int64(cuda.blockIdx.x) * WARPS_PER_BLOCK + warp
    stride = int64(cuda.gridDim.x) * WARPS_PER_BLOCK
    while row < n_rows:
        start_i = int64(offsets[row])
        length = int32(offsets[row + 1] - start_i)
        if length > int32(WARP_ROW_I32):
            if lane == int32(0):
                long_rows[cuda.atomic.add(long_count, 0, 1)] = int32(row)
        elif length > int32(1):
            ulength = uint32(length)
            if length <= int32(REGISTER_ROW):
                v0 = (
                    indices[start_i + int64(ulane)]
                    if ulane < ulength
                    else int32(LARGEST_I32)
                )
                lower = _warp_sort_32_i32(v0, lane)
                if length <= int32(WARP):
                    if ulane < ulength:
                        indices[start_i + int64(ulane)] = lower
                else:
                    slot1 = uint32(ulane + uint32(WARP))
                    v1 = (
                        indices[start_i + int64(slot1)]
                        if slot1 < ulength
                        else int32(LARGEST_I32)
                    )
                    upper = _warp_sort_32_i32(v1, lane)
                    lower, upper = _warp_merge_64_i32(lower, upper, lane)
                    indices[start_i + int64(ulane)] = lower
                    if slot1 < ulength:
                        indices[start_i + int64(slot1)] = upper
            else:
                padded = uint32(128)
                while padded < ulength:
                    padded = uint32(padded << uint32(1))
                chunk = uint32(0)
                while chunk < padded:
                    idx = uint32(chunk + ulane)
                    if chunk < ulength:
                        v = (
                            indices[start_i + int64(idx)]
                            if idx < ulength
                            else int32(LARGEST_I32)
                        )
                        tile[idx] = _warp_sort_32_i32(v, lane)
                    else:
                        tile[idx] = int32(LARGEST_I32)
                    chunk = uint32(chunk + uint32(WARP))
                cuda.syncwarp()
                comparators = uint32(padded >> uint32(1))
                stage_half = uint32(WARP)
                while stage_half <= comparators:
                    half = stage_half
                    mirrored = uint32(uint32(stage_half << uint32(1)) - uint32(1))
                    _compare_exchange_padded(
                        tile, half, mirrored, ulane, uint32(WARP), comparators
                    )
                    cuda.syncwarp()
                    half = uint32(half >> uint32(1))
                    while half >= uint32(WARP):
                        _compare_exchange_padded(
                            tile, half, half, ulane, uint32(WARP), comparators
                        )
                        cuda.syncwarp()
                        half = uint32(half >> uint32(1))
                    if stage_half == comparators:
                        chunk = uint32(0)
                        while chunk < ulength:
                            idx = uint32(chunk + ulane)
                            v = _warp_bitonic_merge_32_i32(tile[idx], lane)
                            if idx < ulength:
                                indices[start_i + int64(idx)] = v
                            chunk = uint32(chunk + uint32(WARP))
                    else:
                        chunk = uint32(0)
                        while chunk < padded:
                            idx = uint32(chunk + ulane)
                            tile[idx] = _warp_bitonic_merge_32_i32(tile[idx], lane)
                            chunk = uint32(chunk + uint32(WARP))
                    cuda.syncwarp()
                    stage_half = uint32(stage_half << uint32(1))
        row += stride


@cuda.jit(cache=True, lto=True)
def _sort_long_indices(offsets, indices, long_count, long_rows):
    """Sort int32 CSR rows longer than :data:`WARP_ROW_I32` in place, one block/row."""
    tile = cuda.shared.array(BLOCK_ROW_I32, int32)
    count = int64(long_count[0])
    if count <= 0:
        return
    thread = int32(cuda.threadIdx.x)
    bdim = int32(cuda.blockDim.x)
    uthread = uint32(thread)
    ubdim = uint32(bdim)
    gdim = int64(cuda.gridDim.x)
    entry = int64(cuda.blockIdx.x)
    while entry < count:
        row = long_rows[entry]
        start_i = int64(offsets[row])
        end_i = int64(offsets[row + 1])
        length = int32(end_i - start_i)
        if length > int32(1):
            ulength = uint32(length)
            if length <= int32(BLOCK_ROW_I32):
                item = uthread
                while item < ulength:
                    tile[item] = indices[start_i + int64(item)]
                    item = uint32(item + ubdim)
                cuda.syncthreads()
                _sort_by_block(tile, length, thread, bdim)
                item = uthread
                while item < ulength:
                    indices[start_i + int64(item)] = tile[item]
                    item = uint32(item + ubdim)
            else:
                row_slice = indices[start_i:end_i]
                _sort_by_block(row_slice, length, thread, bdim)
            cuda.syncthreads()
        entry += gdim


# Key-unpacking int64 sort kernels --------------------------------------------------


@cuda.jit(device=True, inline=True)
def _write_match(key, slot, indices, distances, by_distance, with_distances):
    """Unpack a sorted ``key`` into ``indices[slot]`` and ``distances[slot]``."""
    high = int32(key >> 32)
    low = int32(key & 0xFFFFFFFF)
    slot64 = int64(slot)
    if by_distance:
        indices[slot64] = low
        if with_distances:
            distances[slot64] = libdevice.int_as_float(high)
    else:
        indices[slot64] = high
        if with_distances:
            distances[slot64] = libdevice.int_as_float(low)


@cuda.jit(cache=True, lto=True)
def _sort_short_rows(
    offsets,
    keys,
    indices,
    distances,
    by_distance,
    with_distances,
    long_count,
    long_rows,
):
    """Sort and unpack the rows of up to :data:`WARP_ROW` keys, one warp per row."""
    tiles = cuda.shared.array((WARPS_PER_BLOCK, WARP_ROW), int64)
    n_rows = int64(offsets.size) - 1
    if n_rows <= 0:
        return
    total = offsets[n_rows]
    if total < 0 or total > keys.size or total >= int64(MAX_OFFSETS):
        return
    warp = int32(cuda.threadIdx.x >> 5)
    lane = int32(cuda.laneid)
    ulane = uint32(lane)
    tile = tiles[uint32(warp)]
    row = int64(cuda.blockIdx.x) * WARPS_PER_BLOCK + warp
    stride = int64(cuda.gridDim.x) * WARPS_PER_BLOCK
    while row < n_rows:
        start_i = int64(offsets[row])
        length = int32(offsets[row + 1] - start_i)
        if length == int32(1):
            if lane == int32(0):
                _write_match(
                    keys[start_i],
                    start_i,
                    indices,
                    distances,
                    by_distance,
                    with_distances,
                )
        elif length > int32(WARP_ROW):
            if lane == int32(0):
                long_rows[cuda.atomic.add(long_count, 0, 1)] = int32(row)
        elif length > int32(0):
            ulength = uint32(length)
            if length <= int32(REGISTER_ROW):
                k0 = keys[start_i + int64(ulane)] if ulane < ulength else int64(LARGEST)
                lower = _sort_lanes(k0, lane)
                if length <= int32(WARP):
                    if ulane < ulength:
                        _write_match(
                            lower,
                            start_i + int64(ulane),
                            indices,
                            distances,
                            by_distance,
                            with_distances,
                        )
                else:
                    slot1 = uint32(ulane + uint32(WARP))
                    k1 = (
                        keys[start_i + int64(slot1)]
                        if slot1 < ulength
                        else int64(LARGEST)
                    )
                    upper = _sort_lanes(k1, lane)
                    lower, upper = _merge_lanes(lower, upper, lane)
                    _write_match(
                        lower,
                        start_i + int64(ulane),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    if slot1 < ulength:
                        _write_match(
                            upper,
                            start_i + int64(slot1),
                            indices,
                            distances,
                            by_distance,
                            with_distances,
                        )
            else:
                padded = uint32(128)
                while padded < ulength:
                    padded = uint32(padded << uint32(1))
                chunk = uint32(0)
                while chunk < padded:
                    idx = uint32(chunk + ulane)
                    if chunk < ulength:
                        k = (
                            keys[start_i + int64(idx)]
                            if idx < ulength
                            else int64(LARGEST)
                        )
                        tile[idx] = _sort_lanes(k, lane)
                    else:
                        tile[idx] = int64(LARGEST)
                    chunk = uint32(chunk + uint32(WARP))
                cuda.syncwarp()
                comparators = uint32(padded >> uint32(1))
                stage_half = uint32(WARP)
                while stage_half <= comparators:
                    half = stage_half
                    mirrored = uint32(uint32(stage_half << uint32(1)) - uint32(1))
                    _compare_exchange_padded(
                        tile, half, mirrored, ulane, uint32(WARP), comparators
                    )
                    cuda.syncwarp()
                    half = uint32(half >> uint32(1))
                    while half >= uint32(WARP):
                        _compare_exchange_padded(
                            tile, half, half, ulane, uint32(WARP), comparators
                        )
                        cuda.syncwarp()
                        half = uint32(half >> uint32(1))
                    if stage_half == comparators:
                        chunk = uint32(0)
                        while chunk < ulength:
                            idx = uint32(chunk + ulane)
                            k = _warp_bitonic_merge_32(tile[idx], lane)
                            if idx < ulength:
                                _write_match(
                                    k,
                                    start_i + int64(idx),
                                    indices,
                                    distances,
                                    by_distance,
                                    with_distances,
                                )
                            chunk = uint32(chunk + uint32(WARP))
                    else:
                        chunk = uint32(0)
                        while chunk < padded:
                            idx = uint32(chunk + ulane)
                            tile[idx] = _warp_bitonic_merge_32(tile[idx], lane)
                            chunk = uint32(chunk + uint32(WARP))
                    cuda.syncwarp()
                    stage_half = uint32(stage_half << uint32(1))
        row += stride


@cuda.jit(cache=True, lto=True)
def _sort_long_rows(
    offsets,
    keys,
    indices,
    distances,
    by_distance,
    with_distances,
    long_count,
    long_rows,
):
    """Sort and unpack the rows that :func:`_sort_short_rows` listed."""
    tile = cuda.shared.array(BLOCK_ROW, int64)
    count = int64(long_count[0])
    if count <= 0:
        return
    thread = int32(cuda.threadIdx.x)
    bdim = int32(cuda.blockDim.x)
    uthread = uint32(thread)
    ubdim = uint32(bdim)
    gdim = int64(cuda.gridDim.x)
    entry = int64(cuda.blockIdx.x)
    while entry < count:
        row = long_rows[entry]
        start_i = int64(offsets[row])
        end_i = int64(offsets[row + 1])
        length = int32(end_i - start_i)
        if length > int32(0):
            ulength = uint32(length)
            if length <= int32(BLOCK_ROW):
                item = uthread
                while item < ulength:
                    tile[item] = keys[start_i + int64(item)]
                    item = uint32(item + ubdim)
                cuda.syncthreads()
                _sort_by_block(tile, length, thread, bdim)
                item = uthread
                while item < ulength:
                    _write_match(
                        tile[item],
                        start_i + int64(item),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    item = uint32(item + ubdim)
            else:
                sorted_keys = keys[start_i:end_i]
                _sort_by_block(sorted_keys, length, thread, bdim)
                item = uthread
                while item < ulength:
                    _write_match(
                        sorted_keys[item],
                        start_i + int64(item),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    item = uint32(item + ubdim)
            cuda.syncthreads()
        entry += gdim


# Host launchers --------------------------------------------------------------------


@cache
def _multiprocessors(device_id):
    """Return the number of multiprocessors of device ``device_id``."""
    return cuda.gpus[device_id].MULTIPROCESSOR_COUNT


_unused_long = {}


def _no_long():
    """Return a tiny placeholder int32 device array when no row can be long."""
    key = context_key()
    unused = _unused_long.get(key)
    if unused is None:
        unused = _unused_long[key] = cuda.device_array(1, np.int32)
    return unused


def sort_indices(offsets, indices, stream):
    """Sort every CSR row of ``indices`` ascending in place on ``stream``.

    Parameters
    ----------
    offsets : device array of int64, shape (rows + 1,)
        CSR row offsets.
    indices : device array of int32
        Match indices written by an index-only fill, sorted in place per row.
    stream : cuda.core.Stream
        The stream of every kernel.

    Notes
    -----
    Nothing is written when ``offsets[-1] > indices.size`` (overflow). Checked
    on the device with zero host synchronization.
    """
    n_rows = len(offsets) - 1
    if n_rows <= 0 or not indices.size:
        return
    may_have_long = indices.size > WARP_ROW_I32
    if may_have_long:
        long_count = zeros(1, np.int32, stream=stream)
        long_rows = empty(n_rows, np.int32, stream=stream)
    else:
        long_count = long_rows = _no_long()
    arguments = as_numba(offsets, indices, long_count, long_rows)
    launch(_sort_short_indices, n_rows * WARP, stream, *arguments, block=WARP_BLOCK)
    if may_have_long:
        blocks = BLOCKS_PER_MULTIPROCESSOR * _multiprocessors(current_device_id())
        launch_kernel(_sort_long_indices, blocks, BLOCK_THREADS, stream, *arguments)
        release_after(stream, long_count, long_rows)


def sort_keys(offsets, keys, indices, distances, order, stream):
    """Sort every CSR row of ``keys`` and unpack it into ``indices`` and ``distances``.

    Parameters
    ----------
    offsets : device array of int64, shape (rows + 1,)
        CSR row offsets.
    keys : device array of int64
        One key per match, as written by a fill with ``key_order=order``.
    indices : device array of int32
        Receives the original index of every match, in sorted order.
    distances : device array of float32 or None
        Receives the squared distance of every match, if not None.
    order : {"index", "distance"}
        The order of the keys: by index, or by squared distance, then index.
    stream : cuda.core.Stream
        The stream of every kernel.
    """
    n_rows = len(offsets) - 1
    if n_rows <= 0 or not keys.size:
        return
    with_distances = distances is not None
    if not with_distances:
        distances = no_distances()
    may_have_long = keys.size > WARP_ROW
    if may_have_long:
        long_count = zeros(1, np.int32, stream=stream)
        long_rows = empty(n_rows, np.int32, stream=stream)
    else:
        long_count = long_rows = _no_long()
    arguments = (
        *as_numba(offsets, keys, indices, distances),
        int(order == "distance"),
        int(with_distances),
        *as_numba(long_count, long_rows),
    )
    launch(_sort_short_rows, n_rows * WARP, stream, *arguments, block=WARP_BLOCK)
    if may_have_long:
        blocks = BLOCKS_PER_MULTIPROCESSOR * _multiprocessors(current_device_id())
        launch_kernel(_sort_long_rows, blocks, BLOCK_THREADS, stream, *arguments)
        release_after(stream, long_count, long_rows)
