"""Radius results: sorting CSR rows on the GPU.

A sorted radius search lists every match as an int64 key that packs the
original index and the bits of the squared distance, in the order of the sort
(:func:`gputree._search.fill`). :func:`sort_keys` then sorts the keys of
every CSR row and unpacks them into indices and distances, with small Numba
kernels, so the traversal kernels never pay for sorting. Rows come in tiers:

* Up to :data:`REGISTER_ROW` keys: one warp sorts a row in its registers, one
  or two keys per lane, with shuffles.
* Up to :data:`WARP_ROW` keys: one warp sorts a row in shared memory.
* Longer rows: the warp kernel appends them to a list, which a second kernel
  with a fixed grid of blocks sorts, one row at a time: in shared memory up to
  :data:`BLOCK_ROW` keys, in place in global memory beyond.

All tiers run the same bitonic network, over memory (:func:`_make_sort`) or
over the lanes of a warp (:func:`_sort_lanes`, :func:`_merge_lanes`).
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
from ._stack_search import MAX_POINTS
from ._warp_search import WARP, _warp_merge_64, _warp_sort_32

KEY = np.dtype(np.int64)
"""The type of the keys that sorted radius fills write, one per match."""

LARGEST = 0x7FFFFFFFFFFFFFFF
"""A key above every real one, which pads a row in the registers of a warp."""

REGISTER_ROW = 2 * WARP
"""Longest row sorted in the registers of one warp."""

WARP_ROW = 256
"""Longest row sorted by one warp, in shared memory."""

WARPS_PER_BLOCK = 4
"""Warps per block of the warp kernel; each has its own :data:`WARP_ROW` keys of
shared memory (8 KB per block)."""

WARP_BLOCK = WARPS_PER_BLOCK * WARP
"""Threads per block of the warp kernel."""

BLOCK_ROW = 4096
"""Longest row sorted by one block in shared memory (32 KB); longer rows are
sorted in place in global memory."""

BLOCK_THREADS = 256
"""Threads per block of the long-row kernel."""

BLOCKS_PER_MULTIPROCESSOR = 4
"""Blocks of the long-row kernel per multiprocessor: a fixed grid that loops
over the long rows, however many there are."""


# Bitonic networks ------------------------------------------------------------------


def _make_sort(barrier):
    """Return ``sort(values, length, first, step)``, a bitonic sort for a thread group.

    The threads ``first, first + step, ...`` of the group sort
    ``values[:length]`` together and call ``barrier()``, the group's barrier,
    after every step.

    The network pads ``length`` to a power of two with keys larger than any
    real one. Its comparators all point the same way: each merge first compares
    mirrored entries, then halves. A comparator that reaches into the padding
    would never swap, so it is skipped, and the padding is never stored.
    """

    @cuda.jit(device=True, inline=True)
    def compare_exchange(values, length, half, mirrored, first, step, comparators):
        """Run one step of the network on the comparators of this thread.

        A comparator sits at an entry with a clear ``half`` bit and compares it
        with the entry ``mirrored`` flips it to. All arguments are ``uint32``
        with ``length <= MAX_POINTS`` and ``comparators <= 2**30``.
        """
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
    def sort(values, length, first, step):
        """Sort ``values[:length]`` ascending with the threads of one group."""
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
            compare_exchange(
                values, ulength, half, mirrored, ufirst, ustep, comparators
            )
            barrier()
            half = uint32(half >> uint32(1))
            while half > uint32(0):
                compare_exchange(
                    values, ulength, half, half, ufirst, ustep, comparators
                )
                barrier()
                half = uint32(half >> uint32(1))
            stage_half = uint32(stage_half << uint32(1))

    return sort


@cuda.jit(device=True, inline=True)
def _synchronize_warp():
    """Wait for the warp, as a function that :func:`_make_sort` can take."""
    cuda.syncwarp()


@cuda.jit(device=True, inline=True)
def _synchronize_block():
    """Wait for the block, as a function that :func:`_make_sort` can take."""
    cuda.syncthreads()


_sort_by_warp = _make_sort(_synchronize_warp)
_sort_by_block = _make_sort(_synchronize_block)
_sort_lanes = _warp_sort_32
_merge_lanes = _warp_merge_64


# Kernels ---------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _write_match(key, slot, indices, distances, by_distance, with_distances):
    """Unpack a sorted ``key`` into ``indices[slot]`` and ``distances[slot]``.

    A key holds the original index above the bits of the squared distance, or
    the reverse when sorted by distance (:func:`gputree._search.fill`).
    ``distances`` is left alone unless ``with_distances``.
    """
    high = int32(key >> 32)
    low = int32(key & 0xFFFFFFFF)
    uslot = uint32(slot)
    if by_distance:
        indices[uslot] = low
        if with_distances:
            distances[uslot] = libdevice.int_as_float(high)
    else:
        indices[uslot] = high
        if with_distances:
            distances[uslot] = libdevice.int_as_float(low)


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
    """Sort and unpack the rows of up to :data:`WARP_ROW` keys, one warp per row.

    Longer rows are appended to ``long_rows``, counted in ``long_count[0]``,
    for :func:`_sort_long_rows`. Nothing happens when the offsets exceed the
    keys, which is how a too small fill signals its overflow.
    """
    tiles = cuda.shared.array((WARPS_PER_BLOCK, WARP_ROW), int64)
    n_rows = int64(offsets.size) - 1
    if n_rows <= 0:
        return
    total = offsets[n_rows]
    if total < 0 or total > keys.size or total >= MAX_POINTS:
        return
    warp = int32(cuda.threadIdx.x >> 5)
    lane = int32(cuda.laneid)
    ulane = uint32(lane)
    tile = tiles[uint32(warp)]
    row = int64(cuda.blockIdx.x) * WARPS_PER_BLOCK + warp
    stride = int64(cuda.gridDim.x) * WARPS_PER_BLOCK
    while row < n_rows:
        start_i = offsets[row]
        length = int32(offsets[row + 1] - start_i)
        if length == int32(1):
            if lane == int32(0):
                ustart = uint32(start_i)
                _write_match(
                    keys[ustart],
                    ustart,
                    indices,
                    distances,
                    by_distance,
                    with_distances,
                )
        elif length > int32(WARP_ROW):
            if lane == int32(0):
                long_rows[cuda.atomic.add(long_count, 0, 1)] = int32(row)
        elif length > int32(0):
            ustart = uint32(start_i)
            ulength = uint32(length)
            if length <= int32(REGISTER_ROW):
                # One or two keys per lane: sort and unpack straight from
                # registers, avoiding shared-memory traffic and warp barriers.
                k0 = keys[uint32(ustart + ulane)] if ulane < ulength else int64(LARGEST)
                lower = _sort_lanes(k0, lane)
                if length <= int32(WARP):
                    if ulane < ulength:
                        _write_match(
                            lower,
                            uint32(ustart + ulane),
                            indices,
                            distances,
                            by_distance,
                            with_distances,
                        )
                else:
                    slot1 = uint32(ulane + uint32(WARP))
                    k1 = (
                        keys[uint32(ustart + slot1)]
                        if slot1 < ulength
                        else int64(LARGEST)
                    )
                    upper = _sort_lanes(k1, lane)
                    lower, upper = _merge_lanes(lower, upper, lane)
                    _write_match(
                        lower,
                        uint32(ustart + ulane),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    if slot1 < ulength:
                        _write_match(
                            upper,
                            uint32(ustart + slot1),
                            indices,
                            distances,
                            by_distance,
                            with_distances,
                        )
            else:
                item = ulane
                while item < ulength:
                    tile[item] = keys[uint32(ustart + item)]
                    item = uint32(item + uint32(WARP))
                cuda.syncwarp()
                _sort_by_warp(tile, length, lane, int32(WARP))
                item = ulane
                while item < ulength:
                    _write_match(
                        tile[item],
                        uint32(ustart + item),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    item = uint32(item + uint32(WARP))
                cuda.syncwarp()  # the next row overwrites the tile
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
    """Sort and unpack the rows that :func:`_sort_short_rows` listed.

    A fixed grid of blocks takes the listed rows in turn, one block per row.
    """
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
        start_i = offsets[row]
        end_i = offsets[row + 1]
        length = int32(end_i - start_i)
        if length > int32(0):
            ustart = uint32(start_i)
            ulength = uint32(length)
            if length <= int32(BLOCK_ROW):
                item = uthread
                while item < ulength:
                    tile[item] = keys[uint32(ustart + item)]
                    item = uint32(item + ubdim)
                cuda.syncthreads()
                _sort_by_block(tile, length, thread, bdim)
                item = uthread
                while item < ulength:
                    _write_match(
                        tile[item],
                        uint32(ustart + item),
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
                        uint32(ustart + item),
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
                    item = uint32(item + ubdim)
            cuda.syncthreads()  # the next row overwrites the tile
        entry += gdim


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


def sort_keys(offsets, keys, indices, distances, order, stream):
    """Sort every CSR row of ``keys`` and unpack it into ``indices`` and ``distances``.

    Parameters
    ----------
    offsets : device array of int32, shape (rows + 1,)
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

    Notes
    -----
    Nothing is written when ``offsets[-1] > keys.size`` (the fill overflowed).
    That is checked on the device, so the call never waits for the GPU.
    ``keys`` must stay alive until the stream's kernels finish.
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
