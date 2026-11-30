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
from numba import cuda, int32, int64
from numba.cuda import libdevice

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
from ._warp_search import FULL_MASK, WARP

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
        with the entry ``mirrored`` flips it to.
        """
        for comparator in range(first, comparators, step):
            low = comparator & (half - 1)
            item = ((comparator - low) << 1) | low
            partner = item ^ mirrored
            if partner < length and values[partner] < values[item]:
                values[item], values[partner] = values[partner], values[item]

    @cuda.jit(device=True, inline=True)
    def sort(values, length, first, step):
        """Sort ``values[:length]`` ascending with the threads of one group."""
        padded = 1
        while padded < length:
            padded *= 2
        comparators = padded // 2
        width = 2
        while width <= padded:
            compare_exchange(
                values, length, width // 2, width - 1, first, step, comparators
            )
            barrier()
            half = width // 4
            while half:
                compare_exchange(values, length, half, half, first, step, comparators)
                barrier()
                half //= 2
            width *= 2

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


@cuda.jit(device=True, inline=True)
def _compare_lanes(key, lane, mirrored, half):
    """Return ``key`` after one step of the network, between the lanes of a warp.

    Lane ``lane`` compares its key with the one of lane ``lane ^ mirrored``
    and keeps the smaller if its ``half`` bit is clear, the larger otherwise.
    """
    other = cuda.shfl_xor_sync(FULL_MASK, key, mirrored)
    if (other < key) == ((lane & half) == 0):
        return other
    return key


@cuda.jit(device=True, inline=True)
def _sort_lanes(key, lane):
    """Return the ``lane``-th smallest of the 32 keys of a warp, one per lane.

    This is the network of :func:`_make_sort` in registers: every comparator
    is a shuffle between two lanes.
    """
    width = 2
    while width <= WARP:
        key = _compare_lanes(key, lane, width - 1, width // 2)
        half = width // 4
        while half:
            key = _compare_lanes(key, lane, half, half)
            half //= 2
        width *= 2
    return key


@cuda.jit(device=True, inline=True)
def _merge_lanes(first, second, lane):
    """Merge the sorted keys of two warps, one per lane each, into 64 sorted keys.

    Returns ``(lower, upper)``: the 32 smallest keys and the 32 largest, each
    ordered by lane. This is the last merge of the network: a step between
    mirrored keys (the ``i``-th with the ``63 - i``-th), then half steps.
    """
    first_mirrored = cuda.shfl_xor_sync(FULL_MASK, first, WARP - 1)
    second_mirrored = cuda.shfl_xor_sync(FULL_MASK, second, WARP - 1)
    lower = min(first, second_mirrored)
    upper = max(first_mirrored, second)
    half = WARP // 2
    while half:
        lower = _compare_lanes(lower, lane, half, half)
        upper = _compare_lanes(upper, lane, half, half)
        half //= 2
    return lower, upper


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
    if by_distance:
        indices[slot] = low
        if with_distances:
            distances[slot] = libdevice.int_as_float(high)
    else:
        indices[slot] = high
        if with_distances:
            distances[slot] = libdevice.int_as_float(low)


@cuda.jit(cache=True)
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
    n_rows = offsets.size - 1
    total = offsets[n_rows]
    if total > keys.size or total >= MAX_POINTS:
        return
    warp = cuda.threadIdx.x // WARP
    lane = cuda.threadIdx.x % WARP
    tile = tiles[warp]
    first_row = cuda.blockIdx.x * WARPS_PER_BLOCK + warp
    for row in range(first_row, n_rows, cuda.gridDim.x * WARPS_PER_BLOCK):
        start = offsets[row]
        length = offsets[row + 1] - start
        if length <= 0:
            continue
        if length == 1:
            if lane == 0:
                _write_match(
                    keys[start],
                    start,
                    indices,
                    distances,
                    by_distance,
                    with_distances,
                )
            continue
        if length > WARP_ROW:
            if lane == 0:
                long_rows[cuda.atomic.add(long_count, 0, 1)] = row
            continue
        if length <= REGISTER_ROW:
            # One or two keys per lane: sort and unpack straight from registers,
            # avoiding shared-memory traffic and extra warp barriers.
            lower = _sort_lanes(keys[start + lane] if lane < length else LARGEST, lane)
            if length <= WARP:
                if lane < length:
                    _write_match(
                        lower,
                        start + lane,
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
            else:
                upper = _sort_lanes(
                    keys[start + WARP + lane] if WARP + lane < length else LARGEST,
                    lane,
                )
                lower, upper = _merge_lanes(lower, upper, lane)
                _write_match(
                    lower,
                    start + lane,
                    indices,
                    distances,
                    by_distance,
                    with_distances,
                )
                if WARP + lane < length:
                    _write_match(
                        upper,
                        start + WARP + lane,
                        indices,
                        distances,
                        by_distance,
                        with_distances,
                    )
            continue
        for item in range(lane, length, WARP):
            tile[item] = keys[start + item]
        cuda.syncwarp()
        _sort_by_warp(tile, length, lane, WARP)
        for item in range(lane, length, WARP):
            _write_match(
                tile[item],
                start + item,
                indices,
                distances,
                by_distance,
                with_distances,
            )
        cuda.syncwarp()  # the next row overwrites the tile


@cuda.jit(cache=True)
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
    thread = cuda.threadIdx.x
    for entry in range(cuda.blockIdx.x, long_count[0], cuda.gridDim.x):
        row = long_rows[entry]
        start = offsets[row]
        length = offsets[row + 1] - start
        if length <= BLOCK_ROW:
            for item in range(thread, length, cuda.blockDim.x):
                tile[item] = keys[start + item]
            cuda.syncthreads()
            _sort_by_block(tile, length, thread, cuda.blockDim.x)
            sorted_keys = tile
        else:
            sorted_keys = keys[start : start + length]
            _sort_by_block(sorted_keys, length, thread, cuda.blockDim.x)
        for item in range(thread, length, cuda.blockDim.x):
            _write_match(
                sorted_keys[item],
                start + item,
                indices,
                distances,
                by_distance,
                with_distances,
            )
        cuda.syncthreads()  # the next row overwrites the tile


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
