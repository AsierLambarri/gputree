"""Small GPU primitives built on Numba CUDA: fills, copies, scatter and prefix scans.

Every primitive is a small cached Numba kernel or driver memset, so gputree needs
no external array or thrust library.
"""

import math
from functools import cache

import numpy as np
from cuda.bindings import driver
from numba_cuda_mlir import cuda, types

from ._device import (
    _check,
    as_device_array,
    as_stream,
    empty,
    pointer,
    release_after,
)
from ._launch import launch, launch_kernel

SCAN_THREADS = 256
SCAN_WARPS = SCAN_THREADS // 32
SCAN_ITEMS = 4
SCAN_TILE = SCAN_THREADS * SCAN_ITEMS
"""Elements scanned by one block tile of the prefix sum."""

SINGLE_SCAN_MAX = SCAN_TILE * 8
"""Largest input scanned in a single block (8 KB shared memory, 1 launch)."""


@cuda.jit(cache=True, lto=True)
def _fill_kernel(out, value):
    """Set every element of the 1-D array ``out`` to ``value``."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = value


@cuda.jit(cache=True, lto=True)
def _scatter_rows_kernel(points, ids, out):
    """Compute ``out[ids[i], :] = points[i, :]``."""
    columns = points.shape[1]
    for item in range(cuda.grid(1), ids.size * columns, cuda.gridsize(1)):
        row = item // columns
        column = item - row * columns
        out[ids[row], column] = points[row, column]


@cuda.jit(cache=True, lto=True)
def _copy_1d_kernel(source, out):
    """Copy a strided 1-D array."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = source[position]


@cuda.jit(cache=True, lto=True)
def _copy_2d_kernel(source, out):
    """Copy a strided 2-D array."""
    columns = out.shape[1]
    for item in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        row = item // columns
        column = item - row * columns
        out[row, column] = source[row, column]


def _flat(array):
    """Return the contiguous device ``array`` as a 1-D view (``array`` if it is one)."""
    return array if array.ndim == 1 else array.reshape(-1)


def fill(array, value, stream=None):
    """Set every element of the contiguous device ``array`` to ``value``.

    A value of all-zero bytes (``0``, ``0.0``, but not ``-0.0``) and any value
    of a 32-bit type are written by the driver's memset, which takes a
    microsecond to enqueue; every other value by a kernel, which takes ten.
    """
    stream = as_stream(stream)
    if not array.size:
        return
    word = np.asarray(value, dtype=array.dtype)
    if not any(word.tobytes()):
        nbytes = array.size * array.dtype.itemsize
        _check(driver.cuMemsetD8Async(pointer(array), 0, nbytes, int(stream.handle)))
    elif array.dtype.itemsize == 4:
        bits = int(word.view(np.uint32))
        _check(
            driver.cuMemsetD32Async(
                pointer(array), bits, array.size, int(stream.handle)
            )
        )
    else:
        launch(_fill_kernel, array.size, stream, _flat(array), value)


def full(shape, value, dtype, *, stream=None):
    """Return a pooled device array filled with ``value``."""
    result = empty(shape, dtype, stream=stream)
    fill(result, value, stream)
    return result


def zeros(shape, dtype, *, stream=None):
    """Return a pooled device array of zeros."""
    return full(shape, 0, dtype, stream=stream)


def scatter_rows(points, ids, out, stream=None):
    """Write ``out[ids[i]] = points[i]`` for 2-D device arrays."""
    stream = as_stream(stream)
    launch(_scatter_rows_kernel, len(ids) * points.shape[1], stream, points, ids, out)


def ascontiguous(array, stream=None, dtype=None):
    """Return ``array`` itself if C-contiguous, else a contiguous device copy.

    With ``dtype``, an array of another dtype is converted into a new one.
    """
    array = as_device_array(array)
    dtype = array.dtype if dtype is None else np.dtype(dtype)
    if (array.is_c_contiguous() or array.size == 0) and array.dtype == dtype:
        return array
    stream = as_stream(stream)
    out = empty(array.shape, dtype, stream=stream)
    if array.size == 0:
        return out
    if array.is_c_contiguous():
        launch(_copy_1d_kernel, array.size, stream, _flat(array), _flat(out))
    elif array.ndim == 1:
        launch(_copy_1d_kernel, array.size, stream, array, out)
    elif array.ndim == 2:
        launch(_copy_2d_kernel, array.size, stream, array, out)
    else:
        raise ValueError("non-contiguous device arrays must have at most 2 dimensions")
    return out


# Prefix sum ------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _scan_tile(values, out, totals, store_total, shift, limit):
    """Inclusive-scan one tile of ``SCAN_TILE`` items of the calling block.

    Sums stored in ``out`` saturate at ``limit``; tile totals do not.

    Global loads and stores are coalesced via shared memory, and the block
    prefix sum runs with warp shuffles and two barriers. ``values`` and
    ``out`` may be the same array. Results are stored ``shift`` items after
    the inputs.
    """
    tile = cuda.shared.array(SCAN_TILE, types.int64)
    warp_sums = cuda.shared.array(SCAN_WARPS, types.int64)
    local = cuda.local.array(SCAN_ITEMS, types.int64)
    thread = cuda.threadIdx.x
    warp = thread >> 5
    lane = cuda.laneid
    block_first = types.int64(cuda.blockIdx.x) * SCAN_TILE
    n = values.size
    for item in range(SCAN_ITEMS):
        idx = item * SCAN_THREADS + thread
        position = block_first + idx
        tile[idx] = types.int64(values[position]) if position < n else types.int64(0)
    cuda.syncthreads()
    base = thread * SCAN_ITEMS
    running = types.int64(0)
    for item in range(SCAN_ITEMS):
        running += tile[base + item]
        local[item] = running
    total = running
    below = cuda.shfl_up_sync(0xFFFFFFFF, total, 1)
    total = cuda.selp(lane >= 1, total + below, total)
    below = cuda.shfl_up_sync(0xFFFFFFFF, total, 2)
    total = cuda.selp(lane >= 2, total + below, total)
    below = cuda.shfl_up_sync(0xFFFFFFFF, total, 4)
    total = cuda.selp(lane >= 4, total + below, total)
    below = cuda.shfl_up_sync(0xFFFFFFFF, total, 8)
    total = cuda.selp(lane >= 8, total + below, total)
    below = cuda.shfl_up_sync(0xFFFFFFFF, total, 16)
    total = cuda.selp(lane >= 16, total + below, total)
    if lane == 31:
        warp_sums[warp] = total
    cuda.syncthreads()
    if thread == 0:
        for other in range(1, SCAN_WARPS):
            warp_sums[other] += warp_sums[other - 1]
        if store_total:
            totals[cuda.blockIdx.x] = warp_sums[SCAN_WARPS - 1]
    cuda.syncthreads()
    before = total - running + (warp_sums[warp - 1] if warp else types.int64(0))
    for item in range(SCAN_ITEMS):
        tile[base + item] = local[item] + before
    cuda.syncthreads()
    for item in range(SCAN_ITEMS):
        idx = item * SCAN_THREADS + thread
        position = block_first + idx
        if position < n:
            out[position + shift] = min(tile[idx], limit)


@cuda.jit(cache=True, lto=True)
def _scan_tiles(values, out, totals, shift, limit):
    """Inclusive-scan one tile per block into ``out``, storing tile totals.

    With ``shift`` of one, ``out`` also gets a leading zero (CSR offsets).
    """
    if shift and cuda.blockIdx.x == 0 and cuda.threadIdx.x == 0:
        out[0] = 0
    _scan_tile(values, out, totals, True, shift, limit)


@cuda.jit(device=True, inline=True)
def _scan_single_block_chunks(values, out, shift, limit):
    """Inclusive-scan up to ``SINGLE_SCAN_MAX`` items in one block with 8 KB SMEM."""
    tile = cuda.shared.array(SCAN_TILE, types.int64)
    warp_sums = cuda.shared.array(SCAN_WARPS, types.int64)
    local = cuda.local.array(SCAN_ITEMS, types.int64)
    thread = cuda.threadIdx.x
    warp = thread >> 5
    lane = cuda.laneid
    n = values.size
    carry = types.int64(0)
    chunk_first = types.int64(0)
    while chunk_first < n:
        for item in range(SCAN_ITEMS):
            idx = item * SCAN_THREADS + thread
            position = chunk_first + idx
            tile[idx] = (
                types.int64(values[position]) if position < n else types.int64(0)
            )
        cuda.syncthreads()
        base = thread * SCAN_ITEMS
        running = types.int64(0)
        for item in range(SCAN_ITEMS):
            running += tile[base + item]
            local[item] = running
        total = running
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, 1)
        total = cuda.selp(lane >= 1, total + below, total)
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, 2)
        total = cuda.selp(lane >= 2, total + below, total)
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, 4)
        total = cuda.selp(lane >= 4, total + below, total)
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, 8)
        total = cuda.selp(lane >= 8, total + below, total)
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, 16)
        total = cuda.selp(lane >= 16, total + below, total)
        if lane == 31:
            warp_sums[warp] = total
        cuda.syncthreads()
        if thread == 0:
            for other in range(1, SCAN_WARPS):
                warp_sums[other] += warp_sums[other - 1]
        cuda.syncthreads()
        before = (
            carry + total - running + (warp_sums[warp - 1] if warp else types.int64(0))
        )
        for item in range(SCAN_ITEMS):
            tile[base + item] = local[item] + before
        cuda.syncthreads()
        for item in range(SCAN_ITEMS):
            idx = item * SCAN_THREADS + thread
            position = chunk_first + idx
            if position < n:
                out[position + shift] = min(tile[idx], limit)
        carry += warp_sums[SCAN_WARPS - 1]
        cuda.syncthreads()
        chunk_first += SCAN_TILE


@cuda.jit(cache=True, lto=True)
def _scan_single_tile(values, out, limit):
    """Inclusive-scan ``values`` of at most ``SINGLE_SCAN_MAX`` items into ``out``."""
    _scan_single_block_chunks(values, out, 0, limit)


@cuda.jit(cache=True, lto=True)
def _scan_offsets_single_tile(values, offsets, limit):
    """Write ``offsets[0] = 0`` and the inclusive scan of ``values`` after it."""
    if cuda.threadIdx.x == 0:
        offsets[0] = 0
    _scan_single_block_chunks(values, offsets, 1, limit)


@cuda.jit(cache=True, lto=True)
def _add_tile_offsets(out, scanned_totals, shift, limit):
    """Add the scanned total of all previous tiles to every tile after the first."""
    tile = types.int64(cuda.blockIdx.x) + types.int64(1)
    base = scanned_totals[cuda.blockIdx.x]
    for item in range(cuda.threadIdx.x, SCAN_TILE, cuda.blockDim.x):
        position = tile * SCAN_TILE + item
        if position + shift < out.size:
            out[position + shift] = min(out[position + shift] + base, limit)


@cache
def _largest(dtype):
    """Return the largest value of the integer ``dtype``, where scans saturate.

    Cached: ``np.iinfo`` takes about two microseconds per call.
    """
    return int(np.iinfo(dtype).max)


def inclusive_scan(values, out, stream=None, *, shift=0, limit=None):
    """Write the inclusive prefix sum of integer ``values`` into ``out``.

    Sums are accumulated in int64. ``out`` may alias ``values`` and may be a
    slice, for example ``offsets[1:]`` to build CSR offsets. The scan runs as
    a block scan of tiles, a recursive scan of the tile totals and a
    correction pass. With ``shift=1``, ``out`` must have one more item than
    ``values``: its first item is set to zero and the sums follow it. Sums
    written to ``out`` saturate at ``limit``, the largest value of its dtype
    by default, so an overflow shows as that value.
    """
    if limit is None:
        limit = _largest(out.dtype)
    stream = as_stream(stream)
    n = values.size
    if not n:
        return
    if n <= SINGLE_SCAN_MAX and not shift:
        launch_kernel(_scan_single_tile, 1, SCAN_THREADS, stream, values, out, limit)
        return
    tiles = (n + SCAN_TILE - 1) // SCAN_TILE
    totals = empty(tiles, np.int64, stream=stream)
    launch_kernel(
        _scan_tiles, tiles, SCAN_THREADS, stream, values, out, totals, shift, limit
    )
    if tiles > 1:
        inclusive_scan(totals, totals, stream)
        launch_kernel(
            _add_tile_offsets,
            tiles - 1,
            SCAN_THREADS,
            stream,
            out,
            totals,
            shift,
            limit,
        )
    release_after(stream, totals)


def exclusive_offsets(counts, offsets, stream=None):
    """Write CSR ``offsets`` (length ``len(counts) + 1``) from integer ``counts``.

    ``offsets[0]`` is zero and ``offsets[i + 1]`` the sum of ``counts[:i + 1]``.
    Up to one tile of counts takes a single kernel launch. Offsets saturate
    at the largest value of their dtype, which marks an overflow.
    """
    stream = as_stream(stream)
    if not counts.size:
        fill(offsets, 0, stream)
        return
    if counts.size <= SINGLE_SCAN_MAX:
        launch_kernel(
            _scan_offsets_single_tile,
            1,
            SCAN_THREADS,
            stream,
            counts,
            offsets,
            _largest(offsets.dtype),
        )
        return
    inclusive_scan(counts, offsets, stream, shift=1)


@cuda.jit(cache=True, lto=True)
def normalize_radii(source, mode, out):
    """Convert radii to float32: absolute values (1), NaN for negatives (2) or as is."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        value = types.float32(source[position])
        if mode == 1:
            value = abs(value)
        elif mode == 2 and value < types.float32(0.0):
            value = types.float32(math.nan)
        out[position] = value


@cuda.jit(cache=True, lto=True)
def broadcast_normalize_radii(source, mode, out):
    """Broadcast a single device radius to ``out`` as normalized float32."""
    value = types.float32(source[0])
    if mode == 1:
        value = abs(value)
    elif mode == 2 and value < types.float32(0.0):
        value = types.float32(math.nan)
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = value
