"""Small helpers for the engine: the reported bounding box and CSR row sorting."""

import numpy as np
from numba import cuda, int64

from ._device import as_host, as_numba, launch_kernel

SORT_TILE = 2048
"""Longest row sorted in shared memory; longer rows are sorted in place."""

SORT_THREADS = 256
LARGEST = 0x7FFFFFFFFFFFFFFF


def reported_bounding_box(root_bbox, lower, upper):
    """Return the tree's reported box: ``root_bbox`` if given, else the data's."""
    if root_bbox is None:
        return np.stack((lower, upper))
    return check_root_bbox(root_bbox, lower, upper, lower.dtype)


def check_root_bbox(root_bbox, lower, upper, dtype):
    """Return ``root_bbox`` as a host array after checking it.

    It must have the tree's ``dtype`` and enclose the data.
    """
    bbox = as_host(root_bbox)
    if bbox.dtype != dtype:
        raise TypeError(
            f"root_bbox must have the tree's dtype {dtype}, got {bbox.dtype}"
        )
    if bbox.shape != (2, len(lower)):
        raise ValueError(
            f"root_bbox must have shape (2, {len(lower)}), got {bbox.shape}"
        )
    if not (bbox[0] <= bbox[1]).all() or not (
        (bbox[0] <= lower).all() and (upper <= bbox[1]).all()
    ):
        raise ValueError("root_bbox must enclose the data")
    return bbox


@cuda.jit(cache=True)
def _sort_short_rows(offsets, indices):
    """Sort every row of at most 32 entries with one warp, in registers."""
    thread = cuda.grid(1)
    row = thread // 32
    lane = thread % 32
    if row >= offsets.size - 1:
        return
    start = offsets[row]
    length = offsets[row + 1] - start
    if length <= 1 or length > 32:
        return
    value = indices[start + lane] if lane < length else int64(LARGEST)
    width = 2
    while width <= 32:
        stride = width // 2
        while stride:
            other = cuda.shfl_xor_sync(0xFFFFFFFF, value, stride)
            keep_smaller = ((lane & width) == 0) == ((lane & stride) == 0)
            if (other < value) == keep_smaller:
                value = other
            stride //= 2
        width *= 2
    if lane < length:
        indices[start + lane] = value


@cuda.jit(device=True, inline=True)
def _sort_in_place(values, length):
    """Sort ``values[:length]`` with all threads of the block.

    This is the bitonic network whose comparators all point the same way:
    each merge first compares mirrored entries, then halves. Entries past
    ``length`` act as infinity, so their comparators are skipped.
    """
    thread = cuda.threadIdx.x
    padded = 1
    while padded < length:
        padded *= 2
    width = 2
    while width <= padded:
        stride = width - 1
        while True:
            for item in range(thread, padded, cuda.blockDim.x):
                partner = item ^ stride
                if item < partner < length and values[partner] < values[item]:
                    values[item], values[partner] = values[partner], values[item]
            cuda.syncthreads()
            stride = width // 4 if stride == width - 1 else stride // 2
            if stride == 0:
                break
        width *= 2


@cuda.jit(cache=True)
def _sort_long_rows(offsets, indices):
    """Sort every row of more than 32 entries with one block."""
    tile = cuda.shared.array(SORT_TILE, int64)
    row = cuda.blockIdx.x
    start = offsets[row]
    length = offsets[row + 1] - start
    if length <= 32:
        return
    if length > SORT_TILE:
        _sort_in_place(indices[start : start + length], length)
        return
    for item in range(cuda.threadIdx.x, length, cuda.blockDim.x):
        tile[item] = indices[start + item]
    cuda.syncthreads()
    _sort_in_place(tile, length)
    for item in range(cuda.threadIdx.x, length, cuda.blockDim.x):
        indices[start + item] = tile[item]


def sort_rows(offsets, indices, stream):
    """Sort every CSR row of original indices in place on the device."""
    rows = len(offsets) - 1
    if rows <= 0 or not len(indices):
        return
    arrays = as_numba(offsets, indices)
    launch_kernel(_sort_short_rows, (rows + 3) // 4, 128, stream, *arrays)
    launch_kernel(_sort_long_rows, rows, SORT_THREADS, stream, *arrays)
