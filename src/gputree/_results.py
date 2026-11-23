"""Radius results: CSR rows sorted by index, match distances and typed lists.

Rows are sorted and distances computed on the GPU by small Numba kernels.
Host results are wrapped in Numba typed lists, as numba-kdtree returns them.
"""

import math

from numba import cuda, float32, int32, njit, types
from numba.typed import List

from ._arithmetic import coordinate_squared_distance
from ._device import as_numba, launch_kernel

SORT_TILE = 2048
"""Longest row sorted in shared memory; longer rows are sorted in place."""

SORT_THREADS = 256
LARGEST = 0x7FFFFFFF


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
    value = indices[start + lane] if lane < length else int32(LARGEST)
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
    tile = cuda.shared.array(SORT_TILE, int32)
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


@cuda.jit(cache=True)
def _distances_kernel(points, queries, offsets, indices, distances):
    """Compute the Euclidean distance of every match of one query per thread."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        point = queries[query]
        for slot in range(offsets[query], offsets[query + 1]):
            squared = coordinate_squared_distance(
                points, indices[slot], point, points.shape[1]
            )
            distances[slot] = math.sqrt(float32(squared))


def match_distances(points, queries, offsets, indices, distances, stream):
    """Write the Euclidean distance of every CSR match to its query into ``distances``.

    ``points`` holds the coordinates in their original order. Distances use
    the arithmetic of the searches (see :mod:`gputree._stack_search`).
    """
    if len(queries):
        launch_kernel(
            _distances_kernel,
            (len(queries) + 127) // 128,
            128,
            stream,
            *as_numba(points, queries, offsets, indices, distances),
        )


@njit(cache=True)
def rows_to_list(flat, offsets):
    """Split CSR rows into a Numba typed list of int32 views of ``flat``.

    Rows do not overlap, so writing to one never changes another. Every row
    keeps ``flat`` alive, which must not be reused while any row lives.
    """
    n_rows = len(offsets) - 1
    rows = List.empty_list(types.int32[::1], allocated=n_rows)
    for query in range(n_rows):
        rows.append(flat[offsets[query] : offsets[query + 1]])
    return rows


@njit(cache=True)
def counts_to_list(counts):
    """Wrap every count in a one-element int32 view of ``counts``, as numba-kdtree.

    ``counts`` is kept alive by the rows and must not be reused.
    """
    rows = List.empty_list(types.int32[::1], allocated=len(counts))
    for query in range(len(counts)):
        rows.append(counts[query : query + 1])
    return rows
