"""Exact block-parallel 1-NN for small resident batches."""

from math import inf

import cupy as cp
from numba import cuda, float64, int64

from .device import _distance


_THREADS = 128
_WARPS = _THREADS // 32
_TILE = 2 * _THREADS


@cuda.jit(device=True, inline=True)
def _better(distance, index, best, winner):
    return index >= 0 and (winner < 0 or (distance, index) < (best, winner))


@cuda.jit(device=True, inline=True)
def _warp_min(distance, index):
    offset = 16
    while offset:
        other_d = cuda.shfl_down_sync(0xFFFFFFFF, distance, offset)
        other_i = cuda.shfl_down_sync(0xFFFFFFFF, index, offset)
        if _better(other_d, other_i, distance, index):
            distance, index = other_d, other_i
        offset //= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def _block_min(distance, index):
    distances = cuda.shared.array(_WARPS, float64)
    indices = cuda.shared.array(_WARPS, int64)
    thread = cuda.threadIdx.x
    distance, index = _warp_min(distance, index)
    if thread % 32 == 0:
        distances[thread // 32], indices[thread // 32] = distance, index
    cuda.syncthreads()
    if thread < 32:
        distance, index = inf, int64(-1)
        if thread < _WARPS:
            distance, index = distances[thread], indices[thread]
        distance, index = _warp_min(distance, index)
    return distance, index


@cuda.jit
def _tile_winners(points, ids, queries, bound, distances, indices):
    tile, query = cuda.blockIdx.x, cuda.blockIdx.y
    point = queries[query]
    best, winner = inf, int64(-1)
    first = tile * _TILE + cuda.threadIdx.x
    for slot in range(first, min(first + _TILE, len(ids)), _THREADS):
        distance = _distance(points, slot, point, 2.0)
        index = ids[slot]
        if (distance < bound or (bound == inf and distance == bound)) and _better(distance, index, best, winner):
            best, winner = distance, index
    best, winner = _block_min(best, winner)
    if cuda.threadIdx.x == 0:
        distances[query, tile], indices[query, tile] = best, winner


@cuda.jit
def _query_winners(tile_distances, tile_indices, distances, indices, counts):
    row = cuda.blockIdx.x
    best, winner = inf, int64(-1)
    for tile in range(cuda.threadIdx.x, tile_indices.shape[1], _THREADS):
        distance, index = tile_distances[row, tile], tile_indices[row, tile]
        if _better(distance, index, best, winner):
            best, winner = distance, index
    best, winner = _block_min(best, winner)
    if cuda.threadIdx.x == 0:
        distances[row, 0], indices[row, 0], counts[row] = best, winner, int(winner >= 0)


def query(points, ids, queries, bound, distances, indices, counts, stream):
    tiles = (len(points) + _TILE - 1) // _TILE
    scratch = cp.empty((len(queries), tiles), cp.float64), cp.empty((len(queries), tiles), cp.int64)
    args = tuple(cuda.as_cuda_array(array, sync=False) for array in (*scratch, distances, indices, counts))
    stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
    _tile_winners[(tiles, len(queries)), _THREADS, stream](points, ids, cuda.as_cuda_array(queries, sync=False),
                                                         bound, *args[:2])
    _query_winners[len(queries), _THREADS, stream](*args)
    return scratch
