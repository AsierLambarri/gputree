"""Warp sorting and merging for exact (distance, original ID) pairs."""

from numba import cuda


MASK = 0xFFFFFFFF
MISSING = 0x7FFFFFFFFFFFFFFF


@cuda.jit(device=True, inline=True)
def _insert_warp(row_d, row_i, previous, previous_id, distance, index):
    if (distance, index) < (previous, previous_id):
        return previous, previous_id
    if (distance, index) < (row_d, row_i):
        return distance, index
    return row_d, row_i


@cuda.jit(device=True, inline=True)
def _exchange(distance, index, stride, take_lower):
    other = cuda.shfl_xor_sync(MASK, distance, stride)
    other_id = cuda.shfl_xor_sync(MASK, index, stride)
    if ((other, other_id) < (distance, index)) == take_lower:
        return other, other_id
    return distance, index


@cuda.jit(device=True, inline=True)
def _sort_warp(distance, index, lane):
    width = 2
    while width <= 32:
        stride = width // 2
        while stride:
            lower = ((lane & width) == 0) == ((lane & stride) == 0)
            distance, index = _exchange(distance, index, stride, lower)
            stride //= 2
        width *= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def _merge_bitonic(distance, index, lane):
    stride = 16
    while stride:
        distance, index = _exchange(distance, index, stride, (lane & stride) == 0)
        stride //= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def _merge_split(distance, index, candidate, original, lane):
    other = cuda.shfl_sync(MASK, candidate, 31 - lane)
    other_id = cuda.shfl_sync(MASK, original, 31 - lane)
    if (other, other_id) < (distance, index):
        return other, other_id, distance, index
    return distance, index, other, other_id
