"""Warp-wide reductions and sorted runs of ``(distance, index)`` pairs.

A *run* holds 32 pairs sorted in ascending order, one per lane, so lane ``i``
holds rank ``i``. Missing entries are ``(inf, MISSING)`` and sort last.
"""

from numba import cuda

FULL_MASK = 0xFFFFFFFF
MISSING = 0x7FFFFFFFFFFFFFFF


@cuda.jit(device=True, inline=True)
def warp_min_pair(distance, index):
    """Return the smallest ``(distance, index)`` pair of the warp in every lane."""
    offset = 16
    while offset:
        other_distance = cuda.shfl_xor_sync(FULL_MASK, distance, offset)
        other_index = cuda.shfl_xor_sync(FULL_MASK, index, offset)
        if (other_distance, other_index) < (distance, index):
            distance, index = other_distance, other_index
        offset //= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def warp_argmin(value, lane):
    """Return the lane holding the smallest ``value``, preferring lower lanes."""
    best = lane
    offset = 16
    while offset:
        other_value = cuda.shfl_xor_sync(FULL_MASK, value, offset)
        other_lane = cuda.shfl_xor_sync(FULL_MASK, best, offset)
        if (other_value, other_lane) < (value, best):
            value, best = other_value, other_lane
        offset //= 2
    return best


@cuda.jit(device=True, inline=True)
def _exchange(distance, index, stride, keep_smaller):
    """Swap with the lane ``stride`` away if that keeps the wanted order."""
    other_distance = cuda.shfl_xor_sync(FULL_MASK, distance, stride)
    other_index = cuda.shfl_xor_sync(FULL_MASK, index, stride)
    if ((other_distance, other_index) < (distance, index)) == keep_smaller:
        return other_distance, other_index
    return distance, index


@cuda.jit(device=True, inline=True)
def sort_run(distance, index, lane):
    """Sort one pair per lane into an ascending run (bitonic sort)."""
    width = 2
    while width <= 32:
        stride = width // 2
        while stride:
            keep_smaller = ((lane & width) == 0) == ((lane & stride) == 0)
            distance, index = _exchange(distance, index, stride, keep_smaller)
            stride //= 2
        width *= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def merge_bitonic(distance, index, lane):
    """Sort a bitonic sequence held one pair per lane."""
    stride = 16
    while stride:
        distance, index = _exchange(distance, index, stride, (lane & stride) == 0)
        stride //= 2
    return distance, index


@cuda.jit(device=True, inline=True)
def split_runs(distance, index, other_distance, other_index, lane):
    """Split two ascending runs into their 32 smallest and 32 largest pairs.

    Both results are bitonic; sort them with :func:`merge_bitonic`.
    """
    reversed_distance = cuda.shfl_sync(FULL_MASK, other_distance, 31 - lane)
    reversed_index = cuda.shfl_sync(FULL_MASK, other_index, 31 - lane)
    if (reversed_distance, reversed_index) < (distance, index):
        return reversed_distance, reversed_index, distance, index
    return distance, index, reversed_distance, reversed_index


@cuda.jit(device=True, inline=True)
def insert_into_run(
    distance, index, below_distance, below_index, candidate, candidate_index
):
    """Return this lane's entry after inserting one candidate into a run.

    ``below_*`` is the entry of the previous lane, or ``-inf`` for lane 0.
    """
    if (candidate, candidate_index) < (below_distance, below_index):
        return below_distance, below_index
    if (candidate, candidate_index) < (distance, index):
        return candidate, candidate_index
    return distance, index
