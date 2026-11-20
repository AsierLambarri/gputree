"""Compiled scalar and cooperative scans for contiguous leaf ranges."""

from functools import lru_cache
from math import inf

from numba import cuda, int64, uint32

from gputree._bounds import _classify_box, _compare_euclidean_sq
from gputree._query import _offer, _sift_down
from gputree._tiled import _warp_min
from gputree._warp import MASK, MISSING, _merge_bitonic, _merge_split, _sort_warp
from gputree.device import _distance, _euclidean_sq


START, STOP, PARENT, LEFT, RIGHT, AXIS = range(6)
NEAREST, COUNT, FILL = range(3)


@cuda.jit(device=True, inline=True)
def _match(points, index, point, radius, squared_radius):
    value = _euclidean_sq(points, index, point)
    relation = _compare_euclidean_sq(value, radius, squared_radius)
    return relation < 0 or (relation == 0 and _distance(points, index, point, 2.0) <= radius)


@lru_cache(maxsize=None)
def scan(mode, cooperative, dimensions, register_width=0):
    @cuda.jit
    def kernel(points, ids, lower, upper, nodes, pivots, queries, radius,
               distances, indices, counts, offsets, flat):
        width = 32 if cooperative else 1
        thread = cuda.grid(1)
        i, lane = thread // width, thread % width
        if i >= len(queries) or (mode == FILL and offsets[len(queries)] > len(flat)):
            return
        point = queries[i]
        k = distances.shape[1]
        row_d, row_i = distances[i], indices[i]
        best, winner = inf, int64(-1)
        first_d, first_i = inf, int64(MISSING)
        second_d, second_i = inf, int64(MISSING)
        size = 0
        slot = offsets[i] if mode == FILL else 0
        cutoff = inf if mode == NEAREST else radius
        cutoff_sq = cutoff * cutoff
        node = 0 if len(points) and cutoff >= 0.0 else -1
        previous = -1
        while node >= 0:
            parent, left, start, stop = nodes[node, PARENT], nodes[node, LEFT], nodes[node, START], nodes[node, STOP]
            entering = previous == parent
            next_node = parent
            relation = 0
            if mode != NEAREST and entering:
                relation = _classify_box(lower, upper, node, point, cutoff, cutoff_sq, True, dimensions)
            if relation > 0:
                if mode == FILL:
                    for j in range(start + lane, stop, width):
                        flat[slot + j - start] = ids[j]
                slot += stop - start
            elif relation == 0 and left >= 0:
                right, axis = nodes[node, RIGHT], nodes[node, AXIS]
                near, far = (left, right) if point[axis] <= pivots[node] else (right, left)
                if entering:
                    next_node = near
                elif previous == near:
                    if mode != NEAREST or _classify_box(lower, upper, far, point, cutoff, cutoff_sq,
                                                       False, dimensions) >= 0:
                        next_node = far
            elif relation == 0 and entering:
                for first in range(start, stop, width):
                    j = first + lane
                    if mode == NEAREST:
                        distance, index = inf, int64(-1)
                        if j < stop:
                            distance, index = _distance(points, j, point, 2.0), ids[j]
                        if k == 1:
                            if cooperative:
                                distance, index = _warp_min(distance, index)
                                distance = cuda.shfl_sync(MASK, distance, 0)
                                index = cuda.shfl_sync(MASK, index, 0)
                            if index >= 0 and (winner < 0 or (distance, index) < (best, winner)):
                                best, winner = distance, index
                                cutoff, cutoff_sq = best, best * best
                        elif register_width:
                            if index < 0 or distance > cutoff:
                                distance, index = inf, int64(MISSING)
                            if cuda.ballot_sync(MASK, index != MISSING):
                                distance, index = _sort_warp(distance, index, lane)
                                if register_width == 64:
                                    low, low_id, _, _ = _merge_split(second_d, second_i, distance, index, lane)
                                    distance, index = _merge_bitonic(low, low_id, lane)
                                low, low_id, high, high_id = _merge_split(first_d, first_i, distance, index, lane)
                                first_d, first_i = _merge_bitonic(low, low_id, lane)
                                if register_width == 64:
                                    second_d, second_i = _merge_bitonic(high, high_id, lane)
                                    cutoff = cuda.shfl_sync(MASK, second_d, 31)
                                else:
                                    cutoff = cuda.shfl_sync(MASK, first_d, register_width - 1)
                                cutoff_sq = cutoff * cutoff
                        elif cooperative:
                            pending = uint32(cuda.ballot_sync(MASK, index >= 0 and distance <= cutoff))
                            while pending:
                                selected = cuda.ffs(pending) - 1
                                candidate = cuda.shfl_sync(MASK, distance, selected)
                                original = cuda.shfl_sync(MASK, index, selected)
                                if lane == 0:
                                    size = _offer(row_d, row_i, size, candidate, original)
                                pending = uint32(pending & (pending - uint32(1)))
                            if lane == 0 and size == k:
                                cutoff = row_d[0]
                            cutoff = cuda.shfl_sync(MASK, cutoff, 0)
                            cutoff_sq = cutoff * cutoff
                        elif distance <= cutoff:
                            size = _offer(row_d, row_i, size, distance, index)
                            if size == k:
                                cutoff, cutoff_sq = row_d[0], row_d[0] * row_d[0]
                    else:
                        match = j < stop and _match(points, j, point, cutoff, cutoff_sq)
                        if cooperative:
                            matches = cuda.ballot_sync(MASK, match)
                            if mode == FILL and match:
                                bit = uint32(1) << uint32(lane)
                                flat[slot + cuda.popc(matches & (bit - uint32(1)))] = ids[j]
                            slot += cuda.popc(matches)
                        elif match:
                            if mode == FILL:
                                flat[slot] = ids[j]
                            slot += 1
            previous, node = node, next_node

        if register_width:
            found = cuda.popc(cuda.ballot_sync(MASK, lane < register_width and first_i != MISSING))
            if lane < register_width:
                row_d[lane], row_i[lane] = first_d, -1 if first_i == MISSING else first_i
            if register_width == 64:
                row_d[lane + 32], row_i[lane + 32] = second_d, -1 if second_i == MISSING else second_i
                found += cuda.popc(cuda.ballot_sync(MASK, second_i != MISSING))
            if lane == 0:
                counts[i] = found
            return
        if lane == 0:
            if mode == NEAREST and k == 1:
                row_d[0], row_i[0], counts[i] = best, winner, int(winner >= 0)
            elif mode == NEAREST:
                for end in range(size - 1, 0, -1):
                    row_d[0], row_d[end] = row_d[end], row_d[0]
                    row_i[0], row_i[end] = row_i[end], row_i[0]
                    _sift_down(row_d, row_i, 0, end)
                for j in range(size, k):
                    row_d[j], row_i[j] = inf, -1
                counts[i] = size
            elif mode == COUNT:
                counts[i] = slot

    return kernel
