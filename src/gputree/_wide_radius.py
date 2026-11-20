"""Exact radius counts with warp-parallel reject and bulk acceptance."""

from functools import lru_cache
import cupy as cp
from numba import cuda, float32, int32, int64, uint32

from ._radius_tiles import _stream, _views
from ._warp import MASK
from .device import _distance

from ._wide_tree import _clearly_outside, _screen


@cuda.jit(device=True, inline=True)
def _clearly_inside(squared, lower_limit):
    return 1e-20 < squared < lower_limit


@lru_cache(maxsize=None)
def _count_kernel(dimensions, bits):
    @cuda.jit
    def count(points, ranges, lower, upper, depth, queries, radii, counts):
        thread = cuda.grid(1)
        query, lane = thread // 32, thread % 32
        if query >= len(queries):
            return
        radius = radii[query]
        if radius < 0.0 or radius != radius:
            if lane == 0:
                counts[query] = 0
            return
        point = queries[query]
        limit_sq = radius * radius
        upper_limit = _screen(radius)
        lower_limit = float32(limit_sq * (1.0 - 2.0**-16)) if 1e-20 < limit_sq < 1e20 else float32(0.0)
        leaves = len(ranges)
        node = int32(1)
        level = 0
        saved_base, saved_mask = int32(0), uint32(0)
        total = int64(0)
        while node:
            if node < leaves:
                remaining = depth - level * bits
                shift = max(0, remaining - bits)
                width = 1 << (remaining - shift)
                base = node * width
                child = base + lane
                partial = False
                if lane < width:
                    near_sq, far_sq = float32(0.0), float32(0.0)
                    for axis in range(dimensions):
                        a = lower[axis, child] - point[axis]
                        b = point[axis] - upper[axis, child]
                        near = max(float32(0.0), a, b)
                        far = max(abs(a), abs(b))
                        near_sq += near * near
                        far_sq += far * far
                    if _clearly_inside(far_sq, lower_limit):
                        begin = (child << shift) - leaves
                        end = begin + (1 << shift)
                        total += ranges[end - 1, 1] - ranges[begin, 0]
                    else:
                        partial = not _clearly_outside(near_sq, upper_limit)
                mask = uint32(cuda.ballot_sync(MASK, partial))
                if mask:
                    chosen = cuda.ffs(mask) - 1
                    if lane == level:
                        saved_base = int32(base)
                        saved_mask = mask & (mask - uint32(1))
                    node = int32(base + chosen)
                    level += 1
                    continue
            else:
                start, stop = ranges[node - leaves, 0], ranges[node - leaves, 1]
                for j in range(start + lane, stop, 32):
                    squared = float32(0.0)
                    for axis in range(dimensions):
                        delta = points[j, axis] - point[axis]
                        squared += delta * delta
                    if _clearly_inside(squared, lower_limit):
                        total += 1
                    elif not _clearly_outside(squared, upper_limit):
                        total += int(_distance(points, j, point, 2.0) <= radius)

            node = int32(0)
            while level:
                level -= 1
                mask = uint32(cuda.shfl_sync(MASK, int32(saved_mask), level))
                if mask:
                    base = cuda.shfl_sync(MASK, saved_base, level)
                    chosen = cuda.ffs(mask) - 1
                    if lane == level:
                        saved_mask = mask & (mask - uint32(1))
                    node = int32(base + chosen)
                    level += 1
                    break

        stride = 16
        while stride:
            total += cuda.shfl_down_sync(MASK, total, stride)
            stride //= 2
        if lane == 0:
            counts[query] = total

    return count


def count_into(geometry, queries, radii, counts, stream):
    (points, _, ranges, lower, upper, _, _), depth = geometry
    kernel = _count_kernel(queries.shape[1], 4)
    kernel[(len(queries) + 3) // 4, 128, _stream(stream)](
        points, ranges, lower, upper, depth, *_views(queries, radii, counts),
    )


def count(layout, queries, radii, fanout, stream):
    points, _, ranges, lower, upper, _, _ = layout
    n, dimensions = queries.shape
    counts = cp.empty(n, cp.int64)
    if n:
        kernel = _count_kernel(dimensions, fanout.bit_length() - 1)
        kernel[(n + 3) // 4, 128, _stream(stream)](
            *_views(points, ranges, lower, upper), len(ranges).bit_length() - 1,
            *_views(queries, radii, counts),
        )
    return counts
