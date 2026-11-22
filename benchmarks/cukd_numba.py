"""Literal Numba-CUDA port of cudaKDTree's stack-based traversal.

This module ports cudaKDTree's ``traverse_default`` and its result objects
(closest point, fixed and heap candidate lists, count, fill) onto gputree's
box tree. It works in float32 only and is not exact. It is kept for
comparisons and register measurements, not as library code.
"""

import math
from functools import cache

import numpy as np
from numba import cuda, float32, int32, int64, uint32, uint64
from numba.cuda import libdevice

THREADS = 128
STACK = 30
_U32 = np.uint32
_U64 = np.uint64


@cache
def _make_get_coord(dimensions):
    """Build ``get_coord(q, d)`` like cudaKDTree's coordinate access."""
    if dimensions <= 4:

        @cuda.jit(device=True, inline=True)
        def get_coord(q, d):
            value = q[0]
            for axis in range(1, dimensions):
                if d == axis:
                    value = q[axis]
            return value

    else:

        @cuda.jit(device=True, inline=True)
        def get_coord(q, d):
            return q[d]

    return get_coord


@cache
def _make_sqr_distance(dimensions):
    """Build the squared Euclidean distance between a packed row and q."""

    @cuda.jit(device=True, inline=True)
    def sqr_distance(points, row, q):
        res = float32(0.0)
        for i in range(dimensions):
            diff = points[row, i] - q[i]
            res += diff * diff
        return res

    return sqr_distance


@cuda.jit(device=True, inline=True)
def _encode(f, i):
    """Pack a float32 distance and an int32 id into one uint64."""
    high = _U64(_U32(libdevice.float_as_int(f))) << _U64(32)
    return high | _U64(_U32(i))


@cuda.jit(device=True, inline=True)
def _decode_dist2(v):
    """Return the float32 distance stored in the high 32 bits."""
    return libdevice.int_as_float(int32(uint32(v >> _U64(32))))


@cuda.jit(device=True, inline=True)
def _decode_id(v):
    """Return the int32 id stored in the low 32 bits."""
    return int32(uint32(v & _U64(0xFFFFFFFF)))


@cache
def _make_traversal(dimensions, process):
    """Build the stack walk of ``traverse_default`` around ``process``.

    ``process(fs, is_, es, aux, ids, row, d2)`` handles one candidate and
    returns the new cull distance. ``fs``, ``is_`` and ``es`` are the small
    local arrays that hold the result state.
    """
    get_coord = _make_get_coord(dimensions)
    sqr_distance = _make_sqr_distance(dimensions)

    @cuda.jit(device=True, inline=True)
    def traverse(
        q,
        points,
        split_axes,
        split_values,
        buckets,
        n,
        depth,
        cull,
        fs,
        is_,
        es,
        aux,
        ids,
    ):
        nodes = cuda.local.array(STACK, int32)
        dists = cuda.local.array(STACK, float32)
        top = int32(0)
        node = int32(1)
        while True:
            while node < buckets:
                axis = split_axes[node]
                coord = get_coord(q, axis)
                diff = coord - split_values[node]
                near = int32(2 * node)
                if not coord < split_values[node]:
                    near += int32(1)
                far = near ^ int32(1)
                d2plane = diff * diff
                if d2plane < cull:
                    nodes[top] = far
                    dists[top] = d2plane
                    top += int32(1)
                node = near
            b = int64(node - buckets)
            start = int32((b * n) >> depth)
            stop = int32(((b + int64(1)) * n) >> depth)
            for row in range(start, stop):
                cull = process(fs, is_, es, aux, ids, row, sqr_distance(points, row, q))
            found = False
            while top > 0:
                top -= int32(1)
                if dists[top] >= cull:
                    continue
                node = nodes[top]
                found = True
                break
            if not found:
                return

    return traverse


# ---------------------------------------------------------------- results


@cuda.jit(device=True, inline=True)
def _fcp_process(fs, is_, es, aux, ids, row, d2):
    if d2 < fs[0]:
        fs[0] = d2
        is_[0] = row
    return fs[0]


@cuda.jit(device=True, inline=True)
def _count_process(fs, is_, es, aux, ids, row, d2):
    if d2 <= fs[0]:
        is_[0] += int32(1)
    return fs[1]


@cuda.jit(device=True, inline=True)
def _fill_process(fs, is_, es, aux, ids, row, d2):
    if d2 <= fs[0]:
        aux[is_[0]] = ids[row]
        is_[0] += int32(1)
    return fs[1]


@cache
def _make_fixed_process(k):
    @cuda.jit(device=True, inline=True)
    def process(fs, is_, es, aux, ids, row, d2):
        v = _encode(d2, row)
        for i in range(k):
            vmax = max(es[i], v)
            vmin = min(es[i], v)
            es[i] = vmin
            v = vmax
        return _decode_dist2(es[k - 1])

    return process


@cache
def _make_heap_process(k):
    @cuda.jit(device=True, inline=True)
    def process(fs, is_, es, aux, ids, row, d2):
        e = _encode(d2, row)
        if e < es[0]:
            pos = int32(0)
            while True:
                largest_value = _U64(0xFFFFFFFFFFFFFFFF)
                first = int32(2 * pos + 1)
                largest = int32(k)
                if first < k:
                    largest = first
                    largest_value = es[first]
                second = first + int32(1)
                if second < k and es[second] > largest_value:
                    largest = second
                    largest_value = es[second]
                if largest == k or largest_value < e:
                    es[pos] = e
                    break
                es[pos] = largest_value
                pos = largest
        return _decode_dist2(es[0])

    return process


# ---------------------------------------------------------------- kernels


@cache
def fcp(dimensions):
    """Return the closest-point kernel for ``dimensions`` (k = 1).

    Launch as ``kernel[blocks, 128](q, points, ids, split_axes, split_values,
    buckets, depth, ids_out, dist_out)``.
    """
    traverse = _make_traversal(dimensions, _fcp_process)

    @cuda.jit
    def kernel(
        q, points, ids, split_axes, split_values, buckets, depth, ids_out, dist_out
    ):
        t = cuda.grid(1)
        if t >= q.shape[0]:
            return
        qp = cuda.local.array(dimensions, float32)
        for i in range(dimensions):
            qp[i] = q[t, i]
        fs = cuda.local.array(2, float32)
        is_ = cuda.local.array(2, int32)
        es = cuda.local.array(1, uint64)
        fs[0] = float32(math.inf)
        is_[0] = int32(-1)
        n = int64(points.shape[0])
        traverse(
            qp,
            points,
            split_axes,
            split_values,
            buckets,
            n,
            depth,
            fs[0],
            fs,
            is_,
            es,
            ids_out,
            ids,
        )
        ids_out[t] = int64(-1) if is_[0] < 0 else ids[is_[0]]
        dist_out[t] = math.sqrt(fs[0])

    return kernel


@cache
def knn(dimensions, k, heap):
    """Return the k-NN kernel using a heap list (``heap``) or a fixed list.

    Launch as ``kernel[blocks, 128](q, points, ids, split_axes, split_values,
    buckets, depth, ids_out, dist_out)`` with ``(nq, k)`` outputs.
    """
    process = _make_heap_process(k) if heap else _make_fixed_process(k)
    traverse = _make_traversal(dimensions, process)

    @cuda.jit
    def kernel(
        q, points, ids, split_axes, split_values, buckets, depth, ids_out, dist_out
    ):
        t = cuda.grid(1)
        if t >= q.shape[0]:
            return
        qp = cuda.local.array(dimensions, float32)
        for i in range(dimensions):
            qp[i] = q[t, i]
        fs = cuda.local.array(2, float32)
        is_ = cuda.local.array(2, int32)
        es = cuda.local.array(k, uint64)
        for i in range(k):
            es[i] = _encode(float32(math.inf), int32(-1))
        n = int64(points.shape[0])
        traverse(
            qp,
            points,
            split_axes,
            split_values,
            buckets,
            n,
            depth,
            _decode_dist2(es[0] if heap else es[k - 1]),
            fs,
            is_,
            es,
            ids_out,
            ids,
        )
        for i in range(k):
            j = _decode_id(es[i])
            ids_out[t, i] = int64(-1) if j < 0 else ids[j]
            dist_out[t, i] = math.sqrt(_decode_dist2(es[i]))

    return kernel


@cache
def count(dimensions):
    """Return the kernel counting points within ``radius`` of each query.

    Launch as ``kernel[blocks, 128](q, points, ids, split_axes, split_values,
    buckets, depth, radius, counts)``.
    """
    traverse = _make_traversal(dimensions, _count_process)

    @cuda.jit
    def kernel(
        q, points, ids, split_axes, split_values, buckets, depth, radius, counts
    ):
        t = cuda.grid(1)
        if t >= q.shape[0]:
            return
        qp = cuda.local.array(dimensions, float32)
        for i in range(dimensions):
            qp[i] = q[t, i]
        fs = cuda.local.array(2, float32)
        is_ = cuda.local.array(2, int32)
        es = cuda.local.array(1, uint64)
        fs[0] = radius * radius
        fs[1] = libdevice.nextafterf(fs[0], float32(math.inf))
        is_[0] = int32(0)
        n = int64(points.shape[0])
        traverse(
            qp,
            points,
            split_axes,
            split_values,
            buckets,
            n,
            depth,
            fs[1],
            fs,
            is_,
            es,
            counts,
            ids,
        )
        counts[t] = is_[0]

    return kernel


@cache
def fill(dimensions):
    """Return the kernel writing the ids of points within ``radius``.

    Launch as ``kernel[blocks, 128](q, points, ids, split_axes, split_values,
    buckets, depth, radius, offsets, out)``.
    """
    traverse = _make_traversal(dimensions, _fill_process)

    @cuda.jit
    def kernel(
        q, points, ids, split_axes, split_values, buckets, depth, radius, offsets, out
    ):
        t = cuda.grid(1)
        if t >= q.shape[0]:
            return
        qp = cuda.local.array(dimensions, float32)
        for i in range(dimensions):
            qp[i] = q[t, i]
        fs = cuda.local.array(2, float32)
        is_ = cuda.local.array(2, int32)
        es = cuda.local.array(1, uint64)
        fs[0] = radius * radius
        fs[1] = libdevice.nextafterf(fs[0], float32(math.inf))
        is_[0] = offsets[t]
        n = int64(points.shape[0])
        traverse(
            qp,
            points,
            split_axes,
            split_values,
            buckets,
            n,
            depth,
            fs[1],
            fs,
            is_,
            es,
            out,
            ids,
        )

    return kernel
