"""Collective construction of small k-d trees inside a CUDA block."""

from numba import cuda, int32

from .device import DeviceView, _pivot_index

BLOCK_THREADS = 128


@cuda.jit(device=True)
def build_block(points, heap, indices, axes):
    """Build one tree per 128-thread block in caller-owned device storage.

    Every thread must call this routine with the same non-overlapping buffers.
    points and heap have shape (n, m), indices has length n, and axes has
    at least n.bit_length() elements. Supports 0 <= n <= 128 and m > 0.
    """
    tags = cuda.shared.array(BLOCK_THREADS, int32)
    ids = cuda.shared.array(BLOCK_THREADS, int32)
    tid = cuda.threadIdx.x
    if tid < 8 and (1 << tid) <= points.shape[0]:
        axes[tid] = tid % points.shape[1]
    _build_shared(points, heap, indices, axes, tags, ids)
    return DeviceView(heap, indices, axes)


@cuda.jit
def _build_small_tree(points, heap, indices, axes):
    tags = cuda.shared.array(512, int32)
    ids = cuda.shared.array(512, int32)
    _build_shared(points, heap, indices, axes, tags, ids)


@cuda.jit(device=True)
def _build_shared(points, heap, indices, axes, tags, ids):
    tid = cuda.threadIdx.x
    n, dimensions = points.shape
    span = 1
    while (span << 1) <= n:
        span <<= 1
    pad = span if n == span else span << 1
    if tid < pad:
        ids[tid] = tid
        tags[tid] = 0 if tid < n else n
    cuda.syncthreads()

    last = n - (span - 1)
    base = 0
    level = 0
    while span > 0 and n:
        axis = axes[level]
        if span > 1:
            width = 2
            while width <= pad:
                stride = width >> 1
                while stride:
                    other = tid ^ stride
                    if tid < pad and other > tid:
                        a, b = tags[tid], tags[other]
                        i, j = ids[tid], ids[other]
                        greater = a > b
                        if a == b:
                            if 0 <= a < n:
                                x, y = points[i, axis], points[j, axis]
                                greater = x > y or (x == y and i > j)
                            else:
                                greater = i > j
                        if greater == ((tid & width) == 0):
                            tags[tid], tags[other] = b, a
                            ids[tid], ids[other] = j, i
                    cuda.syncthreads()
                    stride >>= 1
                width <<= 1

        if tid < n and tags[tid] >= 0:
            node = tags[tid]
            pivot = _pivot_index(node, base, span, last)
            if tid == pivot or span == 1:
                original = ids[tid]
                indices[node] = original
                for d in range(dimensions):
                    heap[node, d] = points[original, d]
                tags[tid] = -1
            else:
                tags[tid] = 2 * node + 1 + int(tid > pivot)
        cuda.syncthreads()
        base = 2 * base + 1
        level += 1
        span >>= 1

