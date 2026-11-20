"""Collective construction of small k-d trees inside a CUDA block."""

from numba import cuda, int32, int64

from .device import DeviceView

BLOCK_THREADS = 128


@cuda.jit(device=True, inline=True)
def _pivot_index(node, base, span, last):
    # A subtree spans full levels plus up to span entries on the last level.
    ordinal = node - base
    leftmost = ordinal * span
    start = base + ordinal * (span - 1) + min(last, leftmost)
    half = span // 2
    left_size = half - 1 + min(half, max(0, last - leftmost))
    return start + left_size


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


@cuda.jit
def finish_subtrees(points, sorted_ids, permutation, axes, base, span, last, level, balanced):
    tags = cuda.shared.array(512, int32)
    ids = cuda.shared.array(512, int64)
    subtree = cuda.blockIdx.x
    # The last global sort grouped IDs by parent. Retagging left the
    # parent's pivot between its left and right child ranges.
    parent_base = (base - 1) // 2
    ordinal = subtree // 2
    parent_span = 2 * span
    if subtree % 2:
        start = _pivot_index(parent_base + ordinal, parent_base, parent_span, last) + 1
    else:
        start = parent_base + ordinal * (parent_span - 1) + min(last, ordinal * parent_span)
    local_last = min(span, max(0, last - subtree * span))
    n = span - 1 + local_last
    _partition(points, points, permutation, axes, tags, ids, n, span,
               sorted_ids, start, base + subtree, level, False, balanced)


@cuda.jit(device=True)
def _build_shared(points, heap, indices, axes, tags, ids):
    n = points.shape[0]
    span = 1
    while (span << 1) <= n:
        span <<= 1
    _partition(points, heap, indices, axes, tags, ids, n, span,
               indices, 0, 0, 0, True, True)


@cuda.jit(device=True)
def _partition(points, heap, indices, axes, tags, ids, n, span,
               sorted_ids, start, root, level, write_points, balanced):
    tid = cuda.threadIdx.x
    pad = span if n <= span else span << 1
    if tid < pad:
        original = tid
        if not write_points and tid < n:
            original = sorted_ids[start + tid]
        ids[tid] = original
        tags[tid] = 0 if tid < n else n
    cuda.syncthreads()

    last = n - (span - 1)
    base = 0
    global_base = root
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
                        if a == b and 0 <= a < n:
                            x, y = points[i, axis], points[j, axis]
                            greater = x > y or (balanced and x == y and i > j)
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
                destination = global_base + node - base
                indices[destination] = original
                if write_points:
                    for d in range(points.shape[1]):
                        heap[destination, d] = points[original, d]
                tags[tid] = -1
            else:
                tags[tid] = 2 * node + 1 + int(tid > pivot)
        cuda.syncthreads()
        base = 2 * base + 1
        global_base = 2 * global_base + 1
        level += 1
        span >>= 1
