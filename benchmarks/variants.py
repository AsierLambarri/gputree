"""Experimental traversal and small-tree workloads."""

import cupy as cp
from numba import cuda, float64

from gputree.block import BLOCK_THREADS, build_block
from gputree.device import DeviceView, _advance, _distance, nearest


@cuda.jit
def merge_bounds(lo, hi, start, size, include_node):
    i = cuda.grid(1)
    if i >= size * lo.shape[1]:
        return
    node = start + i // lo.shape[1]
    axis = i % lo.shape[1]
    left = 2 * node + 1
    if left >= lo.shape[0]:
        return
    low, high = lo[left, axis], hi[left, axis]
    if left + 1 < lo.shape[0]:
        low, high = min(low, lo[left + 1, axis]), max(high, hi[left + 1, axis])
    if include_node:
        low, high = min(low, lo[node, axis]), max(high, hi[node, axis])
    lo[node, axis], hi[node, axis] = low, high


@cuda.jit(device=True)
def within_box(lo, hi, node, point, radius_sq):
    distance_sq = 0.0
    for axis in range(lo.shape[1]):
        delta = max(float64(lo[node, axis]) - point[axis],
                    float64(point[axis]) - hi[node, axis], 0.0)
        distance_sq += delta * delta
        if distance_sq > radius_sq:
            return False
    return True


@cuda.jit
def bounded_count(points, ids, axes, lo, hi, queries, radius, result):
    i = cuda.grid(1)
    if i >= queries.shape[0]:
        return
    view = DeviceView(points, ids, axes)
    point = queries[i]
    count = 0
    node, previous, depth = 0, -1, 0
    while node >= 0:
        parent = (node - 1) // 2
        if previous == parent:
            if not within_box(lo, hi, node, point, radius * radius):
                node, previous, depth = parent, node, depth - 1
                continue
            count += _distance(points, node, point, 2.0) <= radius
        node, previous, depth = _advance(view, point, node, previous, depth, radius)
    result[i] = count


@cuda.jit
def morton_keys(points, lo, hi, keys):
    i = cuda.grid(1)
    if i >= len(keys):
        return
    dimensions = min(6, points.shape[1])
    bits = 63 // dimensions
    limit = (1 << bits) - 1
    key = 0
    for d in range(dimensions):
        span = float64(hi[d]) - lo[d]
        if span > 0:
            value = int((float64(points[i, d]) - lo[d]) / span * limit)
            for bit in range(bits):
                key |= ((value >> bit) & 1) << (bit * dimensions + d)
    keys[i] = key


@cuda.jit
def bvh_count(points, lo, hi, queries, radius, result):
    i = cuda.grid(1)
    if i >= queries.shape[0]:
        return
    leaf_start = len(lo) // 2
    point = queries[i]
    count = 0
    node, previous = 0, -1
    while node >= 0:
        parent = (node - 1) // 2
        left, right = 2 * node + 1, 2 * node + 2
        if previous == parent:
            if within_box(lo, hi, node, point, radius * radius):
                if node < leaf_start:
                    node, previous = left, node
                    continue
                leaf = node - leaf_start
                if leaf < len(points):
                    count += _distance(points, leaf, point, 2.0) <= radius
        elif previous == left:
            node, previous = right, node
            continue
        node, previous = parent, node
    result[i] = count


@cuda.jit
def cooperative_scan(points, queries, radius, result):
    query = cuda.grid(1) // 32
    lane = cuda.threadIdx.x % 32
    if query >= queries.shape[0]:
        return
    count = 0
    for node in range(lane, points.shape[0], 32):
        count += _distance(points, node, queries[query], 2.0) <= radius
    offset = 16
    while offset:
        count += cuda.shfl_down_sync(0xFFFFFFFF, count, offset)
        offset //= 2
    if lane == 0:
        result[query] = count


@cuda.jit
def block_search(source, points, indices, axes, queries, output):
    block, lane = cuda.blockIdx.x, cuda.threadIdx.x
    view = build_block(source[block], points[block], indices[block], axes[block])
    for i in range(lane, queries.shape[1], BLOCK_THREADS):
        output[block, i] = nearest(view, queries[block, i])[0]


@cuda.jit
def block_scan(source, queries, output):
    block, lane = cuda.blockIdx.x, cuda.threadIdx.x
    for i in range(lane, queries.shape[1], BLOCK_THREADS):
        best = float("inf")
        for node in range(source.shape[1]):
            best = min(best, _distance(source[block], node, queries[block, i], 2.0))
        output[block, i] = best


def subtree_bounds(tree):
    points = tree._points
    lo, hi = points.copy(), points.copy()
    stream = cp.cuda.get_current_stream()
    for depth in range(tree.n.bit_length() - 2, -1, -1):
        size = 1 << depth
        tree._launch(merge_bounds, size * tree.m, stream, lo, hi, size - 1, size, True)
    return lo, hi


def morton_bvh(tree, points):
    n, m = points.shape
    stream = cp.cuda.get_current_stream()
    keys = cp.empty(n, dtype=cp.int64)
    tree._launch(morton_keys, n, stream, points, points.min(axis=0), points.max(axis=0), keys)
    ordered = points[cp.argsort(keys)]
    leaf_start = (1 << (n - 1).bit_length()) - 1
    lo = cp.full((2 * leaf_start + 1, m), cp.inf, dtype=points.dtype)
    hi = cp.full_like(lo, -cp.inf)
    lo[leaf_start:leaf_start + n] = ordered
    hi[leaf_start:leaf_start + n] = ordered
    for depth in range(leaf_start.bit_length() - 1, -1, -1):
        size = 1 << depth
        tree._launch(merge_bounds, size * m, stream, lo, hi, size - 1, size, False)
    return ordered, lo, hi
