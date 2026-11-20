"""Single-sort Morton leaves using the same exact scanner as the median trees."""

from math import inf

import cupy as cp
from numba import cuda, float64, uint64

from _leaf_scan import AXIS, LEFT, PARENT, RIGHT, START, STOP
from leaves import LeafTree


@cuda.jit
def _keys(points, minimum, extent, bits, keys):
    i = cuda.grid(1)
    if i >= len(points):
        return
    dimensions = points.shape[1]
    scale = extent[0]
    maximum = (1 << bits) - 1
    key = uint64(0)
    if scale > 0.0:
        for axis in range(dimensions):
            delta = float64(points[i, axis]) * 0.5 - minimum[axis] * 0.5
            coordinate = min(maximum, max(0, int((delta / scale) * maximum)))
            for bit in range(bits):
                digit = uint64((coordinate >> bit) & 1)
                key |= digit << (bit * dimensions + dimensions - axis - 1)
    keys[i] = key


@cuda.jit
def _leaf_boxes(points, leaves, nodes, lower, upper):
    thread = cuda.grid(1)
    warp, lane = thread // 32, thread % 32
    dimensions = points.shape[1]
    leaf, axis = warp // dimensions, warp % dimensions
    if leaf >= leaves:
        return
    start, stop = leaf * len(points) // leaves, (leaf + 1) * len(points) // leaves
    low, high = inf, -inf
    if start + lane < stop:
        low = high = float64(points[start + lane, axis])
    stride = 16
    while stride:
        low = min(low, cuda.shfl_down_sync(0xFFFFFFFF, low, stride))
        high = max(high, cuda.shfl_down_sync(0xFFFFFFFF, high, stride))
        stride //= 2
    if lane == 0:
        node = leaves - 1 + leaf
        lower[node, axis], upper[node, axis] = low, high
        if axis == 0:
            nodes[node, START], nodes[node, STOP] = start, stop
            nodes[node, PARENT] = (node - 1) // 2
            nodes[node, LEFT], nodes[node, RIGHT], nodes[node, AXIS] = -1, -1, -1


@cuda.jit
def _merge(nodes, pivots, lower, upper, width):
    i = cuda.grid(1)
    if i >= width:
        return
    node = width - 1 + i
    left, right = 2 * node + 1, 2 * node + 2
    axis, separation, pivot = 0, -1.0, 0.0
    swap = False
    for d in range(lower.shape[1]):
        left_lo, left_hi = float64(lower[left, d]), float64(upper[left, d])
        right_lo, right_hi = float64(lower[right, d]), float64(upper[right, d])
        lower[node, d], upper[node, d] = min(left_lo, right_lo), max(left_hi, right_hi)
        a, b = left_lo * 0.5 + left_hi * 0.5, right_lo * 0.5 + right_hi * 0.5
        delta = abs(a * 0.5 - b * 0.5)
        if delta > separation:
            axis, separation, pivot = d, delta, a * 0.5 + b * 0.5
            swap = a > b
    nodes[node, START], nodes[node, STOP] = nodes[left, START], nodes[right, STOP]
    nodes[node, PARENT] = (node - 1) // 2
    nodes[node, LEFT], nodes[node, RIGHT] = (right, left) if swap else (left, right)
    nodes[node, AXIS], pivots[node] = axis, pivot


class MortonLeafTree(LeafTree):
    @staticmethod
    def _build(data, capacity):
        n, dimensions = data.shape
        if capacity not in (8, 16, 32) or dimensions not in (3, 6):
            raise ValueError("Morton leaves support capacities 8, 16 and 32 in 3D or 6D")
        leaves = 1 << (max(1, (n + capacity - 1) // capacity) - 1).bit_length()
        size = 2 * leaves - 1
        lower = cp.empty((size, dimensions), data.dtype)
        upper = cp.empty_like(lower)
        pivots = cp.empty(size, data.dtype)
        nodes = cp.empty((size, 6), cp.int32)
        if not n:
            lower.fill(0)
            upper.fill(0)
            nodes.fill(-1)
            nodes[0, START], nodes[0, STOP] = 0, 0
            return data, cp.empty(0, cp.int64), lower, upper, nodes, pivots

        minimum = data.min(axis=0).astype(cp.float64)
        maximum = data.max(axis=0).astype(cp.float64)
        extent = cp.max(0.5 * maximum - 0.5 * minimum).reshape(1)
        keys = cp.empty(n, dtype=cp.uint64)
        stream = cp.cuda.get_current_stream()
        stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()

        def launch(kernel, threads, *args):
            views = (cuda.as_cuda_array(a, sync=False) if isinstance(a, cp.ndarray) else a for a in args)
            kernel[(threads + 127) // 128, 128, stream](*views)

        launch(_keys, n, data, minimum, extent, 63 // dimensions, keys)
        ids = cp.argsort(keys)
        points = data[ids]
        launch(_leaf_boxes, leaves * dimensions * 32, points, leaves, nodes, lower, upper)
        width = leaves // 2
        while width:
            launch(_merge, width, nodes, pivots, lower, upper, width)
            width //= 2
        return points, ids, lower, upper, nodes, pivots
