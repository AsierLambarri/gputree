"""Radius traversal and CSR count and fill kernels."""

from math import inf

from numba import cuda, float64, njit, types, uint32
from numba.typed import List

from ._bounds import _classify_box, _compare_euclidean_sq
from .device import DeviceView, _advance, _distance, _euclidean_sq, radius_count, radius_next


@cuda.jit(device=True)
def _bounded_radius(view, lower, upper, point, radius, start, output, fill):
    if not radius >= 0.0:
        return 0
    slot = start
    node, previous, depth = 0, -1, 0
    accepted_parent = -2
    limit_sq = radius * radius
    n = view.indices.size
    while 0 <= node < n:
        parent = (node - 1) // 2
        if previous == parent:
            if accepted_parent == -2 and node < lower.shape[0]:
                relation = _classify_box(lower, upper, node, point, radius, limit_sq, True)
                if relation < 0 or (relation > 0 and not fill):
                    if relation > 0:
                        first, end = node, node + 1
                        while first < n:
                            slot += min(end, n) - first
                            first, end = 2 * first + 1, 2 * end + 1
                    node, previous, depth = parent, node, depth - 1
                    continue
                if relation > 0:
                    accepted_parent = parent
            match = accepted_parent != -2
            if not match:
                relation = _compare_euclidean_sq(_euclidean_sq(view.points, node, point), radius, limit_sq)
                match = relation < 0 or (relation == 0 and _distance(view.points, node, point, 2.0) <= radius)
            if match:
                if fill:
                    output[slot] = view.indices[node]
                slot += 1
        cutoff = radius if accepted_parent == -2 else inf
        node, previous, depth = _advance(view, point, node, previous, depth, cutoff)
        if node == accepted_parent:
            accepted_parent = -2
    return slot - start


def _make_count_batch(use_bounds):
    @cuda.jit
    def count_batch(points, ids, axes, lower, upper, queries, radii, p, counts):
        i = cuda.grid(1)
        if i < queries.shape[0]:
            view = DeviceView(points, ids, axes)
            if use_bounds and p == 2.0:
                counts[i] = _bounded_radius(view, lower, upper, queries[i], radii[i], 0, counts, False)
            else:
                counts[i] = radius_count(view, queries[i], radii[i], p)

    return count_batch


count_batch = _make_count_batch(False)
bounded_count_batch = _make_count_batch(True)


def _make_fill_batch(use_bounds):
    @cuda.jit
    def fill_batch(points, ids, axes, lower, upper, queries, radii, p, offsets, indices):
        i = cuda.grid(1)
        if i >= queries.shape[0] or offsets[queries.shape[0]] > indices.size:
            return
        view = DeviceView(points, ids, axes)
        if use_bounds and p == 2.0:
            _bounded_radius(view, lower, upper, queries[i], radii[i], offsets[i], indices, True)
            return
        node, previous, depth = 0, -1, 0
        for slot in range(offsets[i], offsets[i + 1]):
            index, node, previous, depth = radius_next(
                view, queries[i], radii[i], node, previous, depth, p,
            )
            indices[slot] = index

    return fill_batch


fill_batch = _make_fill_batch(False)
bounded_fill_batch = _make_fill_batch(True)


def _make_selective_radius(dimensions, fill):
    @cuda.jit(device=True)
    def selective_radius(view, lower, upper, point, radius, start, output):
        if not radius >= 0.0:
            return 0
        n = view.indices.size
        slot = start
        limit_sq = radius * radius
        node, previous, depth = 0, -1, 0
        accepted_parent = -2
        while 0 <= node < n:
            parent = (node - 1) // 2
            entering = previous == parent
            if entering:
                match = fill and accepted_parent != -2
                if not match:
                    squared = _euclidean_sq(view.points, node, point)
                    relation = _compare_euclidean_sq(squared, radius, limit_sq)
                    match = relation < 0 or (relation == 0 and _distance(view.points, node, point, 2.0) <= radius)
                if match:
                    if fill:
                        output[slot] = view.indices[node]
                    slot += 1

            next_node, step = parent, -1
            left = 2 * node + 1
            if left < n:
                axis = view.axes[depth]
                delta = float64(point[axis]) - float64(view.points[node, axis])
                near = left + int(delta > 0.0)
                far = 2 * left + 1 - near
                if entering and near < n:
                    next_node, step = near, 1
                elif previous != far and far < n and (accepted_parent != -2 or abs(delta) <= radius):
                    relation = 0
                    if accepted_parent == -2 and far < lower.shape[0]:
                        relation = _classify_box(lower, upper, far, point, radius, limit_sq, True, dimensions)
                    if relation > 0 and not fill:
                        span = 1 << (view.axes.size - depth - 2)
                        last_start = (far + 1) * span - 1
                        slot += span - 1 + min(span, max(0, n - last_start))
                    elif relation >= 0:
                        if fill and relation > 0:
                            accepted_parent = node
                        next_node, step = far, 1
            node, previous, depth = next_node, node, depth + step
            if fill and node == accepted_parent:
                accepted_parent = -2
        return slot - start

    return selective_radius


def _make_selective_kernels(dimensions):
    count = _make_selective_radius(dimensions, False)
    fill = _make_selective_radius(dimensions, True)

    @cuda.jit
    def count_batch(points, ids, axes, lower, upper, queries, radii, p, counts):
        i = cuda.grid(1)
        if i < len(queries):
            counts[i] = count(DeviceView(points, ids, axes), lower, upper, queries[i], radii[i], 0, counts)

    @cuda.jit
    def fill_batch(points, ids, axes, lower, upper, queries, radii, p, offsets, indices):
        i = cuda.grid(1)
        if i < len(queries) and offsets[len(queries)] <= len(indices):
            fill(DeviceView(points, ids, axes), lower, upper, queries[i], radii[i], offsets[i], indices)

    return count_batch, fill_batch


selective_kernels = {dimensions: _make_selective_kernels(dimensions) for dimensions in (3, 6)}


@cuda.jit(device=True, inline=True)
def _warp_matches(points, point, start, radius, lane):
    node = start + lane
    found = node < points.shape[0] and _distance(points, node, point, 2.0) <= radius
    return cuda.ballot_sync(0xFFFFFFFF, found)


@cuda.jit
def count_warps(points, queries, radii, counts):
    i, lane = cuda.grid(1) // 32, cuda.threadIdx.x % 32
    if i >= queries.shape[0]:
        return
    point, radius = queries[i], radii[i]
    count = 0
    for start in range(0, points.shape[0], 32):
        count += cuda.popc(_warp_matches(points, point, start, radius, lane))
    if lane == 0:
        counts[i] = count


@cuda.jit
def fill_warps(points, ids, queries, radii, offsets, indices):
    i, lane = cuda.grid(1) // 32, cuda.threadIdx.x % 32
    if i >= queries.shape[0] or offsets[queries.shape[0]] > indices.size:
        return
    point, radius = queries[i], radii[i]
    slot = offsets[i]
    bit = uint32(1) << uint32(lane)
    for start in range(0, points.shape[0], 32):
        mask = _warp_matches(points, point, start, radius, lane)
        if mask & bit:
            indices[slot + cuda.popc(mask & (bit - uint32(1)))] = ids[start + lane]
        slot += cuda.popc(mask)


@njit
def host_rows(indices, offsets, sort):
    rows = List.empty_list(types.int64[::1])
    n = len(indices) if offsets is None else len(offsets) - 1
    for i in range(n):
        start, stop = (i, i + 1) if offsets is None else (offsets[i], offsets[i + 1])
        row = indices[start:stop].copy()
        if sort:
            row.sort()
        rows.append(row)
    return rows
