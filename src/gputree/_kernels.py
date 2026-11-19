"""Build and batched search kernels."""

from math import inf

from numba import cuda, uint32

from .device import DeviceView, _advance, _distance, _nearest, _pivot_index, radius_count, radius_next


@cuda.jit
def retag(ids, tags, permutation, base, span, last):
    i = cuda.grid(1)
    if i >= ids.size:
        return
    node = tags[i]
    if node < 0:
        return
    pivot = _pivot_index(node, base, span, last)
    if i == pivot or span == 1:
        permutation[node] = ids[i]
        tags[i] = -1
    else:
        tags[i] = 2 * node + 1 + int(i > pivot)


@cuda.jit(device=True, inline=True)
def _sift_down(distances, indices, root, size):
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and (distances[child + 1], indices[child + 1]) > (distances[child], indices[child]):
            child += 1
        if (distances[root], indices[root]) >= (distances[child], indices[child]):
            break
        distances[root], distances[child] = distances[child], distances[root]
        indices[root], indices[child] = indices[child], indices[root]
        root = child


@cuda.jit
def query_batch(points, ids, axes, queries, p, bound, inclusive, distances, indices, counts):
    i = cuda.grid(1)
    if i >= queries.shape[0]:
        return
    view = DeviceView(points, ids, axes)
    point = queries[i]
    k = distances.shape[1]
    if k == 1:
        distance, index = _nearest(view, point, p, bound, inclusive)
        distances[i, 0] = distance
        indices[i, 0] = index
        counts[i] = int(index >= 0)
        return

    row_d = distances[i]
    row_i = indices[i]
    size = 0
    node, previous, depth = 0, -1, 0
    cutoff = bound
    while 0 <= node < ids.size:
        if previous == (node - 1) // 2:
            distance = _distance(points, node, point, p)
            index = ids[node]
            if distance < bound or (inclusive and distance == bound):
                if size < k:
                    slot = size
                    size += 1
                    while slot > 0:
                        parent = (slot - 1) // 2
                        if (row_d[parent], row_i[parent]) >= (distance, index):
                            break
                        row_d[slot], row_i[slot] = row_d[parent], row_i[parent]
                        slot = parent
                    row_d[slot], row_i[slot] = distance, index
                elif (distance, index) < (row_d[0], row_i[0]):
                    row_d[0], row_i[0] = distance, index
                    _sift_down(row_d, row_i, 0, size)
                if size == k:
                    cutoff = row_d[0]
        node, previous, depth = _advance(view, point, node, previous, depth, cutoff)

    for end in range(size - 1, 0, -1):
        row_d[0], row_d[end] = row_d[end], row_d[0]
        row_i[0], row_i[end] = row_i[end], row_i[0]
        _sift_down(row_d, row_i, 0, end)
    for slot in range(size, k):
        row_d[slot], row_i[slot] = inf, -1
    counts[i] = size


@cuda.jit
def count_batch(points, ids, axes, queries, radii, p, counts):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        view = DeviceView(points, ids, axes)
        counts[i] = radius_count(view, queries[i], radii[i], p)


@cuda.jit
def fill_batch(points, ids, axes, queries, radii, p, offsets, indices):
    i = cuda.grid(1)
    if i >= queries.shape[0] or offsets[queries.shape[0]] > indices.size:
        return
    view = DeviceView(points, ids, axes)
    node, previous, depth = 0, -1, 0
    for slot in range(offsets[i], offsets[i + 1]):
        index, node, previous, depth = radius_next(
            view, queries[i], radii[i], node, previous, depth, p,
        )
        indices[slot] = index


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
