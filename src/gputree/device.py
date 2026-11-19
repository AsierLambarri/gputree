"""Stack-free CUDA queries for use inside user kernels."""

from collections import namedtuple
from math import inf, sqrt

from numba import cuda, float64

DeviceView = namedtuple("DeviceView", "points indices axes")


@cuda.jit(device=True, inline=True)
def _pivot_index(node, base, span, last):
    # A subtree spans full levels plus up to span entries on the last level.
    ordinal = node - base
    leftmost = ordinal * span
    start = base + ordinal * (span - 1) + min(last, leftmost)
    half = span // 2
    left_size = half - 1 + min(half, max(0, last - leftmost))
    return start + left_size


@cuda.jit(device=True, inline=True)
def _axis_sq(points, node, point, axis):
    delta = float64(points[node, axis]) - float64(point[axis])
    return delta * delta


@cuda.jit(device=True, inline=True)
def _euclidean_sq(points, node, point):
    dimensions = points.shape[1]
    if dimensions <= 6:
        value = _axis_sq(points, node, point, 0)
        if dimensions >= 2:
            value += _axis_sq(points, node, point, 1)
        if dimensions >= 3:
            value += _axis_sq(points, node, point, 2)
        if dimensions >= 4:
            value += _axis_sq(points, node, point, 3)
        if dimensions >= 5:
            value += _axis_sq(points, node, point, 4)
        if dimensions == 6:
            value += _axis_sq(points, node, point, 5)
        return value
    value = 0.0
    for axis in range(dimensions):
        value += _axis_sq(points, node, point, axis)
    return value


@cuda.jit(device=True)
def _distance(points, node, point, p):
    if p == 2.0:
        squared = _euclidean_sq(points, node, point)
        if 1e-300 <= squared < inf:
            return sqrt(squared)

    maximum = 0.0
    total = 0.0
    for axis in range(points.shape[1]):
        delta = abs(float64(points[node, axis]) - float64(point[axis]))
        if p == 1.0:
            total += delta
        maximum = max(maximum, delta)

    if p == 1.0:
        return total
    if p == inf or maximum == 0.0 or maximum == inf:
        return maximum

    # Normalize first so a large finite p does not overflow intermediate powers.
    for axis in range(points.shape[1]):
        delta = abs(float64(points[node, axis]) - float64(point[axis]))
        total += (delta / maximum) ** p
    return maximum * total ** (1.0 / p)


@cuda.jit(device=True, inline=True)
def _advance(view, point, node, previous, depth, bound):
    parent = (node - 1) // 2
    left = 2 * node + 1
    if left < view.indices.size:
        axis = view.axes[depth]
        delta = float64(point[axis]) - float64(view.points[node, axis])
        near = left + int(delta > 0.0)
        far = 2 * left + 1 - near
        if previous == parent and near < view.indices.size:
            return near, node, depth + 1
        if previous != far and far < view.indices.size and abs(delta) <= bound:
            return far, node, depth + 1
    return parent, node, depth - 1


@cuda.jit(device=True)
def _nearest(view, point, p, bound, inclusive):
    best = inf
    index = -1
    node = -1
    if view.indices.size:
        node = 0
    previous = -1
    depth = 0
    while node >= 0:
        if previous == (node - 1) // 2:
            distance = _distance(view.points, node, point, p)
            original = view.indices[node]
            if distance < bound or (inclusive and distance == bound):
                if index < 0 or distance < best or (distance == best and original < index):
                    best = distance
                    index = original
        node, previous, depth = _advance(view, point, node, previous, depth, min(bound, best))
    return best, index


@cuda.jit(device=True)
def nearest(view, point):
    """Return (Euclidean distance, original index), or (inf, -1) for an empty view."""
    return _nearest(view, point, 2.0, inf, True)


@cuda.jit(device=True)
def radius_next(view, point, radius, node=0, previous=-1, depth=0, p=2.0):
    """Return (index, next_node, next_previous, next_depth).

    Start with (0, -1, 0). Pass the returned state back to continue.
    An index of -1 means the search is exhausted.
    """
    while 0 <= node < view.indices.size:
        index = -1
        if previous == (node - 1) // 2:
            if _distance(view.points, node, point, p) <= radius:
                index = view.indices[node]
        node, previous, depth = _advance(view, point, node, previous, depth, radius)
        if index >= 0:
            return index, node, previous, depth
    return -1, -1, -1, 0


@cuda.jit(device=True)
def radius_count(view, point, radius, p=2.0):
    """Count points at Minkowski distance at most radius."""
    count = 0
    node, previous, depth = 0, -1, 0
    while node >= 0:
        index, node, previous, depth = radius_next(view, point, radius, node, previous, depth, p)
        count += int(index >= 0)
    return count
