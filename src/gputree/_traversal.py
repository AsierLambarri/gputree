"""Stack-free traversal of the box tree by one thread.

A walk remembers only the current node and the node it came from, as in Wald
(2022), "A Stack-Free Traversal Algorithm for Left-Balanced k-d Trees":

* arriving from the parent enters the node: a node with a box is skipped when
  the box is out of reach, a bucket is scanned, and other nodes continue to
  their near child,
* arriving from the near child continues to the far child if it may still
  hold an answer,
* arriving from the far child returns to the parent.

Down to the leaves every node is pruned with its own stored box, the full
distance to the closest point that could lie below it. Inside a leaf the
split planes take over, down to buckets of a few points, so that a single
thread scans little more than it must.

Every function here compiles for the CPU (``numba.njit``) and for CUDA
(``numba.cuda.jit``), so the batched thread-per-query kernels, the CPU
fallback and kernels written by users share one implementation. Distance
tests are first screened in the coordinate precision (see
:mod:`gputree._arithmetic`).
"""

import math

from numba import float64

from ._arithmetic import (
    distance,
    inner_threshold,
    narrow,
    norm_thresholds,
    order_key,
    outer_threshold,
    plane_threshold,
    screened_norm,
    screened_squared_distance,
)
from ._box_tree import DeviceView, bucket_depth, leaf_count, leaf_start
from ._jit import jitable


@jitable
def screened_box_gap(lower, upper, node, point):
    """Return the screened squared Euclidean distance from ``point`` to box ``node``."""
    total = narrow(lower, point, 0.0)
    for axis in range(lower.shape[0]):
        coordinate = narrow(lower, point, point[axis])
        gap = max(
            narrow(lower, point, lower[axis, node]) - coordinate,
            coordinate - narrow(lower, point, upper[axis, node]),
        )
        if gap > 0:
            total += gap * gap
    return total


@jitable
def screened_box_norm(lower, upper, node, point, p):
    """Return a screened lower bound of the ``p`` distance to box ``node``, ``p != 2``.

    Like :func:`~gputree._arithmetic.screened_norm`: the sum of the gaps for
    ``p = 1`` and the largest gap otherwise.
    """
    total = narrow(lower, point, 0.0)
    for axis in range(lower.shape[0]):
        coordinate = narrow(lower, point, point[axis])
        gap = max(
            narrow(lower, point, lower[axis, node]) - coordinate,
            coordinate - narrow(lower, point, upper[axis, node]),
        )
        if gap > 0:
            total = total + gap if p == 1.0 else max(total, gap)
    return total


@jitable
def _limits(points, point, limit, p):
    """Return the box and point screening thresholds for ``limit``.

    ``outer`` applies to screened squared distances for ``p = 2`` and to
    screened norms otherwise; ``inner`` accepts points without the exact test
    when it is positive.
    """
    if p == 2.0:
        outer = outer_threshold(points, point, limit)
        return outer, float64(inner_threshold(points, point, limit))
    outer, inner = norm_thresholds(points, point, limit, p)
    return outer, float64(inner)


@jitable
def _box_far(lower, upper, node, point, p, outer):
    """Return True when every point below ``node`` is certainly beyond the limit."""
    if p == 2.0:
        return screened_box_gap(lower, upper, node, point) > outer
    return screened_box_norm(lower, upper, node, point, p) > outer


@jitable
def _near_child(split_axes, split_values, node, point):
    """Return the child of ``node`` on the query's side of its split plane."""
    axis = split_axes[node]
    return 2 * node + int(float64(point[axis]) >= float64(split_values[node]))


@jitable
def _screened(points, row, point, p):
    """Return the screened measure of ``points[row]`` compared with ``outer``."""
    if p == 2.0:
        return screened_squared_distance(points, row, point)
    return screened_norm(points, row, point, p)


@jitable
def _before(distance_a, index_a, distance_b, index_b):
    """Return True when ``(distance_a, index_a)`` ranks before the other pair."""
    return (order_key(distance_a), index_a) < (order_key(distance_b), index_b)


@jitable
def _within(points, row, point, p, radius, outer, inner):
    """Return True when ``points[row]`` lies within ``radius`` of ``point``."""
    screened = _screened(points, row, point, p)
    if screened > outer:
        return False
    if screened < inner:
        return True
    return distance(points, row, point, p) <= radius


@jitable
def _inclusive_bound(distance_upper_bound, p):
    """Return the effective upper bound and whether it includes equality."""
    bound = float64(distance_upper_bound)
    if p == 2.0:
        bound = abs(bound)
    return bound, bound == math.inf


@jitable
def _shape(n):
    """Return ``(boxed, buckets, bucket_depth)``: nodes below ``boxed`` have boxes."""
    depth = bucket_depth(n)
    return 2 * leaf_count(n), 1 << depth, depth


@jitable
def _move(
    lower,
    upper,
    split_axes,
    split_values,
    points,
    point,
    p,
    node,
    previous,
    outer,
    plane,
    n,
    shape,
):
    """Make one move of the walk from ``node``, reached from ``previous``.

    Returns ``(node, previous, start, stop)``. A bucket that may hold an answer
    is returned as ``start < stop``, the rows to scan before going on; ``node``
    is 0 once the walk is over.
    """
    boxed, buckets, depth = shape
    if previous == node >> 1:
        # Entering: skip out-of-reach boxes, scan buckets, else go near. Until
        # something is found nothing is out of reach, so boxes wait.
        far_box = (
            node < boxed
            and plane < math.inf
            and _box_far(lower, upper, node, point, p, outer)
        )
        if far_box:
            return node >> 1, node, 0, 0
        if node >= buckets:
            bucket = node - buckets
            start = leaf_start(bucket, n, depth)
            return node >> 1, node, start, leaf_start(bucket + 1, n, depth)
        return _near_child(split_axes, split_values, node, point), node, 0, 0
    near = _near_child(split_axes, split_values, node, point)
    if previous == near:
        # The far side of the plane first; its box, if any, on entering.
        axis = split_axes[node]
        offset = narrow(points, point, point[axis]) - narrow(
            points, point, split_values[node]
        )
        if abs(offset) <= plane:
            return near ^ 1, node, 0, 0
    return node >> 1, node, 0, 0


@jitable
def _squared(distance):
    """Return the square of a distance, as every gputree search reports it."""
    return distance * distance


@jitable
def nearest(view, point, distance_upper_bound=math.inf, p=2.0):
    """Return the nearest point to ``point`` as ``(squared distance, index)``.

    Parameters
    ----------
    view : DeviceView
        The tree.
    point : array, shape (m,)
        Query coordinates.
    distance_upper_bound : float, optional
        Return only points strictly closer than this. The default accepts
        every point. The magnitude is used for the Euclidean norm.
    p : float, optional
        Minkowski norm, ``1 <= p <= inf``.

    Returns
    -------
    distance : float64
        **Squared** distance to the nearest point (the square of the ``p``
        distance), or ``inf`` if there is none.
    index : int64
        Original index of that point, or ``-1``. Equal distances are broken
        by the smaller original index.
    """
    points, indices, lower, upper, split_axes, split_values = view
    n = indices.shape[0]
    bound, inclusive = _inclusive_bound(distance_upper_bound, p)
    best = math.inf
    best_index = -1
    outer = _limits(points, point, bound, p)[0]
    plane = plane_threshold(points, point, bound)
    shape = _shape(n)
    node, previous, row, stop = (1 if n else 0), 0, 0, 0
    while node > 0 or row < stop:
        if row < stop:
            if _screened(points, row, point, p) <= outer:
                candidate = distance(points, row, point, p)
                index = indices[row]
                admissible = candidate < bound or (inclusive and candidate == bound)
                if admissible and (
                    best_index < 0 or _before(candidate, index, best, best_index)
                ):
                    best = candidate
                    best_index = index
                    outer = _limits(points, point, best, p)[0]
                    plane = plane_threshold(points, point, best)
            row += 1
            continue
        node, previous, row, stop = _move(
            lower,
            upper,
            split_axes,
            split_values,
            points,
            point,
            p,
            node,
            previous,
            outer,
            plane,
            n,
            shape,
        )
    return _squared(best), best_index


@jitable
def _sift_down(distances, indices, size):
    """Restore a max-heap ordered by ``(distance, index)`` after replacing its root."""
    root = 0
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and _before(
            distances[child], indices[child], distances[child + 1], indices[child + 1]
        ):
            child += 1
        if not _before(
            distances[root], indices[root], distances[child], indices[child]
        ):
            return
        distances[root], distances[child] = distances[child], distances[root]
        indices[root], indices[child] = indices[child], indices[root]
        root = child


@jitable
def _push(distances, indices, size, candidate, index):
    """Insert into a max-heap of ``size`` entries ordered by ``(distance, index)``."""
    slot = size
    while slot:
        parent = (slot - 1) // 2
        if not _before(distances[parent], indices[parent], candidate, index):
            break
        distances[slot] = distances[parent]
        indices[slot] = indices[parent]
        slot = parent
    distances[slot] = candidate
    indices[slot] = index


@jitable
def nearest_k(view, point, distances, indices, distance_upper_bound=math.inf, p=2.0):
    """Find the ``k = len(distances)`` nearest points to ``point``.

    Parameters
    ----------
    view : DeviceView
        The tree.
    point : array, shape (m,)
        Query coordinates.
    distances : float array, shape (k,)
        Output **squared** distances (squares of the ``p`` distance), sorted
        in ascending order. Use float64 so that equal rounded distances are
        not confused during ranking.
    indices : int64 array, shape (k,)
        Output original indices. Ties are broken by the smaller index.
    distance_upper_bound : float, optional
        Return only points strictly closer than this.
    p : float, optional
        Minkowski norm, ``1 <= p <= inf``.

    Returns
    -------
    int
        Number of neighbors found. Remaining slots hold ``inf`` and ``-1``.
    """
    points, ids, lower, upper, split_axes, split_values = view
    n = ids.shape[0]
    k = distances.shape[0]
    bound, inclusive = _inclusive_bound(distance_upper_bound, p)
    found = 0
    outer = _limits(points, point, bound, p)[0]
    plane = plane_threshold(points, point, bound)
    shape = _shape(n)
    node, previous, row, stop = (1 if n and k else 0), 0, 0, 0
    while node > 0 or row < stop:
        if row < stop:
            if _screened(points, row, point, p) <= outer:
                candidate = distance(points, row, point, p)
                if candidate < bound or (inclusive and candidate == bound):
                    index = ids[row]
                    if found < k:
                        _push(distances, indices, found, candidate, index)
                        found += 1
                    elif _before(candidate, index, distances[0], indices[0]):
                        distances[0] = candidate
                        indices[0] = index
                        _sift_down(distances, indices, found)
                    if found == k:
                        outer = _limits(points, point, distances[0], p)[0]
                        plane = plane_threshold(points, point, distances[0])
            row += 1
            continue
        node, previous, row, stop = _move(
            lower,
            upper,
            split_axes,
            split_values,
            points,
            point,
            p,
            node,
            previous,
            outer,
            plane,
            n,
            shape,
        )

    # Heap sort: repeatedly move the largest remaining entry to the end.
    for end in range(found - 1, 0, -1):
        distances[0], distances[end] = distances[end], distances[0]
        indices[0], indices[end] = indices[end], indices[0]
        _sift_down(distances, indices, end)
    for slot in range(found):
        distances[slot] = _squared(distances[slot])
    for slot in range(found, k):
        distances[slot] = math.inf
        indices[slot] = -1
    return found


@jitable
def _radius_limit(r, p):
    """Return the effective radius: its magnitude for the Euclidean norm."""
    radius = float64(r)
    return abs(radius) if p == 2.0 else radius


@jitable
def radius_next(view, point, r, node=0, previous=-1, row=0, p=2.0):
    """Return the next point within ``r`` of ``point`` and the traversal state.

    Start with ``node=0, previous=-1, row=0`` and pass the returned state
    back to continue.

    Returns
    -------
    index : int64
        Original index of the next match, or ``-1`` when the search is done.
    node, previous, row : int
        State for the next call.
    """
    points, indices, lower, upper, split_axes, split_values = view
    n = indices.shape[0]
    radius = _radius_limit(r, p)
    if not radius >= 0.0 or not n or node < 0:
        return -1, -1, -1, 0
    outer, inner = _limits(points, point, radius, p)
    plane = plane_threshold(points, point, radius)
    shape = _shape(n)
    stop = 0
    if node == 0 and previous == -1:
        node, previous, row = 1, 0, 0
    elif row > 0:
        # Resume inside the bucket ``previous``, which ``node`` is the parent of.
        stop = leaf_start(previous - shape[1] + 1, n, shape[2])
    while node > 0 or row < stop:
        if row < stop:
            current = row
            row += 1
            if _within(points, current, point, p, radius, outer, inner):
                return indices[current], node, previous, row if row < stop else 0
            continue
        node, previous, row, stop = _move(
            lower,
            upper,
            split_axes,
            split_values,
            points,
            point,
            p,
            node,
            previous,
            outer,
            plane,
            n,
            shape,
        )
    return -1, -1, -1, 0


@jitable
def radius_count(view, point, r, p=2.0):
    """Return the number of points within distance ``r`` of ``point``.

    The magnitude of ``r`` is used for the Euclidean norm. A negative radius
    with another norm, or a NaN radius, matches nothing.
    """
    points, indices, lower, upper, split_axes, split_values = view
    n = indices.shape[0]
    radius = _radius_limit(r, p)
    if not radius >= 0.0 or not n:
        return 0
    outer, inner = _limits(points, point, radius, p)
    plane = plane_threshold(points, point, radius)
    shape = _shape(n)
    count = 0
    node, previous, row, stop = 1, 0, 0, 0
    while node > 0 or row < stop:
        if row < stop:
            count += int(_within(points, row, point, p, radius, outer, inner))
            row += 1
            continue
        node, previous, row, stop = _move(
            lower,
            upper,
            split_axes,
            split_values,
            points,
            point,
            p,
            node,
            previous,
            outer,
            plane,
            n,
            shape,
        )
    return count


__all__ = [
    "DeviceView",
    "nearest",
    "nearest_k",
    "radius_count",
    "radius_next",
]
