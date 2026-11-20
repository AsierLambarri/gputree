"""Stack-free traversal of the left-balanced heap.

The heap stores one point per node. Node ``i`` has children ``2 * i + 1`` and
``2 * i + 2`` and splits on ``axes[depth]``. A traversal remembers only the
current node, the node it came from and the depth:

* arriving from the parent enters the node and continues to the near child,
* arriving from the near child continues to the far child if it may still
  hold an answer,
* arriving from the far child finishes the subtree and returns to the parent.

This is the stack-free scheme of Wald (2022), "A Stack-Free Traversal
Algorithm for Left-Balanced k-d Trees". Every function in this module
compiles for the CPU (``numba.njit``) and for CUDA (``numba.cuda.jit``), so
the batched GPU kernels, the CPU fallback and kernels written by users share
one implementation. Split-plane tests and Euclidean distance tests are first
screened in the coordinate precision (see :mod:`gputree._arithmetic`).
"""

import math
from collections import namedtuple

from numba import float64

from ._arithmetic import (
    distance,
    outer_threshold,
    plane_threshold,
    screened_offset,
    screened_squared_distance,
)
from ._jit import jitable

DeviceView = namedtuple("DeviceView", "points indices axes")
DeviceView.__doc__ = """Device arrays of a tree, passed to CUDA kernels as one argument.

Attributes
----------
points : array, shape (n, m)
    Coordinates in heap order.
indices : int64 array, shape (n,)
    Original row of each heap node.
axes : int64 array, shape (height,)
    Split axis of each heap level, with ``height >= n.bit_length()``.
"""


@jitable
def step(points, axes, size, point, node, previous, depth, plane_limit):
    """Advance the traversal by one move.

    Parameters
    ----------
    points, axes : arrays
        Heap coordinates and split axis per level.
    size : int
        Number of heap nodes.
    point : array, shape (m,)
        Query point.
    node, previous, depth : int
        Current traversal state.
    plane_limit : float
        Screened offset (from :func:`~gputree._arithmetic.plane_threshold`)
        beyond which the far child cannot hold an answer.

    Returns
    -------
    node, previous, depth : int
        The next state. ``node`` is negative once the traversal is finished.
    """
    parent = (node - 1) // 2
    left = 2 * node + 1
    if left < size:
        offset = screened_offset(points, node, point, axes[depth])
        near = left + int(offset > 0)
        far = left + int(offset <= 0)
        if previous == parent and near < size:
            return near, node, depth + 1
        # A far point at the same distance can still win on its index.
        if previous != far and far < size and abs(offset) <= plane_limit:
            return far, node, depth + 1
    return parent, node, depth - 1


@jitable
def _screened_out(points, node, point, p, outer_limit):
    """Return True when ``points[node]`` is certainly farther than the limit."""
    return p == 2.0 and screened_squared_distance(points, node, point) > outer_limit


@jitable
def _inclusive_bound(distance_upper_bound, p):
    """Return the effective upper bound and whether it includes equality."""
    bound = float64(distance_upper_bound)
    if p == 2.0:
        bound = abs(bound)
    return bound, bound == math.inf


@jitable
def nearest(view, point, distance_upper_bound=math.inf, p=2.0):
    """Return the nearest point to ``point`` as ``(distance, index)``.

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
        Distance to the nearest point, or ``inf`` if there is none.
    index : int64
        Original index of that point, or ``-1``. Equal distances are broken
        by the smaller original index.
    """
    points, indices, axes = view
    size = indices.shape[0]
    bound, inclusive = _inclusive_bound(distance_upper_bound, p)
    best = math.inf
    best_index = -1
    plane_limit = plane_threshold(points, point, bound)
    outer_limit = outer_threshold(points, point, bound)
    node = 0 if size else -1
    previous = -1
    depth = 0
    while node >= 0:
        entering = previous == (node - 1) // 2
        if entering and not _screened_out(points, node, point, p, outer_limit):
            candidate = distance(points, node, point, p)
            index = indices[node]
            admissible = candidate < bound or (inclusive and candidate == bound)
            if admissible and (
                best_index < 0 or (candidate, index) < (best, best_index)
            ):
                best = candidate
                best_index = index
                plane_limit = plane_threshold(points, point, best)
                outer_limit = outer_threshold(points, point, best)
        node, previous, depth = step(
            points, axes, size, point, node, previous, depth, plane_limit
        )
    return best, best_index


@jitable
def _sift_down(distances, indices, size):
    """Restore a max-heap ordered by ``(distance, index)`` after replacing its root."""
    root = 0
    while 2 * root + 1 < size:
        child = 2 * root + 1
        if child + 1 < size and (distances[child + 1], indices[child + 1]) > (
            distances[child],
            indices[child],
        ):
            child += 1
        if (distances[root], indices[root]) >= (distances[child], indices[child]):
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
        if (distances[parent], indices[parent]) >= (candidate, index):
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
        Output distances, sorted in ascending order. Use float64 so that
        equal rounded distances are not confused during ranking.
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
    points, ids, axes = view
    size = ids.shape[0]
    k = distances.shape[0]
    bound, inclusive = _inclusive_bound(distance_upper_bound, p)
    found = 0
    plane_limit = plane_threshold(points, point, bound)
    outer_limit = outer_threshold(points, point, bound)
    node = 0 if size and k else -1
    previous = -1
    depth = 0
    while node >= 0:
        entering = previous == (node - 1) // 2
        if entering and not _screened_out(points, node, point, p, outer_limit):
            candidate = distance(points, node, point, p)
            index = ids[node]
            if candidate < bound or (inclusive and candidate == bound):
                if found < k:
                    _push(distances, indices, found, candidate, index)
                    found += 1
                elif (candidate, index) < (distances[0], indices[0]):
                    distances[0] = candidate
                    indices[0] = index
                    _sift_down(distances, indices, found)
                if found == k:
                    plane_limit = plane_threshold(points, point, distances[0])
                    outer_limit = outer_threshold(points, point, distances[0])
        node, previous, depth = step(
            points, axes, size, point, node, previous, depth, plane_limit
        )

    # Heap sort: repeatedly move the largest remaining entry to the end.
    for end in range(found - 1, 0, -1):
        distances[0], distances[end] = distances[end], distances[0]
        indices[0], indices[end] = indices[end], indices[0]
        _sift_down(distances, indices, end)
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
def radius_next(view, point, r, node=0, previous=-1, depth=0, p=2.0):
    """Return the next point within ``r`` of ``point`` and the traversal state.

    Start with ``node=0, previous=-1, depth=0`` and pass the returned state
    back to continue.

    Returns
    -------
    index : int64
        Original index of the next match, or ``-1`` when the search is done.
    node, previous, depth : int
        State for the next call.
    """
    points, indices, axes = view
    size = indices.shape[0]
    radius = _radius_limit(r, p)
    if not radius >= 0.0:
        return -1, -1, -1, 0
    plane_limit = plane_threshold(points, point, radius)
    outer_limit = outer_threshold(points, point, radius)
    while 0 <= node < size:
        index = -1
        entering = previous == (node - 1) // 2
        matches = entering and not _screened_out(points, node, point, p, outer_limit)
        if matches and distance(points, node, point, p) <= radius:
            index = indices[node]
        node, previous, depth = step(
            points, axes, size, point, node, previous, depth, plane_limit
        )
        if index >= 0:
            return index, node, previous, depth
    return -1, -1, -1, 0


@jitable
def radius_count(view, point, r, p=2.0):
    """Return the number of points within distance ``r`` of ``point``.

    The magnitude of ``r`` is used for the Euclidean norm. A negative radius
    with another norm, or a NaN radius, matches nothing.
    """
    points, indices, axes = view
    size = indices.shape[0]
    radius = _radius_limit(r, p)
    if not radius >= 0.0 or not size:
        return 0
    plane_limit = plane_threshold(points, point, radius)
    outer_limit = outer_threshold(points, point, radius)
    count = 0
    node = 0
    previous = -1
    depth = 0
    while node >= 0:
        entering = previous == (node - 1) // 2
        if entering and not _screened_out(points, node, point, p, outer_limit):
            count += int(distance(points, node, point, p) <= radius)
        node, previous, depth = step(
            points, axes, size, point, node, previous, depth, plane_limit
        )
    return count
