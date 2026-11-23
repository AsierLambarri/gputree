"""Layout of the box tree, its helpers and the CPU builder.

gputree stores one tree: a balanced, bucketed k-d tree whose nodes keep tight
bounding boxes. For ``n`` points:

* The tree is split down to ``buckets = 2 ** bucket_depth(n)`` buckets of 4
  to 7 points (fewer when ``n < 8``). Bucket ``j`` holds the packed rows
  ``leaf_start(j, n, d) : leaf_start(j + 1, n, d)`` with ``d`` the bucket
  depth and ``leaf_start(j, n, d) = j * n >> d``, in ascending original index.
* Boxes are kept down to ``leaves = 2 ** leaf_depth(n)`` *leaves* of 32 to 63
  points (all points when ``n < 64``); every leaf is a run of whole buckets.
  Warps scan whole leaves; single threads walk on into the buckets.
* Nodes are numbered from one: node 1 is the root and node ``v`` has children
  ``2 * v`` and ``2 * v + 1``. Leaf ``j`` is node ``leaves + j``. Node ``v`` at
  level ``l`` covers the leaves ``(v - 2 ** l) * 2 ** (depth - l)`` onwards.
* ``lower[:, v]`` and ``upper[:, v]`` (for ``v < 2 * leaves``) are the exact
  per-axis minimum and maximum of the points below node ``v``.
* An inner node splits on the axis of its widest extent
  (``float64(upper) - float64(lower)``, the first one on ties). Its left child
  takes as many points as the buckets below its first half hold, in
  ``(coordinate, original index)`` order, where ``-0.0`` equals ``0.0``.
  ``split_values[v]`` is the coordinate of the first point of the right child.
  ``split_axes`` and ``split_values`` cover every inner node ``v < buckets``.

The GPU builder in :mod:`gputree._build` and :func:`build_tree_host` produce
the same arrays. Above the leaves the traversals prune with boxes, so the split
axis can follow the data at every node at no query cost; the planes pick which
child to visit first, and below the leaves they also prune.
"""

from collections import namedtuple

import numpy as np
from numba import njit

from ._jit import jitable

LEAF_BITS = 6
"""Trees of ``n`` points have ``2 ** (n.bit_length() - LEAF_BITS)`` leaves."""

BUCKET_BITS = 3
"""Trees of ``n`` points have ``2 ** (n.bit_length() - BUCKET_BITS)`` buckets."""

DeviceView = namedtuple(
    "DeviceView", "points indices lower upper split_axes split_values"
)
DeviceView.__doc__ = """Arrays of a box tree, passed to kernels as one argument.

Attributes
----------
points : array, shape (n, m)
    Coordinates in leaf order.
indices : int32 array, shape (n,)
    Original index of every stored point.
lower, upper : arrays, shape (m, >= 2 * leaf_count(n))
    Box corners of every node down to the leaves, numbered from one.
split_axes : int32 array, shape (>= bucket_count(n),)
    Split axis of every inner node.
split_values : array, shape (>= bucket_count(n),)
    Split coordinate of every inner node.

The layout follows from ``n = len(indices)``; see :func:`leaf_count` and
:func:`bucket_count`.
"""

BoxTree = namedtuple(
    "BoxTree",
    "points ids lower upper split_axes split_values ranges depth views",
)
BoxTree.__doc__ = """Device arrays of a box tree and its kernel views.

``ranges`` (int32, shape ``(leaves, 2)``) holds the packed rows of every leaf
for the warp kernels, and ``views`` the Numba views of ``points, ids, ranges,
lower, upper, split_axes, split_values`` in that order.
"""


@jitable
def leaf_depth(n):
    """Return the number of box levels above the leaves of an ``n``-point tree."""
    depth = 0
    while (n >> (depth + LEAF_BITS)) > 0:
        depth += 1
    return depth


@jitable
def leaf_count(n):
    """Return the number of leaves of an ``n``-point tree.

    ``lower`` and ``upper`` need ``2 * leaf_count(n)`` columns and the split
    arrays ``leaf_count(n)`` entries.
    """
    return 1 << leaf_depth(n)


@jitable
def bucket_depth(n):
    """Return the number of split levels above the buckets of an ``n``-point tree."""
    depth = 0
    while (n >> (depth + BUCKET_BITS)) > 0:
        depth += 1
    return depth


@jitable
def bucket_count(n):
    """Return the number of buckets of an ``n``-point tree.

    ``split_axes`` and ``split_values`` need ``bucket_count(n)`` entries.
    """
    return 1 << bucket_depth(n)


@jitable
def leaf_start(leaf, n, depth):
    """Return the first packed row of ``leaf`` at ``depth`` (``n`` past the last).

    Levels hold a power of two of nodes, so this is a shift, not a division.
    """
    return (leaf * n) >> depth


@jitable
def node_level(node):
    """Return the level of the one-based ``node`` (the root is level 0)."""
    level = 0
    while (node >> (level + 1)) > 0:
        level += 1
    return level


@jitable
def node_rows(node, level, depth, n):
    """Return the packed rows ``(start, stop)`` below ``node`` at ``level``."""
    first = (node - (1 << level)) << (depth - level)
    return (
        leaf_start(first, n, depth),
        leaf_start(first + (1 << (depth - level)), n, depth),
    )


@jitable
def widest_axis(lower, upper, node):
    """Return the axis of the widest extent of box ``node`` (the first on ties)."""
    best = 0
    best_extent = float(upper[0, node]) - float(lower[0, node])
    for axis in range(1, lower.shape[0]):
        extent = float(upper[axis, node]) - float(lower[axis, node])
        if extent > best_extent:
            best = axis
            best_extent = extent
    return best


def leaf_ranges(n, depth):
    """Return the host ``(leaves, 2)`` int32 array of packed leaf rows."""
    leaves = 1 << depth
    starts = (np.arange(leaves + 1, dtype=np.int64) * n) // leaves
    return np.stack((starts[:-1], starts[1:]), axis=1).astype(np.int32)


@njit(cache=True)
def build_tree_host(points):
    """Build the box tree of host ``points`` on the CPU.

    Returns
    -------
    packed : ndarray, shape (n, m)
    ids : ndarray of int32, shape (n,)
    lower, upper : ndarray, shape (m, 2 * leaves)
    split_axes : ndarray of int32, shape (buckets,)
    split_values : ndarray, shape (buckets,)
    """
    n, dimensions = points.shape
    depth = bucket_depth(n)
    leaves = 1 << depth
    lower = np.full((dimensions, 2 * leaves), np.inf, dtype=points.dtype)
    upper = np.full((dimensions, 2 * leaves), -np.inf, dtype=points.dtype)
    split_axes = np.zeros(leaves, dtype=np.int32)
    split_values = np.zeros(leaves, dtype=points.dtype)
    order = np.arange(n).astype(np.int32)
    for node in range(1, 2 * leaves if n else 1):
        level = node_level(node)
        start, stop = node_rows(node, level, depth, n)
        segment = order[start:stop].copy()
        for axis in range(dimensions):
            coordinates = points[segment, axis]
            lower[axis, node] = coordinates.min()
            upper[axis, node] = coordinates.max()
        if node >= leaves:
            continue
        axis = widest_axis(lower, upper, node)
        split_axes[node] = axis
        coordinates = points[segment, axis]
        ranked = np.argsort(coordinates, kind="mergesort")
        middle = node_rows(2 * node, level + 1, depth, n)[1] - start
        split_values[node] = coordinates[ranked[middle]]
        order[start : start + middle] = np.sort(segment[ranked[:middle]])
        order[start + middle : stop] = np.sort(segment[ranked[middle:]])
    packed = np.ascontiguousarray(points[order])
    boxes = 2 << leaf_depth(n)
    lower = np.ascontiguousarray(lower[:, :boxes])
    upper = np.ascontiguousarray(upper[:, :boxes])
    return packed, order, lower, upper, split_axes, split_values
