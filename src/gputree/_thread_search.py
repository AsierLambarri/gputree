"""Batched searches with one CUDA thread or one CPU iteration per query.

These kernels serve every request the warp kernels do not: Minkowski norms
other than the Euclidean one and more than :data:`~gputree._leaf_search.MAX_K`
neighbors. The CPU versions are the host fallback for small problems. Both
call the same traversal functions in :mod:`gputree._traversal`, so they
return identical results. ``arrays`` are the six arrays of a
:class:`~gputree._box_tree.DeviceView`, in its field order.
"""

import numpy as np
from numba import cuda, njit, prange, types
from numba.typed import List

from ._arithmetic import distance
from ._box_tree import DeviceView
from ._device import as_numba, launch_kernel
from ._jit import jitable
from ._traversal import nearest, nearest_k, radius_count, radius_next


@jitable
def _nearest_row(view, point, bound, p, distances, indices):
    """Rank the nearest neighbors of one query into one output row."""
    if distances.shape[0] == 1:
        distances[0], indices[0] = nearest(view, point, bound, p)
        return int(indices[0] >= 0)
    return nearest_k(view, point, distances, indices, bound, p)


@jitable
def _fill_row(view, point, radius, p, start, stop, output):
    """Write the radius matches of one query to ``output[start:stop]``."""
    node, previous, row = 0, -1, 0
    for slot in range(start, stop):
        output[slot], node, previous, row = radius_next(
            view, point, radius, node, previous, row, p
        )


@jitable
def _row_distances(points, point, start, stop, indices, p, distances):
    """Compute the exact distance of ``point`` to every listed original point."""
    for slot in range(start, stop):
        distances[slot] = distance(points, indices[slot], point, p)


@cuda.jit(cache=True)
def _nearest_kernel(
    points,
    ids,
    lower,
    upper,
    split_axes,
    split_values,
    queries,
    bound,
    p,
    distances,
    indices,
    counts,
):
    """Thread-per-query k-NN kernel."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        view = DeviceView(points, ids, lower, upper, split_axes, split_values)
        counts[query] = _nearest_row(
            view, queries[query], bound, p, distances[query], indices[query]
        )


@cuda.jit(cache=True)
def _count_kernel(
    points, ids, lower, upper, split_axes, split_values, queries, radii, p, counts
):
    """Thread-per-query radius-count kernel."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        counts[query] = radius_count(
            DeviceView(points, ids, lower, upper, split_axes, split_values),
            queries[query],
            radii[query],
            p,
        )


@cuda.jit(cache=True)
def _fill_kernel(
    points,
    ids,
    lower,
    upper,
    split_axes,
    split_values,
    queries,
    radii,
    p,
    offsets,
    output,
):
    """Thread-per-query radius-list kernel."""
    query = cuda.grid(1)
    if query < queries.shape[0] and offsets[queries.shape[0]] <= output.shape[0]:
        _fill_row(
            DeviceView(points, ids, lower, upper, split_axes, split_values),
            queries[query],
            radii[query],
            p,
            offsets[query],
            offsets[query + 1],
            output,
        )


@cuda.jit(cache=True)
def _distances_kernel(points, queries, offsets, indices, p, distances):
    """Thread-per-query kernel computing the distance of each CSR match."""
    query = cuda.grid(1)
    if query < queries.shape[0]:
        _row_distances(
            points,
            queries[query],
            offsets[query],
            offsets[query + 1],
            indices,
            p,
            distances,
        )


def nearest_device(arrays, queries, k, bound, p, distances, indices, counts, stream):
    """Run k-NN with one thread per query.

    ``distances`` must be float64 when ``k > 1`` so that ties are ranked at
    full precision.
    """
    if len(queries):
        blocks = (len(queries) + 127) // 128
        launch_kernel(
            _nearest_kernel,
            blocks,
            128,
            stream,
            *arrays,
            *as_numba(queries),
            float(bound),
            float(p),
            *as_numba(distances, indices, counts),
        )


def count_device(arrays, queries, radii, p, counts, stream):
    """Count radius matches with one thread per query."""
    if len(queries):
        launch_kernel(
            _count_kernel,
            (len(queries) + 127) // 128,
            128,
            stream,
            *arrays,
            *as_numba(queries, radii),
            float(p),
            *as_numba(counts),
        )


def fill_device(arrays, queries, radii, p, offsets, output, stream):
    """List radius matches with one thread per query; nothing is written on overflow."""
    if len(queries):
        launch_kernel(
            _fill_kernel,
            (len(queries) + 127) // 128,
            128,
            stream,
            *arrays,
            *as_numba(queries, radii),
            float(p),
            *as_numba(offsets, output),
        )


def distances_device(points, queries, offsets, indices, p, distances, stream):
    """Compute the distance of every CSR match to its query.

    ``points`` holds the coordinates in their original order.
    """
    if len(queries):
        launch_kernel(
            _distances_kernel,
            (len(queries) + 127) // 128,
            128,
            stream,
            *as_numba(points, queries, offsets, indices),
            float(p),
            *as_numba(distances),
        )


@njit(parallel=True, cache=True)
def nearest_host(
    points, ids, lower, upper, split_axes, split_values, queries, k, bound, p
):
    """Run k-NN on the CPU and return ``(distances, indices, counts)``.

    Distances are float64; callers convert them after ranking.
    """
    view = DeviceView(points, ids, lower, upper, split_axes, split_values)
    distances = np.empty((queries.shape[0], k), dtype=np.float64)
    indices = np.empty((queries.shape[0], k), dtype=np.int64)
    counts = np.empty(queries.shape[0], dtype=np.int64)
    for query in prange(queries.shape[0]):
        counts[query] = _nearest_row(
            view, queries[query], bound, p, distances[query], indices[query]
        )
    return distances, indices, counts


@njit(parallel=True, cache=True)
def count_host(points, ids, lower, upper, split_axes, split_values, queries, radii, p):
    """Count radius matches on the CPU."""
    view = DeviceView(points, ids, lower, upper, split_axes, split_values)
    counts = np.empty(queries.shape[0], dtype=np.int64)
    for query in prange(queries.shape[0]):
        counts[query] = radius_count(view, queries[query], radii[query], p)
    return counts


@njit(parallel=True, cache=True)
def fill_host(
    points, ids, lower, upper, split_axes, split_values, queries, radii, p, offsets
):
    """List radius matches on the CPU into one flat array indexed by ``offsets``."""
    view = DeviceView(points, ids, lower, upper, split_axes, split_values)
    output = np.empty(offsets[-1], dtype=np.int64)
    for query in prange(queries.shape[0]):
        _fill_row(
            view,
            queries[query],
            radii[query],
            p,
            offsets[query],
            offsets[query + 1],
            output,
        )
    return output


@njit(parallel=True, cache=True)
def distances_host(points, queries, offsets, indices, p):
    """Compute the distance of every CSR match to its query on the CPU."""
    distances = np.empty(len(indices), dtype=np.float64)
    for query in prange(queries.shape[0]):
        _row_distances(
            points,
            queries[query],
            offsets[query],
            offsets[query + 1],
            indices,
            p,
            distances,
        )
    return distances


@njit(cache=True)
def _row_matches(view, point, radius, p):
    """Collect the radius matches of one query in a single traversal."""
    matches = np.empty(16, dtype=np.int64)
    count = 0
    node, previous, row = 0, -1, 0
    while True:
        index, node, previous, row = radius_next(
            view, point, radius, node, previous, row, p
        )
        if index < 0:
            return matches[:count].copy()
        if count == len(matches):
            grown = np.empty(2 * count, dtype=np.int64)
            grown[:count] = matches
            matches = grown
        matches[count] = index
        count += 1


@njit(parallel=True, cache=True)
def radius_rows_host(
    points, ids, lower, upper, split_axes, split_values, queries, radii, p, sort
):
    """List radius matches on the CPU as a typed list of int64 arrays, in one pass."""
    view = DeviceView(points, ids, lower, upper, split_axes, split_values)
    rows = List.empty_list(types.int64[::1], allocated=queries.shape[0])
    empty = np.empty(0, dtype=np.int64)
    for _ in range(queries.shape[0]):
        rows.append(empty)
    for query in prange(queries.shape[0]):
        row = _row_matches(view, queries[query], radii[query], p)
        if sort:
            _insertion_sort(row)
        rows[query] = row
    return rows


@njit(cache=True)
def _insertion_sort(values):
    """Sort ``values`` in place; short rows use insertion sort."""
    if len(values) > 64:
        values.sort()
        return
    for position in range(1, len(values)):
        value = values[position]
        slot = position
        while slot and values[slot - 1] > value:
            values[slot] = values[slot - 1]
            slot -= 1
        values[slot] = value


@njit(parallel=True, cache=True)
def sort_rows_host(offsets, indices):
    """Sort every CSR row in place: insertion sort for short rows, else ``np.sort``."""
    for row in prange(len(offsets) - 1):
        _insertion_sort(indices[offsets[row] : offsets[row + 1]])


@njit(parallel=True, cache=True)
def rows_to_list(flat, offsets, sort):
    """Split CSR rows into a Numba typed list of int64 arrays, optionally sorted."""
    n_rows = len(offsets) - 1
    rows = List.empty_list(types.int64[::1], allocated=n_rows)
    empty = np.empty(0, dtype=np.int64)
    for _ in range(n_rows):
        rows.append(empty)
    for query in prange(n_rows):
        row = flat[offsets[query] : offsets[query + 1]].copy()
        if sort:
            _insertion_sort(row)
        rows[query] = row
    return rows


@njit(cache=True)
def counts_to_list(counts):
    """Wrap every count in a one-element int64 array, as numba-kdtree does."""
    rows = List.empty_list(types.int64[::1])
    for count in counts:
        rows.append(np.array([count], dtype=np.int64))
    return rows
