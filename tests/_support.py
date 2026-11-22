"""Shared helpers for the gputree tests.

The oracles search by brute force and break equal distances by original
index. By default they rank points by
:func:`gputree._arithmetic.coordinate_squared_distance` in the data's dtype,
the arithmetic of the batched searches, which must match them exactly. With
``exact=True`` or another norm they use the exact float64
:func:`gputree._arithmetic.distance` of the public device functions.
"""

import unittest
import warnings

import numpy as np
from numba import cuda, njit
from numba.core.errors import NumbaPerformanceWarning

from gputree._arithmetic import coordinate_squared_distance, distance


def require_gpu(test_case):
    """Skip unless a physical CUDA device is available."""
    if not cuda.is_available() or cuda.config.ENABLE_CUDASIM:
        raise unittest.SkipTest("these tests require a physical CUDA device")
    warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
    return test_case


@njit(cache=True)
def _all_distances(data, queries, p):
    result = np.empty((queries.shape[0], data.shape[0]))
    for query in range(queries.shape[0]):
        for row in range(data.shape[0]):
            result[query, row] = distance(data, row, queries[query], p)
    return result


@njit(cache=True)
def _squared_distances(data, queries):
    result = np.empty((queries.shape[0], data.shape[0]), dtype=data.dtype)
    for query in range(queries.shape[0]):
        for row in range(data.shape[0]):
            result[query, row] = coordinate_squared_distance(
                data, row, queries[query], data.shape[1]
            )
    return result


def _table(data, queries, p, exact):
    """Return the ranking values and whether they are squared distances."""
    if exact or p != 2.0:
        return _all_distances(data, queries, p), False
    return _squared_distances(data, queries), True


def brute_nearest(data, queries, k, p=2.0, bound=np.inf, exact=False):
    """Return the ``(distances, indices, counts)`` the tree must produce."""
    table, squared = _table(data, queries, p, exact)
    limit = table.dtype.type(abs(bound) if p == 2.0 else bound)
    cutoff = limit * limit if squared else limit
    n_queries = len(queries)
    distances = np.full((n_queries, k), np.inf, dtype=table.dtype)
    indices = np.full((n_queries, k), -1, dtype=np.int64)
    counts = np.zeros(n_queries, dtype=np.int64)
    inclusive = bound == np.inf
    for query in range(n_queries):
        row = table[query]
        admissible = np.flatnonzero((row < cutoff) | (inclusive & (row == cutoff)))
        order = admissible[np.lexsort((admissible, row[admissible]))][:k]
        counts[query] = len(order)
        values = row[order]
        distances[query, : len(order)] = np.sqrt(values) if squared else values
        indices[query, : len(order)] = order
    return distances, indices, counts


def brute_radius(data, queries, radii, p=2.0, exact=False):
    """Return the sorted original indices within every query's radius."""
    table, squared = _table(data, queries, p, exact)
    radii = np.broadcast_to(radii, (len(queries),)).astype(table.dtype)
    cutoffs = radii * radii if squared else radii
    return [
        np.flatnonzero(table[query] <= cutoffs[query]) for query in range(len(queries))
    ]


def tricky_points(rng, n, m, dtype):
    """Uniform points with duplicates, a shared coordinate and a far outlier."""
    points = rng.random((n, m))
    if n > 8:
        points[n // 2 : n // 2 + 4] = points[1]
        points[: n // 4, 0] = 0.5
        points[-1] = 10.0
    return points.astype(dtype)


def query_points(rng, data, count):
    """Random queries plus exact copies of indexed points."""
    queries = rng.random((count, data.shape[1])).astype(data.dtype)
    return np.concatenate([queries, data[: min(len(data), count // 2)]])
