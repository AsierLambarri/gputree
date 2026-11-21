"""Shared helpers for the gputree tests.

The oracle searches by brute force with the same float64 distance function
as the library, so every route must match it exactly, including the order of
equal distances (by original index).
"""

import unittest
import warnings

import numpy as np
from numba import cuda, njit
from numba.core.errors import NumbaPerformanceWarning

from gputree._arithmetic import distance

ROUTES = ("host", "warp", "thread")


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


def brute_nearest(data, queries, k, p=2.0, bound=np.inf):
    """Return the exact ``(distances, indices, counts)`` the tree must produce."""
    table = _all_distances(data, queries, p)
    n_queries = len(queries)
    distances = np.full((n_queries, k), np.inf)
    indices = np.full((n_queries, k), -1, dtype=np.int64)
    counts = np.zeros(n_queries, dtype=np.int64)
    inclusive = bound == np.inf
    for query in range(n_queries):
        row = table[query]
        admissible = np.flatnonzero((row < bound) | (inclusive & (row == bound)))
        order = admissible[np.lexsort((admissible, row[admissible]))][:k]
        counts[query] = len(order)
        distances[query, : len(order)] = row[order]
        indices[query, : len(order)] = order
    return distances, indices, counts


def brute_radius(data, queries, radii, p=2.0):
    """Return the sorted original indices within every query's radius."""
    table = _all_distances(data, queries, p)
    radii = np.broadcast_to(radii, (len(queries),))
    return [
        np.flatnonzero(table[query] <= radii[query]) for query in range(len(queries))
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
