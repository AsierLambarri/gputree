"""Shared helpers for the gputree tests.

The oracles search by brute force. By default they use the arithmetic of the
batched searches, which follow cudaKDTree: the squared distance
:func:`gputree._arithmetic.coordinate_squared_distance` in the data's dtype,
rounded to float32. Searches must return exactly the oracle's distances and
counts; equal distances may come in any order and, at the k-th neighbor, from
any of the tied points, which :func:`check_neighbors` allows. With
``exact=True`` or another norm the oracles use the exact float64
:func:`gputree._arithmetic.distance` of the public device functions, and break
equal distances by original index.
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
    result = np.empty((queries.shape[0], data.shape[0]), dtype=np.float32)
    for query in range(queries.shape[0]):
        for row in range(data.shape[0]):
            result[query, row] = coordinate_squared_distance(
                data, row, queries[query], data.shape[1]
            )
    return result


def search_squared_distances(data, queries):
    """Return the float32 squared distances the batched searches rank by."""
    return _squared_distances(data, queries)


def _table(data, queries, p, exact):
    """Return the ranking values and whether they are squared distances."""
    if exact or p != 2.0:
        return _all_distances(data, queries, p), False
    return _squared_distances(data, queries), True


def brute_nearest(data, queries, k, p=2.0, bound=np.inf, exact=False):
    """Return the ``(distances, indices, counts)`` the tree must produce.

    Distances have the data's dtype; equal distances are ordered by index.
    """
    table, squared = _table(data, queries, p, exact)
    limit = table.dtype.type(abs(bound) if p == 2.0 else bound)
    cutoff = limit * limit if squared else limit
    n_queries = len(queries)
    distances = np.full((n_queries, k), np.inf, dtype=data.dtype)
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


def check_neighbors(test, data, queries, result, k, bound=np.inf):
    """Check a k-NN result of the batched searches against the oracle.

    Distances and counts must match exactly. Every returned index must be a
    distinct point at its reported distance, so ties may be broken either way.
    """
    distances, indices, counts = result
    expected = brute_nearest(data, queries, k, bound=bound)
    test.assertEqual(distances.dtype, data.dtype)
    np.testing.assert_array_equal(counts, expected[2])
    np.testing.assert_array_equal(distances, expected[0])
    table = search_squared_distances(data, queries)
    for query, found in enumerate(counts):
        neighbors = indices[query, :found]
        test.assertEqual(len(set(neighbors.tolist())), found)
        np.testing.assert_array_equal(
            np.sqrt(table[query, neighbors]).astype(data.dtype),
            distances[query, :found],
        )
        np.testing.assert_array_equal(indices[query, found:], -1)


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
