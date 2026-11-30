"""Shared helpers of the gputree tests: the GPU gate, the oracle and the datasets.

The oracle searches by brute force with the arithmetic of the searches: the
squared distance of :func:`gputree._arithmetic.coordinate_squared_distance`, in
float32 with fused multiply-adds. Every distance gputree returns is that value,
so the searches must return exactly the oracle's distances and counts. Equal
distances may come in any order and, at the k-th neighbor, from any of the
tied points, which :func:`check_neighbors` allows.
"""

import unittest
import warnings

import numpy as np
from numba import cuda, njit

try:
    from numba.cuda.core.errors import NumbaPerformanceWarning
except ImportError:  # pragma: no cover  (older numba-cuda)
    from numba.core.errors import NumbaPerformanceWarning

from gputree._arithmetic import coordinate_squared_distance


def require_gpu(test_case):
    """Skip a test case unless a physical CUDA device is available.

    Parameters
    ----------
    test_case : type
        The ``unittest.TestCase`` class to decorate.

    Returns
    -------
    type
        ``test_case``, which silences Numba's launch-size performance warnings
        once the runner has set its warning filters.
    """
    if not cuda.is_available() or cuda.config.ENABLE_CUDASIM:
        raise unittest.SkipTest("these tests require a physical CUDA device")
    own = test_case.__dict__.get("setUpClass")

    def setUpClass(cls):
        warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)
        if own is None:
            super(test_case, cls).setUpClass()
        else:
            own.__func__(cls)

    test_case.setUpClass = classmethod(setUpClass)
    return test_case


# Oracle ----------------------------------------------------------------------------


@njit(cache=True)
def _squared_distances(data, queries):
    """Return the table of squared distances of every query to every point."""
    result = np.empty((queries.shape[0], data.shape[0]), dtype=np.float32)
    for query in range(queries.shape[0]):
        for row in range(data.shape[0]):
            result[query, row] = coordinate_squared_distance(
                data, row, queries[query], data.shape[1]
            )
    return result


def squared_distances(data, queries):
    """Return the float32 squared distances the searches rank by.

    Parameters
    ----------
    data : ndarray of float32, shape (n, m)
        Indexed points.
    queries : ndarray of float32, shape (q, m)
        Query points.

    Returns
    -------
    ndarray of float32, shape (q, n)
    """
    return _squared_distances(
        np.ascontiguousarray(data, np.float32),
        np.ascontiguousarray(queries, np.float32),
    )


def brute_nearest(data, queries, k, bound=np.inf):
    """Return the ``(distances, indices, counts)`` that a k-NN search must produce.

    Parameters
    ----------
    data, queries : ndarray of float32
        Points and query points.
    k : int
        Number of neighbors.
    bound : float, default=inf
        Only points strictly closer than ``|bound|`` count; an infinite bound
        accepts every point.

    Returns
    -------
    distances : ndarray of float32, shape (q, k)
        Squared distances, ``inf`` for missing neighbors. Equal distances are
        ordered by index.
    indices : ndarray of int32, shape (q, k)
        ``-1`` for missing neighbors.
    counts : ndarray of int32, shape (q,)
    """
    table = squared_distances(data, queries)
    limit = table.dtype.type(abs(bound))
    cutoff = limit * limit
    n_queries = len(queries)
    distances = np.full((n_queries, k), np.inf, dtype=np.float32)
    indices = np.full((n_queries, k), -1, dtype=np.int32)
    counts = np.zeros(n_queries, dtype=np.int32)
    inclusive = bound == np.inf
    for query in range(n_queries):
        row = table[query]
        admissible = np.flatnonzero((row < cutoff) | (inclusive & (row == cutoff)))
        order = admissible[np.lexsort((admissible, row[admissible]))][:k]
        counts[query] = len(order)
        distances[query, : len(order)] = row[order]
        indices[query, : len(order)] = order
    return distances, indices, counts


def sort_rows(result):
    """Return a k-NN result with every row sorted by distance, then index.

    Missing neighbors (``inf``, ``-1``) end up last.
    """
    distances, indices, counts = result
    order = np.lexsort((indices, distances))
    return (
        np.take_along_axis(distances, order, 1),
        np.take_along_axis(indices, order, 1),
        counts,
    )


def check_neighbors(test, data, queries, result, k, bound=np.inf, ordered=True):
    """Check a k-NN result against the oracle.

    Distances and counts must match exactly. Every returned index must be a
    distinct point at its reported distance, so ties may be broken either way.

    Parameters
    ----------
    test : unittest.TestCase
        Reports the failures.
    data, queries : ndarray of float32
        Points and query points of the search.
    result : tuple
        ``(distances, indices, counts)`` as arrays on the host.
    k, bound
        The arguments of the search.
    ordered : bool, default=True
        Whether rows must be sorted by distance. Otherwise rows are sorted
        first, which only checks that they hold the right neighbors.
    """
    if not ordered:
        result = sort_rows(result)
    distances, indices, counts = result
    expected = brute_nearest(data, queries, k, bound=bound)
    test.assertEqual(distances.dtype, np.float32)
    test.assertEqual(indices.dtype, np.int32)
    test.assertEqual(counts.dtype, np.int32)
    test.assertEqual(distances.shape, (len(queries), k))
    np.testing.assert_array_equal(counts, expected[2])
    np.testing.assert_array_equal(distances, expected[0])
    table = squared_distances(data, queries)
    for query, found in enumerate(counts):
        neighbors = indices[query, :found]
        test.assertEqual(len(set(neighbors.tolist())), found)
        np.testing.assert_array_equal(table[query, neighbors], distances[query, :found])
        np.testing.assert_array_equal(indices[query, found:], -1)


def brute_radius(data, queries, radii):
    """Return the matches of every query within its radius, as the oracle sees them.

    Parameters
    ----------
    data, queries : ndarray of float32
        Points and query points.
    radii : float or ndarray
        One radius, or one per query. A match has a squared distance of at
        most ``float32(radius) ** 2``; a NaN radius matches nothing. The sign
        of a radius is not used, so pass the radii a search effectively uses.

    Returns
    -------
    dict
        ``{"index": (indices, distances), "distance": (indices, distances)}``:
        the matches of every query as lists of int32 index arrays and float32
        squared distances, with every row sorted by index, or by squared
        distance and then index.
    """
    table = squared_distances(data, queries)
    radii = np.broadcast_to(np.asarray(radii, np.float32), (len(queries),))
    cutoffs = radii * radii
    expected = {"index": ([], []), "distance": ([], [])}
    for query in range(len(queries)):
        found = np.flatnonzero(table[query] <= cutoffs[query]).astype(np.int32)
        values = table[query, found]
        expected["index"][0].append(found)
        expected["index"][1].append(values)
        by_distance = found[np.lexsort((found, values))]
        expected["distance"][0].append(by_distance)
        expected["distance"][1].append(table[query, by_distance])
    return expected


def check_radius_rows(test, expected, indices, distances=None, order="index"):
    """Check radius rows, in any container, against the oracle bit for bit.

    Parameters
    ----------
    test : unittest.TestCase
        Reports the failures.
    expected : dict
        The result of :func:`brute_radius`.
    indices : sequence of 1-D arrays
        The matches of every query.
    distances : sequence of 1-D arrays, optional
        Their squared distances, in the order of ``indices``.
    order : {None, "index", "distance"}, default="index"
        The order the search promised. ``None`` (unsorted) checks the rows after
        sorting them by index.
    """
    want_indices, want_distances = expected[order or "index"]
    test.assertEqual(len(indices), len(want_indices))
    for query, want in enumerate(want_indices):
        row = np.asarray(indices[query])
        values = None if distances is None else np.asarray(distances[query])
        test.assertEqual(row.dtype, np.int32)
        if order is None:
            permutation = np.argsort(row, kind="stable")
            row = row[permutation]
            values = None if values is None else values[permutation]
        np.testing.assert_array_equal(row, want, err_msg=f"query {query}")
        if values is not None:
            test.assertEqual(values.dtype, np.float32)
            np.testing.assert_array_equal(
                values, want_distances[query], err_msg=f"query {query}"
            )


def csr_rows(values, offsets):
    """Return the rows ``values[offsets[i]:offsets[i + 1]]`` of a CSR result."""
    return [values[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


# Datasets --------------------------------------------------------------------------


def tricky_points(rng, n, m, dtype=np.float32):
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


def lattice_points(rng, n, m, steps=16):
    """Random points on a lattice of spacing ``1 / steps``.

    Coordinates and their squared differences are exact in float32 and float64,
    so every library computes the same squared distances, and many points are
    at the same distance from a query.
    """
    return (rng.integers(0, steps, (n, m)) / steps).astype(np.float32)
