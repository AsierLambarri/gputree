"""Invalid arguments raise clear errors across the public API and change nothing."""

import unittest

import numpy as np
from numba_cuda_mlir import cuda

import gputree
from _support import require_gpu
from gputree import cuda as gpu


@require_gpu
class InvalidArguments(unittest.TestCase):
    def test_invalid_arguments(self):
        """Every public call validates its arguments before it searches.

        ``k``, ``p``, ``eps``, ``distance_upper_bound``, radii, ``walk``,
        ``return_sorted``, query shapes and values, and caller buffers of the
        device calls: each invalid value raises ``ValueError`` or ``TypeError``
        with a message naming the problem, and the tree keeps working.
        """
        rng = np.random.default_rng(95)
        points = rng.random((2000, 3)).astype(np.float32)
        queries = rng.random((40, 3)).astype(np.float32)
        tree = gputree.KDTree(points)
        device_queries = cuda.to_device(queries)
        expected = tree.query(queries, 4)
        n = len(queries)
        shared_host = np.zeros(4 * n, np.float32)
        shared_host[: 3 * n] = queries.ravel()
        shared = cuda.to_device(shared_host)  # queries and an output in one buffer
        cases = {
            "k = 0": (lambda: tree.query(queries, 0), ValueError, "positive"),
            "k = -3": (
                lambda: gpu.device_query(tree, device_queries, -3),
                ValueError,
                "positive",
            ),
            "k = True": (lambda: tree.query(queries, True), TypeError, "k"),
            "k = False": (lambda: tree.query(queries, False), TypeError, "k"),
            "k = np.bool_": (
                lambda: tree.query(queries, np.bool_(True)),
                TypeError,
                "k",
            ),
            "k not an integer": (lambda: tree.query(queries, 2.5), TypeError, "k"),
            "r = True": (lambda: tree.query_radius(queries, True), TypeError, "r"),
            "r = complex": (lambda: tree.query_radius(queries, 1 + 2j), TypeError, "r"),
            "r = bool list": (
                lambda: tree.query_radius(queries, [True] * n),
                TypeError,
                "floating",
            ),
            "r = int list": (
                lambda: tree.query_radius(queries, [1] * n),
                TypeError,
                "floating",
            ),
            "device r wrong shape": (
                lambda: gpu.device_query_length(
                    tree, device_queries, cuda.to_device(np.ones(n + 2, np.float32))
                ),
                ValueError,
                "",
            ),
            "non-tree to device_view": (
                lambda: gpu.device_view(object()),
                TypeError,
                "KDTree",
            ),
            "non-tree to device_query": (
                lambda: gpu.device_query("not a tree", device_queries, 1),
                TypeError,
                "KDTree",
            ),
            "non-tree to device_query_radius": (
                lambda: gpu.device_query_radius(None, device_queries, 0.1),
                TypeError,
                "KDTree",
            ),
            "non-tree to device_query_length": (
                lambda: gpu.device_query_length(123, device_queries, 0.1),
                TypeError,
                "KDTree",
            ),
            "non-CUDA indices buffer": (
                lambda: gpu.device_query_radius(
                    tree, device_queries, 0.1, indices=np.empty(100, np.int32)
                ),
                TypeError,
                "CUDA",
            ),
            "non-CUDA distances buffer": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    return_distance=True,
                    indices=cuda.device_array(100, np.int32),
                    distances=np.empty(100, np.float32),
                ),
                TypeError,
                "CUDA",
            ),
            "non-tuple out": (
                lambda: gpu.device_query(tree, device_queries, 1, out="abc"),
                ValueError,
                "tuple",
            ),
            "short out tuple": (
                lambda: gpu.device_query(
                    tree,
                    device_queries,
                    1,
                    out=(
                        cuda.device_array((n, 1), np.float32),
                        cuda.device_array((n, 1), np.int32),
                    ),
                ),
                ValueError,
                "tuple",
            ),
            "out buffers overlapping each other": (
                lambda: gpu.device_query(
                    tree,
                    device_queries,
                    1,
                    out=(
                        cuda.device_array((n, 1), np.float32),
                        shared[:n].view(np.int32).reshape(n, 1),
                        shared[:n].view(np.int32),
                    ),
                ),
                ValueError,
                "overlap",
            ),
            "1-D points to DeviceView": (
                lambda: gpu.DeviceView(
                    np.zeros(5, np.float32),
                    np.zeros(5, np.int32),
                    np.zeros((1, 2), np.float32),
                    np.zeros((1, 2), np.float32),
                    np.zeros(1, np.int32),
                    np.zeros(1, np.float32),
                ),
                ValueError,
                "2-D",
            ),
            "p = 1": (lambda: tree.query(queries, 2, p=1), ValueError, "p"),
            "p = 3, radius": (
                lambda: tree.query_radius(queries, 0.1, p=3),
                ValueError,
                "p",
            ),
            "p = 0.5": (
                lambda: tree.query_length(queries, 0.1, p=0.5),
                ValueError,
                "p",
            ),
            "negative eps": (lambda: tree.query(queries, 2, eps=-1), ValueError, "eps"),
            "NaN bound": (
                lambda: tree.query(queries, 2, distance_upper_bound=np.nan),
                ValueError,
                "NaN",
            ),
            "radii of another length": (
                lambda: tree.query_radius(queries, np.ones(n + 1)),
                ValueError,
                "",
            ),
            "unknown walk": (
                lambda: tree.query(queries, 2, walk="fast"),
                ValueError,
                "walk",
            ),
            "warp with k > 64": (
                lambda: tree.query(queries, 65, walk="warp"),
                ValueError,
                "warp",
            ),
            "bad return_sorted": (
                lambda: tree.query_radius(queries, 0.1, return_sorted="dist"),
                ValueError,
                "return_sorted",
            ),
            "return_sorted None": (
                lambda: gpu.device_query_radius(
                    tree, device_queries, 0.1, return_sorted=None
                ),
                ValueError,
                "return_sorted",
            ),
            "queries of another dimension": (
                lambda: tree.query(np.zeros((5, 4), np.float32), 2),
                ValueError,
                "",
            ),
            "NaN query": (
                lambda: tree.query(np.full((2, 3), np.nan, np.float32), 2),
                ValueError,
                "finite",
            ),
            "infinite query": (
                lambda: tree.query_radius(np.full((2, 3), np.inf), 0.1),
                ValueError,
                "finite",
            ),
            "complex queries": (
                lambda: tree.query(np.zeros((2, 3), np.complex64), 2),
                TypeError,
                "real",
            ),
            "out of the wrong dtype": (
                lambda: gpu.device_query(
                    tree,
                    device_queries,
                    4,
                    out=(
                        cuda.device_array((n, 4), np.float64),
                        cuda.device_array((n, 4), np.int32),
                        cuda.device_array(n, np.int32),
                    ),
                ),
                ValueError,
                "",
            ),
            "out of the wrong shape": (
                lambda: gpu.device_query(
                    tree,
                    device_queries,
                    4,
                    out=(
                        cuda.device_array((n, 5), np.float32),
                        cuda.device_array((n, 5), np.int32),
                        cuda.device_array(n, np.int32),
                    ),
                ),
                ValueError,
                "",
            ),
            "out on the host": (
                lambda: gpu.device_query(
                    tree,
                    device_queries,
                    4,
                    out=(
                        np.empty((n, 4), np.float32),
                        np.empty((n, 4), np.int32),
                        np.empty(n, np.int32),
                    ),
                ),
                TypeError,
                "CUDA",
            ),
            "out overlapping the queries": (
                lambda: gpu.device_query(
                    tree,
                    shared[: 3 * n].reshape(n, 3),
                    1,
                    out=(
                        shared[2 * n : 3 * n].reshape(n, 1),
                        cuda.device_array((n, 1), np.int32),
                        cuda.device_array(n, np.int32),
                    ),
                ),
                ValueError,
                "overlap",
            ),
            "indices buffer of the wrong dtype": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    indices=cuda.device_array(10_000, np.int64),
                ),
                ValueError,
                "",
            ),
            "distances buffer without indices": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    return_distance=True,
                    distances=cuda.device_array(10_000, np.float32),
                ),
                ValueError,
                "distances buffer",
            ),
            "distances buffer without return_distance": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    indices=cuda.device_array(10_000, np.int32),
                    distances=cuda.device_array(10_000, np.float32),
                ),
                ValueError,
                "distances buffer",
            ),
            "counts buffer of the wrong shape": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    counts=cuda.device_array(n + 1, np.int32),
                ),
                ValueError,
                "shape",
            ),
            "counts buffer overlapping offsets": (
                lambda: gpu.device_query_radius(
                    tree,
                    device_queries,
                    0.1,
                    offsets=shared[: 2 * (n + 1)].view(np.int64),
                    counts=shared[:n].view(np.int32),
                ),
                ValueError,
                "overlap",
            ),
            "device_query_length out wrong dtype": (
                lambda: gpu.device_query_length(
                    tree,
                    device_queries,
                    0.1,
                    out=cuda.device_array(n, np.float32),
                ),
                ValueError,
                "int32",
            ),
            "negative trim_pool keep": (
                lambda: gpu.trim_pool(-1),
                ValueError,
                "non-negative",
            ),
            "bool trim_pool keep": (
                lambda: gpu.trim_pool(True),
                TypeError,
                "integer",
            ),
            "negative pool threshold": (
                lambda: gpu.set_pool_release_threshold(-1),
                ValueError,
                "non-negative",
            ),
            "bool pool threshold": (
                lambda: gpu.set_pool_release_threshold(False),
                TypeError,
                "integer",
            ),
        }
        for name, (call, error, message) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(error, message):
                call()
        # Nothing above changed the tree or left work behind.
        for got, want in zip(tree.query(queries, 4), expected, strict=True):
            np.testing.assert_array_equal(got, want)

    def test_large_query_chunked_finite_validation(self):
        """Chunked host finite validation rejects non-finite entries across chunks."""
        from gputree._validation import _FINITE_CHUNK, _check_finite_host

        n_rows = (_FINITE_CHUNK // 3) + 1024
        queries = np.zeros((n_rows, 3), dtype=np.float32)
        _check_finite_host(queries)
        for row, col in ((0, 0), (_FINITE_CHUNK // 3, 2), (n_rows - 1, 2)):
            for bad in (np.nan, np.inf, -np.inf):
                queries[row, col] = bad
                with self.assertRaisesRegex(ValueError, "finite"):
                    _check_finite_host(queries)
                queries[row, col] = 0.0


if __name__ == "__main__":
    unittest.main()
