"""Using gputree.KDTree inside @numba.njit functions."""

import unittest

import numpy as np
from numba import njit, prange

import gputree
from _support import require_gpu


@njit
def _search(tree, queries, k, radius):
    distances, indices, counts = tree.query(queries, k)
    rows = tree.query_radius(queries, radius, return_sorted=True)
    lengths = tree.query_radius_parallel(queries, radius, return_length=True)
    return distances, indices, counts, rows, lengths


@njit
def _build_and_return(points):
    tree = gputree.KDTree(points)
    return tree, tree.size, tree.data.shape[0], tree.idx.shape[0]


@njit
def _query_with_walk(tree, points, walk):
    distances, indices, counts = tree.query(points[:5], 4, walk=walk)
    rows = tree.query_radius(points[:5], 0.3, return_sorted=True, walk=walk)
    return distances, indices, counts, rows


@njit(parallel=True)
def _parallel_caller(tree, queries):
    rows = tree.query_radius_parallel(queries, 0.2)
    sizes = np.empty(len(rows), dtype=np.int64)
    for i in prange(len(rows)):
        sizes[i] = len(rows[i])
    return sizes


@require_gpu
class CompiledCallers(unittest.TestCase):
    def check_against_python(self, tree, queries):
        compiled = _search(tree, queries, 5, 0.2)
        python = (
            *tree.query(queries, 5),
            tree.query_radius(queries, 0.2, return_sorted=True),
            tree.query_radius(queries, 0.2, return_length=True),
        )
        for got, want in zip(compiled[:3], python[:3], strict=True):
            self.assertEqual(got.dtype, want.dtype)
            np.testing.assert_array_equal(got, want)
        for got, want in zip(compiled[3:], python[3:], strict=True):
            self.assertEqual(
                [row.tolist() for row in got], [row.tolist() for row in want]
            )

    def test_compiled_calls_match_python(self):
        rng = np.random.default_rng(61)
        for n, m, batch in ((500, 6, 500), (70000, 3, 40000)):
            data = rng.random((n, m)).astype(np.float32)
            tree = gputree.KDTree(data)
            queries = rng.random((batch, m)).astype(np.float32)
            with self.subTest(n=n):
                self.check_against_python(tree, queries)

    def test_construct_return_and_attributes(self):
        points = np.random.default_rng(67).random((300, 2))
        tree, size, n_data, n_idx = _build_and_return(points)
        self.assertIsInstance(tree, gputree.KDTree)
        self.assertEqual((size, n_data, n_idx), (300, 300, 300))
        np.testing.assert_array_equal(
            tree.query(points[:4], 1)[1].ravel(), np.arange(4)
        )

    def test_queries_with_a_walk(self):
        points = np.random.default_rng(73).random((3000, 6)).astype(np.float32)
        tree = gputree.KDTree(points)
        expected = tree.query(points[:5], 4)
        expected_rows = tree.query_radius(points[:5], 0.3, return_sorted=True)
        for walk in ("auto", "stack", "warp"):
            with self.subTest(walk=walk):
                *found, rows = _query_with_walk(tree, points, walk)
                for got, want in zip(found, expected, strict=True):
                    np.testing.assert_array_equal(got, want)
                self.assertEqual(
                    [row.tolist() for row in rows],
                    [row.tolist() for row in expected_rows],
                )

    def test_parallel_caller_and_errors(self):
        rng = np.random.default_rng(71)
        data = rng.random((2000, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        queries = rng.random((100, 3)).astype(np.float32)
        expected = [len(row) for row in tree.query_radius(queries, 0.2)]
        np.testing.assert_array_equal(_parallel_caller(tree, queries), expected)
        with self.assertRaisesRegex(ValueError, "finite"):
            _search(tree, np.full((1, 3), np.nan, np.float32), 1, 0.1)
        with self.assertRaisesRegex(ValueError, "positive"):
            _search(tree, queries, 0, 0.1)


if __name__ == "__main__":
    unittest.main()
