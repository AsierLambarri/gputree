"""Using gputree.KDTree inside @numba.njit functions."""

import runpy
import unittest
from pathlib import Path

import numpy as np
from numba import njit, prange

import gputree
from _support import require_gpu

KHULUD = Path(__file__).resolve().parents[2] / "khulud"


@njit
def _search(tree, queries, k, radius):
    distances, indices, counts = tree.query(queries, k)
    rows = tree.query_radius(queries, radius, return_sorted=True)
    lengths = tree.query_radius_parallel(queries, radius, return_length=True)
    return distances, indices, counts, rows, lengths


@njit
def _build_and_return(points):
    tree = gputree.KDTree(points, 12)
    return tree, tree.size, tree.leafsize, tree.data.shape[0], tree.idx.shape[0], tree.root_bbox[1, 0]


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
        python = (*tree.query(queries, 5), tree.query_radius(queries, 0.2, return_sorted=True),
                  tree.query_radius(queries, 0.2, return_length=True))
        for got, want in zip(compiled[:3], python[:3], strict=True):
            self.assertEqual(got.dtype, want.dtype)
            np.testing.assert_array_equal(got, want)
        for got, want in zip(compiled[3:], python[3:], strict=True):
            self.assertEqual([row.tolist() for row in got], [row.tolist() for row in want])

    def test_small_trees_on_the_cpu_and_large_ones_on_the_gpu(self):
        rng = np.random.default_rng(61)
        for n, m, batch in ((500, 6, 500), (70000, 3, 40000)):
            data = rng.random((n, m)).astype(np.float32)
            tree = gputree.KDTree(data)
            queries = rng.random((batch, m)).astype(np.float32)
            with self.subTest(n=n):
                self.check_against_python(tree, queries)
            with self.subTest(n=n, fallback=False), gputree.config_context(host_fallback=False):
                self.check_against_python(tree, queries)

    def test_construct_return_and_attributes(self):
        points = np.random.default_rng(67).random((300, 2))
        tree, size, leafsize, n_data, n_idx, upper = _build_and_return(points)
        self.assertIsInstance(tree, gputree.KDTree)
        self.assertEqual((size, leafsize, n_data, n_idx), (300, 12, 300, 300))
        self.assertEqual(upper, points[:, 0].max())
        np.testing.assert_array_equal(tree.query(points[:4], 1)[1].ravel(), np.arange(4))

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

    @unittest.skipUnless((KHULUD / "src/khulud/mbms/range_search.py").exists(), "Khulud is not checked out")
    def test_khulud_replay(self):
        from numba import jit
        from numba_kdtree import KDTree as UpstreamKDTree
        with np.load(KHULUD / "tests/fixtures/datasets/helix_d6.npz") as dataset:
            data = dataset["X"]
        upstream = runpy.run_path(str(KHULUD / "src/khulud/mbms/range_search.py"))["_query_neighbors"]
        replay = jit(**{**upstream.targetoptions, "cache": False})(upstream.py_func)
        options = (data, 0.8, len(data), data.shape[1], 55, True, True)
        actual = replay(gputree.KDTree(data), *options)
        expected = replay(UpstreamKDTree(data), *options)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
