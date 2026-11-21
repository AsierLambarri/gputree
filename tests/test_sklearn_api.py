"""The scikit-learn compatible interface and configuration."""

import unittest

import numpy as np
from scipy.spatial import KDTree as SciPyKDTree

import gputree
from _support import brute_radius, require_gpu
from gputree.sklearn import KDTree as GPUSklearnKDTree

try:
    from sklearn.neighbors import KDTree as SklearnKDTree
except ImportError:  # pragma: no cover
    SklearnKDTree = None


@require_gpu
class SklearnInterface(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(43)
        self.data = rng.random((500, 3))
        self.queries = rng.random((25, 3))
        self.tree = GPUSklearnKDTree(self.data, leaf_size=20)

    def test_query(self):
        distances, indices = self.tree.query(self.queries, k=4)
        self.assertEqual((distances.dtype, indices.dtype), (np.float64, np.intp))
        want = SciPyKDTree(self.data).query(self.queries, 4)
        np.testing.assert_allclose(distances, want[0])
        np.testing.assert_array_equal(indices, want[1])
        np.testing.assert_array_equal(
            self.tree.query(self.queries, 4, return_distance=False), want[1]
        )
        with self.assertRaisesRegex(ValueError, "k must be less"):
            self.tree.query(self.queries, k=501)
        with self.assertRaisesRegex(ValueError, "2-D"):
            self.tree.query(self.queries[0])

    def test_query_radius(self):
        expected = brute_radius(self.data, self.queries, 0.2)
        counts = self.tree.query_radius(self.queries, 0.2, count_only=True)
        np.testing.assert_array_equal(counts, [len(row) for row in expected])
        indices = self.tree.query_radius(self.queries, 0.2)
        self.assertEqual(
            [sorted(row.tolist()) for row in indices],
            [row.tolist() for row in expected],
        )
        indices, distances = self.tree.query_radius(
            self.queries, 0.2, return_distance=True, sort_results=True
        )
        for row, row_distances, query in zip(
            indices, distances, self.queries, strict=True
        ):
            np.testing.assert_allclose(
                row_distances, np.linalg.norm(self.data[row] - query, axis=1)
            )
            self.assertTrue(np.all(np.diff(row_distances) >= 0))
        self.assertEqual(
            self.tree.query_radius(self.queries[:1], -1.0, count_only=True).tolist(),
            [0],
        )
        with self.assertRaises(ValueError):
            self.tree.query_radius(
                self.queries, 0.2, count_only=True, return_distance=True
            )
        with self.assertRaises(ValueError):
            self.tree.query_radius(self.queries, 0.2, sort_results=True)

    def test_metrics(self):
        for metric, options, p in (
            ("manhattan", {}, 1),
            ("chebyshev", {}, np.inf),
            ("minkowski", {"p": 3}, 3),
        ):
            tree = GPUSklearnKDTree(self.data, metric=metric, **options)
            want = SciPyKDTree(self.data).query(self.queries, 3, p=p)
            np.testing.assert_allclose(tree.query(self.queries, 3)[0], want[0])
        with self.assertRaisesRegex(ValueError, "not supported"):
            GPUSklearnKDTree(self.data, metric="cosine")

    @unittest.skipIf(SklearnKDTree is None, "scikit-learn is not installed")
    def test_matches_scikit_learn(self):
        reference = SklearnKDTree(self.data)
        np.testing.assert_allclose(
            self.tree.query(self.queries, 3)[0], reference.query(self.queries, 3)[0]
        )


@require_gpu
class Configuration(unittest.TestCase):
    def test_context_and_validation(self):
        before = gputree.get_config()
        with gputree.config_context(host_fallback=False, route="thread"):
            self.assertEqual(
                gputree.get_config(), {"host_fallback": False, "route": "thread"}
            )
        self.assertEqual(gputree.get_config(), before)
        with self.assertRaisesRegex(ValueError, "route"):
            gputree.set_config(route="fast")
        tree = gputree.KDTree(np.random.default_rng(0).random((100, 2)))
        with (
            gputree.config_context(route="warp"),
            self.assertRaisesRegex(ValueError, "cannot serve"),
        ):
            tree.query(np.zeros(2), 3, p=1)


if __name__ == "__main__":
    unittest.main()
