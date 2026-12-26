"""The scikit-learn compatible interface against ``sklearn.neighbors.KDTree``."""

import copy
import pickle
import unittest

import numpy as np
from numba_cuda_mlir import cuda
from sklearn.neighbors import KDTree as SklearnKDTree

try:
    import cupy as cp
except ImportError:
    cp = None

from _support import require_gpu, squared_distances
from gputree.sklearn import KDTree


def check_rows(test, data, queries, radii, rows, theirs, distances=None):
    """Check radius rows against scikit-learn's.

    Rows hold the same points except points within rounding of the radius;
    returned distances are the squared distances of the points in the row.
    """
    table = squared_distances(data, queries)
    test.assertEqual(rows.dtype, object)
    test.assertEqual(len(rows), len(theirs))
    for query, (row, upstream) in enumerate(zip(rows, theirs, strict=True)):
        test.assertEqual(row.dtype, np.int32)
        radius = radii[query]
        differ = np.setxor1d(row, upstream)
        gaps = np.abs(np.sqrt(table[query, differ].astype(np.float64)) - radius)
        test.assertTrue(np.all(gaps <= 1e-6 * max(abs(radius), 1.0)), query)
        if distances is not None:
            test.assertEqual(distances[query].dtype, np.float32)
            np.testing.assert_array_equal(distances[query], table[query, row])


@require_gpu
class ScikitLearnCompatibility(unittest.TestCase):
    def test_scikit_learn_compatibility(self):
        """``query`` and ``query_radius`` return what scikit-learn's ``KDTree`` does.

        Distances are squared and float32, indices int32. Covers every option of
        both methods (``return_distance``, ``sort_results``, ``count_only``,
        ``dualtree``, ``breadth_first``), per-query and negative radii, device
        queries, and the metrics: the Euclidean ones are accepted, the others
        and unknown arguments are refused.
        """
        rng = np.random.default_rng(41)
        data = rng.random((3000, 3)).astype(np.float32)
        queries = rng.random((60, 3)).astype(np.float32)
        ours, theirs = KDTree(data), SklearnKDTree(data)
        table = squared_distances(data, queries).astype(np.float64)
        for k in (1, 5, 33):
            want_distances, want_indices = theirs.query(queries, k)
            for options in (
                {},
                {"dualtree": True, "breadth_first": True},
                {"sort_results": False},
            ):
                with self.subTest(k=k, **options):
                    distances, indices = ours.query(queries, k, **options)
                    self.assertEqual(distances.dtype, np.float32)
                    self.assertEqual(indices.dtype, np.int32)
                    if not options.get("sort_results", True):
                        order = np.argsort(distances, axis=1, kind="stable")
                        distances = np.take_along_axis(distances, order, 1)
                        indices = np.take_along_axis(indices, order, 1)
                    np.testing.assert_allclose(distances, want_distances**2, rtol=1e-6)
                    rows, slots = np.nonzero(indices != want_indices)
                    np.testing.assert_allclose(
                        table[rows, indices[rows, slots]],
                        table[rows, want_indices[rows, slots]],
                        rtol=1e-6,
                    )
            np.testing.assert_array_equal(
                ours.query(queries, k, return_distance=False), ours.query(queries, k)[1]
            )

        radii = rng.uniform(0.05, 0.2, len(queries))
        radii[:4] = (0.0, -0.1, 0.1, 5.0)
        for r in (0.1, radii):
            per_query = np.broadcast_to(r, (len(queries),))
            with self.subTest(radii=np.ndim(r)):
                upstream = theirs.query_radius(queries, r)
                rows = ours.query_radius(queries, r)
                check_rows(self, data, queries, per_query, rows, upstream)
                for row in rows:
                    np.testing.assert_array_equal(row, np.sort(row))
                found, distances = ours.query_radius(queries, r, return_distance=True)
                check_rows(self, data, queries, per_query, found, upstream, distances)
                found, distances = ours.query_radius(
                    queries, r, return_distance=True, sort_results=True
                )
                check_rows(self, data, queries, per_query, found, upstream, distances)
                for row, values in zip(found, distances, strict=True):
                    order = np.lexsort((row, values))
                    np.testing.assert_array_equal(row, row[order])
                counts = ours.query_radius(queries, r, count_only=True)
                self.assertEqual(counts.dtype, np.int32)
                np.testing.assert_array_equal(counts, [len(row) for row in rows])
                self.assertLessEqual(
                    np.abs(
                        counts - theirs.query_radius(queries, r, count_only=True)
                    ).max(),
                    1,
                )
        device_cases = {"device": cuda.to_device(queries)}
        if cp is not None:
            device_cases["CuPy"] = cp.asarray(queries)
        for label, d_queries in device_cases.items():
            with self.subTest(queries=label):
                device = ours.query_radius(d_queries, 0.1)
                for row, want in zip(
                    device, ours.query_radius(queries, 0.1), strict=True
                ):
                    np.testing.assert_array_equal(row, want)
                np.testing.assert_array_equal(
                    ours.query(d_queries, 4)[1], ours.query(queries, 4)[1]
                )
        self.check_metrics_and_arguments(data, queries)
        self.check_pickle_and_copy(data, queries)

    def check_pickle_and_copy(self, data, queries):
        """Pickling and copying preserve metric, p and search results."""
        self.assertEqual(KDTree.valid_metrics, ("euclidean", "l2", "minkowski", "p"))
        tree = KDTree(data, metric="euclidean")
        want_q = tree.query(queries, 4)
        want_r = tree.query_radius(queries, 0.1)
        for label, clone in (
            ("pickle", pickle.loads(pickle.dumps(tree))),
            ("copy", copy.copy(tree)),
            ("deepcopy", copy.deepcopy(tree)),
        ):
            with self.subTest(clone=label):
                self.assertEqual(clone.metric, "euclidean")
                self.assertEqual(clone.p, 2.0)
                got_q = clone.query(queries, 4)
                np.testing.assert_array_equal(got_q[0], want_q[0])
                np.testing.assert_array_equal(got_q[1], want_q[1])
                got_r = clone.query_radius(queries, 0.1)
                for row, expected in zip(got_r, want_r, strict=True):
                    np.testing.assert_array_equal(row, expected)

    def check_metrics_and_arguments(self, data, queries):
        """Euclidean metrics are accepted; other norms and bad arguments raise."""
        expected = KDTree(data).query(queries, 3)[1]
        for metric, options in (
            ("euclidean", {}),
            ("l2", {}),
            ("minkowski", {}),
            ("minkowski", {"p": 2}),
            ("p", {"p": 2.0}),
        ):
            with self.subTest(metric=metric, **options):
                tree = KDTree(data, metric=metric, **options)
                np.testing.assert_array_equal(tree.query(queries, 3)[1], expected)
        for metric, options in (
            ("manhattan", {}),
            ("chebyshev", {}),
            ("minkowski", {"p": 3}),
            ("cosine", {}),
        ):
            with self.subTest(metric=metric, **options), self.assertRaises(ValueError):
                KDTree(data, metric=metric, **options)
        with self.assertRaises(TypeError):
            KDTree(data, no_such_argument=1)
        tree = KDTree(data)
        with self.assertRaisesRegex(ValueError, "return_distance"):
            tree.query_radius(queries, 0.1, sort_results=True)
        with self.assertRaisesRegex(ValueError, "count_only"):
            tree.query_radius(queries, 0.1, count_only=True, return_distance=True)
        with self.assertRaisesRegex(ValueError, "k must be"):
            tree.query(queries, len(data) + 1)
        with self.assertRaises(ValueError):
            tree.query(queries[0], 2)  # scikit-learn wants 2-D queries

    def test_object_rows_fast_path_and_refcounts(self):
        """Fast C-API object-row view builder preserves values, base, and refcounts."""
        import gc
        import sys

        rng = np.random.default_rng(99)
        data = rng.random((4000, 3), dtype=np.float32)
        queries = rng.random((256, 3), dtype=np.float32)
        tree = KDTree(data)
        idx_rows, dist_rows = tree.query_radius(
            queries, 0.12, return_distance=True, sort_results=True
        )
        self.assertEqual(len(idx_rows), 256)
        self.assertEqual(len(dist_rows), 256)
        for row, dists in zip(idx_rows, dist_rows, strict=True):
            self.assertEqual(row.dtype, np.int32)
            self.assertEqual(dists.dtype, np.float32)
            self.assertTrue(row.flags.writeable)
            self.assertTrue(np.all(dists[:-1] <= dists[1:]))
        # Verify base refcount returns to exact baseline after deletion.
        from gputree._object_views import rows_to_object_array

        vals = np.arange(10_000, dtype=np.int32)
        offs = np.linspace(0, 10_000, 201, dtype=np.int64)
        rc_v = sys.getrefcount(vals)
        rc_d = sys.getrefcount(vals.dtype)
        arr = rows_to_object_array(vals, offs)
        self.assertEqual(len(arr), 200)
        self.assertTrue(np.shares_memory(arr[0], vals))
        np.testing.assert_array_equal(arr[-1], vals[offs[-2] : offs[-1]])
        del arr
        gc.collect()
        self.assertEqual(sys.getrefcount(vals), rc_v)
        self.assertEqual(sys.getrefcount(vals.dtype), rc_d)


if __name__ == "__main__":
    unittest.main()
