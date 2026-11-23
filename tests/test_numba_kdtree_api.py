"""The numba-kdtree compatible interface: results, types, errors and pickling."""

import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np
from numba.typed import List

import gputree
from _support import check_neighbors, require_gpu
from gputree.kd_tree import KDTreeType

try:
    from numba_kdtree import KDTree as UpstreamKDTree
except ImportError:  # pragma: no cover
    UpstreamKDTree = None


@require_gpu
class Interface(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(29)
        self.data = rng.random((800, 4)).astype(np.float32)
        self.queries = rng.random((20, 4)).astype(np.float32)
        self.tree = gputree.KDTree(self.data)

    @unittest.skipIf(UpstreamKDTree is None, "numba-kdtree is not installed")
    def test_matches_numba_kdtree(self):
        upstream = UpstreamKDTree(self.data)
        for k in (1, 6):
            expected = upstream.query(self.queries, k)
            actual = self.tree.query_parallel(self.queries, k)
            for got, want in zip(actual, expected, strict=True):
                self.assertEqual(got.dtype, want.dtype)
                np.testing.assert_allclose(got, want, rtol=1e-6)
        expected = upstream.query_radius(self.queries, 0.2, return_sorted=True)
        actual = self.tree.query_radius_parallel(self.queries, 0.2, return_sorted=True)
        self.assertIsInstance(actual, type(expected))
        self.assertEqual(
            [row.tolist() for row in actual], [row.tolist() for row in expected]
        )

    def test_result_types_and_shapes(self):
        distances, indices, counts = self.tree.query(self.queries[0], k=3)
        self.assertEqual(
            (distances.shape, indices.shape, counts.shape), ((1, 3), (1, 3), (1,))
        )
        self.assertEqual(
            (distances.dtype, indices.dtype, counts.dtype),
            (np.float32, np.int64, np.int64),
        )
        rows = self.tree.query_radius(self.queries, 0.2)
        self.assertIsInstance(rows, List)
        self.assertTrue(all(row.dtype == np.int64 for row in rows))
        lengths = self.tree.query_radius(self.queries, 0.2, return_length=True)
        self.assertTrue(all(row.shape == (1,) for row in lengths))
        float64_tree = gputree.KDTree(self.data.astype(np.float64))
        float64_queries = self.queries.astype(np.float64)
        self.assertEqual(float64_tree.query(float64_queries, 1)[0].dtype, np.float64)

    def test_boundaries(self):
        points = np.array([[0, 0], [0, 0], [1, 0], [-1, 0]], dtype=np.float32)
        tree = gputree.KDTree(points)
        distances, indices, counts = tree.query(points[0], 6, distance_upper_bound=1)
        np.testing.assert_array_equal(indices, [[0, 1, -1, -1, -1, -1]])
        np.testing.assert_array_equal(
            distances, [[0, 0, np.inf, np.inf, np.inf, np.inf]]
        )
        np.testing.assert_array_equal(counts, [2])
        rows = tree.query_radius(
            points[:3], np.array([0.0, 1.0, 2.0]), return_sorted=True
        )
        self.assertEqual(
            [row.tolist() for row in rows], [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3]]
        )
        # The magnitude of a negative Euclidean radius or bound is used.
        rows = tree.query_radius(points[:1], -1.0, return_sorted=True)
        self.assertEqual(rows[0].tolist(), [0, 1, 2, 3])
        np.testing.assert_array_equal(
            tree.query(points[0], 2, distance_upper_bound=-1)[1], [[0, 1]]
        )

    def test_attributes(self):
        np.testing.assert_array_equal(self.tree.data, self.data)
        self.assertEqual(sorted(self.tree.idx.tolist()), list(range(len(self.data))))
        self.assertEqual(self.tree.size, len(self.data))
        self.assertIs(KDTreeType, gputree.KDTree)

    def test_device_input(self):
        expected = self.tree.query(self.queries, 4)
        actual = self.tree.query(cp.asarray(self.queries), 4)
        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(got, want)
        device_tree = gputree.KDTree(cp.asarray(self.data))
        np.testing.assert_array_equal(
            device_tree.query(self.queries, 4)[1], expected[1]
        )

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            self.tree.query(self.queries, k=0)
        with self.assertRaisesRegex(ValueError, "p must be"):
            self.tree.query(self.queries, p=0.5)
        with self.assertRaisesRegex(ValueError, "eps"):
            self.tree.query(self.queries, eps=-1)
        with self.assertRaisesRegex(ValueError, "NaN"):
            self.tree.query(self.queries, distance_upper_bound=np.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.tree.query(np.full(4, np.nan, np.float32))
        with self.assertRaisesRegex(ValueError, "multiple"):
            self.tree.query(np.zeros(5, np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            gputree.KDTree(cp.full((10, 2), cp.inf))
        with self.assertRaisesRegex(ValueError, r"shape \(n, m\)"):
            gputree.KDTree(np.zeros(5))


@require_gpu
class Pickling(unittest.TestCase):
    def test_round_trip_and_state(self):
        rng = np.random.default_rng(31)
        data = rng.random((300, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        restored = pickle.loads(pickle.dumps(tree))
        np.testing.assert_array_equal(
            restored.query(data[:5], 3)[1], tree.query(data[:5], 3)[1]
        )
        version, arrays = tree.__getstate__()
        self.assertEqual((version, len(arrays)), (2, 6))
        # Pickles do not keep the walk.
        warp_tree = gputree.KDTree(data, walk="warp")
        self.assertEqual(pickle.loads(pickle.dumps(warp_tree)).walk, "auto")

    def test_version_1_state_loads(self):
        rng = np.random.default_rng(33)
        data = rng.random((300, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        # gputree 0.2 stored (leafsize, compact, balanced), the points in heap
        # order, their original indices and a bounding box.
        order = rng.permutation(len(data))
        heap = (
            data[order],
            order.astype(np.int64),
            np.stack((data.min(0), data.max(0))),
        )
        restored = gputree.KDTree.__new__(gputree.KDTree)
        restored.__setstate__((1, (10, False, False), heap))
        np.testing.assert_array_equal(
            restored.query(data[:5], 3)[1], tree.query(data[:5], 3)[1]
        )

    def test_legacy_import_paths_and_fresh_process(self):
        from gputree import _tree

        rng = np.random.default_rng(37)
        data = rng.random((100, 2)).astype(np.float32)
        state = gputree.KDTree(data).__getstate__()
        legacy = _tree.KDTree.__new__(_tree.KDTree)
        legacy.__setstate__(state)
        np.testing.assert_array_equal(
            legacy.query(data[:3], 2)[1], gputree.KDTree(data).query(data[:3], 2)[1]
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.pkl"
            path.write_bytes(pickle.dumps(gputree.KDTree(data)))
            script = (
                f"import pickle; tree = pickle.load(open({str(path)!r}, 'rb')); "
                "print(tree.query(tree.data[:2], 1)[1].ravel())"
            )
            output = subprocess.run(
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(output.stdout.split(), ["[0", "1]"])


@require_gpu
class Ties(unittest.TestCase):
    def test_tied_neighbors_are_valid(self):
        data = np.zeros((70, 2), dtype=np.float32)
        data[::2] = 1
        queries = np.zeros((1, 2), np.float32)
        result = gputree.KDTree(data).query(queries, 40)
        check_neighbors(self, data, queries, result, 40)


if __name__ == "__main__":
    unittest.main()
