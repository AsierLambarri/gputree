"""Every search must return the exact oracle results."""

import unittest

import numpy as np

import gputree
from _support import (
    brute_nearest,
    brute_radius,
    query_points,
    require_gpu,
    tricky_points,
)
from gputree import cuda as gpu

SIZES = (1, 5, 63, 64, 65, 1000, 4097)


@require_gpu
class NearestNeighbors(unittest.TestCase):
    def check(self, data, queries, k, bound=np.inf):
        expected = brute_nearest(data, queries, k, bound=bound)
        tree = gputree.KDTree(data)
        with self.subTest(n=len(data), m=data.shape[1], k=k, bound=bound):
            distances, indices, counts = tree.query(
                queries, k=k, distance_upper_bound=bound
            )
            self.assertEqual(distances.dtype, data.dtype)
            np.testing.assert_array_equal(indices, expected[1])
            np.testing.assert_array_equal(counts, expected[2])
            np.testing.assert_array_equal(distances, expected[0])

    def test_sizes_dimensions_and_ranks(self):
        rng = np.random.default_rng(7)
        for dtype in (np.float32, np.float64):
            for n in SIZES:
                for m in (1, 3, 6):
                    data = tricky_points(rng, n, m, dtype)
                    queries = query_points(rng, data, 24)
                    for k in (1, 2, 17, 33, 64, 65):
                        self.check(data, queries, k)

    def test_high_dimensions_bounds_and_norms(self):
        rng = np.random.default_rng(11)
        data = tricky_points(rng, 700, 16, np.float32)
        queries = query_points(rng, data, 20)
        self.check(data, queries, 8)
        self.check(data, queries, 8, bound=0.9)
        self.check(data, queries, 3, bound=0.0)

    def test_unsorted_rows_hold_the_same_neighbors(self):
        rng = np.random.default_rng(41)
        for dtype in (np.float32, np.float64):
            data = tricky_points(rng, 3000, 3, dtype)
            queries = query_points(rng, data, 40)
            tree = gputree.KDTree(data)
            for k in (5, 70):
                expected = brute_nearest(data, queries, k)
                with self.subTest(dtype=dtype, k=k):
                    distances, indices, counts = tree.query(
                        queries, k, return_sorted=False
                    )
                    order = np.lexsort((indices, distances))
                    np.testing.assert_array_equal(
                        np.take_along_axis(indices, order, 1), expected[1]
                    )
                    np.testing.assert_array_equal(
                        np.take_along_axis(distances, order, 1), expected[0]
                    )
                    np.testing.assert_array_equal(counts, expected[2])

    def test_other_norms_are_not_supported_yet(self):
        rng = np.random.default_rng(11)
        tree = gputree.KDTree(rng.random((100, 3)).astype(np.float32))
        queries = rng.random((4, 3)).astype(np.float32)
        for p in (1.0, 3.5, np.inf):
            with self.subTest(p=p):
                with self.assertRaisesRegex(ValueError, "only the Euclidean norm"):
                    tree.query(queries, 2, p=p)
                with self.assertRaisesRegex(ValueError, "only the Euclidean norm"):
                    tree.query_radius(queries, 0.2, p=p)

    def test_degenerate_and_extreme_coordinates(self):
        rng = np.random.default_rng(13)
        equal = np.zeros((300, 3), dtype=np.float32)
        self.check(equal, np.zeros((4, 3), np.float32), 10)
        line = np.zeros((500, 6), dtype=np.float32)
        line[:, 2] = rng.random(500)
        self.check(line, query_points(rng, line, 10), 5)
        tiny = (rng.random((400, 3)) * 1e-30).astype(np.float32)
        self.check(tiny, query_points(rng, tiny, 10) * np.float32(1.0), 4)
        huge = (rng.random((400, 2)) * 1e300).astype(np.float64)
        self.check(huge, huge[:7], 3)

    def test_empty_tree(self):
        tree = gputree.KDTree(np.empty((0, 3), np.float32))
        distances, indices, counts = tree.query(np.zeros((2, 3), np.float32), k=2)
        np.testing.assert_array_equal(indices, -1)
        np.testing.assert_array_equal(distances, np.inf)
        np.testing.assert_array_equal(counts, 0)
        self.assertEqual(
            [len(row) for row in tree.query_radius(np.zeros((2, 3), np.float32), 1.0)],
            [0, 0],
        )


@require_gpu
class RadiusSearches(unittest.TestCase):
    def check(self, data, queries, radii):
        expected = brute_radius(data, queries, np.abs(radii))
        tree = gputree.KDTree(data)
        with self.subTest(n=len(data), m=data.shape[1]):
            rows = tree.query_radius(queries, radii, return_sorted=True)
            self.assertEqual(
                [row.tolist() for row in rows], [row.tolist() for row in expected]
            )
            counts = tree.query_radius(queries, radii, return_length=True)
            self.assertEqual([row[0] for row in counts], [len(row) for row in expected])
            unsorted = tree.query_radius(queries, radii)
            self.assertEqual(
                [sorted(row.tolist()) for row in unsorted],
                [row.tolist() for row in expected],
            )

    def test_radii_from_zero_to_everything(self):
        rng = np.random.default_rng(17)
        for dtype in (np.float32, np.float64):
            for n in SIZES:
                for m in (2, 6):
                    data = tricky_points(rng, n, m, dtype)
                    queries = query_points(rng, data, 16)
                    for radius in (0.0, 1e-9, 0.15, 0.6, 100.0):
                        self.check(data, queries, np.float64(radius))

    def test_per_query_negative_and_boundary_radii(self):
        rng = np.random.default_rng(19)
        data = tricky_points(rng, 3000, 3, np.float32)
        queries = query_points(rng, data, 30)
        radii = rng.random(len(queries)) * 0.3 - 0.1
        self.check(data, queries, radii)
        # A radius equal to an exact distance includes that point.
        exact = np.sqrt(
            np.sum((data[5].astype(np.float64) - queries[0].astype(np.float64)) ** 2)
        )
        self.check(data, queries[:1], np.float64(exact))

    def test_device_csr(self):
        import cupy as cp

        rng = np.random.default_rng(23)
        data = tricky_points(rng, 5000, 6, np.float32)
        queries = query_points(rng, data, 64)
        expected = brute_radius(data, queries, 0.3)
        tree = gputree.KDTree(data)
        offsets, indices = gpu.device_query_radius(
            tree, cp.asarray(queries), 0.3, sort=True
        )
        offsets, indices = offsets.copy_to_host(), indices.copy_to_host()
        rows = [
            indices[offsets[i] : offsets[i + 1]].tolist() for i in range(len(queries))
        ]
        self.assertEqual(rows, [row.tolist() for row in expected])


if __name__ == "__main__":
    unittest.main()
