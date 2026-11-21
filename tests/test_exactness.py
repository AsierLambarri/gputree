"""Every search route must return the exact oracle results."""

import unittest

import numpy as np

import gputree
from _support import (
    ROUTES,
    brute_nearest,
    brute_radius,
    query_points,
    require_gpu,
    tricky_points,
)
from gputree import _stack_search
from gputree import cuda as gpu

SIZES = (1, 5, 63, 64, 65, 1000, 4097)


def _serves(route, p, k):
    """Whether a forced route accepts the query (see gputree.set_config)."""
    if route == "warp":
        return p == 2.0 and k <= 64
    if route == "host":
        # pow() may differ in the last bit between the CPU and the GPU.
        return p in (1.0, 2.0, np.inf)
    return True


@require_gpu
class NearestNeighbors(unittest.TestCase):
    def check_routes(self, data, queries, k, p=2.0, bound=np.inf):
        expected = brute_nearest(
            data.astype(np.float64), queries.astype(np.float64), k, p, bound
        )
        tree = gputree.KDTree(data)
        for route in ROUTES:
            if not _serves(route, p, k):
                continue
            with (
                self.subTest(
                    route=route, n=len(data), m=data.shape[1], k=k, p=p, bound=bound
                ),
                gputree.config_context(route=route),
            ):
                distances, indices, counts = tree.query(
                    queries, k=k, p=p, distance_upper_bound=bound
                )
                self.assertEqual(distances.dtype, data.dtype)
                np.testing.assert_array_equal(indices, expected[1])
                np.testing.assert_array_equal(counts, expected[2])
                np.testing.assert_array_equal(distances, expected[0].astype(data.dtype))

    def test_sizes_dimensions_and_ranks(self):
        rng = np.random.default_rng(7)
        for dtype in (np.float32, np.float64):
            for n in SIZES:
                for m in (1, 3, 6):
                    data = tricky_points(rng, n, m, dtype)
                    queries = query_points(rng, data, 24)
                    for k in (1, 2, 17, 33, 64, 65):
                        self.check_routes(data, queries, k)

    def test_high_dimensions_bounds_and_norms(self):
        rng = np.random.default_rng(11)
        data = tricky_points(rng, 700, 16, np.float32)
        queries = query_points(rng, data, 20)
        self.check_routes(data, queries, 8)
        self.check_routes(data, queries, 8, bound=0.9)
        self.check_routes(data, queries, 3, bound=0.0)
        for p in (1.0, 3.5, np.inf):
            self.check_routes(data[:, :4].copy(), queries[:, :4].copy(), 5, p=p)

    def test_degenerate_and_extreme_coordinates(self):
        rng = np.random.default_rng(13)
        equal = np.zeros((300, 3), dtype=np.float32)
        self.check_routes(equal, np.zeros((4, 3), np.float32), 10)
        line = np.zeros((500, 6), dtype=np.float32)
        line[:, 2] = rng.random(500)
        self.check_routes(line, query_points(rng, line, 10), 5)
        tiny = (rng.random((400, 3)) * 1e-30).astype(np.float32)
        self.check_routes(tiny, query_points(rng, tiny, 10) * np.float32(1.0), 4)
        huge = (rng.random((400, 2)) * 1e300).astype(np.float64)
        self.check_routes(huge, huge[:7], 3)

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
    def check_routes(self, data, queries, radii, p=2.0):
        expected = brute_radius(
            data.astype(np.float64), queries.astype(np.float64), np.abs(radii), p
        )
        tree = gputree.KDTree(data)
        for route in ROUTES:
            if not _serves(route, p, 1):
                continue
            with (
                self.subTest(route=route, n=len(data), m=data.shape[1], p=p),
                gputree.config_context(route=route),
            ):
                rows = tree.query_radius(queries, radii, p=p, return_sorted=True)
                self.assertEqual(
                    [row.tolist() for row in rows], [row.tolist() for row in expected]
                )
                counts = tree.query_radius(queries, radii, p=p, return_length=True)
                self.assertEqual(
                    [row[0] for row in counts], [len(row) for row in expected]
                )
                unsorted = tree.query_radius(queries, radii, p=p)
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
                        self.check_routes(data, queries, np.float64(radius))

    def test_per_query_negative_and_boundary_radii(self):
        rng = np.random.default_rng(19)
        data = tricky_points(rng, 3000, 3, np.float32)
        queries = query_points(rng, data, 30)
        radii = rng.random(len(queries)) * 0.3 - 0.1
        self.check_routes(data, queries, radii)
        # A radius equal to an exact distance includes that point.
        exact = np.sqrt(
            np.sum((data[5].astype(np.float64) - queries[0].astype(np.float64)) ** 2)
        )
        self.check_routes(data, queries[:1], np.float64(exact))
        for p in (1.0, np.inf, 2.5):
            self.check_routes(data, queries, np.float64(0.2), p=p)

    def test_device_csr_matches_on_every_route(self):
        import cupy as cp

        rng = np.random.default_rng(23)
        data = tricky_points(rng, 5000, 6, np.float32)
        queries = query_points(rng, data, 64)
        expected = brute_radius(
            data.astype(np.float64), queries.astype(np.float64), 0.3
        )
        tree = gputree.KDTree(data)
        for route in ("warp", "thread"):
            with self.subTest(route=route), gputree.config_context(route=route):
                offsets, indices = gpu.device_query_radius(
                    tree, cp.asarray(queries), 0.3, sort=True
                )
                offsets, indices = offsets.copy_to_host(), indices.copy_to_host()
                rows = [
                    indices[offsets[i] : offsets[i + 1]].tolist()
                    for i in range(len(queries))
                ]
                self.assertEqual(rows, [row.tolist() for row in expected])


@require_gpu
class LargeThreadBatches(unittest.TestCase):
    """Batches sorted by home leaf before the thread search match the other routes."""

    def test_sorted_batches_match_other_routes(self):
        default = _stack_search.ORDER_MIN_QUERIES
        _stack_search.ORDER_MIN_QUERIES = 1 << 14
        self.addCleanup(setattr, _stack_search, "ORDER_MIN_QUERIES", default)
        rng = np.random.default_rng(23)
        data = tricky_points(rng, 6000, 3, np.float32)
        queries = query_points(rng, data, 20000)
        self.assertGreaterEqual(len(queries), _stack_search.ORDER_MIN_QUERIES)
        tree = gputree.KDTree(data)
        for k, reference in ((1, "warp"), (8, "warp"), (65, "host")):
            with self.subTest(k=k):
                with gputree.config_context(route=reference):
                    expected = tree.query(queries, k=k)
                with gputree.config_context(route="thread"):
                    found = tree.query(queries, k=k)
                for got, want in zip(found, expected, strict=True):
                    np.testing.assert_array_equal(got, want)
        for route in ("warp", "thread"):
            with gputree.config_context(route=route):
                counts = tree.query_radius(queries, 0.05, return_length=True)
                rows = tree.query_radius(queries, 0.05)
            if route == "warp":
                expected_counts = counts
                expected_rows = [sorted(row.tolist()) for row in rows]
            else:
                np.testing.assert_array_equal(
                    np.concatenate(counts), np.concatenate(expected_counts)
                )
                self.assertEqual([sorted(row.tolist()) for row in rows], expected_rows)


if __name__ == "__main__":
    unittest.main()
