"""Radius searches: every row order, distances, counts, radii, buffers and batches."""

import unittest

import numpy as np
from numba_cuda_mlir import cuda

import gputree
from _support import (
    brute_radius,
    check_radius_rows,
    csr_rows,
    lattice_points,
    query_points,
    require_gpu,
    squared_distances,
    tricky_points,
)
from gputree import cuda as gpu

ORDERS = {False: None, True: "index", "index": "index", "distance": "distance"}
"""Every ``return_sorted`` value and the order of the rows it promises."""

WALKS = ("auto", "stack", "warp")

LENGTHS = (0, 1, 31, 32, 33, 64, 65, 255, 256, 257, 1000, 4096, 4097, 9000)
"""Row lengths around the tiers of the GPU row sort (64 and 256 keys per warp,
4,096 per block in shared memory, longer rows in global memory)."""


def pointer(array):
    """Return the device address of a CUDA array."""
    return array.__cuda_array_interface__["data"][0]


def host(arrays):
    """Return device arrays as NumPy arrays."""
    return tuple(array.copy_to_host() for array in arrays)


def radii_for_lengths(data, queries, lengths):
    """Return per-query radii that select about ``lengths`` points each."""
    table = np.sort(squared_distances(data, queries), axis=1)
    radii = np.empty(len(queries), np.float32)
    for query, length in enumerate(lengths):
        inner = table[query, length - 1] if length else 0.0
        radii[query] = np.sqrt((inner + table[query, length]) / 2)
    return radii


@require_gpu
class RadiusSearches(unittest.TestCase):
    def check_search(self, tree, data, queries, radii, walk):
        """Check every radius call on ``tree`` against the oracle.

        ``query_radius`` with every order, with and without distances,
        ``query_length``, and the same calls on device arrays, which must also
        return exactly the host results.
        """
        expected = brute_radius(data, queries, np.abs(radii))
        want_counts = np.array([len(row) for row in expected["index"][0]], np.int32)
        device_queries = cuda.to_device(queries)
        for sort, order in ORDERS.items():
            indices, counts = tree.query_radius(
                queries, radii, return_sorted=sort, walk=walk
            )
            check_radius_rows(self, expected, indices, order=order)
            self.assertEqual(counts.dtype, np.int32)
            np.testing.assert_array_equal(counts, want_counts)
            distances, same, counts = tree.query_radius(
                queries, radii, return_sorted=sort, walk=walk, return_distance=True
            )
            check_radius_rows(self, expected, same, distances, order=order)
            np.testing.assert_array_equal(same.values, indices.values)
            np.testing.assert_array_equal(same.offsets, indices.offsets)

            on_device = host(
                gpu.device_query_radius(
                    tree, device_queries, radii, return_sorted=sort, walk=walk
                )
            )
            np.testing.assert_array_equal(on_device[0], indices.values)
            np.testing.assert_array_equal(on_device[1], want_counts)
            np.testing.assert_array_equal(on_device[2], indices.offsets)
            d_distances, d_indices, _, d_offsets = host(
                gpu.device_query_radius(
                    tree,
                    device_queries,
                    radii,
                    return_sorted=sort,
                    walk=walk,
                    return_distance=True,
                )
            )
            check_radius_rows(
                self,
                expected,
                csr_rows(d_indices, d_offsets),
                csr_rows(d_distances, d_offsets),
                order=order,
            )
            np.testing.assert_array_equal(d_distances, distances.values)
        np.testing.assert_array_equal(
            tree.query_length(queries, radii, walk=walk), want_counts
        )
        np.testing.assert_array_equal(
            gpu.device_query_length(
                tree, device_queries, radii, walk=walk
            ).copy_to_host(),
            want_counts,
        )

    def test_radius_searches(self):
        """``query_radius``, ``query_length`` and device calls against brute force.

        Covers every ``return_sorted`` value with and without distances, every
        walk, scalar and per-query radii (zero, negative, everything), lattice
        data where many points sit at the same distance, rows long enough for
        every tier of the GPU sort, caller buffers that are too small or larger
        than needed, and host batches that run as several chunks.
        """
        rng = np.random.default_rng(5)
        for n, m in ((1, 1), (9, 2), (2000, 3), (3000, 6)):
            data = tricky_points(rng, n, m)
            queries = query_points(rng, data, 30)
            tree = gputree.KDTree(data)
            per_query = rng.uniform(0.0, 0.4, len(queries)).astype(np.float32)
            per_query[:4] = (0.0, -0.2, 50.0, np.nan)  # NaN matches nothing
            for radii in (0.0, 0.15, -0.15, 50.0, per_query):
                for walk in WALKS:
                    with self.subTest(n=n, m=m, radii=np.ndim(radii), walk=walk):
                        self.check_search(tree, data, queries, radii, walk)
        lattice = lattice_points(rng, 3000, 3, steps=8)
        tree = gputree.KDTree(lattice)
        queries = query_points(rng, lattice, 20)
        for radius in (0.125, 0.25, 0.3):
            with self.subTest(data="lattice", radius=radius):
                self.check_search(tree, lattice, queries, radius, "auto")
        self.check_row_lengths(rng)
        self.check_edge_cases(rng)
        self.check_caller_buffers(rng)
        self.check_large_batches(rng)

    def check_edge_cases(self, rng):
        """Empty inputs, high dims, device radii variants, NaN scalar, flattened X."""
        empty_tree = gputree.KDTree(np.empty((0, 3), np.float32))
        queries = rng.random((12, 3)).astype(np.float32)
        for walk in WALKS:
            rows, counts = empty_tree.query_radius(queries, 0.5, walk=walk)
            self.assertEqual((len(rows), len(rows.values)), (len(queries), 0))
            np.testing.assert_array_equal(counts, 0)
        data = tricky_points(rng, 250, 3)
        tree = gputree.KDTree(data)
        rows, counts = tree.query_radius(np.empty((0, 3), np.float32), 0.5)
        self.assertEqual((len(rows), len(rows.values), len(counts)), (0, 0, 0))
        # Scalar NaN radius matches nothing.
        for walk in WALKS:
            rows, counts = tree.query_radius(queries, np.nan, walk=walk)
            np.testing.assert_array_equal(counts, 0)
            self.assertEqual(len(rows.values), 0)
        # Flattened 1-D and 3-D queries.
        r1, c1 = tree.query_radius(queries[0], 0.25, return_sorted=True)
        r_ref, c_ref = tree.query_radius(queries[:1], 0.25, return_sorted=True)
        np.testing.assert_array_equal(r1.values, r_ref.values)
        np.testing.assert_array_equal(c1, c_ref)
        q3 = rng.random((2, 3, 3)).astype(np.float32)
        r3, c3 = tree.query_radius(q3, 0.25, return_sorted=True)
        r3_ref, c3_ref = tree.query_radius(q3.reshape(-1, 3), 0.25, return_sorted=True)
        np.testing.assert_array_equal(r3.values, r3_ref.values)
        np.testing.assert_array_equal(c3, c3_ref)
        # Device radii: float32, float64, strided, and 1-element broadcast.
        dq = cuda.to_device(queries)
        per_q = rng.uniform(0.05, 0.3, len(queries)).astype(np.float32)
        want_per = tree.query_length(queries, per_q)
        want_scalar = tree.query_length(queries, 0.2)
        strided_base = np.empty(2 * len(queries), np.float32)
        strided_base[::2] = per_q
        strided_base[1::2] = 99.0
        for label, d_r, want in (
            ("f32", cuda.to_device(per_q), want_per),
            ("f64", cuda.to_device(per_q.astype(np.float64)), want_per),
            ("strided", cuda.to_device(strided_base)[::2], want_per),
            ("broadcast-1", cuda.to_device(np.array([0.2], np.float32)), want_scalar),
        ):
            with self.subTest(device_r=label):
                got = gpu.device_query_length(tree, dq, d_r).copy_to_host()
                np.testing.assert_array_equal(got, want)
        # High dimensions (m > 32).
        hi_data = rng.random((200, 35)).astype(np.float32)
        hi_q = rng.random((16, 35)).astype(np.float32)
        hi_tree = gputree.KDTree(hi_data)
        for walk in ("stack", "warp"):
            self.check_search(hi_tree, hi_data, hi_q, 2.2, walk)

    def check_row_lengths(self, rng):
        """Rows from empty to 9,000 matches come out complete and sorted."""
        data = rng.random((12_000, 3)).astype(np.float32)
        clustered = np.concatenate(
            [data, np.repeat(data[:50], 40, axis=0)]
        )  # many exact ties
        for name, points in (("uniform", data), ("duplicates", clustered)):
            queries = rng.random((len(LENGTHS), 3)).astype(np.float32)
            radii = radii_for_lengths(points, queries, LENGTHS)
            tree = gputree.KDTree(points)
            for walk in ("stack", "warp"):
                with self.subTest(data=name, walk=walk):
                    self.check_search(tree, points, queries, radii, walk)

    def check_caller_buffers(self, rng):
        """Caller buffers are filled up to the total; too small ones are untouched."""
        data = tricky_points(rng, 4000, 3)
        queries = cuda.to_device(query_points(rng, data, 200))
        tree = gputree.KDTree(data)
        for sort in (False, "index", "distance"):
            want = host(
                gpu.device_query_radius(
                    tree, queries, 0.1, return_sorted=sort, return_distance=True
                )
            )
            total = len(want[1])
            for size in (total, total + 37, total - 1, 0):
                with self.subTest(sort=sort, size=size - total):
                    offsets = cuda.to_device(np.full(len(queries) + 1, -9, np.int64))
                    indices = cuda.to_device(np.full(size, -5, np.int32))
                    distances = cuda.to_device(np.full(size, -3.0, np.float32))
                    found = gpu.device_query_radius(
                        tree,
                        queries,
                        0.1,
                        return_sorted=sort,
                        return_distance=True,
                        offsets=offsets,
                        indices=indices,
                        distances=distances,
                    )
                    for result, buffer in zip(
                        found, (distances, indices, None, offsets), strict=True
                    ):
                        if buffer is not None:
                            self.assertEqual(pointer(result), pointer(buffer))
                    got = host(found)
                    np.testing.assert_array_equal(got[2], want[2])
                    np.testing.assert_array_equal(got[3], want[3])
                    if size >= total:
                        np.testing.assert_array_equal(got[0][:total], want[0])
                        np.testing.assert_array_equal(got[1][:total], want[1])
                        np.testing.assert_array_equal(got[1][total:], -5)
                    else:  # an overflow leaves the buffers as they were
                        self.assertGreater(got[3][-1], size)
                        np.testing.assert_array_equal(got[1], -5)
                        np.testing.assert_array_equal(got[0], -3.0)

    def check_large_batches(self, rng):
        """Host batches of several chunks equal one device call, in every order."""
        data = rng.random((20_000, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        queries = rng.random((3 * 65_536 + 1000, 3)).astype(np.float32)
        device_queries = cuda.to_device(queries)
        sample = np.unique(rng.integers(0, len(queries), 80))
        expected = brute_radius(data, queries[sample], 0.03)
        for sort, order in ORDERS.items():
            with self.subTest(queries=len(queries), sort=sort):
                distances, indices, counts = tree.query_radius(
                    queries, 0.03, return_sorted=sort, return_distance=True
                )
                want = host(
                    gpu.device_query_radius(
                        tree,
                        device_queries,
                        0.03,
                        return_sorted=sort,
                        return_distance=True,
                    )
                )
                np.testing.assert_array_equal(distances.values, want[0])
                np.testing.assert_array_equal(indices.values, want[1])
                np.testing.assert_array_equal(counts, want[2])
                np.testing.assert_array_equal(indices.offsets, want[3])
                check_radius_rows(
                    self,
                    expected,
                    [indices[i] for i in sample],
                    [distances[i] for i in sample],
                    order=order,
                )

    def test_zero_sync_walk_selection(self):
        """Zero-sync 2-boundary walk and coarse-leaf selection across regimes."""
        from gputree import _search

        # Radius searches always pick warp; coarse_leaf is active for d <= 5.
        for d in (1, 2, 3, 4, 5, 6, 8):
            self.assertEqual(_search.select_walk("auto", 100_000, d), "warp")
            self.assertEqual(_search.use_coarse_leaf("warp", d), d <= 5)
            self.assertFalse(_search.use_coarse_leaf("stack", d))
        # k-NN linear boundary: 3 * d + k >= 17 (up to k = 64), stack above 64.
        self.assertEqual(_search.select_walk("auto", 100_000, 3, k=1), "stack")
        self.assertEqual(_search.select_walk("auto", 100_000, 3, k=4), "stack")
        self.assertEqual(_search.select_walk("auto", 100_000, 3, k=8), "warp")
        self.assertEqual(_search.select_walk("auto", 100_000, 6, k=1), "warp")
        self.assertEqual(_search.select_walk("auto", 100_000, 6, k=65), "stack")


if __name__ == "__main__":
    unittest.main()
