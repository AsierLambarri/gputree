"""The Rows sequence returned by radius searches, in Python and in @njit code."""

import unittest

import numpy as np
from numba import cuda, njit
from numba.core.errors import TypingError

import gputree
from _support import require_gpu
from gputree import Rows
from gputree import cuda as gpu
from gputree._device import pointer


def _rows():
    values = np.array([4, 7, 1, 9, 2], dtype=np.int32)
    return Rows(values, np.array([0, 2, 2, 5], dtype=np.int32))


class Sequence(unittest.TestCase):
    def test_rows_are_views_of_the_values(self):
        rows = _rows()
        self.assertEqual(len(rows), 3)
        np.testing.assert_array_equal(rows[0], [4, 7])
        self.assertEqual(rows[1].size, 0)
        np.testing.assert_array_equal(rows[-1], [1, 9, 2])
        self.assertTrue(np.shares_memory(rows[2], rows.values))
        np.testing.assert_array_equal(rows.counts, [2, 0, 3])

    def test_out_of_range_rows_raise(self):
        rows = _rows()
        for index in (3, -4):
            with self.assertRaises(IndexError):
                rows[index]

    def test_iteration_and_slices(self):
        rows = _rows()
        listed = list(rows)
        self.assertEqual(len(listed), 3)
        for got, want in zip(listed, ([4, 7], [], [1, 9, 2]), strict=True):
            np.testing.assert_array_equal(got, want)
        tail = rows[1:]
        self.assertIsInstance(tail, Rows)
        self.assertEqual(len(tail), 2)
        np.testing.assert_array_equal(tail[1], [1, 9, 2])
        self.assertEqual(len(rows[3:]), 0)
        with self.assertRaises(ValueError):
            rows[::2]

    def test_writing_a_row_changes_only_that_row(self):
        rows = _rows()
        rows[0][:] = -1
        np.testing.assert_array_equal(rows[2], [1, 9, 2])
        np.testing.assert_array_equal(rows.values, [-1, -1, 1, 9, 2])

    def test_rows_pass_through_njit_code(self):
        @njit
        def inspect(rows):
            total = 0
            for row in range(len(rows)):
                total += rows[row].sum()
            return rows, len(rows), total, rows[-1], rows.counts

        rows = _rows()
        same, n, total, last, counts = inspect(rows)
        self.assertIsInstance(same, Rows)
        self.assertEqual((n, total), (3, 23))
        np.testing.assert_array_equal(last, [1, 9, 2])
        np.testing.assert_array_equal(counts, [2, 0, 3])
        np.testing.assert_array_equal(same[0], rows[0])


@require_gpu
class RadiusResults(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.tree = gputree.KDTree(rng.random((3_000, 3)).astype(np.float32))
        self.queries = rng.random((500, 3)).astype(np.float32)

    def test_result_types(self):
        indices, counts = self.tree.query_radius(self.queries, 0.1)
        distances, same_indices, same_counts = self.tree.query_radius(
            self.queries, 0.1, return_distance=True
        )
        self.assertIsInstance(indices, Rows)
        self.assertEqual(indices.values.dtype, np.int32)
        self.assertEqual(distances.values.dtype, np.float32)
        self.assertIs(same_indices.offsets, distances.offsets)
        self.assertEqual((counts.shape, counts.dtype), ((500,), np.int32))
        np.testing.assert_array_equal(indices.counts, counts)
        np.testing.assert_array_equal(same_indices.values, indices.values)
        np.testing.assert_array_equal(same_counts, counts)
        np.testing.assert_array_equal(
            self.tree.query_length(self.queries, 0.1), counts
        )

    def test_njit_results(self):
        @njit
        def search(tree, queries):
            indices, counts = tree.query_radius(queries, 0.1, return_sorted=True)
            distances, _, _ = tree.query_radius(
                queries, 0.1, return_sorted=True, return_distance=True
            )
            lengths = tree.query_length(queries, 0.1)
            return indices, counts, distances, lengths

        indices, counts, distances, lengths = search(self.tree, self.queries)
        want_distances, want_indices, want_counts = self.tree.query_radius(
            self.queries, 0.1, return_sorted=True, return_distance=True
        )
        np.testing.assert_array_equal(indices.values, want_indices.values)
        np.testing.assert_array_equal(distances.values, want_distances.values)
        np.testing.assert_array_equal(counts, want_counts)
        np.testing.assert_array_equal(lengths, want_counts)

    def test_njit_flags_must_be_constants(self):
        @njit
        def search(tree, queries, flag):
            return tree.query_radius(queries, 0.1, return_distance=flag)

        with self.assertRaises(TypingError):
            search(self.tree, self.queries, True)


@require_gpu
class DeviceDistances(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.tree = gputree.KDTree(rng.random((5_000, 3)).astype(np.float32))
        self.queries = rng.random((700, 3)).astype(np.float32)
        self.device = cuda.to_device(self.queries)

    def _host(self, sort, walk):
        return self.tree.query_radius(
            self.queries,
            0.08,
            return_sorted=sort,
            walk=walk,
            return_distance=True,
        )

    def test_device_distances_equal_the_host_ones(self):
        for walk in ("stack", "warp"):
            for sort in (False, True, "distance"):
                with self.subTest(walk=walk, sort=sort):
                    distances, indices, counts, offsets = gpu.device_query_radius(
                        self.tree,
                        self.device,
                        0.08,
                        return_sorted=sort,
                        walk=walk,
                        return_distance=True,
                    )
                    want_distances, want_indices, want_counts = self._host(sort, walk)
                    np.testing.assert_array_equal(counts.copy_to_host(), want_counts)
                    np.testing.assert_array_equal(
                        offsets.copy_to_host(), want_indices.offsets
                    )
                    np.testing.assert_array_equal(
                        indices.copy_to_host(), want_indices.values
                    )
                    np.testing.assert_array_equal(
                        distances.copy_to_host(), want_distances.values
                    )

    def test_caller_buffers(self):
        want_distances, want_indices, _ = self._host(True, "stack")
        total = len(want_indices.values)
        offsets = cuda.device_array(len(self.queries) + 1, np.int32)
        indices = cuda.device_array(total + 10, np.int32)
        distances = cuda.device_array(total + 10, np.float32)
        result = gpu.device_query_radius(
            self.tree,
            self.device,
            0.08,
            offsets=offsets,
            indices=indices,
            distances=distances,
            return_sorted=True,
            return_distance=True,
        )
        # The CSR results are the caller's buffers.
        self.assertEqual(
            [pointer(result[index]) for index in (0, 1, 3)],
            [pointer(array) for array in (distances, indices, offsets)],
        )
        np.testing.assert_array_equal(
            indices.copy_to_host()[:total], want_indices.values
        )
        np.testing.assert_array_equal(
            distances.copy_to_host()[:total], want_distances.values
        )

    def test_too_small_buffers_are_left_untouched(self):
        total = len(self._host(False, "stack")[1].values)
        indices = cuda.to_device(np.full(total - 1, -5, np.int32))
        distances = cuda.to_device(np.full(total - 1, -5.0, np.float32))
        offsets = gpu.device_query_radius(
            self.tree,
            self.device,
            0.08,
            indices=indices,
            distances=distances,
            return_distance=True,
        )[3]
        self.assertGreater(offsets.copy_to_host()[-1], total - 1)
        self.assertTrue((indices.copy_to_host() == -5).all())
        self.assertTrue((distances.copy_to_host() == -5).all())

    def test_invalid_distance_buffers(self):
        indices = cuda.device_array(50_000, np.int32)
        distances = cuda.device_array(50_000, np.float32)
        with self.assertRaises(ValueError):  # without return_distance
            gpu.device_query_radius(
                self.tree, self.device, 0.08, indices=indices, distances=distances
            )
        with self.assertRaises(ValueError):  # without an indices buffer
            gpu.device_query_radius(
                self.tree,
                self.device,
                0.08,
                distances=distances,
                return_distance=True,
            )
        with self.assertRaises(ValueError):  # another shape
            gpu.device_query_radius(
                self.tree,
                self.device,
                0.08,
                indices=indices,
                distances=cuda.device_array(10, np.float32),
                return_distance=True,
            )


@require_gpu
class DeviceLength(unittest.TestCase):
    def test_device_counts_equal_the_host_ones(self):
        rng = np.random.default_rng(14)
        tree = gputree.KDTree(rng.random((5_000, 3)).astype(np.float32))
        queries = rng.random((700, 3)).astype(np.float32)
        counts = gpu.device_query_length(tree, cuda.to_device(queries), 0.08)
        _, want = tree.query_radius(queries, 0.08)
        self.assertEqual(counts.dtype, np.int32)
        np.testing.assert_array_equal(counts.copy_to_host(), want)
        np.testing.assert_array_equal(tree.query_length(queries, 0.08), want)


if __name__ == "__main__":
    unittest.main()
