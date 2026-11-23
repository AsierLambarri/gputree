"""The Rows sequence returned by radius searches, in Python and in @njit code."""

import unittest

import numpy as np
from numba import njit
from numba.core.errors import TypingError

import gputree
from _support import require_gpu
from gputree import Rows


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
        rows = self.tree.query_radius(self.queries, 0.1)
        indices, distances = self.tree.query_radius(
            self.queries, 0.1, return_distance=True
        )
        counts = self.tree.query_radius(self.queries, 0.1, return_length=True)
        self.assertIsInstance(rows, Rows)
        self.assertEqual(rows.values.dtype, np.int32)
        self.assertEqual(distances.values.dtype, np.float32)
        self.assertIs(indices.offsets, distances.offsets)
        self.assertEqual((counts.shape, counts.dtype), ((500,), np.int32))
        np.testing.assert_array_equal(rows.counts, counts)
        with self.assertRaises(ValueError):
            self.tree.query_radius(
                self.queries, 0.1, return_length=True, return_distance=True
            )

    def test_njit_results(self):
        @njit
        def search(tree, queries):
            rows = tree.query_radius(queries, 0.1, return_sorted=True)
            indices, distances = tree.query_radius(
                queries, 0.1, return_sorted=True, return_distance=True
            )
            counts = tree.query_radius(queries, 0.1, return_length=True)
            return rows, indices, distances, counts

        rows, indices, distances, counts = search(self.tree, self.queries)
        want_indices, want_distances = self.tree.query_radius(
            self.queries, 0.1, return_sorted=True, return_distance=True
        )
        np.testing.assert_array_equal(rows.values, want_indices.values)
        np.testing.assert_array_equal(indices.values, want_indices.values)
        np.testing.assert_array_equal(distances.values, want_distances.values)
        np.testing.assert_array_equal(counts, want_indices.counts)

    def test_njit_flags_must_be_constants(self):
        @njit
        def search(tree, queries, flag):
            return tree.query_radius(queries, 0.1, return_length=flag)

        with self.assertRaises(TypingError):
            search(self.tree, self.queries, True)


if __name__ == "__main__":
    unittest.main()
