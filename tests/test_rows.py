"""``gputree.Rows``: the variable-length rows of radius results."""

import unittest

import numpy as np
from numba import njit

import gputree
from _support import require_gpu
from gputree import Rows


@require_gpu
class RowsSequence(unittest.TestCase):
    def test_rows(self):
        """``Rows`` behaves as an ``(n,)`` sequence of 1-D arrays cut from one array.

        Rows are views of ``values`` between consecutive ``offsets``: indexing
        (negative too), step-1 slicing (which returns ``Rows``), iteration,
        ``len``, ``counts`` and the repr; writes to a row change that row only;
        bad indices, slices and constructions raise. Radius results are
        ``Rows`` that hold the same rows as the search.
        """
        values = np.array([4, 7, 1, 9, 9, 2], np.int32)
        offsets = np.array([0, 2, 2, 3, 6], np.int32)
        rows = Rows(values, offsets)
        expected = [[4, 7], [], [1], [9, 9, 2]]
        self.assertEqual(len(rows), 4)
        self.assertEqual([row.tolist() for row in rows], expected)
        self.assertEqual([rows[i].tolist() for i in range(-4, 4)], expected * 2)
        self.assertEqual(rows[np.int64(3)].tolist(), [9, 9, 2])
        np.testing.assert_array_equal(rows.counts, [2, 0, 1, 3])
        self.assertTrue(np.shares_memory(rows[0], rows.values))  # views, not copies
        self.assertEqual(rows[1].dtype, np.int32)
        for part, want in (
            (rows[1:3], expected[1:3]),
            (rows[2:], expected[2:]),
            (rows[:-1], expected[:-1]),
            (rows[3:1], []),
            (rows[:], expected),
        ):
            self.assertIsInstance(part, Rows)
            self.assertEqual([row.tolist() for row in part], want)
            self.assertEqual(part.counts.tolist(), [len(row) for row in want])
        self.assertEqual(repr(rows), "Rows(n=4, total=6, dtype=int32)")
        self.assertEqual(repr(rows[1:3]), "Rows(n=2, total=1, dtype=int32)")
        self.assertEqual(repr(rows[3:1]), "Rows(n=0, total=0, dtype=int32)")

        rows[3][:] = -1  # a row is a view: writing it changes only that row
        self.assertEqual(
            [row.tolist() for row in rows], [[4, 7], [], [1], [-1, -1, -1]]
        )

        for index in (4, -5):
            with self.subTest(index=index), self.assertRaises(IndexError):
                rows[index]
        with self.assertRaises(ValueError):
            rows[::2]
        with self.assertRaises(TypeError):
            rows[1.5]
        for bad in (
            (np.zeros((2, 2)), offsets),
            (values, np.zeros((2, 2), np.int32)),
            (values, np.empty(0, np.int32)),
        ):
            with (
                self.subTest(construction=[np.shape(part) for part in bad]),
                self.assertRaises(ValueError),
            ):
                Rows(*bad)
        empty = Rows(np.empty(0, np.float32), np.zeros(1, np.int32))
        self.assertEqual((len(empty), list(empty), empty.counts.tolist()), (0, [], []))

        @njit(cache=True)
        def sum_row(data, idx):
            return data[idx].sum(), len(data), data.counts[idx]

        self.assertEqual(sum_row(rows, 0), (11, 4, 2))
        self.assertEqual(sum_row(rows, -1), (-3, 4, 3))

        rng = np.random.default_rng(91)
        points = rng.random((3000, 3)).astype(np.float32)
        queries = rng.random((50, 3)).astype(np.float32)
        tree = gputree.KDTree(points)
        distances, indices, counts = tree.query_radius(
            queries, 0.2, return_sorted=True, return_distance=True
        )
        for result, dtype in ((indices, np.int32), (distances, np.float32)):
            self.assertIsInstance(result, Rows)
            self.assertEqual(result.values.dtype, dtype)
            self.assertEqual(result.offsets.dtype, np.int64)
            self.assertEqual(len(result), len(queries))
            np.testing.assert_array_equal(result.counts, counts)
        np.testing.assert_array_equal(indices.offsets, distances.offsets)
        for query, row in enumerate(indices):
            squared = ((points[row] - queries[query]) ** 2).sum(1)
            np.testing.assert_allclose(distances[query], squared, rtol=1e-5, atol=1e-7)
            self.assertTrue(np.all(np.diff(row) > 0))


if __name__ == "__main__":
    unittest.main()
