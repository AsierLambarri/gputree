"""Host results that share memory: radius rows as views, and the pinned pool."""

import gc
import unittest

import numpy as np
from numba import njit

import gputree
from _support import require_gpu
from gputree import cuda as gpu
from gputree._device import PINNED_MINIMUM, PinnedPool


def _csr_rows(tree, queries, radius):
    """Return the reference rows of a radius search, sorted, from the device CSR."""
    offsets, indices = gpu.device_query_radius(tree, queries, radius, sort=True)
    offsets, indices = offsets.copy_to_host(), indices.copy_to_host()
    return [indices[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


@require_gpu
class RadiusRows(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.data = rng.random((20_000, 3)).astype(np.float32)
        self.tree = gputree.KDTree(self.data)
        # About 30 matches for 20,000 queries: 2.4 MB of indices, a pinned block.
        self.radius = 0.07
        self.queries = [rng.random((20_000, 3)).astype(np.float32) for _ in range(4)]

    def _rows(self, queries):
        return self.tree.query_radius(queries, self.radius, return_sorted=True)

    def test_results_use_the_pinned_pool(self):
        rows = self._rows(self.queries[0])
        total = sum(len(row) for row in rows)
        self.assertGreaterEqual(4 * total, PINNED_MINIMUM)

    def test_writing_a_row_changes_only_that_row(self):
        rows = self._rows(self.queries[0])
        expected = _csr_rows(self.tree, self.queries[0], self.radius)
        rows[3][:] = -7
        for query in (2, 4):
            np.testing.assert_array_equal(rows[query], expected[query])
        np.testing.assert_array_equal(self._rows(self.queries[0])[3], expected[3])

    def test_kept_rows_and_slices_survive_later_calls(self):
        rows = self._rows(self.queries[0])
        expected = _csr_rows(self.tree, self.queries[0], self.radius)
        row, piece = rows[5], rows[7][2:]
        del rows
        gc.collect()
        for queries in self.queries[1:] * 2:  # would reuse a wrongly freed block
            self._rows(queries)
            gc.collect()
        np.testing.assert_array_equal(row, expected[5])
        np.testing.assert_array_equal(piece, expected[7][2:])

    def test_rows_outlive_their_list_in_njit_code(self):
        @njit
        def first_rows(tree, queries, radius):
            rows = tree.query_radius(queries, radius, return_sorted=True)
            return rows[0], rows[1][1:]

        expected = _csr_rows(self.tree, self.queries[0], self.radius)
        row, piece = first_rows(self.tree, self.queries[0], self.radius)
        gc.collect()
        for queries in self.queries[1:] * 2:
            first_rows(self.tree, queries, self.radius)
            gc.collect()
        np.testing.assert_array_equal(row, expected[0])
        np.testing.assert_array_equal(piece, expected[1][1:])

    def test_freed_results_are_reused(self):
        self._rows(self.queries[0])
        gc.collect()
        pool = gputree._device._pinned_pool
        pinned = pool.pinned_bytes
        for queries in self.queries[1:] * 3:
            self._rows(queries)
            gc.collect()
        self.assertLessEqual(pool.pinned_bytes, pinned)

    def test_lengths_are_independent_views(self):
        lengths = self.tree.query_radius(
            self.queries[0], self.radius, return_length=True
        )
        rows = _csr_rows(self.tree, self.queries[0], self.radius)
        expected = [len(row) for row in rows]
        self.assertEqual([int(item[0]) for item in lengths], expected)
        self.assertTrue(all(len(item) == 1 for item in lengths))
        lengths[0][0] = -1
        self.assertEqual(int(lengths[1][0]), expected[1])


@require_gpu
class Pool(unittest.TestCase):
    def setUp(self):
        self.pool = PinnedPool(limit=8 * PINNED_MINIMUM)
        self.count = PINNED_MINIMUM  # int32 items: 4 MiB

    def _empty(self):
        return self.pool.empty((self.count,), np.int32)[0]

    def test_a_block_is_lent_once(self):
        first = self._empty()
        second = self._empty()
        self.assertNotEqual(first.ctypes.data, second.ctypes.data)

    def test_a_freed_block_is_lent_again(self):
        first = self._empty()
        address = first.ctypes.data
        del first
        gc.collect()
        self.assertEqual(self._empty().ctypes.data, address)

    def test_views_keep_the_block(self):
        first = self._empty()
        address = first.ctypes.data
        view = first[10:][::2]
        del first
        gc.collect()
        again = self._empty()
        self.assertNotEqual(again.ctypes.data, address)
        del view
        gc.collect()
        self.assertEqual(self._empty().ctypes.data, address)
        del again

    def test_limit_falls_back_to_ordinary_memory(self):
        lent = [self._empty(), self._empty()]  # 2 x 4 MiB of the 8 MiB limit
        extra = self._empty()
        self.assertIsNone(extra.base)
        self.assertLessEqual(self.pool.pinned_bytes, self.pool.limit)
        del lent

    def test_small_requests_use_ordinary_memory(self):
        small, _ = self.pool.empty((16,), np.int32)
        self.assertIsNone(small.base)
        self.assertEqual(self.pool.pinned_bytes, 0)

    def test_pending_copies_are_waited_for(self):
        calls = []

        class Event:
            def sync(self):
                calls.append("sync")

        array, copies = self.pool.empty((self.count,), np.int32)
        copies.append(Event())
        del array
        gc.collect()
        self.assertEqual(calls, ["sync"])


if __name__ == "__main__":
    unittest.main()
