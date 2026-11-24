"""Sorted radius rows: every row length, both orders, host and device."""

import unittest
from collections import namedtuple

import numpy as np
from numba import cuda, njit

import gputree
from _support import require_gpu
from gputree import cuda as gpu
from gputree._pipeline import MIN_CHUNK
from gputree._validation import check_radius_order

Flat = namedtuple("Flat", "indices distances counts offsets")
"""A radius result as flat arrays: matches of query ``i`` are
``indices[offsets[i]:offsets[i + 1]]``; ``distances`` is None if not asked."""

ORDERS = (True, "index", "distance")
WALKS = ("stack", "warp")

LENGTHS = (0, 1, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1000, 4096, 4097, 9000)
"""Row lengths around every tier of the sort: a warp's registers (up to 32 keys,
then up to 64), its shared memory (up to 256), a block's shared memory (up to
4,096) and global memory."""


def host_call(tree, queries, radii, order, distance, walk):
    """Return a host ``query_radius`` result as :class:`Flat`."""
    result = tree.query_radius(
        queries, radii, return_sorted=order, walk=walk, return_distance=distance
    )
    if distance:
        distances, indices, counts = result
        return Flat(indices.values, distances.values, counts, indices.offsets)
    indices, counts = result
    return Flat(indices.values, None, counts, indices.offsets)


def device_call(tree, queries, radii, order, distance, walk, **buffers):
    """Return a ``device_query_radius`` result as :class:`Flat`."""
    result = gpu.device_query_radius(
        tree,
        cuda.to_device(queries),
        radii,
        return_sorted=order,
        walk=walk,
        return_distance=distance,
        **buffers,
    )
    arrays = [array.copy_to_host() for array in result]
    if distance:
        distances, indices, counts, offsets = arrays
    else:
        (indices, counts, offsets), distances = arrays, None
    return Flat(indices, distances, counts, offsets)


CALLS = {"host": host_call, "device": device_call}


def reordered(unsorted, order):
    """Return ``unsorted`` with every row sorted as ``order`` says.

    The reference is NumPy's ``lexsort``, which takes the last key first: by
    row, then by index for ``True`` and ``"index"``, by squared distance and
    then index for ``"distance"``.
    """
    owners = np.repeat(np.arange(len(unsorted.counts)), unsorted.counts)
    if order == "distance":
        permutation = np.lexsort((unsorted.indices, unsorted.distances, owners))
    else:
        permutation = np.lexsort((unsorted.indices, owners))
    return Flat(
        unsorted.indices[permutation],
        unsorted.distances[permutation],
        unsorted.counts,
        unsorted.offsets,
    )


def assert_sorted_rows(test, got, unsorted, order):
    """Check ``got`` is ``unsorted`` with every row sorted, bit for bit."""
    want = reordered(unsorted, order)
    np.testing.assert_array_equal(got.counts, want.counts)
    np.testing.assert_array_equal(got.offsets, want.offsets)
    np.testing.assert_array_equal(got.indices, want.indices)
    if got.distances is not None:
        np.testing.assert_array_equal(
            got.distances.view(np.int32), want.distances.view(np.int32)
        )


def check_all_orders(test, tree, queries, radii, walks=WALKS):
    """Check every order, call, walk and ``return_distance`` on the unsorted rows."""
    for call_name, call in CALLS.items():
        for walk in walks:
            unsorted = call(tree, queries, radii, False, True, walk)
            for order in ORDERS:
                for distance in (False, True):
                    with test.subTest(
                        call=call_name, walk=walk, order=order, distance=distance
                    ):
                        got = call(tree, queries, radii, order, distance, walk)
                        assert_sorted_rows(test, got, unsorted, order)


@require_gpu
class RowLengths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Index points ``(i, 0, 0)`` in shuffled order: the ids do not grow with
        the distance. A query at the origin with radius ``L - 0.5`` finds ``L``."""
        n = max(LENGTHS)
        shuffled = np.random.default_rng(5).permutation(n)
        cls.points = np.zeros((n, 3), np.float32)
        cls.points[:, 0] = shuffled
        cls.tree = gputree.KDTree(cls.points)
        cls.queries = np.zeros((len(LENGTHS), 3), np.float32)
        cls.queries[LENGTHS.index(0), 0] = -1.0  # nothing within 0.5 of it
        cls.radii = np.array([length - 0.5 for length in LENGTHS], np.float32)

    def test_every_length_is_sorted(self):
        unsorted = host_call(self.tree, self.queries, self.radii, False, True, "stack")
        np.testing.assert_array_equal(unsorted.counts, LENGTHS)
        check_all_orders(self, self.tree, self.queries, self.radii)

    def test_orders_differ_where_ids_do_not_follow_distances(self):
        got = {
            order: host_call(self.tree, self.queries, self.radii, order, True, "warp")
            for order in ("index", "distance")
        }
        long_row = slice(*got["index"].offsets[LENGTHS.index(1000) :][:2])
        by_index = got["index"].indices[long_row]
        by_distance = got["distance"].indices[long_row]
        self.assertTrue((np.diff(by_index) > 0).all())
        self.assertTrue((np.diff(self.points[by_distance, 0]) > 0).all())
        self.assertFalse((by_index == by_distance).all())
        np.testing.assert_array_equal(np.sort(by_distance), by_index)


@require_gpu
class Ties(unittest.TestCase):
    def test_equal_distances_come_out_by_increasing_index(self):
        """Each position holds several points (so several ids tie), in rows of
        every tier: 4 x 8, 4 x 100 and 3 x 1,500 matches."""
        for copies, positions in ((8, 4), (100, 4), (1_500, 3)):
            with self.subTest(copies=copies):
                coordinates = np.repeat(np.arange(1.0, positions + 1), copies)
                shuffled = np.random.default_rng(copies).permutation(coordinates)
                points = np.zeros((len(shuffled), 3), np.float32)
                points[:, 0] = shuffled
                tree = gputree.KDTree(points)
                queries = np.zeros((2, 3), np.float32)
                radii = np.array([positions + 0.5, positions + 0.5], np.float32)
                for walk in WALKS:
                    unsorted = host_call(tree, queries, radii, False, True, walk)
                    got = host_call(tree, queries, radii, "distance", True, walk)
                    assert_sorted_rows(self, got, unsorted, "distance")
                    row = slice(0, got.offsets[1])
                    distances, indices = got.distances[row], got.indices[row]
                    self.assertEqual(len(indices), copies * positions)
                    ties = np.diff(distances) == 0
                    self.assertTrue(ties.any())
                    self.assertTrue((np.diff(distances) >= 0).all())
                    self.assertTrue((np.diff(indices)[ties] > 0).all())


@require_gpu
class RandomData(unittest.TestCase):
    def test_random_points_in_both_walks(self):
        rng = np.random.default_rng(21)
        tree = gputree.KDTree(rng.random((50_000, 3)).astype(np.float32))
        queries = rng.random((3_000, 3)).astype(np.float32)
        # About 25 to 360 matches: rows of the warp tier and of the block tier.
        radii = rng.uniform(0.05, 0.12, len(queries)).astype(np.float32)
        counts = host_call(tree, queries, radii, False, False, "stack").counts
        self.assertLess(counts.min(), 64)
        self.assertGreater(counts.max(), 256)
        check_all_orders(self, tree, queries, radii)


@require_gpu
class CallerBuffers(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(22)
        self.tree = gputree.KDTree(rng.random((5_000, 3)).astype(np.float32))
        self.queries = rng.random((700, 3)).astype(np.float32)
        self.radius = np.float32(0.08)

    def _reference(self, order):
        radii = np.full(len(self.queries), self.radius, np.float32)
        unsorted = device_call(self.tree, self.queries, radii, False, True, "stack")
        return reordered(unsorted, order), len(unsorted.indices)

    def test_larger_buffers_are_filled_up_to_the_total(self):
        for order in ("index", "distance"):
            with self.subTest(order=order):
                want, total = self._reference(order)
                offsets = cuda.device_array(len(self.queries) + 1, np.int32)
                indices = cuda.to_device(np.full(total + 10, -5, np.int32))
                distances = cuda.to_device(np.full(total + 10, -5.0, np.float32))
                result = device_call(
                    self.tree,
                    self.queries,
                    self.radius,
                    order,
                    True,
                    "stack",
                    offsets=offsets,
                    indices=indices,
                    distances=distances,
                )
                np.testing.assert_array_equal(result.offsets, want.offsets)
                self.assertEqual(len(result.indices), total + 10)
                np.testing.assert_array_equal(result.indices[:total], want.indices)
                np.testing.assert_array_equal(
                    result.distances[:total].view(np.int32),
                    want.distances.view(np.int32),
                )
                self.assertTrue((result.indices[total:] == -5).all())
                self.assertTrue((result.distances[total:] == -5.0).all())

    def test_too_small_buffers_are_left_untouched(self):
        for order in ("index", "distance"):
            with self.subTest(order=order):
                _, total = self._reference(order)
                indices = cuda.to_device(np.full(total - 1, -5, np.int32))
                distances = cuda.to_device(np.full(total - 1, -5.0, np.float32))
                result = device_call(
                    self.tree,
                    self.queries,
                    self.radius,
                    order,
                    True,
                    "stack",
                    indices=indices,
                    distances=distances,
                )
                self.assertGreater(result.offsets[-1], total - 1)
                self.assertTrue((result.indices == -5).all())
                self.assertTrue((result.distances == -5.0).all())

    def test_an_empty_buffer_is_left_untouched(self):
        indices = cuda.to_device(np.empty(0, np.int32))
        offsets = gpu.device_query_radius(
            self.tree,
            cuda.to_device(self.queries),
            self.radius,
            indices=indices,
            return_sorted="distance",
        )[2]
        self.assertGreater(offsets.copy_to_host()[-1], 0)


@require_gpu
class Pipelined(unittest.TestCase):
    def test_chunks_equal_the_device_call(self):
        rng = np.random.default_rng(23)
        tree = gputree.KDTree(rng.random((20_000, 3)).astype(np.float32))
        queries = rng.random((2 * MIN_CHUNK + 777, 3)).astype(np.float32)
        radii = np.full(len(queries), 0.03, np.float32)
        for walk in WALKS:
            unsorted = device_call(tree, queries, radii, False, True, walk)
            for order in ("index", "distance"):
                with self.subTest(walk=walk, order=order):
                    host = host_call(tree, queries, radii, order, True, walk)
                    device = device_call(tree, queries, radii, order, True, walk)
                    assert_sorted_rows(self, host, unsorted, order)
                    for name in Flat._fields:
                        np.testing.assert_array_equal(
                            getattr(host, name), getattr(device, name)
                        )


@require_gpu
class NjitCallers(unittest.TestCase):
    def test_orders_from_njit_code(self):
        @njit
        def by_index(tree, queries):
            return tree.query_radius(queries, 0.1, return_sorted="index")

        @njit
        def by_distance(tree, queries):
            return tree.query_radius(
                queries, 0.1, return_sorted="distance", return_distance=True
            )

        @njit
        def by_flag(tree, queries):
            return tree.query_radius(queries, 0.1, return_sorted=True)

        rng = np.random.default_rng(24)
        tree = gputree.KDTree(rng.random((3_000, 3)).astype(np.float32))
        queries = rng.random((500, 3)).astype(np.float32)
        want_index, want_counts = tree.query_radius(
            queries, 0.1, return_sorted="index"
        )
        indices, counts = by_index(tree, queries)
        np.testing.assert_array_equal(indices.values, want_index.values)
        np.testing.assert_array_equal(counts, want_counts)
        np.testing.assert_array_equal(
            by_flag(tree, queries)[0].values, want_index.values
        )
        want = tree.query_radius(
            queries, 0.1, return_sorted="distance", return_distance=True
        )
        got = by_distance(tree, queries)
        for got_part, want_part in zip(got[:2], want[:2], strict=True):
            np.testing.assert_array_equal(got_part.values, want_part.values)
        np.testing.assert_array_equal(got[2], want[2])
        self.assertFalse(np.array_equal(got[1].values, want_index.values))


class Validation(unittest.TestCase):
    def test_accepted_values(self):
        self.assertIsNone(check_radius_order(False))
        self.assertIsNone(check_radius_order(np.False_))
        self.assertEqual(check_radius_order(True), "index")
        self.assertEqual(check_radius_order(np.True_), "index")
        self.assertEqual(check_radius_order("index"), "index")
        self.assertEqual(check_radius_order("distance"), "distance")

    def test_other_values_raise(self):
        for value in (None, 0, 1, 2, "Index", "dist", "", b"index", ["index"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "return_sorted must be"):
                    check_radius_order(value)

    @require_gpu
    def test_calls_validate_before_searching(self):
        tree = gputree.KDTree(np.zeros((4, 3), np.float32))
        queries = np.zeros((2, 3), np.float32)
        with self.assertRaisesRegex(ValueError, "got 'nearest'"):
            tree.query_radius(queries, 1.0, return_sorted="nearest")
        with self.assertRaises(ValueError):
            tree.query_radius_parallel(queries, 1.0, return_sorted=2)
        with self.assertRaises(ValueError):
            gpu.device_query_radius(
                tree, cuda.to_device(queries), 1.0, return_sorted="nearest"
            )


if __name__ == "__main__":
    unittest.main()
