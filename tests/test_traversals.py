"""Every walk of gputree._stack_search must return the oracle's results."""

import unittest

import numpy as np
from numba import cuda

import gputree
from _support import (
    brute_radius,
    check_neighbors,
    query_points,
    require_gpu,
    tricky_points,
)
from gputree import _stack_search
from gputree import cuda as gpu
from gputree.sklearn import KDTree as SklearnKDTree

WALKS = ("stack", "stack_free", "cct", "warp")
SIZES = (0, 1, 5, 65, 1000, 4097)


def build(rng, n, m, dtype):
    """Return data, queries and the tree's box tree and stream."""
    if n == 0:
        data = np.empty((0, m), dtype)
        queries = rng.random((8, m)).astype(dtype)
    else:
        data = tricky_points(rng, n, m, dtype)
        queries = query_points(rng, data, 24)
    tree = gputree.KDTree(data)
    return data, queries, tree._engine.box_tree(), tree._engine.use_stream()


@require_gpu
class Walks(unittest.TestCase):
    def test_nearest_neighbors(self):
        rng = np.random.default_rng(3)
        for walk in WALKS:
            for dtype in (np.float32, np.float64):
                for n in SIZES:
                    for m in (1, 3, 6):
                        data, queries, index, stream = build(rng, n, m, dtype)
                        queries_d = cuda.to_device(queries)
                        for k in (1, 5, 70) if walk != "warp" else (1, 5, 32):
                            for bound in (np.inf, 0.3) if k == 5 else (np.inf,):
                                with self.subTest(
                                    walk=walk, dtype=dtype, n=n, m=m, k=k, bound=bound
                                ):
                                    self.check_nearest(
                                        walk,
                                        data,
                                        queries,
                                        queries_d,
                                        index,
                                        stream,
                                        k,
                                        bound,
                                    )

    def check_nearest(self, walk, data, queries, queries_d, index, stream, k, bound):
        count = len(queries)
        distances = cuda.device_array((count, k), data.dtype)
        indices = cuda.device_array((count, k), np.int64)
        counts = cuda.device_array(count, np.int64)
        _stack_search.nearest(
            index, queries_d, k, bound, distances, indices, counts, stream, walk=walk
        )
        stream.sync()
        result = (
            distances.copy_to_host(),
            indices.copy_to_host(),
            counts.copy_to_host(),
        )
        check_neighbors(self, data, queries, result, k, bound)

    def test_radius(self):
        rng = np.random.default_rng(5)
        for walk in WALKS:
            for dtype in (np.float32, np.float64):
                for n in SIZES:
                    for m in (1, 3, 6):
                        with self.subTest(walk=walk, dtype=dtype, n=n, m=m):
                            data, queries, index, stream = build(rng, n, m, dtype)
                            self.check_radius(walk, data, queries, index, stream)

    def check_radius(self, walk, data, queries, index, stream):
        count = len(queries)
        queries_d = cuda.to_device(queries)
        radii_d = cuda.to_device(np.full(count, 0.15))
        counts_d = cuda.device_array(count, np.int64)
        _stack_search.count(index, queries_d, radii_d, counts_d, stream, walk=walk)
        stream.sync()
        counts = counts_d.copy_to_host()
        offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        offsets_d = cuda.to_device(offsets)
        output_d = cuda.device_array(max(int(offsets[-1]), 1), np.int64)
        _stack_search.fill(
            index, queries_d, radii_d, offsets_d, output_d, stream, walk=walk
        )
        stream.sync()
        output = output_d.copy_to_host()
        got = [np.sort(output[offsets[i] : offsets[i + 1]]) for i in range(count)]
        want = brute_radius(data, queries, 0.15)
        for query in range(count):
            self.assertEqual(got[query].tolist(), want[query].tolist())


@require_gpu
class WarpLimits(unittest.TestCase):
    def test_warp_walk_refuses_more_than_32_neighbors(self):
        rng = np.random.default_rng(7)
        data, queries, index, stream = build(rng, 100, 3, np.float32)
        outputs = (
            cuda.device_array((len(queries), 33), np.float32),
            cuda.device_array((len(queries), 33), np.int64),
            cuda.device_array(len(queries), np.int64),
        )
        with self.assertRaisesRegex(ValueError, "k <= 32"):
            _stack_search.nearest(
                index,
                cuda.to_device(queries),
                33,
                np.inf,
                *outputs,
                stream,
                walk="warp",
            )


class AutoWalk(unittest.TestCase):
    """The boundaries of walk="auto", measured on an RTX 4060."""

    def test_boundaries(self):
        cases = (
            # (points, dimensions, k or None for radius, walk)
            (1 << 20, 3, 1, "stack"),
            (10_000_000, 6, 1, "stack"),
            (1 << 20, 3, 4, "stack"),
            (1 << 20, 3, 16, "warp"),
            (1 << 20, 3, 32, "warp"),
            (1 << 20, 3, 33, "stack"),
            (1 << 20, 3, None, "stack"),
            (1 << 21, 3, 4, "warp"),
            (1 << 21, 3, None, "warp"),
            (1000, 6, 4, "warp"),
            (1000, 6, None, "warp"),
            (1000, 6, 64, "stack"),
        )
        for points, dimensions, k, walk in cases:
            with self.subTest(points=points, dimensions=dimensions, k=k):
                found = _stack_search.select_walk("auto", points, dimensions, k)
                self.assertEqual(found, walk)

    def test_named_walks(self):
        self.assertEqual(_stack_search.select_walk("cct", 10, 3, 1), "cct")
        self.assertEqual(_stack_search.select_walk("warp", 10, 3, None), "warp")
        with self.assertRaisesRegex(ValueError, "k <= 32"):
            _stack_search.select_walk("warp", 10, 3, 33)


@require_gpu
class PublicWalks(unittest.TestCase):
    """Every walk through the public calls of both interfaces."""

    def test_every_walk_matches_the_oracle(self):
        rng = np.random.default_rng(13)
        for m in (3, 6):
            data = tricky_points(rng, 5000, m, np.float32)
            queries = query_points(rng, data, 40)
            expected_rows = brute_radius(data, queries, 0.2)
            for walk in ("auto", "stack", "cct", "warp"):
                tree = gputree.KDTree(data, walk=walk)
                self.assertEqual(tree.walk, walk)
                for k in (1, 5, 16):
                    with self.subTest(m=m, walk=walk, k=k):
                        result = tree.query(queries, k)
                        check_neighbors(self, data, queries, result, k)
                with self.subTest(m=m, walk=walk, query="radius"):
                    rows = tree.query_radius(queries, 0.2, return_sorted=True)
                    self.assertEqual(
                        [row.tolist() for row in rows],
                        [row.tolist() for row in expected_rows],
                    )
                    offsets, indices = gpu.device_query_radius(
                        tree, cuda.to_device(queries), 0.2, sort=True
                    )
                    offsets, indices = offsets.copy_to_host(), indices.copy_to_host()
                    self.assertEqual(
                        [
                            indices[offsets[i] : offsets[i + 1]].tolist()
                            for i in range(len(queries))
                        ],
                        [row.tolist() for row in expected_rows],
                    )
                with self.subTest(m=m, walk=walk, interface="sklearn"):
                    sklearn_tree = SklearnKDTree(data, walk=walk)
                    self.assertEqual(sklearn_tree.walk, walk)
                    distances, _ = sklearn_tree.query(queries, 5)
                    expected = tree.query(queries, 5)[0]
                    np.testing.assert_array_equal(distances, expected)

    def test_invalid_walks(self):
        data = np.random.default_rng(17).random((100, 3)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "walk must be one of"):
            gputree.KDTree(data, walk="fast")
        with self.assertRaisesRegex(ValueError, "k <= 32"):
            gputree.KDTree(data, walk="warp").query(data[:2], 33)
        # walk="auto" answers k > 32 with the stack walk.
        self.assertEqual(gputree.KDTree(data).query(data[:2], 33)[2].tolist(), [33, 33])
