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
