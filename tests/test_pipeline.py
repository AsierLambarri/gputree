"""Pipelined host searches: chunked results equal the device path and stay safe."""

import gc
import threading
import unittest

import numpy as np
from numba import cuda, int32

import gputree
from _support import require_gpu
from gputree import _device, _pipeline
from gputree import cuda as gpu
from gputree._device import SCAN_TILE, empty, exclusive_offsets, numba_stream, pointer
from gputree._pipeline import MAX_CHUNKS, MIN_CHUNK, Pipeline, chunk_count
from gputree.sklearn import KDTree as SklearnKDTree

SIZES = (0, 1, MIN_CHUNK - 1, 2 * MIN_CHUNK + 5, MAX_CHUNKS * MIN_CHUNK + 123)
"""Batch sizes of one chunk, two chunks with a remainder, and every chunk."""

RADIUS = 0.03


@cuda.jit
def _sleep(milliseconds):
    """Keep a stream busy for about ``milliseconds``."""
    for _ in range(milliseconds):
        cuda.nanosleep(int32(1_000_000))

BOTH = ("stack", "warp")


def _flat_rows(rows):
    """Return the lengths and the concatenation of radius rows."""
    return rows.counts, rows.values


@require_gpu
class Chunks(unittest.TestCase):
    def test_chunk_count(self):
        self.assertEqual(chunk_count(0), 1)
        self.assertEqual(chunk_count(2 * MIN_CHUNK - 1), 1)
        self.assertEqual(chunk_count(2 * MIN_CHUNK), 2)
        self.assertEqual(chunk_count(100 * MIN_CHUNK), MAX_CHUNKS)

    def test_chunks_cover_the_batch_on_their_own_streams(self):
        tree = gputree.KDTree(np.random.default_rng(0).random((100, 3), np.float32))
        n = 5 * MIN_CHUNK + 7
        with Pipeline(tree._engine, n) as pipeline:
            chunks = pipeline.chunks
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].stop, n)
        for before, after in zip(chunks, chunks[1:], strict=False):
            self.assertEqual(before.stop, after.start)
        handles = {int(chunk.stream.handle) for chunk in chunks}
        self.assertEqual(len(handles), len(chunks))
        self.assertTrue(all(chunk.stream.is_nonblocking for chunk in chunks))


@require_gpu
class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8)
        cls.tree = gputree.KDTree(rng.random((20_000, 3)).astype(np.float32))
        cls.queries = {n: rng.random((n, 3)).astype(np.float32) for n in SIZES}

    def _device(self, n):
        return cuda.to_device(self.queries[n]) if n else self.queries[n]

    def test_nearest_equals_the_device_path(self):
        for n in SIZES:
            for k, walks in ((1, BOTH), (16, BOTH), (100, ("stack",))):
                for walk in walks:
                    for sort, bound in ((True, np.inf), (False, 0.05)):
                        with self.subTest(n=n, k=k, walk=walk, sort=sort):
                            host = self.tree.query(
                                self.queries[n], k, distance_upper_bound=bound,
                                return_sorted=sort, walk=walk,
                            )
                            self.assertEqual(host[0].shape, (n, k))
                            self.assertEqual(
                                [a.dtype for a in host],
                                [np.float32, np.int32, np.int32],
                            )
                            if not n:
                                continue
                            device = gpu.device_query(
                                self.tree, self._device(n), k,
                                distance_upper_bound=bound,
                                return_sorted=sort,
                                walk=walk,
                            )
                            for got, want in zip(host, device, strict=True):
                                np.testing.assert_array_equal(got, want.copy_to_host())

    def test_radius_rows_equal_the_device_path(self):
        for n in SIZES:
            for walk in ("stack", "warp"):
                for sort in (False, True, "distance"):
                    with self.subTest(n=n, walk=walk, sort=sort):
                        rows, counts = self.tree.query_radius(
                            self.queries[n], RADIUS, return_sorted=sort, walk=walk
                        )
                        self.assertEqual((len(rows), len(counts)), (n, n))
                        if not n:
                            continue
                        indices, device_counts, offsets = gpu.device_query_radius(
                            self.tree,
                            self._device(n),
                            RADIUS,
                            return_sorted=sort,
                            walk=walk,
                        )
                        offsets = offsets.copy_to_host()
                        lengths, values = _flat_rows(rows)
                        np.testing.assert_array_equal(lengths, np.diff(offsets))
                        np.testing.assert_array_equal(counts, lengths)
                        np.testing.assert_array_equal(
                            device_counts.copy_to_host(), counts
                        )
                        np.testing.assert_array_equal(values, indices.copy_to_host())

    def test_radius_distances_follow_their_indices(self):
        points = self.tree.data.astype(np.float64)
        for n in SIZES[1:]:
            for walk in ("stack", "warp"):
                queries = self.queries[n]
                far, unsorted, _ = self.tree.query_radius(
                    queries, RADIUS, walk=walk, return_distance=True
                )
                owners = np.repeat(np.arange(n), unsorted.counts)
                for sort in ("index", "distance"):
                    with self.subTest(n=n, walk=walk, sort=sort):
                        distances, indices, _ = self.tree.query_radius(
                            queries, RADIUS, return_sorted=sort, walk=walk,
                            return_distance=True,
                        )
                        np.testing.assert_array_equal(far.offsets, indices.offsets)
                        exact = np.sum(
                            (points[indices.values] - queries[owners]) ** 2, axis=1
                        )
                        np.testing.assert_allclose(
                            distances.values, exact, rtol=1e-6, atol=1e-7
                        )
                        # Sorting reorders each row; the distances come from the
                        # same arithmetic either way.
                        keys = (unsorted.values, owners)
                        if sort == "distance":
                            keys = (unsorted.values, far.values, owners)
                        order = np.lexsort(keys)
                        np.testing.assert_array_equal(
                            unsorted.values[order], indices.values
                        )
                        np.testing.assert_array_equal(
                            far.values[order], distances.values
                        )

    def test_counts_equal_the_device_path(self):
        sklearn_tree = SklearnKDTree(self.tree.data)
        for n in SIZES:
            with self.subTest(n=n):
                lengths = self.tree.query_length(self.queries[n], RADIUS)
                counts = sklearn_tree.query_radius(
                    self.queries[n], RADIUS, count_only=True
                )
                self.assertEqual(lengths.shape, (n,))
                if not n:
                    continue
                offsets = gpu.device_query_radius(self.tree, self._device(n), RADIUS)[2]
                want = np.diff(offsets.copy_to_host())
                np.testing.assert_array_equal(lengths, want)
                np.testing.assert_array_equal(counts, want)

    def test_rows_of_every_chunk_survive_later_calls(self):
        n = SIZES[-1]
        rows, _ = self.tree.query_radius(self.queries[n], RADIUS, return_sorted=True)
        kept = {query: rows[query] for query in (0, n // 2, n - 1)}
        expected = {query: row.copy() for query, row in kept.items()}
        piece = rows[n - 2][1:]
        expected_piece = piece.copy()
        del rows
        gc.collect()
        for size in SIZES[-2:] * 2:
            self.tree.query_radius(self.queries[size], RADIUS, return_sorted=True)
            gc.collect()
        for query, row in kept.items():
            np.testing.assert_array_equal(row, expected[query])
        np.testing.assert_array_equal(piece, expected_piece)

    def test_concurrent_threads_get_their_own_results(self):
        n = SIZES[-2]
        expected = self.tree.query(self.queries[n], 8)[1]
        results, errors = [None] * 4, []

        def search(slot):
            try:
                for _ in range(3):
                    results[slot] = self.tree.query(self.queries[n], 8)[1]
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=search, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        for result in results:
            np.testing.assert_array_equal(result, expected)


@require_gpu
class Safety(unittest.TestCase):
    def setUp(self):
        points = np.random.default_rng(1).random((100, 3), np.float32)
        self.tree = gputree.KDTree(points)

    def test_an_error_inside_synchronizes_and_releases(self):
        with self.assertRaises(KeyError):
            with Pipeline(self.tree._engine, 3 * MIN_CHUNK) as pipeline:
                for chunk in pipeline.chunks:
                    chunk.hold(empty(16, np.int32, stream=chunk.stream))
                raise KeyError("inside")
        self.assertTrue(all(not chunk._held for chunk in pipeline.chunks))

    def test_scan_temporaries_outlive_their_queued_kernels(self):
        busy, other = _pipeline._streams(2)
        n = 64 * SCAN_TILE
        counts = cuda.to_device(np.ones(n, np.int32), stream=numba_stream(busy))
        offsets = empty(n + 1, np.int32, stream=busy)
        busy.sync()
        _sleep[1, 1, numba_stream(busy)](200)  # the scan waits behind this
        temporaries, allocate = [], _device.empty

        def recording(*args, **kwargs):
            array = allocate(*args, **kwargs)
            temporaries.append(pointer(array))
            return array

        _device.empty = recording
        try:
            exclusive_offsets(counts, offsets, busy)
        finally:
            _device.empty = allocate
        gc.collect()
        # While the scan is queued, the pool must not hand its temporaries out.
        others = [empty(n // SCAN_TILE, np.int64, stream=other) for _ in range(64)]
        reused = set(temporaries) & {pointer(array) for array in others}
        busy.sync()
        self.assertEqual(reused, set())
        expected = np.arange(n + 1, dtype=np.int32)
        np.testing.assert_array_equal(offsets.copy_to_host(), expected)

    def test_a_failed_synchronization_never_frees_buffers(self):
        class FailingStream:
            def sync(self):
                raise RuntimeError("sync failed")

        before = len(_pipeline._unsynchronized)
        with self.assertRaises(RuntimeError):
            with Pipeline(self.tree._engine, 2 * MIN_CHUNK) as pipeline:
                chunks = pipeline.chunks
                buffers = [empty(16, np.int32, stream=c.stream) for c in chunks]
                for chunk, buffer in zip(chunks, buffers, strict=True):
                    chunk.hold(buffer)
                    chunk.stream.sync()
                pipeline.chunks[0].stream = FailingStream()
        kept = _pipeline._unsynchronized[before:]
        self.assertEqual(len(kept), len(buffers))
        del _pipeline._unsynchronized[before:]


if __name__ == "__main__":
    unittest.main()
