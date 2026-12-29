"""Streams, asynchronous work and the lifetime of results."""

import gc
import threading
import unittest

import numpy as np
from cuda.core import Device, StreamOptions
from numba_cuda_mlir import cuda

try:
    import cupy as cp
except ImportError:
    cp = None

import gputree
from _support import require_gpu
from gputree import cuda as gpu


class StreamProtocol:
    """An object that exposes a stream only through ``__cuda_stream__``."""

    def __init__(self, handle):
        self.handle = handle

    def __cuda_stream__(self):
        return (0, self.handle)


def host(arrays):
    """Return device arrays as NumPy arrays."""
    return tuple(array.copy_to_host() for array in arrays)


def nonblocking_stream():
    """Return a non-blocking ``cuda.core.Stream`` on the current device."""
    device = Device()
    device.set_current()
    return device.create_stream(options=StreamOptions(nonblocking=True))


@require_gpu
class StreamsAndMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rng = np.random.default_rng(81)
        cls.points = rng.random((200_000, 3)).astype(np.float32)
        cls.queries = rng.random((140_000, 3)).astype(np.float32)
        cls.tree = gputree.KDTree(cls.points)
        cls.device_queries = cuda.to_device(cls.queries)
        # Arrays made on one stream must be ready before another stream reads
        # them: gputree orders its own work, not the caller's.
        cuda.synchronize()

    def reference(self, tree, queries, radius):
        """Return k-NN, sorted radius CSR and counts, computed on the default stream."""
        knn = host(gpu.device_query(tree, queries, 8))
        csr = host(gpu.device_query_radius(tree, queries, radius, return_sorted=True))
        counts = gpu.device_query_length(tree, queries, radius).copy_to_host()
        return knn, csr, counts

    def test_streams_and_memory(self):
        """Calls on any stream, queued without synchronization, give the same results.

        Inputs are ready on the stream that uses them, as the caller must
        ensure. Covers Numba, ``cuda.core`` (and CuPy if installed) streams,
        raw handles and the ``__cuda_stream__`` protocol; several calls queued
        on busy non-blocking streams with caller buffers (temporaries must
        outlive the kernels that use them); searches issued right after a build
        on another stream; results that outlive their tree; host results that
        stay intact while later calls reuse pinned memory; and calls from
        several threads.
        """
        self.check_stream_kinds()
        self.check_queued_work()
        self.check_searches_right_after_a_build()
        self.check_lifetimes()
        self.check_threads()
        self.check_fresh_thread_build()

    def check_stream_kinds(self):
        """Every kind of stream object is accepted and orders the work."""
        queries = self.device_queries[:20_000]
        expected = self.reference(self.tree, queries, 0.02)
        # The streams behind the raw handles must stay alive while they are used.
        raw, protocol = nonblocking_stream(), nonblocking_stream()
        streams = {
            "Numba": cuda.stream(),
            "cuda.core": nonblocking_stream(),
            "raw handle": int(raw.handle),
            "__cuda_stream__": StreamProtocol(int(protocol.handle)),
            "per-thread default": 2,
        }
        if cp is not None:
            streams["CuPy"] = cp.cuda.Stream(non_blocking=True)
        for name, stream in streams.items():
            with self.subTest(stream=name):
                knn = gpu.device_query(self.tree, queries, 8, stream=stream)
                csr = gpu.device_query_radius(
                    self.tree, queries, 0.02, return_sorted=True, stream=stream
                )
                counts = gpu.device_query_length(
                    self.tree, queries, 0.02, stream=stream
                )
                cuda.synchronize()
                for got, want in zip(host(knn), expected[0], strict=True):
                    np.testing.assert_array_equal(got, want)
                for got, want in zip(host(csr), expected[1], strict=True):
                    np.testing.assert_array_equal(got, want)
                np.testing.assert_array_equal(counts.copy_to_host(), expected[2])
        # Non-contiguous & float64 queries and 1-element device r on a stream.
        nb = nonblocking_stream()
        nb_numba = cuda.external_stream(int(nb.handle))
        wide = cuda.to_device(
            self.queries[:40_000].astype(np.float64), stream=nb_numba
        )[::2]
        one_r = cuda.to_device(np.array([0.02], dtype=np.float32), stream=nb_numba)
        knn_nb = gpu.device_query(self.tree, wide, 8, stream=nb)
        cnt_nb = gpu.device_query_length(self.tree, wide, one_r, stream=nb)
        nb.sync()
        want_nb = self.reference(
            self.tree,
            cuda.to_device(np.ascontiguousarray(self.queries[:40_000:2])),
            0.02,
        )
        np.testing.assert_array_equal(host(knn_nb)[1], want_nb[0][1])
        np.testing.assert_array_equal(cnt_nb.copy_to_host(), want_nb[2])
        # Many rapid async calls exercise amortized O(1) stream retention cleanup.
        fast = nonblocking_stream()
        small = queries[:32]
        last = None
        for _ in range(500):
            last = gpu.device_query(self.tree, small, 4, stream=fast)
        fast.sync()
        np.testing.assert_array_equal(host(last)[1], expected[0][1][:32, :4])

    def check_queued_work(self):
        """Work queued behind a long search on a non-blocking stream stays correct."""
        radii = (0.01, 0.02, 0.03, 0.015)
        expected = [self.reference(self.tree, self.device_queries, r) for r in radii]
        for repeat in range(3):
            stream = nonblocking_stream()
            nb_numba = cuda.external_stream(int(stream.handle))
            busy = cuda.to_device(self.points[:100_000], stream=nb_numba)
            with self.subTest(repeat=repeat):
                gpu.device_query(self.tree, busy, 32, stream=stream)  # keeps it busy
                results, others = [], []
                for (_, csr, _), r in zip(expected, radii, strict=True):
                    indices = cuda.to_device(
                        np.full(len(csr[0]) + 11, -1, np.int32), stream=nb_numba
                    )
                    results.append(
                        gpu.device_query_radius(
                            self.tree,
                            self.device_queries,
                            r,
                            return_sorted="index",
                            indices=indices,
                            stream=stream,
                        )
                    )
                    # Small calls on the default stream allocate and write right
                    # away, while the calls above still wait in the queue: memory
                    # those calls still need must not be handed out again.
                    for size in range(64, 400, 16):
                        others.append(
                            gpu.device_query_length(
                                self.tree, self.device_queries[:size], 0.05
                            )
                        )
                    results.append(
                        gpu.device_query(
                            self.tree, self.device_queries, 4, stream=stream
                        )
                    )
                stream.sync()
                for position, (_, csr, counts) in enumerate(expected):
                    found, found_counts, offsets = host(results[2 * position])
                    np.testing.assert_array_equal(offsets, csr[2])
                    np.testing.assert_array_equal(found_counts, counts)
                    np.testing.assert_array_equal(found[: len(csr[0])], csr[0])
                    knn = host(results[2 * position + 1])
                    np.testing.assert_array_equal(knn[1], expected[0][0][1][:, :4])

    def check_searches_right_after_a_build(self):
        """A search on another stream waits for the build of its tree."""
        rng = np.random.default_rng(83)
        for n in (300_000, 2_000_000):
            with self.subTest(n=n):
                points = cuda.to_device(rng.random((n, 3)).astype(np.float32))
                queries = cuda.to_device(rng.random((50_000, 3)).astype(np.float32))
                cuda.synchronize()  # the uploads, not the builds
                expected = None
                for _ in range(3):
                    stream = nonblocking_stream()
                    tree = gputree.KDTree(points)
                    found = gpu.device_query(tree, queries, 4, stream=stream)
                    counts = gpu.device_query_length(tree, queries, 0.01, stream=stream)
                    stream.sync()
                    result = (*host(found), counts.copy_to_host())
                    if expected is None:
                        cuda.synchronize()
                        expected = (
                            *host(gpu.device_query(tree, queries, 4)),
                            gpu.device_query_length(tree, queries, 0.01).copy_to_host(),
                        )
                    for got, want in zip(result, expected, strict=True):
                        np.testing.assert_array_equal(got, want)

    def check_lifetimes(self):
        """Results outlive their tree, and host results survive later calls."""
        rng = np.random.default_rng(85)
        points = rng.random((100_000, 3)).astype(np.float32)
        queries = cuda.to_device(rng.random((100_000, 3)).astype(np.float32))
        tree = gputree.KDTree(points)
        expected = host(gpu.device_query(tree, queries, 6))
        stream = nonblocking_stream()
        found = gpu.device_query(tree, queries, 6, stream=stream)
        stream.sync()
        del tree
        gc.collect()
        replacement = gputree.KDTree(points[::-1].copy())  # reuses the freed memory
        replacement.query(points[:1000], 6)
        for got, want in zip(host(found), expected, strict=True):
            np.testing.assert_array_equal(got, want)

        host_queries = queries.copy_to_host()
        rows, _ = self.tree.query_radius(host_queries, 0.02, return_sorted=True)
        values, offsets = rows.values.copy(), rows.offsets.copy()
        kept = rows[5:9]
        del rows
        for r in (0.02, 0.03, 0.01):
            later, _ = self.tree.query_radius(host_queries, r, return_sorted=True)
            del later
            gc.collect()
        distances, indices, _ = self.tree.query_radius(
            host_queries, 0.025, return_distance=True
        )
        np.testing.assert_array_equal(kept.values, values)
        for position, row in enumerate(kept, start=5):
            np.testing.assert_array_equal(
                row, values[offsets[position] : offsets[position + 1]]
            )
        self.assertEqual(len(distances.values), len(indices.values))

    def check_threads(self):
        """Python threads that search one tree at once get their own results."""
        queries = [self.queries[i::4][:70_000] for i in range(4)]
        expected = [
            (self.tree.query(q, 8), self.tree.query_radius(q, 0.02, return_sorted=True))
            for q in queries
        ]
        results = [None] * len(queries)
        errors = []

        def work(position):
            try:
                for _ in range(3):
                    results[position] = (
                        self.tree.query(queries[position], 8),
                        self.tree.query_radius(
                            queries[position], 0.02, return_sorted=True
                        ),
                    )
            except Exception as error:  # reported by the main thread
                errors.append(error)

        threads = [
            threading.Thread(target=work, args=(i,)) for i in range(len(queries))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        for (knn, (rows, counts)), (want_knn, (want_rows, want_counts)) in zip(
            results, expected, strict=True
        ):
            for got, want in zip(knn, want_knn, strict=True):
                np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(rows.values, want_rows.values)
            np.testing.assert_array_equal(counts, want_counts)

    def check_fresh_thread_build(self):
        """A worker thread can build, query and download a tree on its own."""
        result = []
        errors = []

        def run():
            try:
                pts = self.points[:4000]
                tree = gputree.KDTree(pts)
                knn = tree.query(pts[:32], 4)
                rows, counts = tree.query_radius(pts[:32], 0.05, return_sorted=True)
                result.append((knn, rows.values, counts))
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        self.assertEqual(errors, [])
        knn, values, counts = result[0]
        ref = gputree.KDTree(self.points[:4000])
        want_knn = ref.query(self.points[:32], 4)
        want_rows, want_counts = ref.query_radius(
            self.points[:32], 0.05, return_sorted=True
        )
        np.testing.assert_array_equal(knn[1], want_knn[1])
        np.testing.assert_array_equal(values, want_rows.values)
        np.testing.assert_array_equal(counts, want_counts)

    def test_staged_pageable_downloads_and_pool_trim(self):
        """Pageable fallback outputs download via StagingRing with exact parity."""
        from gputree import _pinned

        queries = self.queries
        d_queries = self.device_queries
        want_knn = host(gpu.device_query(self.tree, d_queries, 16))
        want_rad = host(
            gpu.device_query_radius(
                self.tree,
                d_queries,
                0.03,
                return_sorted="distance",
                return_distance=True,
            )
        )
        pool = _pinned._pinned_pool
        saved_limit, saved_cache = pool.limit, pool.cache_limit
        try:
            # Force all large host outputs onto pageable memory + StagingRing.
            pool.limit = 0
            pool.cache_limit = 0
            pool.trim()
            got_knn = self.tree.query(queries, 16)
            for got, want in zip(got_knn, want_knn, strict=True):
                np.testing.assert_array_equal(got, want)
            got_dist, got_idx, got_cnt = self.tree.query_radius(
                queries, 0.03, return_sorted="distance", return_distance=True
            )
            np.testing.assert_array_equal(got_dist.values, want_rad[0])
            np.testing.assert_array_equal(got_idx.values, want_rad[1])
            np.testing.assert_array_equal(got_cnt, want_rad[2])
            np.testing.assert_array_equal(got_idx.offsets, want_rad[3])
        finally:
            pool.limit = saved_limit
            pool.cache_limit = saved_cache
        # Verify pool trim releases idle blocks while keeping live arrays valid.
        kept = self.tree.query(queries, 16)
        snap = tuple(a.copy() for a in kept)
        _pinned.trim_pinned_pools()
        self.assertEqual(pool._cached, 0)
        for got, want in zip(kept, snap, strict=True):
            np.testing.assert_array_equal(got, want)

    def test_zero_alloc_device_buffers_and_pool_controls(self):
        """Caller ``counts=``/``out=`` buffers, zero-sync density, and pool controls."""
        queries = self.device_queries[:8192]
        want_idx, want_cnt, want_off = host(
            gpu.device_query_radius(
                self.tree, queries, 0.02, return_sorted="index", walk="warp"
            )
        )
        want_d2, _, _, _ = host(
            gpu.device_query_radius(
                self.tree,
                queries,
                0.02,
                return_sorted="distance",
                return_distance=True,
                walk="warp",
            )
        )
        stream = nonblocking_stream()
        nb_numba = cuda.external_stream(int(stream.handle))
        d_off = cuda.device_array(len(queries) + 1, np.int64, stream=nb_numba)
        d_cnt = cuda.device_array(len(queries), np.int32, stream=nb_numba)
        d_idx = cuda.device_array(len(want_idx) + 16, np.int32, stream=nb_numba)
        d_d2 = cuda.device_array(len(want_idx) + 16, np.float32, stream=nb_numba)

        # Fresh tree: async device calls must not force _get_density_summary host sync.
        fresh = gputree.KDTree(self.points[:20_000])
        d_cnt_half = d_cnt[:4096]
        len_out = gpu.device_query_length(
            fresh, queries[:4096], 0.02, stream=stream, out=d_cnt_half
        )
        self.assertIs(len_out, d_cnt_half)
        self.assertIsNone(fresh._engine._density_summary)
        got_d2, got_idx, got_cnt, got_off = gpu.device_query_radius(
            self.tree,
            queries,
            0.02,
            stream=stream,
            offsets=d_off,
            indices=d_idx,
            counts=d_cnt,
            distances=d_d2,
            return_sorted="distance",
            return_distance=True,
            walk="warp",
        )
        self.assertIs(got_off, d_off)
        self.assertIs(got_idx, d_idx)
        self.assertIs(got_cnt, d_cnt)
        self.assertIs(got_d2, d_d2)
        got_len = gpu.device_query_length(
            self.tree, queries, 0.02, stream=stream, out=d_cnt
        )
        self.assertIs(got_len, d_cnt)
        stream.sync()
        np.testing.assert_array_equal(got_off.copy_to_host(), want_off)
        np.testing.assert_array_equal(got_cnt.copy_to_host(), want_cnt)
        np.testing.assert_array_equal(got_d2.copy_to_host()[: len(want_d2)], want_d2)

        # Pool threshold & explicit trim_pool keep live allocations intact.
        dev = Device()
        res = dev.memory_resource
        old_thresh = res.attributes.release_threshold
        try:
            gpu.set_pool_release_threshold(128 << 20)
            self.assertEqual(res.attributes.release_threshold, 128 << 20)
            live = gpu.device_query_length(self.tree, queries, 0.02)
            live_ref = live.copy_to_host()
            from gputree._device import empty as pooled_empty

            spike = pooled_empty(24 * 1024 * 1024, np.int32)
            cuda.synchronize()
            del spike
            gc.collect()
            cuda.synchronize()
            before_trim = res.attributes.reserved_mem_current
            gpu.trim_pool(0)
            after_trim = res.attributes.reserved_mem_current
            self.assertLess(after_trim, before_trim)
            np.testing.assert_array_equal(live.copy_to_host(), live_ref)
        finally:
            gpu.set_pool_release_threshold(old_thresh)


if __name__ == "__main__":
    unittest.main()
