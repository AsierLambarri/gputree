"""End-to-end tests executed on the physical CUDA device."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import warnings

import cupy as cp
import numpy as np
from numba import cuda, njit
from numba.core.errors import NumbaPerformanceWarning
from numba_kdtree import KDTree as CPUKDTree
from scipy.spatial import KDTree as SciPyKDTree

from gputree import KDTree
from gputree import cuda as gpu_api
from gputree._engine import KDTree as Engine
from gputree._query_filtered import query_kernel
from gputree._query_packed import build_layout, query as packed_query
from gputree.cuda import nearest, radius_count, radius_next
from gputree.block import BLOCK_THREADS, build_block
from gputree.native import _compile_queries, _driver_library, compile_queries
from gputree.scipy import KDTree as SciPyGPUKDTree


@cuda.jit(device=True)
def fused_values(view, point):
    distance, index = nearest(view, point)
    count = radius_count(view, point, 0.7)
    total = 0
    node, previous, depth = 0, -1, 0
    while node >= 0:
        match, node, previous, depth = radius_next(view, point, 0.7, node, previous, depth)
        if match >= 0:
            total += match
    return distance, index, count, total


@cuda.jit
def fused_queries(view, queries, output):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        d, index, count, total = fused_values(view, queries[i])
        output[i, 0], output[i, 1] = d, index
        output[i, 2], output[i, 3] = count, total


@cuda.jit
def produce(points):
    i = cuda.grid(1)
    if i < points.shape[0]:
        for axis in range(points.shape[1]):
            points[i, axis] = ((i * (axis + 7)) % 79) / 13.0


@cuda.jit
def collective(source, points, ids, axes, output):
    block, thread = cuda.blockIdx.x, cuda.threadIdx.x
    n = source.shape[1] - (block % 2) * 29
    if thread < n:
        for axis in range(source.shape[2]):
            source[block, thread, axis] = ((thread * (axis + 11) + block) % 127) / 23.0
    view = build_block(source[block, :n], points[block, :n], ids[block, :n], axes[block])
    if thread < n:
        distance, index = nearest(view, source[block, thread])
        output[block, thread, 0] = distance
        output[block, thread, 1] = index


class GPUWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not cuda.is_available() or cuda.config.ENABLE_CUDASIM:
            raise RuntimeError("these tests require real CUDA hardware")
        warnings.filterwarnings("ignore", message="Grid size .*", category=NumbaPerformanceWarning)

    def test_upstream_queries(self):
        rng = np.random.default_rng(479)
        for dtype in (np.float32, np.float64):
            for dimensions in (*range(1, 9), 16, 32, 64):
                with self.subTest(dtype=dtype, dimensions=dimensions):
                    x = rng.uniform(-0.5, 0.5, (69, dimensions)).astype(dtype)
                    q = rng.uniform(-0.5, 0.5, (12, dimensions)).astype(dtype)
                    old, new = CPUKDTree(x), KDTree(x)
                    scipy, gpu_scipy = SciPyKDTree(x), SciPyGPUKDTree(x)
                    d, i, c = old.query(q, 5)
                    actual_d, actual_i, actual_c = new.query_parallel(q, 5)
                    self.assertEqual(actual_d.dtype, dtype)
                    np.testing.assert_allclose(actual_d, d, rtol=5e-6)
                    np.testing.assert_array_equal(actual_i, i)
                    np.testing.assert_array_equal(actual_c, c)
                    q = q.reshape(3, 4, dimensions)
                    d, i = scipy.query(q, [4, 1, 75, 1], p=1.5, distance_upper_bound=2)
                    actual_d, actual_i = gpu_scipy.query(
                        q, [4, 1, 75, 1], eps=0.1, p=1.5, distance_upper_bound=2, workers=-1,
                    )
                    np.testing.assert_allclose(actual_d, d)
                    np.testing.assert_array_equal(actual_i, i)
                    for radius in (0.02, 0.7, 100.0):
                        expected = old.query_radius(x[:6], radius, return_sorted=True)
                        result = new.query_radius_parallel(x[:6], radius, return_sorted=True)
                        self.assertEqual(type(result), type(expected))
                        self.assertEqual([row.tolist() for row in result], [row.tolist() for row in expected])
                        expected = scipy.query_ball_point(q, radius, p=np.inf, return_length=True)
                        actual = gpu_scipy.query_ball_point(q, radius, p=np.inf, return_length=True)
                        np.testing.assert_array_equal(expected, actual)

    def test_boundaries_and_shapes(self):
        x = np.array([[0, 0], [0, 0], [1, 0], [-1, 0]], dtype=np.float32)
        base = KDTree(x, 4, True, True, [[-2, -1], [2, 1]])
        np.testing.assert_array_equal(base.data, x)
        np.testing.assert_array_equal(np.sort(base.idx), np.arange(len(x)))
        with self.assertRaisesRegex(ValueError, "enclose"):
            KDTree(x, root_bbox=[[0, 0], [1, 1]])
        d, i, c = base.query(x[0], 6, distance_upper_bound=1)
        np.testing.assert_array_equal(i, [[0, 1, -1, -1, -1, -1]])
        np.testing.assert_array_equal(c, [2])
        np.testing.assert_array_equal(d, [[0, 0, np.inf, np.inf, np.inf, np.inf]])
        r = np.array([0, 1, 2])
        results = base.query_radius(x[:3], r, return_sorted=True)
        self.assertEqual([row.tolist() for row in results], [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3]])
        counts = base.query_radius(x[:3], r, return_length=True)
        self.assertEqual([row.tolist() for row in counts], [[2], [4], [4]])
        sci = SciPyGPUKDTree(x)
        self.assertEqual(sci.query(x[0]), (0, 0))
        self.assertEqual(sci.query_ball_point(x[0], 1, return_sorted=True), [0, 1, 2, 3])
        self.assertEqual(sci.query_ball_point(x[0], 0, return_length=True), 2)
        self.assertEqual(sci.query_ball_point(x[:2], r[:2]).tolist(), [[0, 1], [0, 1, 2, 3]])
        self.assertEqual(sci.query(np.empty((2, 0, 2)))[0].shape, (2, 0))
        empty = SciPyGPUKDTree(np.empty((0, 2)))
        self.assertEqual(empty.query(x[0]), (np.inf, 0))
        self.assertEqual(empty.query_ball_point(x[0], 1), [])
        with self.assertRaisesRegex(NotImplementedError, "periodic"):
            SciPyGPUKDTree(x, boxsize=2)

    def test_resident_pipeline_and_fused_queries(self):
        source_stream = cp.cuda.Stream(non_blocking=True)
        query_stream = cp.cuda.Stream(non_blocking=True)
        with source_stream:
            x = cp.empty((75, 4), dtype=cp.float32)
            nb_stream = cuda.external_stream(source_stream.ptr)
            produce[3, 32, nb_stream](cuda.as_cuda_array(x, sync=False))
            tree = KDTree(x)
            q = x[:12] + 0.06
            dist = cp.empty((12, 1), cp.float32)
            ids = cp.empty((12, 1), cp.int64)
            counts = cp.empty(12, cp.int64)
            outputs = gpu_api.query_device(tree, q, out=(dist, ids, counts))
            self.assertIs(outputs[0], dist)
            nb_input = cuda.as_cuda_array(q, sync=False)
            nb_counts = cuda.device_array(12, dtype=np.int64, stream=nb_stream)
            _, _, wrapped_counts = gpu_api.query_device(tree, nb_input, out=(None, None, nb_counts))
            self.assertEqual(wrapped_counts.data.ptr, nb_counts.__cuda_array_interface__["data"][0])
            source_ready = source_stream.record()
        with query_stream:
            query_stream.wait_event(source_ready)
            output = cp.empty((12, 4))
            nb_stream = cuda.external_stream(query_stream.ptr)
            fused_queries[1, 32, nb_stream](
                gpu_api.device_view(tree, query_stream), cuda.as_cuda_array(q, sync=False),
                cuda.as_cuda_array(output, sync=False),
            )
            offsets = cp.empty(13, dtype=cp.int64)
            short = cp.full(11, -2, dtype=cp.int64)
            overflow = gpu_api.query_radius_csr(tree, q, 0.7, offsets=offsets, indices=short)
            full = cp.full(1000, -2, dtype=cp.int64)
            csr = gpu_api.query_radius_csr(tree, q, 0.7, indices=full)
            actual = output.get()
            expected = SciPyKDTree(x.get())
            rows = expected.query_ball_point(q.get(), 0.7)
            np.testing.assert_allclose(actual[:, 0], expected.query(q.get())[0])
            np.testing.assert_array_equal(actual[:, 1], ids.get().ravel())
            np.testing.assert_array_equal(actual[:, 2], list(map(len, rows)))
            np.testing.assert_array_equal(actual[:, 3], list(map(sum, rows)))
            self.assertTrue(overflow.overflow.item())
            np.testing.assert_array_equal(short.get(), -2)
            self.assertIs(overflow.offsets, offsets)
            self.assertIs(csr.indices, full)
            self.assertFalse(csr.overflow.item())
            self.assertEqual(csr.required.item(), sum(map(len, rows)))
            flat, ptr = csr.indices.get(), csr.offsets.get()
            for row, expected_row in enumerate(rows):
                self.assertEqual(sorted(flat[ptr[row]:ptr[row + 1]]), expected_row)

    def test_fresh_process_pickle(self):
        root = Path(".cache").resolve()
        root.mkdir(exist_ok=True)
        x = np.arange(42, dtype=np.float32).reshape(14, 3)
        with TemporaryDirectory(dir=root) as directory:
            saved = Path(directory) / "trees.pkl"
            saved.write_bytes(pickle.dumps((KDTree(x), SciPyGPUKDTree(x))))
            subprocess.run(
                [sys.executable, "-c", """
import pickle, sys
from gputree import _build
def fail(*args):
    raise AssertionError("pickle restore rebuilt the tree")
_build.build_heap = fail
with open(sys.argv[1], "rb") as file:
    base, scipy = pickle.load(file)
assert base.query([3, 4, 5])[1].item() == 1
assert scipy.query([3, 4, 5]) == (0.0, 1)
""", os.fspath(saved)],
                check=True,
            )

    def test_cooperative_csr(self):
        rng = np.random.default_rng(70)
        data = rng.uniform(-1, 1, (257, 6)).astype(np.float32)
        queries = data[:131]
        radii = np.resize([0.0, 0.8, 8.0], len(queries))
        tree = KDTree(data)
        result = gpu_api.query_radius_csr(tree, cp.asarray(queries), cp.asarray(radii))
        offsets, indices = result.offsets.get(), result.indices.get()
        expected = SciPyKDTree(data).query_ball_point(queries, radii)
        for i, row in enumerate(expected):
            self.assertEqual(sorted(indices[offsets[i]:offsets[i + 1]]), row)
        too_short = cp.full(indices.size - 1, -5, dtype=cp.int64)
        result = gpu_api.query_radius_csr(tree, queries, radii, indices=too_short)
        self.assertTrue(result.overflow.item())
        np.testing.assert_array_equal(too_short.get(), -5)

    def test_build_size_boundary(self):
        rng = np.random.default_rng(512)
        for size in (1, 255, 511, 512, 513):
            data = rng.normal(size=(size, 7))
            data[:, 2] *= 10
            queries = rng.normal(size=(32, 7))
            tree = SciPyGPUKDTree(data)
            expected_d, expected_i = SciPyKDTree(data).query(queries)
            actual_d, actual_i = tree.query(queries)
            np.testing.assert_array_equal(actual_i, expected_i)
            np.testing.assert_allclose(actual_d, expected_d)

    def test_collective_construction(self):
        source = cp.empty((4, 128, 7), dtype=cp.float32)
        points = cp.empty_like(source)
        ids = cp.empty((4, 128), dtype=cp.int64)
        axes = cp.empty((4, 8), dtype=cp.int64)
        output = cp.empty((4, 128, 2), dtype=cp.float64)
        collective[4, BLOCK_THREADS](source, points, ids, axes, output)
        result, data = output.get(), source.get()
        for block in range(4):
            n = 128 - (block % 2) * 29
            np.testing.assert_array_equal(np.sort(ids[block, :n].get()), np.arange(n))
            expected_d, expected_id = SciPyKDTree(data[block, :n]).query(data[block, :n])
            np.testing.assert_allclose(result[block, :n, 0], expected_d)
            np.testing.assert_array_equal(result[block, :n, 1], expected_id)

    def test_cuda_tree_argument_and_collective_output(self):
        @cuda.jit(extensions=[gpu_api.tree_argument])
        def nearest_indices(tree, queries, out):
            i = cuda.grid(1)
            if i < len(queries):
                out[i] = nearest(tree, queries[i])[1]

        @cuda.jit(device=True)
        def build(source, points, ids, axes):
            return build_block(source, points, ids, axes)

        @cuda.jit
        def construct(source, points, ids, axes, out):
            tree = build(source, points, ids, axes)
            i = cuda.threadIdx.x
            if i < len(source):
                out[i] = nearest(tree, source[i])[1]

        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        with producer:
            source = cp.arange(279, dtype=np.float32).reshape(-1, 3)
            tree = KDTree(source)
            scipy_tree = SciPyGPUKDTree(source)
            ready = producer.record()
        consumer.wait_event(ready)
        stream = cuda.external_stream(consumer.ptr)
        nearest_ids = cp.empty(len(source), dtype=np.int64)
        points, ids = cp.empty_like(source), cp.empty_like(nearest_ids)
        axes = cp.empty(len(source).bit_length(), dtype=np.int64)
        nearest_indices[1, 128, stream](tree, source, nearest_ids)
        consumer.synchronize()
        np.testing.assert_array_equal(nearest_ids.get(), np.arange(len(source)))
        nearest_indices[1, 128, stream](scipy_tree, source, nearest_ids)
        consumer.synchronize()
        np.testing.assert_array_equal(nearest_ids.get(), np.arange(len(source)))
        construct[1, 128, stream](source, points, ids, axes, nearest_ids)
        consumer.synchronize()
        np.testing.assert_array_equal(nearest_ids.get(), np.arange(len(source)))
        nearest_indices[1, 128, stream](gpu_api.DeviceView(points, ids, axes), source, nearest_ids)
        consumer.synchronize()
        np.testing.assert_array_equal(nearest_ids.get(), np.arange(len(source)))

    def test_compatibility_signatures(self):
        from inspect import signature
        from numba_kdtree import KDTreeType as ReferenceType
        from gputree import KDTreeType

        def parameters(func):
            return [(p.name, p.kind, p.default) for p in signature(func).parameters.values()]

        self.assertEqual(parameters(KDTree), parameters(CPUKDTree))
        for name in ("query", "query_parallel", "query_radius", "query_radius_parallel"):
            self.assertEqual(parameters(getattr(KDTreeType, name)), parameters(getattr(ReferenceType, name)))

    def test_compiled_constructor_and_attributes(self):
        @njit
        def build(data):
            tree = KDTree(data, 3)
            return tree, tree.idx, tree.size, tree.query(data[:1])[1]

        data = np.arange(48.).reshape(-1, 2)
        tree, idx, size, indices = build(data)
        reference = CPUKDTree(data, 3)
        np.testing.assert_array_equal(idx, reference.idx)
        self.assertEqual(size, reference.size)
        np.testing.assert_array_equal(indices, [[0]])
        self.assertEqual(tree.leafsize, 3)
        for adapter in (tree, SciPyGPUKDTree(data)):
            for name in ("query_device", "device_view", "query_radius_csr"):
                self.assertFalse(hasattr(adapter, name))

    def test_bounded_search_and_cooperative_finish(self):
        class Bounded(Engine):
            _bounded = True

        @njit
        def compiled(tree, queries):
            nearest = tree.query(queries, 16)
            rows = tree.query_radius(queries, 5.0, return_sorted=True)
            counts = tree.query_radius(queries, 5.0, return_length=True)
            return nearest, rows, counts

        rng = np.random.default_rng(18)
        for dtype in (np.float32, np.float64):
            # Duplicates and a partially populated last heap level.
            data = rng.integers(-6, 7, (767, 3)).astype(dtype)
            queries = data[:16]
            baseline = Engine(data, balanced=True)
            for capacity in (256, 512):
                class Hybrid(Bounded):
                    _subtree_capacity = capacity

                for balanced in (False, True):
                    tree = Hybrid(data, balanced=balanced)
                    np.testing.assert_array_equal(np.sort(tree.idx), np.arange(len(data)))
                    if balanced:
                        np.testing.assert_array_equal(tree.idx, baseline.idx)
                    for k in (1, 16, 64):
                        for actual, expected in zip(tree.query(queries, k), baseline.query(queries, k)):
                            np.testing.assert_array_equal(actual, expected)
                    for radius in (0, 1, np.sqrt(2), 5, np.inf, np.nan):
                        expected = baseline.query_radius(queries, radius, return_sorted=True)
                        actual = tree.query_radius(queries, radius, return_sorted=True)
                        counts = tree.query_radius(queries, radius, return_length=True)
                        for observed, reference, count in zip(actual, expected, counts, strict=True):
                            np.testing.assert_array_equal(observed, reference)
                            self.assertEqual(count[0], len(reference))

            # Version 1 stores heap coordinates, IDs and axes only.
            adapter = KDTree(data)
            adapter._engine = Bounded.__new__(Bounded)
            adapter._engine.__setstate__(baseline.__getstate__())
            nearest, rows, counts = compiled(adapter, queries)
            for actual, expected in zip(nearest, baseline.query(queries, 16)):
                np.testing.assert_array_equal(actual, expected)
            expected_rows = baseline.query_radius(queries, 5, return_sorted=True)
            for actual, expected, count in zip(rows, expected_rows, counts, strict=True):
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(count[0], len(expected))
            for radius in (5.0, np.inf):
                for actual, expected in zip(adapter.query_radius(queries, radius),
                                            baseline.query_radius(queries, radius)):
                    np.testing.assert_array_equal(actual, expected)
            output = cp.full(8, -7, dtype=cp.int64)
            overflow = adapter._engine.query_radius_csr(queries, np.inf, indices=output)
            self.assertTrue(overflow.overflow.item())
            np.testing.assert_array_equal(output.get(), -7)
            for p in (1.0, 1.5, np.inf):
                for actual, expected in zip(adapter.query(queries, 16, p, distance_upper_bound=1),
                                            baseline.query(queries, 16, p, distance_upper_bound=1)):
                    np.testing.assert_array_equal(actual, expected)
                for actual, expected in zip(adapter.query_radius(queries, 5, p, return_sorted=True),
                                            baseline.query_radius(queries, 5, p, return_sorted=True)):
                    np.testing.assert_array_equal(actual, expected)

    def test_default_cooperative_build_at_uneven_size(self):
        class SplitPlane(Engine):
            _subtree_capacity = 0

        rng = np.random.default_rng(93)
        for dtype, dimensions in ((np.float32, 3), (np.float64, 6)):
            data = rng.integers(-12, 13, (4097, dimensions)).astype(dtype)
            queries = data[:12]
            for balanced in (False, True):
                actual = KDTree(data, balanced=balanced)
                reference = SplitPlane(data, balanced=balanced)
                np.testing.assert_array_equal(np.sort(actual._engine.idx), np.arange(len(data)))
                if balanced:
                    np.testing.assert_array_equal(actual._engine.idx, reference.idx)
                for observed, expected in zip(actual.query(queries, 16), reference.query(queries, 16), strict=True):
                    np.testing.assert_array_equal(observed, expected)
                rows = actual.query_radius(queries, 5, return_sorted=True)
                expected_rows = reference.query_radius(queries, 5, return_sorted=True)
                for row, expected in zip(rows, expected_rows, strict=True):
                    np.testing.assert_array_equal(row, expected)

    def test_bounded_extreme_euclidean_distances(self):
        class Bounded(Engine):
            _bounded = True

        for scale in (1e-200, 1e200):
            data = np.array([[0., 0.], [1., 1.], [-1., -1.], [2., 1.], [0., 0.]]) * scale
            tree = Bounded(data)
            reference = Engine(data)
            queries = np.zeros((1, 2))
            for radius in (0, scale, np.sqrt(2) * scale, np.inf):
                actual = tree.query_radius(queries, radius, return_sorted=True)
                expected = reference.query_radius(queries, radius, return_sorted=True)
                np.testing.assert_array_equal(actual[0], expected[0])
            for actual, expected in zip(tree.query(queries, 8), reference.query(queries, 8)):
                np.testing.assert_array_equal(actual, expected)

    def test_cpu_njit_native_queries(self):
        @njit
        def search(tree, q):
            return tree.query_parallel(q, 3), tree.query_radius_parallel(q, 1.6, return_sorted=True)

        for dtype in (np.float32, np.float64):
            x = np.arange(42, dtype=dtype).reshape(21, 2) / 3
            q = x[:5] + 0.1
            stream = cp.cuda.Stream(non_blocking=True)
            cpu = CPUKDTree(x)
            with stream:
                tree = KDTree(cp.asarray(x))
            self.assertEqual(compile_queries(tree, stream=stream).tree.dimensions, 2)
            (dist, ids, counts), rows = search(tree, q)
            expected, expected_ids, expected_counts = cpu.query(q, 3)
            np.testing.assert_allclose(dist, expected, rtol=1e-6)
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(counts, expected_counts)
            old_rows = cpu.query_radius(q, 1.6, return_sorted=True)
            self.assertEqual([row.tolist() for row in rows], [row.tolist() for row in old_rows])
        self.assertEqual(len(search.nopython_signatures), 2)

    def test_native_workspace_repeated_concurrent_and_distinct_streams(self):
        @njit(nogil=True)
        def search(handle, queries):
            rows = handle.query_radius(queries, 0.25, return_sorted=True)
            counts = handle.query_radius(queries, 0.25, return_length=True)
            return rows, counts, handle.query(queries, 3)

        rng = np.random.default_rng(82)
        data = rng.random((513, 3)).astype(np.float64)
        producer = cp.cuda.Stream(non_blocking=True)
        streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        with producer:
            tree = KDTree(cp.asarray(data))
        handles = [_compile_queries(tree, stream=stream, reuse_workspace=True) for stream in streams]
        search(handles[0].tree, data[:0])
        reference = SciPyKDTree(data)

        def check(i, handle, size):
            queries = np.ascontiguousarray(data[(np.arange(size) + 13 * i) % len(data)])
            rows, counts, (dist, ids, found) = search(handle.tree, queries)
            expected = reference.query_ball_point(queries, 0.25, return_sorted=True)
            for row, count, want in zip(rows, counts, expected, strict=True):
                np.testing.assert_array_equal(row, want)
                self.assertEqual(count.item(), len(want))
            distance, index = reference.query(queries, 3)
            np.testing.assert_array_equal(ids, index)
            np.testing.assert_allclose(dist, distance)
            np.testing.assert_array_equal(found, 3)

        with ThreadPoolExecutor(max_workers=3) as threads:
            calls = [threads.submit(check, i, handles[(i // 3) % 2], size)
                     for i, size in enumerate((1, 129, 35, 65, 1, 257, 9, 1025, 2))]
            for call in calls:
                call.result()

    def test_native_workspace_generation_and_temporary_allocation(self):
        cache_dir = str(Path(".cache/native").resolve())
        launch = _driver_library(cache_dir).gputree_launch
        exact = np.arange(12, dtype=np.float32).reshape(-1, 3)
        owned = _compile_queries(KDTree(exact), cache_dir=cache_dir, reuse_workspace=True)
        state = owned.tree.state

        def count(state, queries, result, token):
            radii = np.zeros(len(queries), dtype=np.float64)
            return launch(state.ctypes, 1, len(queries), 0, queries.ctypes, radii.ctypes,
                          2.0, 0.0, result.ctypes, result.ctypes, result.ctypes, token.ctypes)

        a, b = exact[0:1], exact[1:2]
        counts = np.empty(1, dtype=np.int64)
        first = np.zeros(1, dtype=np.uint64)
        second = np.zeros_like(first)
        self.assertEqual(count(state, a, counts, first), 0)
        self.assertEqual(count(state, b, counts, second), 0)
        self.assertNotEqual(first.item(), 0)
        self.assertNotEqual(second.item(), first.item())
        self.assertEqual(counts.item(), 1)
        radii = np.zeros(1, dtype=np.float64)
        offsets = np.array([0, 1], dtype=np.int64)
        ids = np.full(1, -1, dtype=np.int64)
        self.assertEqual(launch(state.ctypes, 2, 1, 1, a.ctypes, radii.ctypes, 2.0, 0.0,
                                offsets.ctypes, ids.ctypes, counts.ctypes, first.ctypes), 0)
        self.assertEqual(ids.item(), 0)

        # An empty tree keeps compute small while the query upload exceeds the cap.
        width = 256
        large = _compile_queries(KDTree(np.empty((0, width), dtype=np.float32)),
                                 cache_dir=cache_dir, reuse_workspace=True)
        state = large.tree.state
        queries = np.zeros((32769, width), dtype=np.float32)
        counts = np.full(len(queries), -1, dtype=np.int64)
        self.assertEqual(count(state, queries, counts, first), 0)
        self.assertEqual(first.item(), 0)
        np.testing.assert_array_equal(counts, 0)
        self.assertEqual(count(state, queries[:3], counts[:3], first), 0)
        self.assertNotEqual(first.item(), 0)

    def test_selective_radius_preserves_unsorted_csr_and_cross_stream_bounds(self):
        rng = np.random.default_rng(37)
        producer = cp.cuda.Stream(non_blocking=True)
        consumers = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        for dimensions, dtype in ((3, np.float64), (6, np.float32)):
            source = rng.integers(-3, 4, (1537, dimensions)).astype(dtype)
            q = cp.asarray(np.concatenate((source[:8], source[:8] + 1)))
            radii = cp.asarray(np.tile([0., 1., np.sqrt(2.), 2., 4., 10., np.inf, np.nan], 2))
            exact = Engine(source).query_radius_csr(q, radii)
            for levels in (4, -1):
                class Selective(Engine):
                    _radius_bounds_levels = levels

                with producer:
                    tree = Selective(source)
                for consumer in consumers:
                    indices = cp.empty_like(exact.indices)
                    result = tree.query_radius_csr(q, radii, indices=indices, stream=consumer)
                    consumer.synchronize()
                    np.testing.assert_array_equal(result.offsets.get(), exact.offsets.get())
                    np.testing.assert_array_equal(result.indices.get(), exact.indices.get())
                    short = cp.full(len(indices) - 1, -17, dtype=np.int64)
                    result = tree.query_radius_csr(q, radii, indices=short, stream=consumer)
                    consumer.synchronize()
                    self.assertTrue(result.overflow.item())
                    np.testing.assert_array_equal(short.get(), -17)
                old = tree.__getstate__()
                restored = Selective.__new__(Selective)
                restored.__setstate__(old)
                self.assertIsNone(restored._radius_bounds)
                result = restored.query_radius_csr(q, 3.0, p=1.0)
                reference = Engine(source).query_radius_csr(q, 3.0, p=1.0)
                np.testing.assert_array_equal(result.indices.get(), reference.indices.get())
                self.assertIsNone(restored._radius_bounds)

    def test_tiled_nearest_ties_exact_bounds_and_missing(self):
        class Tiled(Engine):
            _tiled_1nn = True

        for dtype, dimensions in ((np.float32, 3), (np.float64, 6)):
            data = np.full((4097, dimensions), 10., dtype=dtype)
            data[0], data[1], data[-1] = 1., -1., 1.
            tree = Tiled(data)
            queries = cp.zeros((8, dimensions), dtype=dtype)
            queries[1] = 1
            queries[2] = -1
            stream = cp.cuda.Stream(non_blocking=True)
            cp.cuda.get_current_stream().synchronize()
            shape = len(queries), 1
            out = cp.empty(shape, dtype), cp.empty(shape, np.int64), cp.empty(len(queries), np.int64)
            for bound in (np.inf, 0., np.sqrt(dimensions), np.nextafter(np.sqrt(dimensions), np.inf)):
                expected = Engine(data).query_device(queries, distance_upper_bound=bound)
                result = tree.query_device(queries, distance_upper_bound=bound, stream=stream, out=out)
                stream.synchronize()
                self.assertIs(result[1], out[1])
                for observed, reference in zip(result, expected, strict=True):
                    np.testing.assert_array_equal(observed.get(), reference.get())
            self.assertEqual(result[1][0, 0].item(), 0)

    def test_radius_tiles_vector_radii_streams_and_overflow(self):
        class Tiled(Engine):
            _radius_tile_height = 8

        rng = np.random.default_rng(63)
        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        source = rng.integers(-3, 4, (4097, 6)).astype(np.float32)
        queries = np.concatenate((source[:15], np.zeros((1, 6), np.float32)))
        radii = np.tile([0., np.sqrt(2.), 3., 10., np.inf, np.nan, -2., 1e-80], 2)
        reference = Engine(source).query_radius(queries, radii, return_sorted=True)
        with producer:
            tree = Tiled(source)
        length = sum(len(row) for row in reference)
        offsets = cp.empty(len(queries) + 1, dtype=np.int64)
        indices = cp.empty(length, dtype=np.int64)
        result = tree.query_radius_csr(queries, radii, stream=consumer, offsets=offsets, indices=indices)
        consumer.synchronize()
        self.assertIs(result.indices, indices)
        self.assertFalse(result.overflow.item())
        actual, starts = indices.get(), offsets.get()
        for expected, start, stop in zip(reference, starts[:-1], starts[1:], strict=True):
            np.testing.assert_array_equal(np.sort(actual[start:stop]), expected)
        with consumer:
            counts = tree.query_radius(queries, radii, return_length=True)
        np.testing.assert_array_equal(np.asarray(counts).ravel(), np.diff(starts))
        short = cp.full(length - 1, -33, dtype=np.int64)
        cp.cuda.get_current_stream().synchronize()
        result = tree.query_radius_csr(queries, radii, stream=consumer, offsets=offsets, indices=short)
        consumer.synchronize()
        self.assertTrue(result.overflow.item())
        self.assertEqual(result.required.item(), length)
        np.testing.assert_array_equal(short.get(), -33)
        restored = Tiled.__new__(Tiled)
        restored.__setstate__(tree.__getstate__())
        self.assertIsNone(restored._tile_geometry)

    def test_squared_nearest_cutoff_and_original_id_ties(self):
        rng = np.random.default_rng(48)
        for dimensions, dtype in ((3, np.float32), (6, np.float64)):
            data = rng.integers(-3, 4, (513, dimensions)).astype(dtype)
            data[:9] = 0
            queries = np.concatenate((data[-10:], data[:1]))
            reference, filtered = Engine(data), Engine(data)
            filtered._query_kernel = query_kernel(dimensions, dtype == np.float32, False)
            for k in (1, 16, 64):
                for p, bound in ((2., np.inf), (2., 0.), (2., np.sqrt(2.)), (1.5, 2.0)):
                    want = reference.query(queries, k, p=p, distance_upper_bound=bound)
                    got = filtered.query(queries, k, p=p, distance_upper_bound=bound)
                    for actual, expected in zip(got, want, strict=True):
                        np.testing.assert_array_equal(actual, expected)

    def test_packed_nearest_counts_and_cached_geometry(self):
        rng = np.random.default_rng(84)
        data = rng.integers(-3, 4, (513, 6)).astype(np.float32)
        data[:5] = 0
        queries = cp.asarray(data[:12])
        producer, consumer = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()
        for size in (17, 513):
            with producer:
                tree = Engine(data[:size])
            reference = Engine(data[:size])
            for k in (1, 16, 64):
                expected = reference.query_device(queries, k)
                with consumer:
                    layout = tree._derived("_packed_geometry", consumer, build_layout,
                                           tree._points, tree._ids, tree._axes, 6)
                    distances = cp.empty((len(queries), k), np.float32)
                    indices = cp.empty((len(queries), k), np.int64)
                    counts = cp.empty(len(queries), np.int64)
                    packed_query(layout, queries, k, distances, indices, counts, consumer)
                consumer.synchronize()
                for actual, want in zip((distances, indices, counts), expected, strict=True):
                    np.testing.assert_array_equal(actual.get(), want.get())
            restored = Engine.__new__(Engine)
            restored.__setstate__(tree.__getstate__())
            self.assertIsNone(restored._packed_geometry)

    def test_wide_query_and_radius_counts_share_cached_geometry(self):
        class Previous(Engine):
            _wide_search = False

        rng = np.random.default_rng(42)
        data = rng.random((65_536, 6), dtype=np.float32)
        data[:40] = 0.0
        data[40] = (1, 0, 0, 0, 0, 0)
        host_queries = rng.random((2048, 6), dtype=np.float32)
        host_queries[:2] = 0.0
        radii = np.full(2048, .2)
        radii[:2] = (0.0, 1.0)
        queries = cp.asarray(host_queries)
        reference = Previous(data).query_device(queries, 64)
        cp.cuda.get_current_stream().synchronize()
        producer = cp.cuda.Stream(non_blocking=True)
        consumer = cp.cuda.Stream(non_blocking=True)
        with producer:
            tree = Engine(data)
        with consumer:
            out = cp.empty((2048, 64), cp.float32), cp.empty((2048, 64), cp.int64), cp.empty(2048, cp.int64)
            result = tree.query_device(queries, 64, stream=consumer, out=out)
            for supplied, returned, expected in zip(out, result, reference, strict=True):
                self.assertEqual(supplied.data.ptr, returned.data.ptr)
                np.testing.assert_array_equal(returned.get(), expected.get())
            np.testing.assert_array_equal(result[1][0, :40].get(), np.arange(40))
            geometry = tree._wide_geometry
            self.assertIsNotNone(geometry)
            counts = tree.query_radius(host_queries, radii, return_length=True)
            expected = SciPyKDTree(data).query_ball_point(host_queries, radii, return_length=True)
            np.testing.assert_array_equal(np.asarray(counts).ravel(), expected)
            self.assertIs(tree._wide_geometry, geometry)
            restored = Engine.__new__(Engine)
            restored.__setstate__(tree.__getstate__())
            self.assertIsNone(restored._wide_geometry)
