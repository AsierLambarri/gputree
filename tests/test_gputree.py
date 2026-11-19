"""End-to-end tests executed on the physical CUDA device."""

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
from gputree.cuda import nearest, radius_count, radius_next
from gputree.block import BLOCK_THREADS, build_block
from gputree.native import compile_queries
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
from gputree import _kernels
def fail(*args):
    raise AssertionError("pickle restore rebuilt the tree")
_kernels.retag = fail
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
