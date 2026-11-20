"""Device-resident batches, device functions in user kernels, and streams."""

import gc
import unittest

import cupy as cp
import numpy as np
from numba import cuda, float64, int64, njit

import gputree
from _support import brute_nearest, brute_radius, require_gpu, tricky_points
from gputree import cuda as gpu

K = 5


@cuda.jit(extensions=[gpu.tree_argument])
def _fused(view, queries, nearest_ids, k_ids, counts, totals):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        point = queries[i]
        _, nearest_ids[i] = gpu.nearest(view, point)
        distances = cuda.local.array(K, float64)
        indices = cuda.local.array(K, int64)
        gpu.nearest_k(view, point, distances, indices)
        for slot in range(K):
            k_ids[i, slot] = indices[slot]
        counts[i] = gpu.radius_count(view, point, -0.3)
        total = 0
        node, previous, depth = 0, -1, 0
        while node >= 0:
            match, node, previous, depth = gpu.radius_next(
                view, point, 0.3, node, previous, depth
            )
            total += max(match, 0)
        totals[i] = total


@cuda.jit
def _build_and_query(source, heap, ids, axes, found):
    block, thread = cuda.blockIdx.x, cuda.threadIdx.x
    n = source.shape[1] - 37 * block
    view = gpu.build_block(
        source[block, :n], heap[block, :n], ids[block, :n], axes[block]
    )
    for row in range(thread, n, cuda.blockDim.x):
        _, found[block, row] = gpu.nearest(view, source[block, row])


@cuda.jit
def _build_large(source, heap, ids, axes, tags, scratch, found):
    view = gpu.build_block_into(source, heap, ids, axes, tags, scratch)
    for row in range(cuda.threadIdx.x, source.shape[0], cuda.blockDim.x):
        _, found[row] = gpu.nearest(view, source[row])


@njit
def _host_device_functions(view, point):
    distances = np.empty(3)
    indices = np.empty(3, dtype=np.int64)
    gpu.nearest_k(view, point, distances, indices, 0.5)
    return (
        gpu.nearest(view, point, np.inf, 1.0),
        indices,
        gpu.radius_count(view, point, 0.3, np.inf),
    )


@require_gpu
class DeviceFunctions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        self.data = tricky_points(rng, 3000, 3, np.float32)
        self.queries = rng.random((200, 3)).astype(np.float32)
        self.tree = gputree.KDTree(self.data)

    def test_fused_kernel_with_tree_argument(self):
        n = len(self.queries)
        outputs = (
            cp.empty(n, np.int64),
            cp.empty((n, K), np.int64),
            cp.empty(n, np.int64),
            cp.empty(n, np.int64),
        )
        _fused[(n + 63) // 64, 64](self.tree, cp.asarray(self.queries), *outputs)
        data, queries = self.data.astype(np.float64), self.queries.astype(np.float64)
        expected_k = brute_nearest(data, queries, K)[1]
        expected_rows = brute_radius(data, queries, 0.3)
        np.testing.assert_array_equal(outputs[0].get(), expected_k[:, 0])
        np.testing.assert_array_equal(outputs[1].get(), expected_k)
        np.testing.assert_array_equal(
            outputs[2].get(), [len(row) for row in expected_rows]
        )
        np.testing.assert_array_equal(
            outputs[3].get(), [row.sum() for row in expected_rows]
        )

    def test_build_block_into_scratch_for_any_size(self):
        source = cp.asarray(
            np.random.default_rng(57).random((5000, 2)), dtype=cp.float32
        )
        heap, ids, axes = (
            cp.empty_like(source),
            cp.empty(5000, cp.int64),
            cp.empty(13, cp.int64),
        )
        tags, scratch = cp.empty(8192, cp.int32), cp.empty(8192, cp.int32)
        found = cp.full(5000, -1, cp.int64)
        _build_large[1, 256](source, heap, ids, axes, tags, scratch, found)
        np.testing.assert_array_equal(found.get(), np.arange(5000))

    def test_device_functions_compile_for_the_cpu(self):
        points, ids, axes = self.tree._engine.host_arrays()
        view = gpu.DeviceView(points, ids, axes)
        (distance, index), indices, count = _host_device_functions(
            view, self.queries[0]
        )
        data, query = self.data.astype(np.float64), self.queries[:1].astype(np.float64)
        self.assertEqual(index, brute_nearest(data, query, 1, p=1.0)[1][0, 0])
        np.testing.assert_array_equal(
            indices, brute_nearest(data, query, 3, bound=0.5)[1][0]
        )
        self.assertEqual(count, len(brute_radius(data, query, 0.3, p=np.inf)[0]))

    def test_build_block_up_to_1024_points(self):
        rng = np.random.default_rng(53)
        # Fewer threads than points are fine; 1,024 threads exceed this kernel's
        # register budget.
        for threads, size in ((128, 300), (256, 1024), (512, 1024), (32, 5)):
            source = cp.asarray(rng.random((4, size, 3)), dtype=cp.float32)
            heap = cp.empty_like(source)
            ids = cp.empty((4, size), cp.int64)
            axes = cp.empty((4, 11), cp.int64)
            found = cp.full((4, size), -1, cp.int64)
            _build_and_query[4, threads](source, heap, ids, axes, found)
            for block in range(4):
                n = max(0, size - 37 * block)
                with self.subTest(threads=threads, size=size, block=block):
                    self.assertEqual(
                        sorted(ids[block, :n].get().tolist()), list(range(n))
                    )
                    np.testing.assert_array_equal(found[block, :n].get(), np.arange(n))


@require_gpu
class DeviceBatches(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(59)
        self.data = rng.random((5000, 6)).astype(np.float32)
        self.queries = cp.asarray(rng.random((300, 6)).astype(np.float32))
        self.tree = gputree.KDTree(cp.asarray(self.data))

    def test_device_query_outputs_and_validation(self):
        distances, indices, counts = gpu.device_query(self.tree, self.queries, k=4)
        out = (
            cp.empty((300, 4), cp.float32),
            cp.empty((300, 4), cp.int64),
            cp.empty(300, cp.int64),
        )
        result = gpu.device_query(self.tree, self.queries, k=4, out=out)
        self.assertTrue(
            all(
                a is b or a.data.ptr == b.data.ptr
                for a, b in zip(result, out, strict=True)
            )
        )
        np.testing.assert_array_equal(out[1].get(), indices.get())
        with self.assertRaisesRegex(ValueError, "C-contiguous"):
            gpu.device_query(
                self.tree, self.queries, k=4, out=(out[0][:, :2],) + out[1:]
            )
        with self.assertRaisesRegex(ValueError, "overlap"):
            alias = self.queries.view(cp.int64).reshape(-1)[:300]
            gpu.device_query(
                self.tree,
                self.queries,
                k=1,
                out=(
                    cp.empty((300, 1), cp.float32),
                    alias.reshape(300, 1),
                    cp.empty(300, cp.int64),
                ),
            )

    def test_device_query_radius_capacity_and_sorting(self):
        reference_offsets, reference_indices = gpu.device_query_radius(
            self.tree, self.queries, 0.4, sort=True
        )
        total = int(reference_offsets[-1].item())
        offsets = cp.empty(301, cp.int64)
        small = cp.full(total - 1, -7, cp.int64)
        result = gpu.device_query_radius(
            self.tree, self.queries, 0.4, offsets=offsets, indices=small
        )
        self.assertIs(result[1], small)
        # The buffer is too small: it stays untouched and the offsets report the size.
        self.assertGreater(int(offsets[-1].item()), small.size)
        self.assertTrue(bool((small == -7).all()))
        np.testing.assert_array_equal(offsets.get(), reference_offsets.get())
        exact = cp.empty(total, cp.int64)
        gpu.device_query_radius(self.tree, self.queries, 0.4, indices=exact, sort=True)
        np.testing.assert_array_equal(exact.get(), reference_indices.get())

    def test_streams_and_construction_stream_lifetime(self):
        expected = gpu.device_query(self.tree, self.queries, k=3)[1].get()
        producer = cp.cuda.Stream(non_blocking=True)
        with producer:
            tree = gputree.KDTree(cp.asarray(self.data))
        del producer
        gc.collect()
        for stream in (
            cp.cuda.Stream(non_blocking=True),
            cuda.stream(),
            cp.cuda.Stream.null,
            cp.cuda.Stream.ptds,
        ):
            with self.subTest(stream=stream):
                indices = gpu.device_query(tree, self.queries, k=3, stream=stream)[1]
                stream.synchronize()
                np.testing.assert_array_equal(cp.asnumpy(indices), expected)
                view = gpu.device_view(tree, stream)
                self.assertEqual(view.points.shape, self.data.shape)

    def test_explain(self):
        self.assertEqual(gpu.explain(self.tree, "nearest", 300, k=4), "leaf")
        self.assertEqual(gpu.explain(self.tree, "nearest", 300, k=100), "heap")
        self.assertEqual(gpu.explain(self.tree, "radius", 10, on_host=True), "host")
        self.assertEqual(gpu.explain(self.tree, "radius", 300, p=1.0), "heap")


if __name__ == "__main__":
    unittest.main()
