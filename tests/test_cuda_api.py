"""Device-resident batches, device functions in user kernels, and streams."""

import gc
import os
import subprocess
import sys
import unittest

import cupy as cp
import numpy as np
from numba import cuda, float64, int64, njit

import gputree
from _support import brute_nearest, brute_radius, require_gpu, tricky_points
from gputree import cuda as gpu
from gputree._device import pointer
from gputree._routing import nearest_route, radius_route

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
        node, previous, row = 0, -1, 0
        while node >= 0:
            match, node, previous, row = gpu.radius_next(
                view, point, 0.3, node, previous, row
            )
            total += max(match, 0)
        totals[i] = total


def _view_arrays(shape, n, dtype=cp.float32):
    """Allocate CuPy arrays for a DeviceView of ``n`` points per leading index."""
    leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
    return (
        cp.empty((*shape, n, 3), dtype),
        cp.empty((*shape, n), cp.int64),
        cp.empty((*shape, 3, 2 * leaves), dtype),
        cp.empty((*shape, 3, 2 * leaves), dtype),
        cp.empty((*shape, buckets), cp.int32),
        cp.empty((*shape, buckets), dtype),
    )


@cuda.jit
def _build_and_query(source, points, ids, lower, upper, axes, values, found):
    block, thread = cuda.blockIdx.x, cuda.threadIdx.x
    n = source.shape[1] - 37 * block
    view = gpu.DeviceView(
        points[block, :n],
        ids[block, :n],
        lower[block],
        upper[block],
        axes[block],
        values[block],
    )
    view = gpu.build_block(source[block, :n], view)
    for row in range(thread, n, cuda.blockDim.x):
        _, found[block, row] = gpu.nearest(view, source[block, row])


@cuda.jit
def _build_large(source, points, ids, lower, upper, axes, values, scratch, found):
    view = gpu.DeviceView(points, ids, lower, upper, axes, values)
    view = gpu.build_block_into(source, view, *scratch)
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
            np.random.default_rng(57).random((5000, 3)), dtype=cp.float32
        )
        scratch = (
            cp.empty((2, 5000), cp.int32),
            cp.empty(5000, cp.int32),
            cp.empty(5000 // 4 + 16, cp.int64),
        )
        found = cp.full(5000, -1, cp.int64)
        _build_large[1, 256](source, *_view_arrays((), 5000), scratch, found)
        np.testing.assert_array_equal(found.get(), np.arange(5000))

    def test_device_functions_compile_for_the_cpu(self):
        view = gpu.DeviceView(*self.tree._engine.host_arrays())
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
            arrays = _view_arrays((4,), size)
            ids = arrays[1]
            found = cp.full((4, size), -1, cp.int64)
            _build_and_query[4, threads](source, *arrays, found)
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
        self.assertIsInstance(indices, cuda.devicearray.DeviceNDArray)
        out = (
            cp.empty((300, 4), cp.float32),
            cp.empty((300, 4), cp.int64),
            cp.empty(300, cp.int64),
        )
        result = gpu.device_query(self.tree, self.queries, k=4, out=out)
        self.assertTrue(
            all(pointer(a) == pointer(b) for a, b in zip(result, out, strict=True))
        )
        np.testing.assert_array_equal(out[1].get(), indices.copy_to_host())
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
        total = int(reference_offsets.copy_to_host()[-1])
        offsets = cp.empty(301, cp.int64)
        small = cp.full(total - 1, -7, cp.int64)
        result = gpu.device_query_radius(
            self.tree, self.queries, 0.4, offsets=offsets, indices=small
        )
        self.assertEqual(pointer(result[1]), pointer(small))
        # The buffer is too small: it stays untouched and the offsets report the size.
        self.assertGreater(int(offsets[-1].item()), small.size)
        self.assertTrue(bool((small == -7).all()))
        np.testing.assert_array_equal(offsets.get(), reference_offsets.copy_to_host())
        exact = cp.empty(total, cp.int64)
        gpu.device_query_radius(self.tree, self.queries, 0.4, indices=exact, sort=True)
        np.testing.assert_array_equal(exact.get(), reference_indices.copy_to_host())

    def test_streams_and_construction_stream_lifetime(self):
        expected = gpu.device_query(self.tree, self.queries, k=3)[1].copy_to_host()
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
                np.testing.assert_array_equal(indices.copy_to_host(), expected)
                view = gpu.device_view(tree, stream)
                self.assertEqual(view.points.shape, self.data.shape)

    def test_explain(self):
        self.assertEqual(gpu.explain(self.tree, "nearest", 300, k=4), "warp")
        self.assertEqual(gpu.explain(self.tree, "nearest", 300, k=100), "thread")
        self.assertEqual(gpu.explain(self.tree, "radius", 10, on_host=True), "host")
        self.assertEqual(gpu.explain(self.tree, "radius", 300, p=1.0), "thread")


NO_CUPY_SCRIPT = """
import sys
sys.modules["cupy"] = None
import numpy as np
import gputree
import gputree.cuda as gpu
rng = np.random.default_rng(0)
data = rng.random((20000, 3)).astype(np.float32)
tree = gputree.KDTree(data)
distances, indices, counts = gpu.device_query(tree, data[:100], k=3)
assert (indices.copy_to_host()[:, 0] == np.arange(100)).all()
offsets, found = gpu.device_query_radius(tree, data[:100], 0.05, sort=True)
assert offsets.copy_to_host()[-1] == found.shape[0]
"""


@require_gpu
class WithoutCupy(unittest.TestCase):
    def test_package_runs_without_cupy(self):
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        result = subprocess.run(
            [sys.executable, "-c", NO_CUPY_SCRIPT],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


class SpatialQueryOrder(unittest.TestCase):
    """Sorting queries by home leaf must not change any result."""

    def test_reordered_radius_matches_plain(self):
        require_gpu(self)
        from gputree import _leaf_search
        from gputree._device import as_stream

        stream = as_stream()

        rng = np.random.default_rng(3)
        data = rng.random((5000, 4)).astype(np.float32)
        queries = rng.random((700, 4)).astype(np.float32)
        tree = gputree.KDTree(data)
        radius = 0.3
        plain = gpu.device_query_radius(tree, cp.asarray(queries), radius)
        plain = [cp.asnumpy(cp.asarray(a)) for a in plain]
        saved = (_leaf_search.ORDER_MIN_POINTS, dict(_leaf_search.ORDER_MIN_QUERIES))
        _leaf_search.ORDER_MIN_POINTS = 1
        _leaf_search.ORDER_MIN_QUERIES.update({False: 1, True: 1})
        try:
            order = _leaf_search._reorder(
                tree._engine.box_tree(), cuda.to_device(queries), stream
            )
            self.assertIsNotNone(order)
            reordered = gpu.device_query_radius(tree, cp.asarray(queries), radius)
        finally:
            _leaf_search.ORDER_MIN_POINTS, orders = saved
            _leaf_search.ORDER_MIN_QUERIES.update(orders)
        for a, b in zip(plain, reordered, strict=True):
            np.testing.assert_array_equal(a, cp.asnumpy(cp.asarray(b)))


class RouteChoice(unittest.TestCase):
    """The automatic route for Euclidean k-NN on the GPU."""

    def test_thread_route_for_large_batches_in_few_dimensions(self):
        cases = (
            (2048, 3, 1, "warp"),
            (1 << 14, 3, 1, "thread"),
            (1 << 14, 6, 1, "thread"),
            (1 << 14, 8, 1, "warp"),
            (1 << 14, 2, 8, "thread"),
            (1 << 14, 3, 16, "warp"),
            (1 << 17, 3, 16, "thread"),
            (1 << 17, 6, 16, "warp"),
            (1 << 20, 6, 16, "thread"),
            (1 << 20, 3, 17, "warp"),
            (1 << 20, 3, 64, "warp"),
        )
        for n_queries, dimensions, k, route in cases:
            with self.subTest(n_queries=n_queries, dimensions=dimensions, k=k):
                found = nearest_route(
                    1 << 20, n_queries, dimensions, k, 2.0, on_host=False
                )
                self.assertEqual(found, route)
        self.assertEqual(radius_route(1 << 20, 1 << 20, 2, 2.0, on_host=False), "warp")


if __name__ == "__main__":
    unittest.main()
