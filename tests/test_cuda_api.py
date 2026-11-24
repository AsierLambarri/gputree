"""Device-resident batches, device functions in user kernels, and streams.

The device functions run the walks of the batched searches, so a kernel must
return exactly what ``device_query(..., walk="stack")`` and
``device_query_radius(..., walk="stack", return_sorted=False)`` return.
"""

import gc
import math
import os
import pickle
import subprocess
import sys
import unittest

import cupy as cp
import numpy as np
from numba import cuda, float32, int32
from numba.core.errors import TypingError

import gputree
from _support import (
    query_points,
    require_gpu,
    search_squared_distances,
    tricky_points,
)
from gputree import _stack_search
from gputree import cuda as gpu
from gputree._box_tree import build_tree_host, leaf_depth, leaf_ranges
from gputree._build import make_box_tree
from gputree._device import as_numba, default_stream, launch_kernel, pointer

K = 5
RADIUS = 0.3
View3 = gpu.DeviceView.for_dimensions(3)


# Kernels ---------------------------------------------------------------------------


@cuda.jit(extensions=[gpu.tree_argument])
def _nearest_kernel(tree, queries, bound, distances, indices):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        distances[i], indices[i] = gpu.nearest(tree, queries[i], bound)


@cuda.jit(extensions=[gpu.tree_argument])
def _nearest_k_kernel(tree, queries, bound, distances, indices, counts):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        counts[i] = gpu.nearest_k(tree, queries[i], distances[i], indices[i], bound)


@cuda.jit(extensions=[gpu.tree_argument])
def _radius_count_kernel(tree, queries, radii, counts):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        counts[i] = gpu.radius_count(tree, queries[i], radii[i])


@cuda.jit(extensions=[gpu.tree_argument])
def _radius_next_kernel(tree, queries, radii, matches, found, calls):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        node, previous, row = 0, -1, 0
        while node >= 0:
            match, node, previous, row = gpu.radius_next(
                tree, queries[i], radii[i], node, previous, row
            )
            calls[i] += 1
            if match >= 0:
                if found[i] < matches.shape[1]:
                    matches[i, found[i]] = match
                found[i] += 1


@cuda.jit(extensions=[gpu.tree_argument])
def _fused(view, queries, nearest_ids, k_ids, counts, totals):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        point = queries[i]
        _, nearest_ids[i] = gpu.nearest(view, point)
        distances = cuda.local.array(K, float32)
        indices = cuda.local.array(K, int32)
        gpu.nearest_k(view, point, distances, indices)
        for slot in range(K):
            k_ids[i, slot] = indices[slot]
        counts[i] = gpu.radius_count(view, point, -RADIUS)
        total = 0
        node, previous, row = 0, -1, 0
        while node >= 0:
            match, node, previous, row = gpu.radius_next(
                view, point, RADIUS, node, previous, row
            )
            total += max(match, 0)
        totals[i] = total


@cuda.jit(extensions=[gpu.tree_argument])
def _empty_outputs_kernel(tree, queries, counts):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        counts[i] = gpu.nearest_k(
            tree,
            queries[i],
            cuda.local.array(K, float32)[:0],
            cuda.local.array(K, int32)[:0],
        )


@cuda.jit
def _states_kernel(view, point, radius, states):
    """Record the ``(index, node, previous, row)`` of every call of one thread."""
    if cuda.grid(1) == 0:
        node, previous, row = 0, -1, 0
        call = 0
        while node >= 0:
            match, node, previous, row = gpu.radius_next(
                view, point, radius, node, previous, row
            )
            states[call, 0] = match
            states[call, 1] = node
            states[call, 2] = previous
            states[call, 3] = row
            call += 1


# Trees built inside kernels. Views are made with the class of their dimension.


def _view_arrays(shape, n, dtype=cp.float32):
    """Allocate CuPy arrays for a DeviceView of ``n`` points per leading index."""
    leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
    return (
        cp.empty((*shape, n, 3), dtype),
        cp.empty((*shape, n), cp.int32),
        cp.empty((*shape, 3, 2 * leaves), dtype),
        cp.empty((*shape, 3, 2 * leaves), dtype),
        cp.empty((*shape, buckets), cp.int32),
        cp.empty((*shape, buckets), dtype),
    )


@cuda.jit
def _build_and_query(
    source, points, ids, lower, upper, axes, values, found, neighbors, counts
):
    block, thread = cuda.blockIdx.x, cuda.threadIdx.x
    n = max(source.shape[1] - 37 * block, 0)
    view = View3(
        points[block, :n],
        ids[block, :n],
        lower[block],
        upper[block],
        axes[block],
        values[block],
    )
    view = gpu.build_block(source[block, :n], view)
    distances = cuda.local.array(K, float32)
    for row in range(thread, n, cuda.blockDim.x):
        point = source[block, row]
        _, found[block, row] = gpu.nearest(view, point)
        gpu.nearest_k(view, point, distances, neighbors[block, row])
        counts[block, row] = gpu.radius_count(view, point, RADIUS)


@cuda.jit
def _build_large(
    source, points, ids, lower, upper, axes, values, scratch, found, counts
):
    view = View3(points, ids, lower, upper, axes, values)
    view = gpu.build_block_into(source, view, *scratch)
    for row in range(cuda.threadIdx.x, source.shape[0], cuda.blockDim.x):
        point = source[row]
        _, found[row] = gpu.nearest(view, point)
        counts[row] = gpu.radius_count(view, point, RADIUS)


# Error cases


@cuda.jit
def _plain_view_kernel(points, ids, lower, upper, axes, values, point, found):
    view = gpu.DeviceView(points, ids, lower, upper, axes, values)
    _, found[0] = gpu.nearest(view, point)


@cuda.jit(extensions=[gpu.tree_argument])
def _int64_indices_kernel(tree, point):
    distances = cuda.local.array(K, float32)
    indices = cuda.local.array(K, np.int64)
    gpu.nearest_k(tree, point, distances, indices)


@cuda.jit(extensions=[gpu.tree_argument])
def _float64_distances_kernel(tree, point):
    distances = cuda.local.array(K, np.float64)
    indices = cuda.local.array(K, int32)
    gpu.nearest_k(tree, point, distances, indices)


# References ------------------------------------------------------------------------


def _unit_ball_radius(n, m, matches):
    """Return the radius of a ball with ``matches`` of ``n`` uniform points."""
    volume = math.pi ** (m / 2) / math.gamma(m / 2 + 1)
    return (matches / (n * volume)) ** (1 / m)


def _host(arrays):
    return tuple(array.copy_to_host() for array in arrays)


def _bits(array):
    """View float32 values as integers, so that comparisons are bitwise."""
    return array.view(np.int32)


class Batch:
    """Queries, radii and the results of the batched stack searches on one tree."""

    def __init__(self, tree, data, queries):
        self.tree = tree
        self.n = len(data)
        self.m = queries.shape[1]
        self.queries = queries
        self.device_queries = cuda.to_device(queries)
        radius = _unit_ball_radius(max(self.n, 1), self.m, 33)
        small = 0.1
        pattern = [0.0, -small, np.nan, radius, small, np.inf, -radius, 1e-6]
        self.radii = np.resize(np.array(pattern, np.float32), len(queries))
        self.device_radii = cuda.to_device(self.radii)

    def nearest(self, k, bound):
        """Return the batched ``(distances, indices, counts)`` of ``k`` neighbors."""
        return _host(
            gpu.device_query(
                self.tree,
                self.device_queries,
                k=k,
                distance_upper_bound=bound,
                walk="stack",
            )
        )

    def heap_nearest_one(self, bound):
        """Return the batched k-NN heap's answer for ``k = 1``.

        ``device_query`` answers ``k = 1`` with the closest-point search, which
        takes the first of several equal distances it meets; the heap, like
        ``nearest_k``, keeps the one with the smallest row.
        """
        engine = self.tree._engine
        stream = engine.use_stream()
        kernel = _stack_search._k_nearest_kernel(
            self.m, np.dtype(np.float32), _stack_search._capacity(1), True, "stack"
        )
        count = len(self.queries)
        outputs = (
            cuda.device_array((count, 1), np.float32),
            cuda.device_array((count, 1), np.int32),
            cuda.device_array(count, np.int32),
        )
        launch_kernel(
            kernel,
            _stack_search._blocks(count),
            _stack_search.THREADS,
            stream,
            *as_numba(self.device_queries),
            *_stack_search._tree_arguments(engine.box_tree()),
            1,
            float(bound),
            _stack_search._no_scratch(),
            *as_numba(*outputs),
        )
        stream.sync()
        return _host(outputs)

    def radius_counts(self):
        return gpu.device_query_length(
            self.tree, self.device_queries, self.radii, walk="stack"
        ).copy_to_host()

    def radius_rows(self):
        """Return the matches of every query in the order of the stack fill."""
        indices, counts, offsets = _host(
            gpu.device_query_radius(
                self.tree,
                self.device_queries,
                self.radii,
                walk="stack",
                return_sorted=False,
            )
        )
        return [indices[offsets[i] : offsets[i + 1]] for i in range(len(counts))]


def _blocks(count, threads=64):
    return (count + threads - 1) // threads


@require_gpu
class DeviceFunctions(unittest.TestCase):
    def check_nearest(self, source, batch, bound):
        count = len(batch.queries)
        distances = cuda.device_array(count, np.float32)
        indices = cuda.device_array(count, np.int32)
        _nearest_kernel[_blocks(count), 64](
            source, batch.device_queries, bound, distances, indices
        )
        expected = batch.nearest(1, bound)
        np.testing.assert_array_equal(
            _bits(distances.copy_to_host()), _bits(expected[0][:, 0])
        )
        np.testing.assert_array_equal(indices.copy_to_host(), expected[1][:, 0])

    def check_nearest_k(self, source, batch, k, bound):
        count = len(batch.queries)
        distances = cuda.device_array((count, k), np.float32)
        indices = cuda.device_array((count, k), np.int32)
        counts = cuda.device_array(count, np.int32)
        _nearest_k_kernel[_blocks(count), 64](
            source, batch.device_queries, bound, distances, indices, counts
        )
        expected = batch.heap_nearest_one(bound) if k == 1 else batch.nearest(k, bound)
        np.testing.assert_array_equal(counts.copy_to_host(), expected[2])
        np.testing.assert_array_equal(
            _bits(distances.copy_to_host()), _bits(expected[0])
        )
        np.testing.assert_array_equal(indices.copy_to_host(), expected[1])

    def check_radii(self, source, batch):
        count = len(batch.queries)
        counts = cuda.device_array(count, np.int32)
        _radius_count_kernel[_blocks(count), 64](
            source, batch.device_queries, batch.device_radii, counts
        )
        np.testing.assert_array_equal(counts.copy_to_host(), batch.radius_counts())
        rows = batch.radius_rows()
        capacity = max(len(row) for row in rows) + 1
        matches = cuda.to_device(np.full((count, capacity), -7, np.int32))
        found = cuda.to_device(np.zeros(count, np.int32))
        calls = cuda.to_device(np.zeros(count, np.int32))
        _radius_next_kernel[_blocks(count), 64](
            source, batch.device_queries, batch.device_radii, matches, found, calls
        )
        found, calls, matches = _host((found, calls, matches))
        np.testing.assert_array_equal(found, [len(row) for row in rows])
        np.testing.assert_array_equal(calls, found + 1)
        for query, row in enumerate(rows):
            np.testing.assert_array_equal(matches[query, : len(row)], row)
            self.assertEqual(matches[query, len(row)], -7)

    def check_tree(self, data, queries, ks=(1, 5, 33, 100), bounds=(np.inf, 0.0, 0.25)):
        """Compare every device function on one tree, passed in both ways."""
        tree = gputree.KDTree(data)
        batch = Batch(tree, data, queries)
        for source in (tree, gpu.device_view(tree)):
            for bound in bounds:
                with self.subTest(function="nearest", bound=bound):
                    self.check_nearest(source, batch, bound)
                for k in ks:
                    with self.subTest(function="nearest_k", k=k, bound=bound):
                        self.check_nearest_k(source, batch, k, bound)
            with self.subTest(function="radius"):
                self.check_radii(source, batch)

    def test_every_function_matches_the_batched_search(self):
        rng = np.random.default_rng(47)
        for m in (1, 2, 3, 4, 5, 8):
            for n in (1, 7, 8, 9, 100, 3000):
                with self.subTest(m=m, n=n):
                    data = tricky_points(rng, n, m, np.float32)
                    self.check_tree(data, query_points(rng, data, 24))

    def test_empty_tree(self):
        rng = np.random.default_rng(3)
        data = np.empty((0, 3), np.float32)
        self.check_tree(data, rng.random((8, 3)).astype(np.float32), ks=(1, 5))

    def test_equal_points_and_a_bound_at_a_distance(self):
        data = np.repeat(np.array([[0.25, 0.5, 0.75]], np.float32), 40, axis=0)
        data = np.concatenate([data, data + 0.5])
        queries = np.concatenate([data[:3], data[-2:] - 0.125])
        self.check_tree(data, queries, bounds=(np.inf, 0.0, 0.25, 0.875))

    def test_nearest_k_with_no_slots_or_unequal_outputs(self):
        rng = np.random.default_rng(5)
        data = tricky_points(rng, 200, 3, np.float32)
        queries = query_points(rng, data, 6)
        tree = gputree.KDTree(data)
        batch = Batch(tree, data, queries)
        count = len(queries)
        counts = cuda.to_device(np.full(count, -1, np.int32))
        _empty_outputs_kernel[1, 64](tree, batch.device_queries, counts)
        np.testing.assert_array_equal(counts.copy_to_host(), 0)
        # The shorter of two outputs sets k; the rest of the longer one is left alone.
        wide = cuda.to_device(np.full((count, 9), -1, np.float32))
        narrow = cuda.to_device(np.full((count, 4), -9, np.int32))
        _nearest_k_kernel[1, 64](
            tree, batch.device_queries, np.inf, wide, narrow, counts
        )
        expected = batch.nearest(4, np.inf)
        np.testing.assert_array_equal(counts.copy_to_host(), expected[2])
        np.testing.assert_array_equal(narrow.copy_to_host(), expected[1])
        np.testing.assert_array_equal(
            _bits(wide.copy_to_host()[:, :4]), _bits(expected[0])
        )
        np.testing.assert_array_equal(wide.copy_to_host()[:, 4:], -1)

    def test_nan_bound_and_nan_radius_match_nothing(self):
        rng = np.random.default_rng(7)
        data = tricky_points(rng, 300, 3, np.float32)
        tree = gputree.KDTree(data)
        queries = cuda.to_device(query_points(rng, data, 6))
        count = len(queries)
        distances = cuda.device_array((count, K), np.float32)
        indices = cuda.device_array((count, K), np.int32)
        counts = cuda.device_array(count, np.int32)
        _nearest_k_kernel[1, 64](tree, queries, np.nan, distances, indices, counts)
        np.testing.assert_array_equal(counts.copy_to_host(), 0)
        np.testing.assert_array_equal(distances.copy_to_host(), np.inf)
        np.testing.assert_array_equal(indices.copy_to_host(), -1)
        nearest_distances = cuda.device_array(count, np.float32)
        nearest_indices = cuda.device_array(count, np.int32)
        _nearest_kernel[1, 64](
            tree, queries, np.nan, nearest_distances, nearest_indices
        )
        np.testing.assert_array_equal(nearest_distances.copy_to_host(), np.inf)
        np.testing.assert_array_equal(nearest_indices.copy_to_host(), -1)

    def test_counts_agree_with_brute_force(self):
        rng = np.random.default_rng(9)
        data = tricky_points(rng, 2000, 3, np.float32)
        queries = query_points(rng, data, 20)
        tree = gputree.KDTree(data)
        count = len(queries)
        radii = np.full(count, RADIUS, np.float32)
        counts = cuda.device_array(count, np.int32)
        _radius_count_kernel[_blocks(count), 64](
            tree, cuda.to_device(queries), radii, counts
        )
        table = search_squared_distances(data, queries)
        np.testing.assert_array_equal(
            counts.copy_to_host(), (table <= np.float32(RADIUS) ** 2).sum(axis=1)
        )
        distances = cuda.device_array(count, np.float32)
        indices = cuda.device_array(count, np.int32)
        _nearest_kernel[_blocks(count), 64](
            tree, cuda.to_device(queries), np.inf, distances, indices
        )
        np.testing.assert_array_equal(distances.copy_to_host(), table.min(axis=1))

    def test_fused_kernel_with_tree_argument(self):
        rng = np.random.default_rng(11)
        data = tricky_points(rng, 3000, 3, np.float32)
        queries = rng.random((200, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        n = len(queries)
        outputs = (
            cp.empty(n, np.int32),
            cp.empty((n, K), np.int32),
            cp.empty(n, np.int32),
            cp.empty(n, np.int64),
        )
        _fused[_blocks(n), 64](tree, cp.asarray(queries), *outputs)
        _, indices, _ = _host(gpu.device_query(tree, queries, k=K, walk="stack"))
        rows = gpu.device_query_radius(tree, queries, RADIUS, walk="stack")
        matches, counts, offsets = _host(rows)
        np.testing.assert_array_equal(outputs[0].get(), indices[:, 0])
        np.testing.assert_array_equal(outputs[1].get(), indices)
        np.testing.assert_array_equal(outputs[2].get(), counts)
        np.testing.assert_array_equal(
            outputs[3].get(),
            [matches[offsets[i] : offsets[i + 1]].sum() for i in range(n)],
        )

    def test_radius_next_states_in_a_single_bucket(self):
        # Fewer than 8 points make the root a bucket, whose parent is node 0.
        data = np.array([[0.1], [0.2], [0.3], [0.9], [0.5]], np.float32)
        tree = gputree.KDTree(data)
        order = tree.idx
        view = gpu.device_view(tree)
        for center, radius in ((0.2, 0.15), (0.9, 0.5), (0.0, 0.01)):
            with self.subTest(center=center):
                states = cuda.to_device(np.full((8, 4), -5, np.int32))
                point = cuda.to_device(np.array([center], np.float32))
                _states_kernel[1, 1](view, point, radius, states)
                # The state after a match is (parent, bucket, next row), with
                # next row 0 after the bucket's last row.
                rows = [
                    row
                    for row in range(len(order))
                    if abs(data[order[row], 0] - center) <= radius
                ]
                expected = [
                    [order[row], 0, 1, row + 1 if row + 1 < len(order) else 0]
                    for row in rows
                ] + [[-1, -1, -1, 0]]
                got = states.copy_to_host()
                self.assertEqual(got[: len(expected)].tolist(), expected)
                self.assertTrue((got[len(expected) :] == -5).all())

    def test_float64_views_are_ranked_in_float32(self):
        rng = np.random.default_rng(13)
        data = tricky_points(rng, 700, 3, np.float64)
        queries = query_points(rng, data, 30)
        arrays = build_tree_host(data)
        view = gpu.DeviceView(*(cuda.to_device(array) for array in arrays))
        self.assertIs(type(view), gpu.DeviceView.for_dimensions(3))
        count = len(queries)
        device_queries = cuda.to_device(queries)
        # The batched reference for float64 trees: the stack search on a box tree.
        ranges = leaf_ranges(len(data), leaf_depth(len(data)))
        index = make_box_tree(*(cuda.to_device(array) for array in (*arrays, ranges)))
        stream = default_stream()
        expected = (
            cuda.device_array((count, K), np.float32),
            cuda.device_array((count, K), np.int32),
            cuda.device_array(count, np.int32),
        )
        _stack_search.nearest(
            index, device_queries, K, np.inf, *expected, stream, walk="stack"
        )
        stream.sync()
        distances = cuda.device_array((count, K), np.float32)
        indices = cuda.device_array((count, K), np.int32)
        counts = cuda.device_array(count, np.int32)
        _nearest_k_kernel[_blocks(count), 64](
            view, device_queries, np.inf, distances, indices, counts
        )
        expected = _host(expected)
        np.testing.assert_array_equal(counts.copy_to_host(), expected[2])
        np.testing.assert_array_equal(
            _bits(distances.copy_to_host()), _bits(expected[0])
        )
        np.testing.assert_array_equal(indices.copy_to_host(), expected[1])

    def test_query_points_may_have_any_real_dtype_and_extra_coordinates(self):
        rng = np.random.default_rng(15)
        data = tricky_points(rng, 500, 3, np.float32)
        tree = gputree.KDTree(data)
        queries = query_points(rng, data, 10)
        expected = _host(gpu.device_query(tree, queries, k=K, walk="stack"))
        wide = np.concatenate([queries, np.zeros((len(queries), 2), np.float32)], 1)
        for rows in (wide.astype(np.float64), wide):
            count = len(rows)
            distances = cuda.device_array((count, K), np.float32)
            indices = cuda.device_array((count, K), np.int32)
            counts = cuda.device_array(count, np.int32)
            _nearest_k_kernel[1, 64](
                tree, cuda.to_device(rows), np.inf, distances, indices, counts
            )
            np.testing.assert_array_equal(indices.copy_to_host(), expected[1])
            np.testing.assert_array_equal(
                _bits(distances.copy_to_host()), _bits(expected[0])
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
        found = cp.full(5000, -1, cp.int32)
        counts = cp.empty(5000, cp.int32)
        _build_large[1, 256](source, *_view_arrays((), 5000), scratch, found, counts)
        np.testing.assert_array_equal(found.get(), np.arange(5000))
        self.check_built_counts(source, counts)

    def test_build_block_up_to_1024_points(self):
        rng = np.random.default_rng(53)
        # Fewer threads than points are fine; 1,024 threads exceed this kernel's
        # register budget.
        for threads, size in ((128, 300), (256, 1024), (512, 1024), (32, 5)):
            source = cp.asarray(rng.random((4, size, 3)), dtype=cp.float32)
            arrays = _view_arrays((4,), size)
            ids = arrays[1]
            found = cp.full((4, size), -1, cp.int32)
            neighbors = cp.empty((4, size, K), cp.int32)
            counts = cp.empty((4, size), cp.int32)
            _build_and_query[4, threads](source, *arrays, found, neighbors, counts)
            for block in range(4):
                n = max(0, size - 37 * block)
                with self.subTest(threads=threads, size=size, block=block):
                    self.assertEqual(
                        sorted(ids[block, :n].get().tolist()), list(range(n))
                    )
                    np.testing.assert_array_equal(found[block, :n].get(), np.arange(n))
                    if n:
                        self.check_built_tree(source[block, :n], neighbors[block, :n])
                        self.check_built_counts(source[block, :n], counts[block, :n])

    def check_built_tree(self, source, neighbors):
        """Compare neighbors found in a tree built in a kernel with the batched ones."""
        tree = gputree.KDTree(source)
        _, expected, _ = _host(gpu.device_query(tree, source, k=K, walk="stack"))
        np.testing.assert_array_equal(neighbors.get(), expected)

    def check_built_counts(self, source, counts):
        tree = gputree.KDTree(source)
        expected = gpu.device_query_length(tree, source, RADIUS, walk="stack")
        np.testing.assert_array_equal(counts.get(), expected.copy_to_host())


@require_gpu
class DeviceFunctionErrors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.data = tricky_points(rng, 300, 3, np.float32)
        self.tree = gputree.KDTree(self.data)
        self.point = cuda.to_device(self.data[0])

    def test_device_functions_cannot_be_called_from_python(self):
        view = gpu.device_view(self.tree)
        point = self.data[0]
        calls = (
            lambda: gpu.nearest(view, point),
            lambda: gpu.nearest_k(
                view, point, np.empty(K, np.float32), np.empty(K, np.int32)
            ),
            lambda: gpu.radius_count(view, point, 0.1),
            lambda: gpu.radius_next(view, point, 0.1),
        )
        for call in calls:
            with self.assertRaisesRegex(TypeError, "device function"):
                call()

    def test_a_view_made_in_a_kernel_needs_its_dimension(self):
        arrays = [cuda.to_device(array) for array in self.tree._engine.host_arrays()]
        found = cuda.device_array(1, np.int32)
        with self.assertRaisesRegex(TypingError, "for_dimensions"):
            _plain_view_kernel[1, 1](*arrays, self.point, found)

    def test_nearest_k_outputs_must_be_float32_and_int32(self):
        with self.assertRaisesRegex(TypingError, "indices must be"):
            _int64_indices_kernel[1, 1](self.tree, self.point)
        with self.assertRaisesRegex(TypingError, "distances must be"):
            _float64_distances_kernel[1, 1](self.tree, self.point)

    def test_views_of_the_wrong_width_are_rejected_on_the_host(self):
        arrays = self.tree._engine.host_arrays()
        with self.assertRaisesRegex(ValueError, "2 columns"):
            View3(arrays[0][:, :2], *arrays[1:])

    def test_views_carry_the_dimension_of_their_points(self):
        arrays = self.tree._engine.host_arrays()
        view = gpu.DeviceView(*arrays)
        self.assertIs(type(view), View3)
        self.assertIsNone(gpu.DeviceView.dimensions)
        self.assertEqual(view.dimensions, 3)
        self.assertIs(type(gpu.device_view(self.tree)), View3)
        self.assertIs(type(view._replace(indices=arrays[1])), View3)
        self.assertIs(type(gpu.DeviceView._make(arrays)), View3)
        self.assertTrue(repr(view).startswith("DeviceView(points="))
        self.assertIs(pickle.loads(pickle.dumps(View3)), View3)
        self.assertIsInstance(view, gpu.DeviceView)
        with self.assertRaises(ValueError):
            gpu.DeviceView.for_dimensions(0)


# Device batches --------------------------------------------------------------------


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
            cp.empty((300, 4), cp.int32),
            cp.empty(300, cp.int32),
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
            alias = self.queries.view(cp.int32).reshape(-1)[:300]
            gpu.device_query(
                self.tree,
                self.queries,
                k=1,
                out=(
                    cp.empty((300, 1), cp.float32),
                    alias.reshape(300, 1),
                    cp.empty(300, cp.int32),
                ),
            )

    def test_device_query_radius_capacity_and_sorting(self):
        reference_indices, _, reference_offsets = gpu.device_query_radius(
            self.tree, self.queries, 0.4, return_sorted=True
        )
        total = int(reference_offsets.copy_to_host()[-1])
        offsets = cp.empty(301, cp.int32)
        small = cp.full(total - 1, -7, cp.int32)
        result = gpu.device_query_radius(
            self.tree, self.queries, 0.4, offsets=offsets, indices=small
        )
        self.assertEqual(pointer(result[0]), pointer(small))
        # The buffer is too small: it stays untouched and the offsets report the size.
        self.assertGreater(int(offsets[-1].item()), small.size)
        self.assertTrue(bool((small == -7).all()))
        np.testing.assert_array_equal(offsets.get(), reference_offsets.copy_to_host())
        exact = cp.empty(total, cp.int32)
        gpu.device_query_radius(
            self.tree, self.queries, 0.4, indices=exact, return_sorted=True
        )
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
found, counts, offsets = gpu.device_query_radius(
    tree, data[:100], 0.05, return_sorted=True
)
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


if __name__ == "__main__":
    unittest.main()
