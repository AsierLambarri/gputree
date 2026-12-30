"""Device functions in ``@cuda.jit`` kernels: searches, views and in-kernel builds."""

import pickle
import unittest
from functools import cache

import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.errors import TypingError
from numba_cuda_mlir.types import float32, int32

import gputree
from _support import brute_radius, check_neighbors, require_gpu, tricky_points
from gputree import cuda as gpu

View3 = gpu.DeviceView.for_dimensions(3)


@cache
def search_kernel(k):
    """Return a kernel that runs every device function for every query."""

    @cuda.jit(extensions=[gpu.tree_argument])
    def kernel(tree, queries, bound, r, offsets, nearest, knn, counts, matches, ends):
        q = cuda.grid(1)
        if q >= queries.shape[0]:
            return
        point = queries[q]
        nearest[0][q], nearest[1][q] = gpu.nearest(tree, point, bound)
        distances = cuda.local.array(k, float32)
        indices = cuda.local.array(k, int32)
        knn[2][q] = gpu.nearest_k(tree, point, distances, indices, bound)
        for slot in range(k):
            knn[0][q, slot] = distances[slot]
            knn[1][q, slot] = indices[slot]
        counts[q] = gpu.radius_count(tree, point, r)
        position = offsets[q]
        node, previous, row = 0, -1, 0
        while node >= 0:
            match, node, previous, row = gpu.radius_next(
                tree, point, r, node, previous, row
            )
            if match >= 0:
                if position < matches.shape[0]:
                    matches[position] = match
                position += 1
        ends[q] = position

    return kernel


def run_searches(tree, queries, k, bound, r, offsets, total):
    """Launch :func:`search_kernel` and return its results on the host."""
    n = len(queries)
    nearest = (cuda.device_array(n, np.float32), cuda.device_array(n, np.int32))
    knn = (
        cuda.device_array((n, k), np.float32),
        cuda.device_array((n, k), np.int32),
        cuda.device_array(n, np.int32),
    )
    counts = cuda.device_array(n, np.int32)
    ends = cuda.device_array(n, np.int64)
    matches = cuda.to_device(np.full(max(total, 1), -7, np.int32))
    search_kernel(k)[(n + 63) // 64, 64](
        tree,
        cuda.to_device(queries),
        bound,
        r,
        offsets,
        nearest,
        knn,
        counts,
        matches,
        ends,
    )
    return (
        get(nearest),
        get(knn),
        counts.copy_to_host(),
        matches.copy_to_host()[:total],
        ends.copy_to_host(),
    )


def get(arrays):
    """Return device arrays as NumPy arrays."""
    return tuple(array.copy_to_host() for array in arrays)


@cuda.jit(max_registers=128)
def build_and_search(
    sources, sizes, points, ids, lower, upper, axes, values, knn, counts
):
    """Block b builds a tree of its first sizes[b] sources and searches it."""
    block = cuda.blockIdx.x
    n = sizes[block]
    view = View3(
        points[block, :n],
        ids[block, :n],
        lower[block],
        upper[block],
        axes[block],
        values[block],
    )
    tree = gpu.build_block(sources[block, :n], view)
    distances = cuda.local.array(4, float32)
    indices = cuda.local.array(4, int32)
    for row in range(cuda.threadIdx.x, n, cuda.blockDim.x):
        gpu.nearest_k(tree, sources[block, row], distances, indices)
        for slot in range(4):
            knn[0][block, row, slot] = distances[slot]
            knn[1][block, row, slot] = indices[slot]
        counts[block, row] = gpu.radius_count(tree, sources[block, row], 0.1)


@cuda.jit
def build_large_and_search(
    sources, points, ids, lower, upper, axes, values, scratch, counts
):
    """One block builds a tree of any size in global scratch memory and searches it."""
    view = View3(points, ids, lower, upper, axes, values)
    tree = gpu.build_block_into(sources, view, *scratch)
    for row in range(cuda.threadIdx.x, sources.shape[0], cuda.blockDim.x):
        counts[row] = gpu.radius_count(tree, sources[row], 0.05)


@cuda.jit
def plain_view_kernel(points, ids, lower, upper, axes, values, out):
    view = gpu.DeviceView(points, ids, lower, upper, axes, values)
    out[0] = gpu.radius_count(view, points[0], 0.1)


def view_arrays(shape, n):
    """Allocate the arrays of a 3D ``DeviceView`` of ``n`` points per leading index."""
    leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
    return (
        cuda.device_array((*shape, n, 3), np.float32),
        cuda.device_array((*shape, n), np.int32),
        cuda.device_array((*shape, 3, 2 * leaves), np.float32),
        cuda.device_array((*shape, 3, 2 * leaves), np.float32),
        cuda.device_array((*shape, buckets), np.int32),
        cuda.device_array((*shape, buckets), np.float32),
    )


@require_gpu
class Kernels(unittest.TestCase):
    def check_against_batched(self, tree, view, data, queries, k, bound, r):
        """The device functions must return exactly what the batched stack walk does."""
        # The batched calls reject a NaN bound; in a kernel it finds no
        # neighbor. A NaN radius matches nothing in both.
        device_queries = cuda.to_device(queries)
        if np.isnan(r):
            want_matches = np.empty(0, np.int32)
            offsets = cuda.to_device(np.zeros(len(queries) + 1, np.int64))
        else:
            indices, _, offsets = gpu.device_query_radius(
                tree, device_queries, r, walk="stack"
            )
            want_matches = indices.copy_to_host()
        nearest, knn, counts, matches, ends = run_searches(
            view, queries, k, bound, r, offsets, len(want_matches)
        )
        if np.isnan(bound):
            np.testing.assert_array_equal(nearest[0], np.inf)
            np.testing.assert_array_equal(nearest[1], -1)
            np.testing.assert_array_equal(knn[1], -1)
            np.testing.assert_array_equal(knn[2], 0)
        else:
            closest = gpu.device_query(
                tree, device_queries, 1, distance_upper_bound=bound, walk="stack"
            )
            np.testing.assert_array_equal(nearest[0], closest[0].copy_to_host()[:, 0])
            np.testing.assert_array_equal(nearest[1], closest[1].copy_to_host()[:, 0])
            batched = gpu.device_query(
                tree, device_queries, k, distance_upper_bound=bound, walk="stack"
            )
            for got, want in zip(knn, batched, strict=True):
                np.testing.assert_array_equal(got, want.copy_to_host())
            check_neighbors(self, data, queries, knn, k, bound)
        if np.isnan(r):
            np.testing.assert_array_equal(counts, 0)
        else:
            np.testing.assert_array_equal(
                counts,
                gpu.device_query_length(
                    tree, device_queries, r, walk="stack"
                ).copy_to_host(),
            )
        np.testing.assert_array_equal(ends, offsets.copy_to_host()[1:])
        np.testing.assert_array_equal(matches, want_matches)

    def test_kernels(self):
        """``nearest``, ``nearest_k``, ``radius_count`` and ``radius_next`` in kernels.

        They return bit for bit what the batched calls return with
        ``walk="stack"`` (``radius_next`` in the order of an unsorted
        ``device_query_radius``), for trees passed with ``tree_argument`` or
        ``device_view``, in 1 to 8 dimensions, with duplicates, odd sizes,
        finite, zero, negative and NaN bounds and radii. Trees built inside a
        kernel with ``build_block`` and ``build_block_into`` find the oracle's
        neighbors. Misuse fails clearly.
        """
        rng = np.random.default_rng(71)
        for m in (1, 2, 3, 4, 5, 8):
            for n in (1, 7, 8, 9, 100, 3000):
                data = tricky_points(rng, n, m)
                queries = np.concatenate([rng.random((40, m)), data[:10]]).astype(
                    np.float32
                )
                tree = gputree.KDTree(data)
                radius = 0.3 if m < 5 else 0.6
                cases = [(5, np.inf, radius), (5, 0.2, 0.0)]
                if m == 3:
                    cases += [
                        (1, np.inf, radius),
                        (33, np.inf, -radius),
                        (5, -np.inf, radius),
                        (5, np.nan, radius),
                        (5, 0.3, np.nan),
                    ]
                for k, bound, r in cases:
                    for name, view in (("tree", tree), ("view", gpu.device_view(tree))):
                        with self.subTest(m=m, n=n, k=k, bound=bound, r=r, passed=name):
                            self.check_against_batched(
                                tree, view, data, queries, k, bound, r
                            )
        self.check_empty_view()
        self.check_zero_k()
        self.check_in_kernel_builds(rng)
        self.check_misuse()

    def test_radius_fill(self):
        """``radius_fill`` matches batched stack radius, including overflow & edges."""

        @cuda.jit(extensions=[gpu.tree_argument])
        def fill_kernel(
            tree,
            queries,
            r,
            idx_only,
            cnt_only,
            idx_both,
            dist_both,
            cnt_both,
            idx_short,
            dist_short,
            cnt_short,
        ):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                pt = queries[q]
                cnt_only[q] = gpu.radius_fill(tree, pt, r, idx_only[q])
                cnt_both[q] = gpu.radius_fill(tree, pt, r, idx_both[q], dist_both[q])
                cnt_short[q] = gpu.radius_fill(tree, pt, r, idx_short[q], dist_short[q])

        @cuda.jit(extensions=[gpu.tree_argument])
        def fill_local_and_zero_kernel(tree, queries, r, out_idx, out_d2, out_cnt, z):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                pt = queries[q]
                loc_i = cuda.local.array(4, int32)
                loc_d = cuda.local.array(3, float32)
                for s in range(4):
                    loc_i[s] = int32(-9)
                for s in range(3):
                    loc_d[s] = float32(-1.0)
                c = gpu.radius_fill(tree, pt, r, loc_i, loc_d)
                out_cnt[q] = c
                for s in range(4):
                    out_idx[q, s] = loc_i[s]
                for s in range(3):
                    out_d2[q, s] = loc_d[s]
                z[q] = gpu.radius_fill(tree, pt, r, loc_i[:0], None)

        rng = np.random.default_rng(73)
        for m in (1, 3, 6):
            data = tricky_points(rng, 400, m)
            queries = np.concatenate([rng.random((32, m)), data[:8]]).astype(np.float32)
            tree = gputree.KDTree(data)
            dq = cuda.to_device(queries)
            radius = 0.25 if m <= 3 else 0.7
            for r in (radius, -radius, 0.0, np.nan):
                if np.isnan(r):
                    want_cnt = np.zeros(len(queries), np.int32)
                    want_off = np.zeros(len(queries) + 1, np.int64)
                    want_idx = np.empty(0, np.int32)
                    want_d2 = np.empty(0, np.float32)
                else:
                    d_d2, d_idx, d_cnt, d_off = gpu.device_query_radius(
                        tree, dq, r, walk="stack", return_distance=True
                    )
                    want_d2 = d_d2.copy_to_host()
                    want_idx = d_idx.copy_to_host()
                    want_cnt = d_cnt.copy_to_host()
                    want_off = d_off.copy_to_host()
                cap_full = int(want_cnt.max()) + 2
                cap_short = 3
                for name, target in (("tree", tree), ("view", gpu.device_view(tree))):
                    with self.subTest(m=m, r=r, passed=name):
                        idx_only = cuda.to_device(
                            np.full((len(queries), cap_full), -7, np.int32)
                        )
                        cnt_only = cuda.device_array(len(queries), np.int32)
                        idx_both = cuda.to_device(
                            np.full((len(queries), cap_full), -7, np.int32)
                        )
                        dist_both = cuda.to_device(
                            np.full((len(queries), cap_full), -1.0, np.float32)
                        )
                        cnt_both = cuda.device_array(len(queries), np.int32)
                        idx_short = cuda.to_device(
                            np.full((len(queries), cap_short), -7, np.int32)
                        )
                        dist_short = cuda.to_device(
                            np.full((len(queries), cap_short), -1.0, np.float32)
                        )
                        cnt_short = cuda.device_array(len(queries), np.int32)
                        fill_kernel[(len(queries) + 31) // 32, 32](
                            target,
                            dq,
                            r,
                            idx_only,
                            cnt_only,
                            idx_both,
                            dist_both,
                            cnt_both,
                            idx_short,
                            dist_short,
                            cnt_short,
                        )
                        h_cnt_only = cnt_only.copy_to_host()
                        h_cnt_both = cnt_both.copy_to_host()
                        h_cnt_short = cnt_short.copy_to_host()
                        np.testing.assert_array_equal(h_cnt_only, want_cnt)
                        np.testing.assert_array_equal(h_cnt_both, want_cnt)
                        np.testing.assert_array_equal(h_cnt_short, want_cnt)
                        h_idx_only = idx_only.copy_to_host()
                        h_idx_both = idx_both.copy_to_host()
                        h_dist_both = dist_both.copy_to_host()
                        h_idx_short = idx_short.copy_to_host()
                        h_dist_short = dist_short.copy_to_host()
                        for q in range(len(queries)):
                            s, e = int(want_off[q]), int(want_off[q + 1])
                            c = e - s
                            np.testing.assert_array_equal(
                                h_idx_only[q, :c], want_idx[s:e]
                            )
                            np.testing.assert_array_equal(h_idx_only[q, c:], -7)
                            np.testing.assert_array_equal(
                                h_idx_both[q, :c], want_idx[s:e]
                            )
                            np.testing.assert_array_equal(
                                h_dist_both[q, :c], want_d2[s:e]
                            )
                            np.testing.assert_array_equal(h_idx_both[q, c:], -7)
                            np.testing.assert_array_equal(h_dist_both[q, c:], -1.0)
                            written = min(c, cap_short)
                            np.testing.assert_array_equal(
                                h_idx_short[q, :written], want_idx[s : s + written]
                            )
                            np.testing.assert_array_equal(
                                h_dist_short[q, :written], want_d2[s : s + written]
                            )
                            np.testing.assert_array_equal(h_idx_short[q, written:], -7)
                            np.testing.assert_array_equal(
                                h_dist_short[q, written:], -1.0
                            )

            # Local-array mismatched lengths (cap = min(4, 3) = 3) and cap = 0
            # with explicit distances=None.
            out_idx = cuda.device_array((len(queries), 4), np.int32)
            out_d2 = cuda.device_array((len(queries), 3), np.float32)
            out_cnt = cuda.device_array(len(queries), np.int32)
            z_cnt = cuda.device_array(len(queries), np.int32)
            fill_local_and_zero_kernel[(len(queries) + 31) // 32, 32](
                tree, dq, radius, out_idx, out_d2, out_cnt, z_cnt
            )
            d_d2, d_idx, d_cnt, d_off = gpu.device_query_radius(
                tree, dq, radius, walk="stack", return_distance=True
            )
            want_d2 = d_d2.copy_to_host()
            want_idx = d_idx.copy_to_host()
            want_cnt = d_cnt.copy_to_host()
            want_off = d_off.copy_to_host()
            np.testing.assert_array_equal(out_cnt.copy_to_host(), want_cnt)
            np.testing.assert_array_equal(z_cnt.copy_to_host(), want_cnt)
            h_oi = out_idx.copy_to_host()
            h_od = out_d2.copy_to_host()
            for q in range(len(queries)):
                s, e = int(want_off[q]), int(want_off[q + 1])
                written = min(e - s, 3)
                np.testing.assert_array_equal(
                    h_oi[q, :written], want_idx[s : s + written]
                )
                np.testing.assert_array_equal(h_oi[q, written:], -9)
                np.testing.assert_array_equal(
                    h_od[q, :written], want_d2[s : s + written]
                )
                np.testing.assert_array_equal(h_od[q, written:], -1.0)

        # Empty view returns 0 and leaves outputs untouched.
        empty = gpu.DeviceView(*view_arrays((), 0))
        q_empty = cuda.to_device(np.zeros((4, 3), np.float32))
        e_idx = cuda.to_device(np.full((4, 2), -7, np.int32))
        e_d2 = cuda.to_device(np.full((4, 2), -1.0, np.float32))
        e_cnt = cuda.device_array(4, np.int32)
        e_cnt2 = cuda.device_array(4, np.int32)
        e_cnt3 = cuda.device_array(4, np.int32)
        fill_kernel[1, 32](
            empty, q_empty, 1.0, e_idx, e_cnt, e_idx, e_d2, e_cnt2, e_idx, e_d2, e_cnt3
        )
        np.testing.assert_array_equal(e_cnt.copy_to_host(), 0)
        np.testing.assert_array_equal(e_cnt2.copy_to_host(), 0)
        np.testing.assert_array_equal(e_idx.copy_to_host(), -7)
        np.testing.assert_array_equal(e_d2.copy_to_host(), -1.0)

    def test_radius_next_return_distance(self):
        """``radius_next(..., return_distance=True)`` yields exact squared distances."""

        @cuda.jit(extensions=[gpu.tree_argument])
        def stream_dist_kernel(
            tree, queries, r, offsets, out_idx, out_d2, ends, done_d2, done_idx
        ):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                pt = queries[q]
                pos = offsets[q]
                node, previous, row = int32(0), int32(-1), int32(0)
                last_d2 = float32(0.0)
                last_idx = int32(0)
                while node >= 0:
                    d2, match, node, previous, row = gpu.radius_next(
                        tree, pt, r, node, previous, row, return_distance=True
                    )
                    last_d2 = d2
                    last_idx = match
                    if match >= 0:
                        if pos < out_idx.shape[0]:
                            out_idx[pos] = match
                            out_d2[pos] = d2
                        pos += 1
                ends[q] = pos
                done_d2[q] = last_d2
                done_idx[q] = last_idx

        rng = np.random.default_rng(79)
        for m in (2, 3, 5):
            data = tricky_points(rng, 350, m)
            queries = np.concatenate([rng.random((30, m)), data[:8]]).astype(np.float32)
            tree = gputree.KDTree(data)
            dq = cuda.to_device(queries)
            radius = 0.25 if m <= 3 else 0.55
            for r in (radius, -radius, 0.0, np.nan):
                with self.subTest(m=m, r=r):
                    if np.isnan(r):
                        want_d2 = np.empty(0, np.float32)
                        want_idx = np.empty(0, np.int32)
                        d_off = cuda.to_device(np.zeros(len(queries) + 1, np.int64))
                    else:
                        d_d2, d_idx, _, d_off = gpu.device_query_radius(
                            tree, dq, r, walk="stack", return_distance=True
                        )
                        want_d2 = d_d2.copy_to_host()
                        want_idx = d_idx.copy_to_host()
                    total = len(want_idx)
                    out_idx = cuda.to_device(np.full(max(total, 1), -7, np.int32))
                    out_d2 = cuda.to_device(np.full(max(total, 1), -1.0, np.float32))
                    ends = cuda.device_array(len(queries), np.int64)
                    done_d2 = cuda.device_array(len(queries), np.float32)
                    done_idx = cuda.device_array(len(queries), np.int32)
                    stream_dist_kernel[(len(queries) + 31) // 32, 32](
                        tree, dq, r, d_off, out_idx, out_d2, ends, done_d2, done_idx
                    )
                    np.testing.assert_array_equal(
                        ends.copy_to_host(), d_off.copy_to_host()[1:]
                    )
                    np.testing.assert_array_equal(
                        out_idx.copy_to_host()[:total], want_idx
                    )
                    np.testing.assert_array_equal(
                        out_d2.copy_to_host()[:total], want_d2
                    )
                    np.testing.assert_array_equal(done_d2.copy_to_host(), np.inf)
                    np.testing.assert_array_equal(done_idx.copy_to_host(), -1)

        # Empty view terminates immediately with (inf, -1, -1, -1, 0).
        empty = gpu.DeviceView(*view_arrays((), 0))
        q_empty = cuda.to_device(np.zeros((4, 3), np.float32))
        d_off = cuda.to_device(np.zeros(5, np.int64))
        out_idx = cuda.device_array(1, np.int32)
        out_d2 = cuda.device_array(1, np.float32)
        ends = cuda.device_array(4, np.int64)
        done_d2 = cuda.device_array(4, np.float32)
        done_idx = cuda.device_array(4, np.int32)
        stream_dist_kernel[1, 32](
            empty, q_empty, 1.0, d_off, out_idx, out_d2, ends, done_d2, done_idx
        )
        np.testing.assert_array_equal(ends.copy_to_host(), 0)
        np.testing.assert_array_equal(done_d2.copy_to_host(), np.inf)
        np.testing.assert_array_equal(done_idx.copy_to_host(), -1)

    def test_layout_helpers_in_kernel(self):
        """Box-tree layout helpers are exported on ``gputree.cuda`` for kernels."""

        @cuda.jit(extensions=[gpu.tree_argument])
        def verify_boxes_kernel(tree, out_min, out_max, bucket_spans, meta):
            n = tree.indices.shape[0]
            ld = gpu.leaf_depth(n)
            bd = gpu.bucket_depth(n)
            leaves = gpu.leaf_count(n)
            buckets = gpu.bucket_count(n)
            tid = cuda.grid(1)
            if tid == 0:
                meta[0] = ld
                meta[1] = bd
                meta[2] = leaves
                meta[3] = buckets
            node = tid + 1
            if node < 2 * leaves:
                level = int32(0)
                while (node >> (level + 1)) > 0:
                    level += 1
                start, stop = gpu.node_rows(node, level, ld, n)
                for ax in range(tree.points.shape[1]):
                    lo = tree.points[start, ax]
                    hi = lo
                    for r in range(start + 1, stop):
                        val = tree.points[r, ax]
                        if val < lo:
                            lo = val
                        if val > hi:
                            hi = val
                    out_min[ax, node] = lo
                    out_max[ax, node] = hi
            if tid < buckets:
                bucket_spans[tid] = gpu.leaf_start(tid + 1, n, bd) - gpu.leaf_start(
                    tid, n, bd
                )

        rng = np.random.default_rng(83)
        for n in (1, 17, 64, 500):
            with self.subTest(n=n):
                pts = rng.random((n, 3)).astype(np.float32)
                tree = gputree.KDTree(pts)
                view = gpu.device_view(tree)
                leaves = gpu.leaf_count(n)
                buckets = gpu.bucket_count(n)
                out_min = cuda.device_array((3, 2 * leaves), np.float32)
                out_max = cuda.device_array((3, 2 * leaves), np.float32)
                bucket_spans = cuda.device_array(buckets, np.int32)
                meta = cuda.device_array(4, np.int32)
                threads = max(2 * leaves, buckets, 32)
                verify_boxes_kernel[(threads + 31) // 32, 32](
                    tree, out_min, out_max, bucket_spans, meta
                )
                np.testing.assert_array_equal(
                    meta.copy_to_host(),
                    [
                        gpu.leaf_depth(n),
                        gpu.bucket_depth(n),
                        leaves,
                        buckets,
                    ],
                )
                np.testing.assert_array_equal(
                    out_min.copy_to_host()[:, 1:], view.lower.copy_to_host()[:, 1:]
                )
                np.testing.assert_array_equal(
                    out_max.copy_to_host()[:, 1:], view.upper.copy_to_host()[:, 1:]
                )
                self.assertEqual(int(bucket_spans.copy_to_host().sum()), n)

    def check_zero_k(self):
        """``nearest_k`` with an empty output array returns 0 cleanly."""

        @cuda.jit(extensions=[gpu.tree_argument])
        def zero_k_kernel(tree, queries, out):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                d = cuda.local.array(1, float32)[:0]
                idx = cuda.local.array(1, int32)[:0]
                out[q] = gpu.nearest_k(tree, queries[q], d, idx)

        pts = np.random.default_rng(77).random((50, 3)).astype(np.float32)
        tree = gputree.KDTree(pts)
        out = cuda.to_device(np.full(8, -1, np.int32))
        zero_k_kernel[1, 32](tree, cuda.to_device(pts[:8]), out)
        np.testing.assert_array_equal(out.copy_to_host(), 0)

    def check_empty_view(self):
        """A view of no points finds nothing."""
        empty = gpu.DeviceView(*view_arrays((), 0))
        nearest, knn, counts, _, ends = run_searches(
            empty,
            np.zeros((3, 3), np.float32),
            5,
            np.inf,
            1.0,
            cuda.to_device(np.zeros(4, np.int32)),
            0,
        )
        np.testing.assert_array_equal(nearest[0], np.inf)
        np.testing.assert_array_equal(nearest[1], -1)
        np.testing.assert_array_equal(knn[2], 0)
        np.testing.assert_array_equal(knn[1], -1)
        np.testing.assert_array_equal(counts, 0)
        np.testing.assert_array_equal(ends, 0)

    def check_in_kernel_builds(self, rng):
        """Trees built by one block, in shared or in global memory, are searchable."""
        for threads, size in ((32, 5), (128, 300), (256, 1024), (512, 1024)):
            with self.subTest(build="build_block", threads=threads, size=size):
                sources = rng.random((4, size, 3)).astype(np.float32)
                sizes = np.array([size, max(size - 37, 1), 1, 0], np.int32)
                knn = (
                    cuda.device_array((4, size, 4), np.float32),
                    cuda.to_device(np.full((4, size, 4), -9, np.int32)),
                )
                counts = cuda.device_array((4, size), np.int32)
                build_and_search[4, threads](
                    cuda.to_device(sources),
                    cuda.to_device(sizes),
                    *view_arrays((4,), size),
                    knn,
                    counts,
                )
                distances = knn[0].copy_to_host()
                indices = knn[1].copy_to_host()
                counts = counts.copy_to_host()
                for block, n in enumerate(sizes):
                    if n == 0:
                        continue
                    points = sources[block, :n]
                    result = (
                        distances[block, :n],
                        indices[block, :n],
                        np.minimum(n, 4) * np.ones(n, np.int32),
                    )
                    check_neighbors(self, points, points, result, 4)
                    expected = brute_radius(points, points, 0.1)["index"][0]
                    np.testing.assert_array_equal(
                        counts[block, :n], [len(row) for row in expected]
                    )
        with self.subTest(build="build_block_into", size=5000):
            sources = rng.random((5000, 3)).astype(np.float32)
            scratch = (
                cuda.device_array((2, 5000), np.int32),
                cuda.device_array(5000, np.int32),
                cuda.device_array(5000 // 4 + 16, np.int64),
            )
            counts = cuda.device_array(5000, np.int32)
            build_large_and_search[1, 256](
                cuda.to_device(sources), *view_arrays((), 5000), scratch, counts
            )
            np.testing.assert_array_equal(
                counts.copy_to_host(),
                gputree.KDTree(sources).query_length(sources, 0.05),
            )

    def check_misuse(self):
        """Device functions are for kernels, and views must carry the dimension."""
        point = np.zeros(3, np.float32)
        tree = gputree.KDTree(
            np.random.default_rng(0).random((50, 3)).astype(np.float32)
        )
        for function, arguments in (
            (gpu.nearest, (tree, point)),
            (
                gpu.nearest_k,
                (tree, point, np.empty(2, np.float32), np.empty(2, np.int32)),
            ),
            (gpu.radius_count, (tree, point, 0.1)),
            (gpu.radius_fill, (tree, point, 0.1, np.empty(2, np.int32))),
            (gpu.radius_next, (tree, point, 0.1)),
        ):
            with (
                self.subTest(function=function.__name__),
                self.assertRaisesRegex(TypeError, "device function"),
            ):
                function(*arguments)
        with self.assertRaisesRegex(TypingError, "for_dimensions"):
            plain_view_kernel[1, 1](
                *view_arrays((), 50), cuda.device_array(1, np.int32)
            )

        @cuda.jit(extensions=[gpu.tree_argument])
        def bad_fill_indices(tree, queries, out):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                gpu.radius_fill(tree, queries[q], 0.1, out[q])

        with self.assertRaisesRegex(TypingError, "indices"):
            bad_fill_indices[1, 1](
                tree,
                cuda.to_device(point[None]),
                cuda.device_array((1, 4), np.float32),
            )

        @cuda.jit(extensions=[gpu.tree_argument])
        def bad_fill_distances(tree, queries, idx, dist):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                gpu.radius_fill(tree, queries[q], 0.1, idx[q], dist[q])

        with self.assertRaisesRegex(TypingError, "distances"):
            bad_fill_distances[1, 1](
                tree,
                cuda.to_device(point[None]),
                cuda.device_array((1, 4), np.int32),
                cuda.device_array((1, 4), np.int32),
            )

        @cuda.jit(extensions=[gpu.tree_argument])
        def bad_return_distance(tree, queries, flag, out):
            q = cuda.grid(1)
            if q < queries.shape[0]:
                out[q] = gpu.radius_next(tree, queries[q], 0.1, 0, -1, 0, flag)[0]

        with self.assertRaisesRegex(TypingError, "compile-time constant bool"):
            bad_return_distance[1, 1](
                tree,
                cuda.to_device(point[None]),
                True,
                cuda.device_array(1, np.int32),
            )
        with self.assertRaisesRegex(ValueError, "dimensions"):
            gpu.DeviceView.for_dimensions(2)(*view_arrays((), 10))
        with self.assertRaisesRegex(ValueError, "at least 1"):
            gpu.DeviceView.for_dimensions(0)
        self.assertIs(pickle.loads(pickle.dumps(View3)), View3)


if __name__ == "__main__":
    unittest.main()
