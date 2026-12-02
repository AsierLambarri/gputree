"""k nearest neighbors: host and device calls, every walk, bound and buffer."""

import unittest

import numpy as np
from numba_cuda_mlir import cuda

try:
    import cupy as cp
except ImportError:
    cp = None

import gputree
from _support import (
    check_neighbors,
    lattice_points,
    query_points,
    require_gpu,
    sort_rows,
    tricky_points,
)
from gputree import cuda as gpu

SHAPES = ((1, 1), (5, 2), (63, 3), (65, 3), (1000, 3), (1000, 6), (4097, 6))
"""Sizes and dimensions of the trees that every search runs on."""

NEIGHBORS = (1, 2, 5, 16, 17, 32, 33, 64, 65, 100)
"""Numbers of neighbors around the capacities of the heaps (16 and 64) and of a warp."""

WALKS = ("auto", "stack", "warp")


def pointer(array):
    """Return the device address of a CUDA array."""
    return array.__cuda_array_interface__["data"][0]


def host(arrays):
    """Return device arrays as NumPy arrays."""
    return tuple(array.copy_to_host() for array in arrays)


@require_gpu
class NearestNeighbors(unittest.TestCase):
    def check_search(self, tree, data, queries, device_queries, k, walk, **options):
        """Check ``query``, ``query_parallel`` and ``device_query`` against the oracle.

        All three must find the oracle's neighbors, and the device call and the host
        calls must agree entry by entry.
        """
        bound = options.get("distance_upper_bound", np.inf)
        unsorted = not options.get("return_sorted", True)
        found = tree.query(queries, k, walk=walk, **options)
        check_neighbors(self, data, queries, found, k, bound, ordered=not unsorted)
        for other in (
            tree.query_parallel(queries, k, walk=walk, **options),
            tree.query(device_queries, k, walk=walk, **options),
            host(gpu.device_query(tree, device_queries, k, walk=walk, **options)),
        ):
            if unsorted:
                other, found_rows = sort_rows(other), sort_rows(found)
            else:
                found_rows = found
            for got, want in zip(other, found_rows, strict=True):
                np.testing.assert_array_equal(got, want)

    def test_k_nearest_neighbors(self):
        """``query``, ``query_parallel`` and ``device_query`` against brute force.

        Covers trees of several sizes and dimensions, ``k`` from 1 to more than
        the number of points (and more than 64), finite and infinite bounds,
        sorted and unsorted rows, every walk, caller buffers and batches that
        run as several chunks.
        """
        rng = np.random.default_rng(3)
        for n, m in SHAPES:
            data = tricky_points(rng, n, m)
            queries = query_points(rng, data, 24)
            tree = gputree.KDTree(data)
            device_queries = cuda.to_device(queries)
            for k in (*NEIGHBORS, n + 1):
                for walk in WALKS:
                    if walk == "warp" and k > 64:
                        continue
                    with self.subTest(n=n, m=m, k=k, walk=walk):
                        self.check_search(tree, data, queries, device_queries, k, walk)
                        self.check_search(
                            tree,
                            data,
                            queries,
                            device_queries,
                            k,
                            walk,
                            return_sorted=False,
                        )
        self.check_bounds(rng)
        self.check_edge_cases(rng)
        self.check_caller_buffers(rng)
        self.check_large_batches(rng)

    def check_edge_cases(self, rng):
        """Empty trees/queries, flattened shapes, -inf bound, high dims and ties."""
        empty_tree = gputree.KDTree(np.empty((0, 3), np.float32))
        queries = rng.random((10, 3)).astype(np.float32)
        for walk in WALKS:
            for k in (1, 16, 40):
                d, idx, cnt = empty_tree.query(queries, k, walk=walk)
                np.testing.assert_array_equal(d, np.inf)
                np.testing.assert_array_equal(idx, -1)
                np.testing.assert_array_equal(cnt, 0)
        data = tricky_points(rng, 200, 3)
        tree = gputree.KDTree(data)
        empty_q = np.empty((0, 3), np.float32)
        for walk in WALKS:
            d, idx, cnt = tree.query(empty_q, 16, walk=walk)
            self.assertEqual((d.shape, idx.shape, cnt.shape), ((0, 16), (0, 16), (0,)))
        # Flattened 1-D and 3-D queries and -inf bound.
        d1, i1, c1 = tree.query(queries[0], 4)
        d_ref, i_ref, c_ref = tree.query(queries[:1], 4)
        np.testing.assert_array_equal(i1, i_ref)
        np.testing.assert_array_equal(d1, d_ref)
        np.testing.assert_array_equal(c1, c_ref)
        q3 = rng.random((2, 3, 3)).astype(np.float32)
        np.testing.assert_array_equal(
            tree.query(q3, 4)[1], tree.query(q3.reshape(-1, 3), 4)[1]
        )
        np.testing.assert_array_equal(
            tree.query(queries, 4, distance_upper_bound=-np.inf)[1],
            tree.query(queries, 4, distance_upper_bound=np.inf)[1],
        )
        # Stack and warp agree bit-for-bit on distances and counts on ties.
        lattice = lattice_points(rng, 400, 3, steps=6)
        ltree = gputree.KDTree(lattice)
        lq = query_points(rng, lattice, 32)
        for k in (1, 16, 33, 64):
            s_res = ltree.query(lq, k, walk="stack")
            w_res = ltree.query(lq, k, walk="warp")
            np.testing.assert_array_equal(w_res[0], s_res[0])
            np.testing.assert_array_equal(w_res[2], s_res[2])
            check_neighbors(self, lattice, lq, w_res, k)
            check_neighbors(self, lattice, lq, s_res, k)
        # High dimension (m > 32) with stack and warp.
        hi_data = rng.random((200, 35)).astype(np.float32)
        hi_q = rng.random((16, 35)).astype(np.float32)
        hi_tree = gputree.KDTree(hi_data)
        hi_dq = cuda.to_device(hi_q)
        for k in (1, 16, 40):
            for walk in ("stack", "warp"):
                self.check_search(hi_tree, hi_data, hi_q, hi_dq, k, walk)

    def check_bounds(self, rng):
        """A point at the bound does not count; the sign of the bound is not used."""
        for name, data in (
            ("random", tricky_points(rng, 3000, 3)),
            ("lattice", lattice_points(rng, 800, 3, steps=8)),
        ):
            queries = query_points(rng, data, 20)
            tree = gputree.KDTree(data)
            device_queries = cuda.to_device(queries)
            for bound in (0.0, 1e-3, 0.125, 0.25, 0.9, np.inf):
                for k, walk in ((1, "auto"), (5, "stack"), (20, "warp"), (70, "auto")):
                    with self.subTest(data=name, bound=bound, k=k, walk=walk):
                        self.check_search(
                            tree,
                            data,
                            queries,
                            device_queries,
                            k,
                            walk,
                            distance_upper_bound=bound,
                        )
            with self.subTest(data=name, bound="negative"):
                self.assertEqual(
                    tree.query(queries, 4, distance_upper_bound=-0.25)[1].tolist(),
                    tree.query(queries, 4, distance_upper_bound=0.25)[1].tolist(),
                )
        # Points exactly at the bound (distance 0.25 on this lattice) are left out.
        line = np.zeros((6, 2), np.float32)
        line[:, 0] = np.arange(6) * 0.25
        found = gputree.KDTree(line).query(line[:1], 6, distance_upper_bound=0.25)
        np.testing.assert_array_equal(found[1], [[0, -1, -1, -1, -1, -1]])
        np.testing.assert_array_equal(found[2], [1])

    def check_caller_buffers(self, rng):
        """``out`` buffers are filled in place and may be reused."""
        data = tricky_points(rng, 5000, 6)
        queries = query_points(rng, data, 150)
        tree = gputree.KDTree(data)
        device_queries = cuda.to_device(queries)
        allocators = {
            "Numba": lambda shape, dtype: cuda.to_device(np.full(shape, -7, dtype)),
        }
        if cp is not None:
            allocators["CuPy"] = lambda shape, dtype: cp.full(shape, -7, dtype)
        for k in (5, 70):
            shapes = ((len(queries), k), (len(queries), k), (len(queries),))
            for name, allocate in allocators.items():
                out = tuple(
                    allocate(shape, dtype)
                    for shape, dtype in zip(
                        shapes, (np.float32, np.int32, np.int32), strict=True
                    )
                )
                for bound in (np.inf, 0.2):
                    with self.subTest(buffers=name, k=k, bound=bound):
                        result = gpu.device_query(
                            tree, device_queries, k, distance_upper_bound=bound, out=out
                        )
                        for got, buffer in zip(result, out, strict=True):
                            self.assertEqual(pointer(got), pointer(buffer))
                        check_neighbors(self, data, queries, host(result), k, bound)

    def check_large_batches(self, rng):
        """A host batch of several chunks equals one device call and the oracle."""
        data = rng.random((20_000, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        queries = rng.random((3 * 65_536 + 1000, 3)).astype(np.float32)
        sample = np.unique(
            np.concatenate(
                [
                    rng.integers(0, len(queries), 60),
                    np.arange(0, 20),
                    np.arange(len(queries) - 20, len(queries)),
                    *(
                        np.arange(boundary - 3, boundary + 3)
                        for boundary in (
                            len(queries) // 3,
                            len(queries) // 2,
                            2 * len(queries) // 3,
                            65_536,
                            2 * 65_536,
                        )
                    ),
                ]
            )
        )
        for k, walk, sort in (
            (1, "auto", True),
            (8, "stack", True),
            (16, "warp", False),
            (70, "stack", True),
        ):
            with self.subTest(queries=len(queries), k=k, walk=walk, sort=sort):
                found = tree.query(queries, k, walk=walk, return_sorted=sort)
                expected = host(
                    gpu.device_query(
                        tree, cuda.to_device(queries), k, walk=walk, return_sorted=sort
                    )
                )
                for got, want in zip(found, expected, strict=True):
                    np.testing.assert_array_equal(got, want)
                check_neighbors(
                    self,
                    data,
                    queries[sample],
                    tuple(array[sample] for array in found),
                    k,
                    ordered=sort,
                )


if __name__ == "__main__":
    unittest.main()
