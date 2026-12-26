"""Using gputree.KDTree and its results inside ``@numba.njit`` functions."""

import unittest

import numpy as np
from numba import njit, prange
from numba.core.errors import TypingError

import gputree
from _support import require_gpu


@njit
def build_and_return(points):
    tree = gputree.KDTree(points)
    return tree, tree.size, tree.data.shape[0], tree.idx.shape[0]


@njit
def search(tree, queries, k, radius):
    nearest = tree.query(queries, k)
    unsorted = tree.query_parallel(
        queries, k, distance_upper_bound=0.2, return_sorted=False
    )
    by_index = tree.query_radius(queries, radius, return_sorted=True)
    by_distance = tree.query_radius_parallel(
        queries, radius, return_sorted="distance", return_distance=True
    )
    lengths = tree.query_length(queries, radius)
    return nearest, unsorted, by_index, by_distance, lengths


@njit
def search_with_walk(tree, queries, walk):
    nearest = tree.query(queries, 4, walk=walk)
    rows, counts = tree.query_radius(queries, 0.3, return_sorted=True, walk=walk)
    return nearest, rows, counts, tree.query_length(queries, 0.3, walk=walk)


@njit
def summarize(rows):
    """Use rows inside compiled code: length, indexing, iteration, counts."""
    total = 0
    largest = 0
    for i in range(len(rows)):
        row = rows[i]
        total += row.size
        for value in row:
            largest = max(largest, value)
    return total, largest, rows.counts, rows[len(rows) - 1], rows[-1]


@njit
def first_rows(tree, queries, radius):
    """Return rows of a result whose other rows are dropped."""
    rows, _ = tree.query_radius(queries, radius, return_sorted=True)
    return rows[0], rows[1]


@njit(parallel=True)
def row_sizes(tree, queries):
    rows, _ = tree.query_radius_parallel(queries, 0.2)
    sizes = np.empty(len(rows), dtype=np.int64)
    for i in prange(len(rows)):
        sizes[i] = len(rows[i])
    return sizes


@njit
def flag_from_argument(tree, queries, flag):
    return tree.query_radius(queries, 0.2, return_distance=flag)


def assert_rows_equal(got, want):
    """Check that two ``Rows`` hold the same rows."""
    np.testing.assert_array_equal(got.values, want.values)
    np.testing.assert_array_equal(got.offsets, want.offsets)


@require_gpu
class NjitCallers(unittest.TestCase):
    def test_njit(self):
        """Trees are built, searched and returned in ``@njit`` code like in Python.

        Every search compiled in ``@njit`` code (``query``, ``query_parallel``,
        ``query_radius`` in every order, with distances, ``query_length``, every
        walk) returns exactly what the Python call returns, and ``Rows`` work in
        compiled code (length, indexing, iteration, counts, ``prange``) and
        outlive the result they came from.
        """
        rng = np.random.default_rng(61)
        for n, m in ((40, 2), (5000, 3), (3000, 6)):
            points = rng.random((n, m)).astype(np.float32)
            queries = rng.random((25, m)).astype(np.float32)
            with self.subTest(n=n, m=m, case="build"):
                tree, size, rows, ids = build_and_return(points)
                self.assertIsInstance(tree, gputree.KDTree)
                self.assertEqual((size, rows, ids), (n, n, n))
                np.testing.assert_array_equal(tree.data, points)
            with self.subTest(n=n, m=m, case="searches"):
                nearest, unsorted, by_index, by_distance, lengths = search(
                    tree, queries, 5, 0.25
                )
                python = (
                    tree.query(queries, 5),
                    tree.query_parallel(
                        queries, 5, distance_upper_bound=0.2, return_sorted=False
                    ),
                )
                for got, want in zip((nearest, unsorted), python, strict=True):
                    for got_array, want_array in zip(got, want, strict=True):
                        self.assertEqual(got_array.dtype, want_array.dtype)
                        np.testing.assert_array_equal(got_array, want_array)
                rows, counts = tree.query_radius(queries, 0.25, return_sorted=True)
                assert_rows_equal(by_index[0], rows)
                np.testing.assert_array_equal(by_index[1], counts)
                want = tree.query_radius(
                    queries, 0.25, return_sorted="distance", return_distance=True
                )
                assert_rows_equal(by_distance[0], want[0])
                assert_rows_equal(by_distance[1], want[1])
                np.testing.assert_array_equal(lengths, counts)
            for walk in ("auto", "stack", "warp"):
                with self.subTest(n=n, m=m, walk=walk):
                    nearest, rows, counts, lengths = search_with_walk(
                        tree, queries, walk
                    )
                    want = tree.query(queries, 4, walk=walk)
                    for got_array, want_array in zip(nearest, want, strict=True):
                        np.testing.assert_array_equal(got_array, want_array)
                    want_rows, want_counts = tree.query_radius(
                        queries, 0.3, return_sorted=True, walk=walk
                    )
                    assert_rows_equal(rows, want_rows)
                    np.testing.assert_array_equal(counts, want_counts)
                    np.testing.assert_array_equal(lengths, want_counts)
        self.check_rows_in_compiled_code(rng)

    def check_rows_in_compiled_code(self, rng):
        """``Rows`` passed to, used in and returned from compiled code."""
        points = rng.random((4000, 3)).astype(np.float32)
        queries = rng.random((300, 3)).astype(np.float32)
        tree = gputree.KDTree(points)
        rows, counts = tree.query_radius(queries, 0.15, return_sorted=True)
        total, largest, row_counts, last, also_last = summarize(rows)
        self.assertEqual(total, counts.sum())
        self.assertEqual(largest, rows.values.max())
        np.testing.assert_array_equal(row_counts, counts)
        np.testing.assert_array_equal(last, rows[-1])
        np.testing.assert_array_equal(also_last, rows[-1])

        first, second = first_rows(tree, queries, 0.15)
        tree.query_radius(queries, 0.3)  # later calls must not reuse their memory
        np.testing.assert_array_equal(first, rows[0])
        np.testing.assert_array_equal(second, rows[1])

        np.testing.assert_array_equal(
            row_sizes(tree, queries), tree.query_length(queries, 0.2)
        )

        with self.assertRaisesRegex(TypingError, "constant"):
            flag_from_argument(tree, queries, True)

    def test_plain_python_gpu_zero_numba_import(self):
        """Plain-Python GPU usage never imports ``numba`` or ``llvmlite``."""
        import subprocess
        import sys

        code = """
import sys
import numpy as np
from gputree import Rows, gpuKDTree
from gputree.sklearn import gpuKDTree as SkGPU
assert "numba" not in sys.modules
assert "llvmlite" not in sys.modules
rng = np.random.default_rng(7)
pts = rng.random((2000, 3), dtype=np.float32)
qs = rng.random((100, 3), dtype=np.float32)
tree = gpuKDTree(pts)
tree.query(qs, k=4)
tree.query_radius(qs, 0.2, return_sorted="distance", return_distance=True)
tree.query_length(qs, 0.2)
sk = SkGPU(pts)
sk.query(qs, k=4)
sk.query_radius(qs, 0.2, count_only=True)
assert "numba" not in sys.modules
assert "llvmlite" not in sys.modules
print("ZERO_NUMBA_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
        self.assertIn("ZERO_NUMBA_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
