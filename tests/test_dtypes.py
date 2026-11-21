"""Coordinates must be float32 or float64, and the tree's dtype is kept everywhere."""

import unittest

import cupy as cp
import numpy as np
from numba import njit
from numba.core.errors import TypingError

import gputree
from _support import require_gpu
from gputree import cuda as gpu
from gputree.sklearn import KDTree as SklearnKDTree

FLOATS = (np.float32, np.float64)
NON_FLOATS = (np.int32, np.int64, np.bool_, np.complex64, np.float16)


@njit
def _query(tree, queries):
    return tree.query(queries, 2)


@njit
def _query_radius(tree, queries, r):
    return tree.query_radius(queries, r)


@njit
def _build(points):
    return gputree.KDTree(points)


@require_gpu
class Rejection(unittest.TestCase):
    def test_non_float_data_is_rejected(self):
        for dtype in NON_FLOATS:
            for points in (np.zeros((5, 2), dtype), cp.zeros((5, 2), dtype)):
                with self.subTest(dtype=dtype, device=isinstance(points, cp.ndarray)):
                    with self.assertRaisesRegex(TypeError, "float32 or float64"):
                        gputree.KDTree(points)
                    with self.assertRaisesRegex(TypeError, "float32 or float64"):
                        SklearnKDTree(points)
        with self.assertRaisesRegex(TypeError, "float32 or float64"):
            gputree.KDTree([[0, 1], [2, 3]])

    def test_queries_must_have_the_tree_dtype(self):
        for tree_dtype in FLOATS:
            tree = gputree.KDTree(np.zeros((50, 3), tree_dtype))
            for dtype in (*NON_FLOATS, *FLOATS):
                if dtype == tree_dtype:
                    continue
                queries = np.zeros((4, 3), dtype)
                with self.subTest(tree=tree_dtype, queries=dtype):
                    with self.assertRaisesRegex(TypeError, "tree's dtype"):
                        tree.query(queries)
                    with self.assertRaisesRegex(TypeError, "tree's dtype"):
                        tree.query_radius(queries, 0.1)
                    with self.assertRaisesRegex(TypeError, "tree's dtype"):
                        gpu.device_query(tree, cp.asarray(queries))

    def test_radii_and_root_bbox(self):
        points = np.random.default_rng(0).random((50, 2)).astype(np.float32)
        tree = gputree.KDTree(points)
        for radii in (np.ones(2, np.int64), True, np.ones(2, np.complex64)):
            with (
                self.subTest(radii=radii),
                self.assertRaisesRegex(TypeError, "r must be"),
            ):
                tree.query_radius(points[:2], radii)
        # Python numbers and float arrays of any precision are accepted.
        for radius in (1, 0.5, np.float32(0.5), np.full(2, 0.5, np.float16)):
            self.assertEqual(len(tree.query_radius(points[:2], radius)), 2)
        bbox = np.array([[-1, -1], [2, 2]])
        with self.assertRaisesRegex(TypeError, "root_bbox"):
            gputree.KDTree(points, root_bbox=bbox)
        gputree.KDTree(points, root_bbox=bbox.astype(np.float32))

    def test_compiled_callers_reject_at_compile_time(self):
        tree = gputree.KDTree(np.zeros((50, 3), np.float32))
        with self.assertRaisesRegex(TypingError, "queries must be an array of float32"):
            _query(tree, np.zeros((2, 3), np.float64))
        with self.assertRaisesRegex(TypingError, "r must be a float"):
            _query_radius(tree, np.zeros((2, 3), np.float32), np.ones(2, np.int64))
        with self.assertRaisesRegex(TypingError, "data must be an array"):
            _build(np.zeros((5, 2), np.int64))


@require_gpu
class Preservation(unittest.TestCase):
    def test_every_output_keeps_the_tree_dtype(self):
        rng = np.random.default_rng(1)
        for dtype in FLOATS:
            points = rng.random((2000, 3)).astype(dtype)
            queries = rng.random((40, 3)).astype(dtype)
            with self.subTest(dtype=dtype):
                for route in ("host", "warp", "thread"):
                    with gputree.config_context(route=route):
                        tree = gputree.KDTree(points)
                        self.assertEqual(tree.query(queries, 3)[0].dtype, dtype)
                tree = gputree.KDTree(
                    points, root_bbox=np.stack((points.min(0), points.max(0)))
                )
                self.assertEqual(tree.data.dtype, dtype)
                self.assertEqual(tree.root_bbox.dtype, dtype)
                distances = gpu.device_query(tree, cp.asarray(queries), k=2)[0]
                self.assertEqual(distances.dtype, dtype)
                self.assertEqual(_query(tree, queries)[0].dtype, dtype)
                sklearn_tree = SklearnKDTree(points)
                self.assertEqual(sklearn_tree.data.dtype, dtype)
                self.assertEqual(sklearn_tree.query(queries, k=2)[0].dtype, dtype)
                _, rows = sklearn_tree.query_radius(queries, 0.2, return_distance=True)
                self.assertTrue(all(row.dtype == dtype for row in rows))


if __name__ == "__main__":
    unittest.main()
