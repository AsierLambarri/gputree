"""Building trees: every size and dimension, degenerate data and every input type."""

import unittest

import numpy as np
from numba_cuda_mlir import cuda

try:
    import cupy as cp
except ImportError:  # CuPy is optional (and has no Python 3.15 wheel yet)
    cp = None

import gputree
from _support import check_neighbors, query_points, require_gpu, tricky_points
from gputree import cuda as gpu

SIZES = (0, 1, 7, 8, 9, 63, 64, 65, 3000, 70_000)
"""Sizes around the changes of the tree's layout: buckets and leaves of 4 to 7 and
32 to 63 points, and a tree that is built in several levels."""

DIMENSIONS = range(1, 9)


def degenerate_cases(rng):
    """Return ``{name: (points, search)}`` of data that is hard to split.

    ``search`` is False when squared distances would overflow float32, so that
    the tree can be built but not meaningfully searched.
    """
    base = rng.random((40, 3)).astype(np.float32)
    along_axis = np.zeros((500, 6), np.float32)
    along_axis[:, 2] = rng.random(500)
    line = rng.random(500)[:, None] * np.array([1.0, -2.0, 0.5, 3.0])
    lattice = np.stack(np.meshgrid(*[np.arange(10.0)] * 3), -1).reshape(-1, 3)
    zeros = np.where(rng.random((300, 3)) < 0.5, 0.0, -0.0)
    zeros[::7] = 1.0
    clusters = np.concatenate([rng.random((200, 2)), 1e6 + rng.random((200, 2))])
    return {
        "all equal": (np.full((300, 3), 0.7, np.float32), True),
        "all equal, many": (np.full((4000, 6), -3.0, np.float32), True),
        "duplicates": (rng.permutation(np.repeat(base, 25, axis=0)), True),
        "collinear on an axis": (along_axis, True),
        "collinear on a diagonal": (line.astype(np.float32), True),
        "lattice with equal distances": (lattice.astype(np.float32), True),
        "signed zeros": (zeros.astype(np.float32), True),
        "far clusters": (clusters.astype(np.float32), True),
        "denormal magnitudes": (
            (rng.random((400, 3)) * 1e-40).astype(np.float32),
            True,
        ),
        "tiny magnitudes": ((rng.random((400, 3)) * 1e-30).astype(np.float32), True),
        "large magnitudes": ((rng.random((400, 3)) * 1e15).astype(np.float32), True),
        "far from the origin": ((1e4 + rng.random((500, 3))).astype(np.float32), True),
        "largest float32 values": (
            rng.uniform(-3.4e38, 3.4e38, (100, 2)).astype(np.float32),
            False,
        ),
    }


@require_gpu
class Building(unittest.TestCase):
    def check_tree(self, source, expected, search=True, seed=0):
        """Build a tree from ``source`` and check what it stores and finds.

        Parameters
        ----------
        source : array_like or CUDA array
            The input of ``gputree.KDTree``.
        expected : ndarray of float32, shape (n, m)
            The points, in their original order, as float32.
        search : bool, default=True
            Whether to compare k-NN results with the oracle.

        Returns
        -------
        gputree.KDTree
        """
        n = len(expected)
        tree = gputree.KDTree(source)
        self.assertEqual(tree.size, n)
        self.assertEqual(tree.data.dtype, np.float32)
        np.testing.assert_array_equal(tree.data, expected)
        self.assertEqual(tree.idx.dtype, np.int32)
        np.testing.assert_array_equal(np.sort(tree.idx), np.arange(n))
        if n:
            view = gpu.device_view(tree)
            np.testing.assert_array_equal(
                view.points.copy_to_host(), expected[tree.idx]
            )
            np.testing.assert_array_equal(
                view.lower.copy_to_host()[:, 1], expected.min(0)
            )
            np.testing.assert_array_equal(
                view.upper.copy_to_host()[:, 1], expected.max(0)
            )
        if search:
            rng = np.random.default_rng(seed)
            queries = query_points(rng, expected, 8)
            check_neighbors(self, expected, queries, tree.query(queries, 3), 3)
        return tree

    def test_building(self):
        """Build trees from any data and input type; reject invalid data.

        A tree stores the points as float32 in their original order (``data``),
        a permutation of the original indices in the tree's order (``idx``)
        and the number of points (``size``), and finds the oracle's neighbors.
        """
        rng = np.random.default_rng(1)
        for n in SIZES:
            for m in DIMENSIONS:
                with self.subTest(n=n, m=m):
                    data = tricky_points(rng, n, m)
                    self.check_tree(data, data, seed=n + m)
        for name, (data, search) in degenerate_cases(rng).items():
            with self.subTest(degenerate=name):
                self.check_tree(data, data, search)
        self.check_high_dimensions_and_parity(rng)
        self.check_input_types(rng)
        self.check_independence_from_the_input(rng)
        self.check_invalid_data()

    def check_high_dimensions_and_parity(self, rng):
        """High dimensions (> 32 and > 64) and bit-exact parity with CPU build."""
        from gputree._box_tree import build_tree_host

        for n, m in ((0, 3), (1, 3), (7, 3), (63, 3), (64, 3), (500, 33), (5000, 65)):
            with self.subTest(parity_n=n, m=m):
                data = tricky_points(rng, n, m)
                tree = self.check_tree(data, data, seed=n + m)
                view = gpu.device_view(tree)
                got = tuple(array.copy_to_host() for array in view)
                want = build_tree_host(data)
                for g, w in zip(got, want, strict=True):
                    np.testing.assert_array_equal(g, w)

    def check_input_types(self, rng):
        """Float64, integer, list, strided, read-only and device inputs."""
        reals = rng.random((500, 3)) * 100 - 50
        integers = rng.integers(0, 120, (500, 3))
        wide = rng.random((1000, 8)) * 10
        read_only = reals.copy()
        read_only.flags.writeable = False
        host = {
            "float64": reals,
            "float16": reals.astype(np.float16),
            "nested lists": reals.tolist(),
            "tuples": tuple(map(tuple, reals.tolist())),
            "Fortran order": np.asfortranarray(reals.astype(np.float32)),
            "rows with a stride": wide[::2, 1:4],
            "reversed columns": reals[:, ::-1],
            "transposed": reals.T.copy().T,
            "read-only": read_only,
            "big float64": wide.astype(np.float64),
        }
        for dtype in (np.int8, np.uint8, np.int16, np.int32, np.int64, np.uint64):
            host[f"{np.dtype(dtype).name} integers"] = integers.astype(dtype)
        for name, source in host.items():
            with self.subTest(host=name):
                expected = np.asarray(source).astype(np.float32)
                self.check_tree(source, expected)
        device = {
            "device float32": cuda.to_device(reals.astype(np.float32)),
            "device float64": cuda.to_device(reals),
            "device int32": cuda.to_device(integers.astype(np.int32)),
            "device with a stride": cuda.to_device(wide.astype(np.float32))[::2],
            "device columns with a stride": cuda.to_device(wide.astype(np.float32))[
                :, 1:7:2
            ],
            "device Fortran order": cuda.to_device(np.asfortranarray(reals)),
        }
        if cp is not None:
            device.update(
                {
                    "cupy float32": cp.asarray(reals.astype(np.float32)),
                    "cupy float64": cp.asarray(reals),
                    "cupy int32": cp.asarray(integers.astype(np.int32)),
                    "cupy with a stride": cp.asarray(wide)[::2],
                    "cupy columns with a stride": cp.asarray(wide)[:, 1:7:2],
                    "cupy Fortran order": cp.asfortranarray(cp.asarray(reals)),
                }
            )
        for name, source in device.items():
            with self.subTest(device=name):
                expected = (
                    source.get()
                    if cp is not None and isinstance(source, cp.ndarray)
                    else source.copy_to_host()
                ).astype(np.float32)
                self.check_tree(source, expected)

    def check_independence_from_the_input(self, rng):
        """A tree owns its points: changing the input afterwards changes nothing."""
        points = rng.random((2000, 3)).astype(np.float32)
        copies = {"NumPy": points.copy(), "device": cuda.to_device(points)}
        if cp is not None:
            copies["CuPy"] = cp.asarray(points)
        for name, source in copies.items():
            with self.subTest(input=name):
                tree = self.check_tree(source, points)
                if name == "device":
                    source.copy_to_device(np.full_like(points, -1.0))
                    cuda.synchronize()
                else:
                    source[:] = -1.0
                    if name == "CuPy":
                        cp.cuda.Stream.null.synchronize()
                np.testing.assert_array_equal(tree.data, points)
                queries = points[:20]
                check_neighbors(self, points, queries, tree.query(queries, 4), 4)

    def check_invalid_data(self):
        """Non-finite values, bad shapes and non-real types are rejected."""
        nan_last = np.zeros((70_000, 2), np.float32)
        nan_last[-1, 1] = np.nan
        cases = [
            (np.array([[0.0, np.nan]], np.float32), ValueError, "finite"),
            (np.array([[0.0, 1.0], [np.nan, 2.0]]), ValueError, "finite"),
            (np.array([[np.inf, 1.0]], np.float32), ValueError, "finite"),
            (np.array([[1.0, -np.inf]]), ValueError, "finite"),
            (np.array([[1e39, 0.0]]), ValueError, "finite"),
            (np.array([[-1e300, 0.0]]), ValueError, "finite"),
            (nan_last, ValueError, "finite"),
            (
                cuda.to_device(np.full((10, 2), np.nan, np.float32)),
                ValueError,
                "finite",
            ),
            (
                cuda.to_device(np.full((10, 2), np.inf, np.float64)),
                ValueError,
                "finite",
            ),
            (np.zeros(5), ValueError, r"shape \(n, m\)"),
            (np.zeros((2, 2, 2)), ValueError, r"shape \(n, m\)"),
            (np.zeros((5, 0)), ValueError, r"shape \(n, m\)"),
            (np.float32(1.0), ValueError, r"shape \(n, m\)"),
            ([], ValueError, r"shape \(n, m\)"),
            (cuda.to_device(np.zeros(5, np.float32)), ValueError, r"shape \(n, m\)"),
            (np.zeros((5, 2), bool), TypeError, "real numbers"),
            (np.zeros((5, 2), np.complex64), TypeError, "real numbers"),
            (np.array([["a", "b"]]), TypeError, "real numbers"),
            (cuda.to_device(np.zeros((5, 2), np.bool_)), TypeError, "real numbers"),
        ]
        if cp is not None:
            cases += [
                (cp.full((10, 2), cp.nan, cp.float32), ValueError, "finite"),
                (cp.full((10, 2), cp.inf, cp.float64), ValueError, "finite"),
                (cp.zeros(5, cp.float32), ValueError, r"shape \(n, m\)"),
                (cp.zeros((5, 2), cp.bool_), TypeError, "real numbers"),
            ]
        for position, (data, error, message) in enumerate(cases):
            with self.subTest(case=position), self.assertRaisesRegex(error, message):
                gputree.KDTree(data)
        # A failed build leaves everything else working.
        data = np.random.default_rng(2).random((100, 3)).astype(np.float32)
        self.check_tree(data, data)


if __name__ == "__main__":
    unittest.main()
