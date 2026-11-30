"""The numba-kdtree compatible interface: results, signatures, aliases and pickling."""

import inspect
import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba_kdtree import KDTree as UpstreamKDTree

import gputree
from _support import require_gpu, squared_distances
from gputree.kd_tree import KDTreeType


def same_neighbors(data, queries, ours, theirs, k):
    """Check gputree's k-NN result against numba-kdtree's.

    numba-kdtree returns plain float32 distances, gputree squared ones, so the
    distances agree to float32 rounding. Where the indices differ, the two
    points must be equally far from the query (a tie, within rounding).
    """
    # numba-kdtree leaves the slots past the number of points uninitialized.
    found = min(k, len(data))
    distances, indices, counts = ours[0][:, :found], ours[1][:, :found], ours[2]
    upstream_distances, upstream_indices = theirs[0][:, :found], theirs[1][:, :found]
    if found < k:
        np.testing.assert_array_equal(ours[0][:, found:], np.inf)
        np.testing.assert_array_equal(ours[1][:, found:], -1)
    np.testing.assert_allclose(
        distances, np.asarray(upstream_distances, np.float64) ** 2, rtol=1e-5
    )
    np.testing.assert_array_equal(counts, np.full(len(queries), min(k, len(data))))
    table = squared_distances(data, queries).astype(np.float64)
    rows, slots = np.nonzero(indices != upstream_indices)
    np.testing.assert_allclose(
        table[rows, indices[rows, slots]],
        table[rows, upstream_indices[rows, slots]],
        rtol=1e-5,
    )


def same_radius_rows(test, data, queries, radius, ours, theirs):
    """Check radius rows: only points within rounding of the radius may differ."""
    table = squared_distances(data, queries).astype(np.float64)
    test.assertEqual(len(ours), len(theirs))
    for query, (row, upstream) in enumerate(zip(ours, theirs, strict=True)):
        differ = np.setxor1d(row, np.asarray(upstream))
        gaps = np.abs(np.sqrt(table[query, differ]) - radius)
        test.assertTrue(np.all(gaps <= 1e-6 * max(radius, 1.0)), (query, differ))


@require_gpu
class NumbaKDTreeCompatibility(unittest.TestCase):
    def test_numba_kdtree_compatibility(self):
        """``gputree.KDTree`` behaves as ``numba_kdtree.KDTree`` where they overlap.

        Same neighbors (with squared distances), the argument names and defaults
        that both have, the ``*_parallel`` and ``KDTreeType`` aliases, the
        attributes, and pickles: round trips, version 1 states of gputree 0.2,
        the legacy import path and loading in a fresh process.
        """
        rng = np.random.default_rng(29)
        for n, m in ((5, 2), (800, 4), (20_000, 3)):
            data = rng.random((n, m)).astype(np.float32)
            queries = rng.random((40, m)).astype(np.float32)
            ours, theirs = gputree.KDTree(data), UpstreamKDTree(data)
            for k in (1, 6, 40):
                with self.subTest(n=n, m=m, k=k):
                    same_neighbors(
                        data,
                        queries,
                        ours.query(queries, k),
                        theirs.query(queries, k),
                        k,
                    )
                    same_neighbors(
                        data,
                        queries,
                        ours.query_parallel(queries, k),
                        theirs.query_parallel(queries, k),
                        k,
                    )
            radius = 0.25
            with self.subTest(n=n, m=m, search="radius"):
                rows, counts = ours.query_radius_parallel(
                    queries, radius, return_sorted=True
                )
                upstream = theirs.query_radius_parallel(
                    queries, radius, return_sorted=True
                )
                same_radius_rows(self, data, queries, radius, rows, upstream)
                np.testing.assert_array_equal(counts, rows.counts)
                # numba-kdtree's return_length is gputree's query_length; both
                # count the rows above, so only rounding at the radius may differ.
                lengths = theirs.query_radius(queries, radius, return_length=True)
                upstream_lengths = np.array([row[0] for row in lengths])
                self.assertLessEqual(
                    np.abs(ours.query_length(queries, radius) - upstream_lengths).max(),
                    1,
                )
                np.testing.assert_array_equal(
                    ours.query_length(queries, radius), counts
                )
        self.check_signatures()
        self.check_attributes_and_aliases(rng)
        self.check_pickling(rng)

    def check_signatures(self):
        """Arguments that both libraries have keep numba-kdtree's names and defaults."""
        # numba_kdtree.KDTree is a factory; its trees are KDTreeType instances.
        upstream_class = type(UpstreamKDTree(np.zeros((2, 3), np.float32)))
        for name in (
            "query",
            "query_parallel",
            "query_radius",
            "query_radius_parallel",
        ):
            ours = inspect.signature(getattr(gputree.KDTree, name)).parameters
            theirs = inspect.signature(getattr(upstream_class, name)).parameters
            shared = [parameter for parameter in theirs if parameter in ours]
            with self.subTest(method=name):
                self.assertGreaterEqual(len(shared), 4)
                for parameter in shared:
                    self.assertEqual(
                        ours[parameter].default, theirs[parameter].default, parameter
                    )
                order = [p for p in ours if p in shared]
                self.assertEqual(order, shared)

    def check_attributes_and_aliases(self, rng):
        """``data``, ``idx``, ``size`` and the aliases of the numba-kdtree API."""
        data = rng.random((300, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        self.assertIs(KDTreeType, gputree.KDTree)
        np.testing.assert_array_equal(tree.data, data)
        self.assertEqual(sorted(tree.idx.tolist()), list(range(len(data))))
        self.assertEqual(tree.size, len(data))
        queries = data[:7]
        for got, want in zip(
            tree.query_parallel(queries, 3), tree.query(queries, 3), strict=True
        ):
            np.testing.assert_array_equal(got, want)
        rows, counts = tree.query_radius_parallel(queries, 0.2, return_sorted=True)
        want_rows, want_counts = tree.query_radius(queries, 0.2, return_sorted=True)
        np.testing.assert_array_equal(rows.values, want_rows.values)
        np.testing.assert_array_equal(counts, want_counts)

    def check_pickling(self, rng):
        """Trees pickle, load old states and load in another process."""
        data = rng.random((300, 3)).astype(np.float32)
        tree = gputree.KDTree(data)
        expected = tree.query(data[:5], 3)
        restored = pickle.loads(pickle.dumps(tree))
        for got, want in zip(restored.query(data[:5], 3), expected, strict=True):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(restored.data, data)

        # gputree 0.2 stored (leafsize, compact, balanced), the points in heap
        # order, their original indices and a bounding box, in float64.
        order = rng.permutation(len(data))
        heap = (
            data[order].astype(np.float64),
            order.astype(np.int64),
            np.stack((data.min(0), data.max(0))).astype(np.float64),
        )
        old = gputree.KDTree.__new__(gputree.KDTree)
        old.__setstate__((1, (10, False, False), heap))
        self.assertEqual(old.data.dtype, np.float32)
        np.testing.assert_array_equal(old.query(data[:5], 3)[1], expected[1])

        from gputree import _tree  # the class path of version 1 pickles

        legacy = _tree.KDTree.__new__(_tree.KDTree)
        legacy.__setstate__(tree.__getstate__())
        np.testing.assert_array_equal(legacy.query(data[:5], 3)[1], expected[1])

        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.pkl"
            path.write_bytes(pickle.dumps(tree))
            script = (
                "import pickle; "
                f"f = open({str(path)!r}, 'rb'); "
                "tree = pickle.load(f); f.close(); "
                "print(tree.query(tree.data[:3], 1)[1].ravel().tolist())"
            )
            output = subprocess.run(
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(output.stdout.strip(), str(expected[1][:3, 0].tolist()))


if __name__ == "__main__":
    unittest.main()
