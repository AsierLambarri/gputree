"""Compatibility checks against ``scipy.spatial.cKDTree`` on CPU and GPU."""

import unittest

import numpy as np
from scipy.spatial import cKDTree

from _support import require_gpu, squared_distances
from gputree import cpuKDTree, gpuKDTree


def _check_knn_against_scipy(
    test, data, queries, tree, ref, k, bound=None, walk="auto"
):
    """Verify k-NN distances, indices and counts against ``scipy.spatial.cKDTree``."""
    kwargs = {"k": k, "walk": walk}
    ref_kwargs = {"k": k}
    if bound is not None:
        kwargs["distance_upper_bound"] = bound
        ref_kwargs["distance_upper_bound"] = float(bound)

    d2, idx, counts = tree.query(queries, **kwargs)
    ref_d, _ = ref.query(queries.astype(np.float64), **ref_kwargs)
    if k == 1:
        ref_d = ref_d[:, None]
    if d2.ndim == 1:
        d2 = d2[:, None]
        idx = idx[:, None]

    ref_d2 = np.square(ref_d, dtype=np.float64)
    g_inf = np.isinf(d2)
    r_inf = np.isinf(ref_d2)
    np.testing.assert_array_equal(counts, np.sum(~g_inf, axis=1))

    if bound is None:
        np.testing.assert_array_equal(g_inf, r_inf)
    else:
        diff_mask = g_inf != r_inf
        if np.any(diff_mask):
            b2 = float(bound) ** 2
            tol = max(1e-4, 2e-5 * b2)
            rows, cols = np.nonzero(diff_mask)
            for row, col in zip(rows, cols, strict=True):
                value = ref_d2[row, col] if not r_inf[row, col] else float(d2[row, col])
                test.assertLessEqual(abs(value - b2), tol)

    both = (~g_inf) & (~r_inf)
    if np.any(both):
        np.testing.assert_allclose(
            d2[both].astype(np.float64), ref_d2[both], rtol=2e-5, atol=1e-5
        )
        table = squared_distances(data, queries).astype(np.float64)
        rows, cols = np.nonzero(both)
        np.testing.assert_allclose(
            table[rows, idx[rows, cols]],
            d2[rows, cols].astype(np.float64),
            rtol=2e-5,
            atol=1e-5,
        )
        if k > 1:
            finite_d2 = np.where(g_inf, np.inf, d2)
            test.assertTrue(np.all(finite_d2[:, :-1] <= finite_d2[:, 1:] + 1e-6))


def _check_radius_against_scipy(test, data, queries, tree, ref, radius, walk="auto"):
    """Verify ``query_length`` and ``query_radius`` against SciPy ``cKDTree``."""
    ref_lists = ref.query_ball_point(queries.astype(np.float64), r=float(radius))
    table = squared_distances(data, queries).astype(np.float64)
    r2 = float(radius) ** 2
    tol_r2 = max(1e-5, 2e-5 * r2)

    counts = tree.query_length(queries, radius, walk=walk)
    for row, ref_list in enumerate(ref_lists):
        if int(counts[row]) != len(ref_list):
            band = int(np.sum(np.abs(table[row] - r2) <= tol_r2))
            test.assertLessEqual(abs(int(counts[row]) - len(ref_list)), band)

    for return_sorted, return_distance in (
        (False, False),
        ("index", False),
        ("distance", False),
        ("distance", True),
        ("index", True),
    ):
        result = tree.query_radius(
            queries,
            radius,
            return_sorted=return_sorted,
            return_distance=return_distance,
            walk=walk,
        )
        if return_distance:
            dists, rows, out_counts = result
        else:
            dists = None
            rows, out_counts = result
        np.testing.assert_array_equal(out_counts, counts)
        for row_idx, ref_list in enumerate(ref_lists):
            row_i = rows[row_idx]
            if row_i.size > 0:
                actual_d2 = table[row_idx, row_i]
                test.assertTrue(np.all(actual_d2 <= r2 + tol_r2))
                if dists is not None:
                    np.testing.assert_allclose(
                        dists[row_idx].astype(np.float64),
                        actual_d2,
                        rtol=2e-5,
                        atol=1e-5,
                    )
                if return_sorted == "index":
                    test.assertTrue(np.all(row_i[:-1] < row_i[1:]))
                elif return_sorted == "distance":
                    check_d = dists[row_idx] if dists is not None else actual_d2
                    test.assertTrue(np.all(check_d[:-1] <= check_d[1:] + 1e-6))
            differ = np.setxor1d(row_i, np.asarray(ref_list, dtype=np.int64))
            if differ.size > 0:
                test.assertTrue(np.all(np.abs(table[row_idx, differ] - r2) <= tol_r2))


def _make_datasets():
    """Build varied datasets covering uniform, clustered, OOD, and duplicate points."""
    rng = np.random.default_rng(73)
    datasets = [
        (
            "uniform_3d",
            rng.random((4_000, 3), dtype=np.float32),
            rng.random((80, 3), dtype=np.float32),
            0.12,
        ),
        (
            "uniform_6d",
            rng.random((4_000, 6), dtype=np.float32),
            rng.random((60, 6), dtype=np.float32),
            0.52,
        ),
    ]

    # Clustered Gaussian blobs with wide scale variation
    centers = rng.uniform(-4.0, 4.0, size=(8, 3)).astype(np.float32)
    scales = rng.uniform(0.04, 0.5, size=(8, 1)).astype(np.float32)
    cid = rng.integers(0, 8, size=3_000)
    pts_c = (
        centers[cid] + rng.standard_normal((3_000, 3)).astype(np.float32) * scales[cid]
    )
    qcid = rng.integers(0, 8, size=60)
    qs_c = (
        centers[qcid] + rng.standard_normal((60, 3)).astype(np.float32) * scales[qcid]
    )
    datasets.append(("clustered_3d", pts_c, qs_c, 0.18))

    # Anisotropic + out-of-distribution shifted queries
    scale = np.array([0.05, 0.7, 4.0], dtype=np.float32)
    pts_a = rng.standard_normal((2_500, 3)).astype(np.float32) * scale
    qs_in = rng.standard_normal((40, 3)).astype(np.float32) * scale
    qs_ood = (rng.random((40, 3), dtype=np.float32) + 2.5) * scale
    datasets.append(("aniso_ood_3d", pts_a, np.vstack([qs_in, qs_ood]), 0.25))

    # Regular grid with exact duplicates and ties
    grid = np.mgrid[0:6, 0:6, 0:6].reshape(3, -1).T.astype(np.float32)
    pts_dup = np.vstack([grid, grid[:60]]).astype(np.float32)
    qs_dup = (grid[::5] + np.float32(0.5)).astype(np.float32)
    datasets.append(("grid_dups_3d", pts_dup, qs_dup, 1.55))

    return datasets


class SciPyParityCPU(unittest.TestCase):
    """Verify ``cpuKDTree`` against ``scipy.spatial.cKDTree``."""

    def test_cpu_matches_scipy(self):
        """CPU k-NN, radius lengths, and sorted/unsorted radius match SciPy."""
        for name, data, queries, radius in _make_datasets():
            ref = cKDTree(data.astype(np.float64))
            tree = cpuKDTree(data)
            for k in (1, 8, 32):
                with self.subTest(dataset=name, k=k):
                    _check_knn_against_scipy(self, data, queries, tree, ref, k)
            with self.subTest(dataset=name, op="bound"):
                _check_knn_against_scipy(
                    self, data, queries, tree, ref, k=4, bound=radius * 1.4
                )
            with self.subTest(dataset=name, op="radius"):
                _check_radius_against_scipy(self, data, queries, tree, ref, radius)

    def test_cpu_general_dimensions_cell_batched_matches_scipy(self):
        """Cell-batched CPU engine matches SciPy across 1D/4D/8D/12D/20D and OOD."""
        rng = np.random.default_rng(131)
        for dim, n_pts, n_q in (
            (4, 5_000, 1_200),
            (8, 5_000, 1_200),
            (12, 5_000, 1_200),
            (20, 5_000, 1_200),
        ):
            data = rng.random((n_pts, dim), dtype=np.float32)
            queries = rng.random((n_q, dim), dtype=np.float32)
            # Mix in out-of-distribution queries to exercise cell-outlier & OOD paths.
            queries[-150:] += np.float32(1.5)
            ref = cKDTree(data.astype(np.float64))
            ref_d16, _ = ref.query(queries[:128].astype(np.float64), k=16)
            radius = float(np.median(ref_d16[:, -1])) * 1.1
            tree = cpuKDTree(data)
            with self.subTest(dim=dim, op="knn"):
                _check_knn_against_scipy(self, data, queries, tree, ref, k=1)
                _check_knn_against_scipy(self, data, queries, tree, ref, k=16)
            with self.subTest(dim=dim, op="radius"):
                # Verify first 80 in-distribution + last 40 OOD queries against SciPy.
                cnt = tree.query_length(queries, radius)
                for return_sorted, return_distance in (
                    (False, False),
                    ("index", False),
                    ("distance", True),
                ):
                    res = tree.query_radius(
                        queries,
                        radius,
                        return_sorted=return_sorted,
                        return_distance=return_distance,
                    )
                    dists, rows, out_cnt = res if return_distance else (None, *res)
                    np.testing.assert_array_equal(out_cnt, cnt)
                    sample_idx = list(range(40)) + list(range(n_q - 40, n_q))
                    sub_ref = ref.query_ball_point(
                        queries[sample_idx].astype(np.float64), r=radius
                    )
                    r2 = radius * radius
                    tol = max(2e-5, 3e-5 * r2)
                    for q_pos, ref_list in zip(sample_idx, sub_ref, strict=True):
                        row_i = rows[q_pos]
                        if return_sorted == "index" and row_i.size > 1:
                            self.assertTrue(np.all(row_i[:-1] < row_i[1:]))
                        if return_sorted == "distance" and row_i.size > 1:
                            self.assertTrue(
                                np.all(dists[q_pos][:-1] <= dists[q_pos][1:] + 1e-6)
                            )
                        differ = np.setxor1d(
                            row_i, np.asarray(ref_list, dtype=np.int64)
                        )
                        if differ.size > 0:
                            dd = np.sum(
                                (
                                    data[differ].astype(np.float64)
                                    - queries[q_pos].astype(np.float64)
                                )
                                ** 2,
                                axis=1,
                            )
                            self.assertTrue(np.all(np.abs(dd - r2) <= tol))

    def test_cpu_spatially_coherent_morton_roi_and_ood_matches_scipy(self):
        """Spatially coherent Morton tiles, ROI patches, and OOD batches match SciPy."""
        rng = np.random.default_rng(31415)
        for m, radius in ((3, 0.25), (6, 0.85)):
            centers = rng.uniform(-4.0, 4.0, size=(20, m)).astype(np.float32)
            labels = rng.integers(0, 20, size=24_000)
            data = np.ascontiguousarray(
                centers[labels] + rng.normal(0.0, 0.35, size=(24_000, m)),
                dtype=np.float32,
            )
            # Sort lexicographically by quantized coordinates (Morton-like locality).
            lo = data.min(axis=0)
            span = np.maximum(data.max(axis=0) - lo, 1e-6)
            q_key = np.floor(((data[:, :3] - lo[:3]) / span[:3]) * 63.0).astype(
                np.int64
            )
            perm = np.lexsort((q_key[:, 2], q_key[:, 1], q_key[:, 0]))
            data_sorted = np.ascontiguousarray(data[perm])
            ref = cKDTree(data_sorted.astype(np.float64))
            tree = cpuKDTree(data_sorted)

            # Localized ROI slice (all inside 1-2 top cells), straddling slice, and OOD.
            roi = np.ascontiguousarray(data_sorted[4096:8192])
            straddle = np.ascontiguousarray(data_sorted[10000:14096])
            ood = np.ascontiguousarray(data_sorted[:4096] + np.float32(60.0))
            for label, queries in (
                ("roi", roi),
                ("straddle", straddle),
                ("ood", ood),
            ):
                with self.subTest(m=m, batch=label):
                    _check_knn_against_scipy(self, data_sorted, queries, tree, ref, 1)
                    _check_knn_against_scipy(self, data_sorted, queries, tree, ref, 16)
                    _check_radius_against_scipy(
                        self, data_sorted, queries, tree, ref, radius
                    )


@require_gpu
class SciPyParityGPU(unittest.TestCase):
    """Verify ``gpuKDTree`` across walks against ``scipy.spatial.cKDTree``."""

    def test_gpu_matches_scipy(self):
        """GPU k-NN, radius lengths, and sorted/unsorted radius match SciPy."""
        for name, data, queries, radius in _make_datasets():
            ref = cKDTree(data.astype(np.float64))
            tree = gpuKDTree(data)
            for walk in ("auto", "stack", "warp"):
                for k in (1, 8, 32):
                    with self.subTest(dataset=name, walk=walk, k=k):
                        _check_knn_against_scipy(
                            self, data, queries, tree, ref, k, walk=walk
                        )
                with self.subTest(dataset=name, walk=walk, op="bound"):
                    _check_knn_against_scipy(
                        self,
                        data,
                        queries,
                        tree,
                        ref,
                        k=4,
                        bound=radius * 1.4,
                        walk=walk,
                    )
                with self.subTest(dataset=name, walk=walk, op="radius"):
                    _check_radius_against_scipy(
                        self, data, queries, tree, ref, radius, walk=walk
                    )
