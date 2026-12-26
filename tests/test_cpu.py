"""Tests for cpuKDTree, sklearn.cpuKDTree, native @njit, and zero-CUDA use."""

import copy
import gc
import inspect
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import warnings

import numba
import numpy as np
from numba import njit, prange
from numba.core.errors import TypingError
from numba_kdtree import KDTree as UpstreamKDTree
from sklearn.neighbors import KDTree as SklearnKDTree

import gputree
from gputree import KDTree, Rows, cpuKDTree, gpuKDTree
from gputree.sklearn import KDTree as SklearnGPUTreeAlias
from gputree.sklearn import cpuKDTree as SklearnCPUTree
from gputree.sklearn import gpuKDTree as SklearnGPUTree


def _has_gpu():
    try:
        from numba_cuda_mlir import cuda

        return bool(
            cuda.is_available() and not getattr(cuda.config, "ENABLE_CUDASIM", False)
        )
    except ImportError:
        return False


def _squared_distances(points, queries):
    diff = queries[:, None, :].astype(np.float64) - points[None, :, :].astype(
        np.float64
    )
    return np.sum(diff * diff, axis=2)


@njit
def _njit_build_and_attrs(points):
    tree = cpuKDTree(points)
    return tree, tree.size, tree.data, tree.idx


@njit
def _njit_search_all(tree, queries, k, radius):
    nearest = tree.query(queries, k)
    unsorted = tree.query_parallel(
        queries, k, distance_upper_bound=0.25, return_sorted=False
    )
    rows_idx, cnt_idx = tree.query_radius(queries, radius, return_sorted=True)
    d_rows, i_rows, cnt_dist = tree.query_radius_parallel(
        queries, radius, return_sorted="distance", return_distance=True
    )
    lengths = tree.query_length(queries, radius)
    return nearest, unsorted, rows_idx, cnt_idx, d_rows, i_rows, cnt_dist, lengths


@njit
def _njit_array_radii(tree, queries, radii):
    d_rows, i_rows, counts = tree.query_radius(
        queries, radii, return_sorted="index", return_distance=True
    )
    lengths = tree.query_length(queries, radii)
    return d_rows, i_rows, counts, lengths


@njit
def _njit_sequential_single_queries(tree, queries):
    total = np.int64(0)
    for i in range(queries.shape[0]):
        _, idx, _ = tree.query(queries[i], k=1)
        total += idx[0, 0]
    return total


@njit(parallel=True)
def _njit_prange_rows(tree, queries, radius):
    rows, _ = tree.query_radius(queries, radius, return_sorted="index")
    out = np.empty(len(rows), dtype=np.int64)
    for i in prange(len(rows)):
        out[i] = len(rows[i])
    return out


@njit
def _njit_flag_runtime(tree, queries, flag):
    return tree.query_radius(queries, 0.2, return_distance=flag)


class CPUKDTreeTests(unittest.TestCase):
    """Pure-CPU tests: run with or without a CUDA GPU."""

    def test_aliases_and_signatures(self):
        """Public exports and method signatures match between CPU and GPU trees."""
        self.assertIs(KDTree, gpuKDTree)
        self.assertIs(gputree.KDTreeType, gpuKDTree)
        self.assertIs(SklearnGPUTreeAlias, SklearnGPUTree)
        for name in (
            "query",
            "query_parallel",
            "query_radius",
            "query_radius_parallel",
            "query_length",
        ):
            self.assertEqual(
                list(inspect.signature(getattr(cpuKDTree, name)).parameters),
                list(inspect.signature(getattr(gpuKDTree, name)).parameters),
            )
        for name in ("query", "query_radius"):
            self.assertEqual(
                list(inspect.signature(getattr(SklearnCPUTree, name)).parameters),
                list(inspect.signature(getattr(SklearnGPUTree, name)).parameters),
            )

    def test_exactness_against_bruteforce_and_edge_cases(self):
        """Exact k-NN, radius list, and counts across sizes, dims, and edge cases."""
        rng = np.random.default_rng(101)
        datasets = [
            ("empty_3d", np.empty((0, 3), dtype=np.float32)),
            ("single_3d", np.array([[0.25, -0.5, 1.0]], dtype=np.float32)),
            ("tiny_7_2d", rng.random((7, 2), dtype=np.float32)),
            ("small_64_1d", rng.random((64, 1), dtype=np.float32)),
            ("med_500_2d", rng.random((500, 2), dtype=np.float32)),
            ("med_500_3d", rng.random((500, 3), dtype=np.float32)),
            ("med_500_6d", rng.random((500, 6), dtype=np.float32)),
            ("med_400_7d", rng.random((400, 7), dtype=np.float32)),
            ("all_zero_400", np.zeros((400, 3), dtype=np.float32)),
            (
                "neg_zero_200",
                np.where(
                    rng.random((200, 3)) < 0.5,
                    np.float32(-0.0),
                    np.float32(0.0),
                ),
            ),
            (
                "dups_500",
                rng.integers(0, 4, size=(500, 3)).astype(np.float32),
            ),
        ]
        for label, pts in datasets:
            with self.subTest(case=label):
                n, m = pts.shape
                tree = cpuKDTree(pts)
                self.assertEqual(tree.size, n)
                np.testing.assert_array_equal(tree.data, pts)
                if n > 0:
                    np.testing.assert_array_equal(np.sort(tree.idx), np.arange(n))
                q = rng.random((80, m), dtype=np.float32)
                if label in ("all_zero_400", "neg_zero_200", "dups_500"):
                    q = pts[:80].copy()
                d2_ref = _squared_distances(pts, q) if n > 0 else np.empty((80, 0))

                # k-NN (including k > n, k > 64, walk="warp" with k > 64)
                for k in (1, 5, 70):
                    d_got, i_got, c_got = tree.query(q, k=k, walk="warp")
                    self.assertEqual(d_got.shape, (len(q), k))
                    self.assertEqual(i_got.shape, (len(q), k))
                    self.assertEqual(d_got.dtype, np.float32)
                    self.assertEqual(i_got.dtype, np.int32)
                    self.assertEqual(c_got.dtype, np.int32)
                    found = min(k, n)
                    np.testing.assert_array_equal(c_got, np.full(len(q), found))
                    if found < k:
                        np.testing.assert_array_equal(d_got[:, found:], np.inf)
                        np.testing.assert_array_equal(i_got[:, found:], -1)
                    if found > 0:
                        ref_sorted = np.sort(d2_ref, axis=1)[:, :found]
                        np.testing.assert_allclose(
                            d_got[:, :found], ref_sorted, rtol=1e-5, atol=1e-6
                        )

                # distance_upper_bound (strict)
                ub = 0.2
                d_ub, i_ub, c_ub = tree.query(q, k=8, distance_upper_bound=ub)
                for qi in range(len(q)):
                    cnt = int(c_ub[qi])
                    if cnt > 0:
                        self.assertTrue(np.all(d_ub[qi, :cnt] < ub * ub + 1e-6))
                    if cnt < 8:
                        self.assertTrue(np.all(i_ub[qi, cnt:] == -1))

                # Radius searches (scalar + negative -> abs, unsorted/index/distance)
                r = 0.25 if m <= 3 else 0.75
                cnt_len = tree.query_length(q, r)
                cnt_neg = tree.query_length(q, -r)
                np.testing.assert_array_equal(cnt_len, cnt_neg)
                for order in (False, True, "index", "distance"):
                    d_rows, i_rows, cnt = tree.query_radius(
                        q, r, return_sorted=order, return_distance=True
                    )
                    self.assertIsInstance(d_rows, Rows)
                    self.assertIsInstance(i_rows, Rows)
                    self.assertEqual(i_rows.offsets.dtype, np.int64)
                    self.assertEqual(d_rows.offsets.dtype, np.int64)
                    np.testing.assert_array_equal(cnt, cnt_len)
                    np.testing.assert_array_equal(i_rows.counts, cnt)
                    for qi in range(len(q)):
                        if order in (True, "index"):
                            self.assertTrue(np.all(i_rows[qi][:-1] <= i_rows[qi][1:]))
                        elif order == "distance":
                            self.assertTrue(np.all(d_rows[qi][:-1] <= d_rows[qi][1:]))
                        if n > 0:
                            want = np.flatnonzero(d2_ref[qi] <= np.float32(r * r))
                            differ = np.setxor1d(i_rows[qi], want)
                            if len(differ):
                                # Only float32 boundary rounding may differ
                                gaps = np.abs(
                                    np.sqrt(d2_ref[qi, differ].astype(np.float64)) - r
                                )
                                self.assertTrue(np.all(gaps <= 1e-5))

                # Per-query array radii
                radii = np.linspace(0.0, r, len(q), dtype=np.float32)
                d_a, i_a, c_a = tree.query_radius(
                    q, radii, return_sorted="index", return_distance=True
                )
                np.testing.assert_array_equal(c_a, tree.query_length(q, radii))
                np.testing.assert_array_equal(d_a.counts, c_a)

    def test_parallel_large_and_overflow_refill(self):
        """Parallel build (>16k), 1-pass radius, and skewed chunk overflow refill."""
        rng = np.random.default_rng(202)
        # Parallel build with duplicates & all-equal
        for pts in (
            np.zeros((20_000, 3), dtype=np.float32),
            rng.integers(0, 6, size=(20_000, 3)).astype(np.float32),
            rng.random((20_000, 3), dtype=np.float32),
            rng.random((20_000, 6), dtype=np.float32),
        ):
            tree = cpuKDTree(pts)
            np.testing.assert_array_equal(tree.data, pts)
            q = pts[:300]
            d, idx, cnt = tree.query(q, k=4)
            self.assertTrue(np.all(cnt == 4))
            self.assertTrue(np.all(d[:, 0] == 0.0))

        # Skewed queries forcing 1-pass chunk overflow + exact refill
        pts_skew = np.vstack(
            [
                rng.random((1500, 3), dtype=np.float32) * 0.01,
                rng.random((1500, 3), dtype=np.float32) + 10.0,
            ]
        )
        q_skew = np.vstack(
            [
                rng.random((3500, 3), dtype=np.float32) + 50.0,
                rng.random((400, 3), dtype=np.float32) * 0.01,
            ]
        )
        tree_s = cpuKDTree(pts_skew)
        cnt_only = tree_s.query_length(q_skew, 0.02)
        for order in (False, "index", "distance"):
            for wd in (False, True):
                res = tree_s.query_radius(
                    q_skew, 0.02, return_sorted=order, return_distance=wd
                )
                if wd:
                    d_r, i_r, c_r = res
                    np.testing.assert_array_equal(d_r.counts, cnt_only)
                else:
                    i_r, c_r = res
                np.testing.assert_array_equal(c_r, cnt_only)
                np.testing.assert_array_equal(i_r.counts, cnt_only)
                if order == "index":
                    for qi in range(3500, 3550):
                        self.assertTrue(np.all(i_r[qi][:-1] <= i_r[qi][1:]))
                elif order == "distance" and wd:
                    for qi in range(3500, 3550):
                        self.assertTrue(np.all(d_r[qi][:-1] <= d_r[qi][1:]))

    def test_numba_kdtree_and_sklearn_parity(self):
        """cpuKDTree matches numba-kdtree and sklearn.cpuKDTree matches scikit-learn."""
        rng = np.random.default_rng(303)
        pts = rng.random((4000, 3), dtype=np.float32)
        q = rng.random((100, 3), dtype=np.float32)

        # vs numba-kdtree
        ct = cpuKDTree(pts)
        nk = UpstreamKDTree(pts)
        d_c, i_c, c_c = ct.query(q, k=8)
        d_nk, i_nk, _ = nk.query_parallel(q, k=8)
        np.testing.assert_allclose(d_c, np.asarray(d_nk, np.float64) ** 2, rtol=1e-5)
        np.testing.assert_array_equal(i_c, i_nk)
        np.testing.assert_array_equal(c_c, np.full(len(q), 8))

        rows_c, cnt_c = ct.query_radius_parallel(q, 0.12, return_sorted=True)
        rows_nk = nk.query_radius_parallel(q, 0.12, return_sorted=True)
        for qi in range(len(q)):
            differ = np.setxor1d(rows_c[qi], np.asarray(rows_nk[qi]))
            if len(differ):
                dists = np.linalg.norm(pts[differ] - q[qi], axis=1)
                self.assertTrue(np.all(np.abs(dists - 0.12) <= 1e-5))

        # gputree.sklearn.cpuKDTree vs sklearn.neighbors.KDTree
        sk_cpu = SklearnCPUTree(pts, metric="euclidean")
        sk_ref = SklearnKDTree(pts, metric="euclidean")
        d_s, i_s = sk_cpu.query(q, k=8)
        d_ref, i_ref = sk_ref.query(q, k=8)
        np.testing.assert_allclose(d_s, d_ref**2, rtol=1e-5)
        np.testing.assert_array_equal(i_s, i_ref)
        i_only = sk_cpu.query(q, k=8, return_distance=False)
        np.testing.assert_array_equal(i_only, i_s)

        cnt_sk = sk_cpu.query_radius(q, 0.12, count_only=True)
        np.testing.assert_array_equal(cnt_sk, cnt_c)
        # Negative radii match nothing in sklearn interface
        self.assertTrue(np.all(sk_cpu.query_radius(q, -0.5, count_only=True) == 0))
        r_arr = np.full(len(q), 0.12, dtype=np.float32)
        r_arr[::2] = -0.1
        self.assertTrue(
            np.all(sk_cpu.query_radius(q, r_arr, count_only=True)[::2] == 0)
        )
        idx_obj, dist_obj = sk_cpu.query_radius(
            q, 0.12, return_distance=True, sort_results=True
        )
        for qi in range(len(q)):
            self.assertTrue(np.all(dist_obj[qi][:-1] <= dist_obj[qi][1:]))

    def test_thread_count_invariance(self):
        """Changing numba.set_num_threads() produces identical results."""
        rng = np.random.default_rng(404)
        pts = rng.random((6000, 3), dtype=np.float32)
        q = rng.random((4500, 3), dtype=np.float32)
        prev = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            t1 = cpuKDTree(pts)
            d1, i1, c1 = t1.query(q, k=8)
            r1, rc1 = t1.query_radius(q, 0.12, return_sorted="index")
            l1 = t1.query_length(q, 0.12)
            target_t = min(4, prev)
            numba.set_num_threads(target_t)
            t4 = cpuKDTree(pts)
            d4, i4, c4 = t4.query(q, k=8)
            r4, rc4 = t4.query_radius(q, 0.12, return_sorted="index")
            l4 = t4.query_length(q, 0.12)
            np.testing.assert_array_equal(d1, d4)
            np.testing.assert_array_equal(i1, i4)
            np.testing.assert_array_equal(c1, c4)
            np.testing.assert_array_equal(l1, l4)
            np.testing.assert_array_equal(r1.values, r4.values)
            np.testing.assert_array_equal(r1.offsets, r4.offsets)
            np.testing.assert_array_equal(rc1, rc4)
        finally:
            numba.set_num_threads(prev)

    def test_native_njit_nopython(self):
        """cpuKDTree compiles and runs 100% natively in @njit nopython mode."""
        rng = np.random.default_rng(505)
        pts = rng.random((1500, 3), dtype=np.float32)
        q = rng.random((300, 3), dtype=np.float32)
        radii = np.full(len(q), 0.15, dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("error", numba.NumbaWarning)
            tree, sz, data, idx = _njit_build_and_attrs(pts)
            self.assertIsInstance(tree, cpuKDTree)
            self.assertEqual(sz, len(pts))
            np.testing.assert_array_equal(data, pts)
            np.testing.assert_array_equal(idx, tree.idx)

            (
                nearest,
                unsorted,
                rows_idx,
                cnt_idx,
                d_rows,
                i_rows,
                cnt_dist,
                lengths,
            ) = _njit_search_all(tree, q, 6, 0.15)
            want_knn = tree.query(q, 6)
            for a, b in zip(nearest, want_knn, strict=True):
                np.testing.assert_array_equal(a, b)
            want_r, want_c = tree.query_radius(q, 0.15, return_sorted=True)
            np.testing.assert_array_equal(rows_idx.values, want_r.values)
            np.testing.assert_array_equal(rows_idx.offsets, want_r.offsets)
            np.testing.assert_array_equal(cnt_idx, want_c)
            np.testing.assert_array_equal(lengths, want_c)
            want_dr, want_ir, _ = tree.query_radius(
                q, 0.15, return_sorted="distance", return_distance=True
            )
            np.testing.assert_array_equal(d_rows.values, want_dr.values)
            np.testing.assert_array_equal(i_rows.values, want_ir.values)
            np.testing.assert_array_equal(cnt_dist, want_c)

            ad_rows, ai_rows, a_cnt, a_len = _njit_array_radii(tree, q, radii)
            np.testing.assert_array_equal(a_cnt, want_c)
            np.testing.assert_array_equal(a_len, want_c)
            np.testing.assert_array_equal(ai_rows.values, want_r.values)

            # 1-D sequential queries and prange Rows iteration
            seq_sum = _njit_sequential_single_queries(tree, q)
            self.assertEqual(seq_sum, int(tree.query(q, 1)[1][:, 0].sum()))
            np.testing.assert_array_equal(_njit_prange_rows(tree, q, 0.15), want_c)

        # Verify zero objmode in compiled LLVM IR
        for fn in (
            _njit_build_and_attrs,
            _njit_search_all,
            _njit_sequential_single_queries,
        ):
            for ir in fn.inspect_llvm().values():
                self.assertNotIn("objmode", ir.lower())

        with self.assertRaisesRegex(TypingError, "constant"):
            _njit_flag_runtime(tree, q, True)

        # Refcount stress test: repeated box/unbox must not crash or leak
        for _ in range(50):
            t_tmp, _, _, _ = _njit_build_and_attrs(pts[:200])
            _ = _njit_sequential_single_queries(t_tmp, q[:10])
        gc.collect()

    def test_pickle_copy_and_validation(self):
        """cpuKDTree and sklearn.cpuKDTree pickle/copy cleanly and validate errors."""
        rng = np.random.default_rng(606)
        pts = rng.random((300, 3), dtype=np.float32)
        q = rng.random((20, 3), dtype=np.float32)

        ct = cpuKDTree(pts)
        self.assertIn("cpuKDTree", repr(ct))
        for restored in (pickle.loads(pickle.dumps(ct)), copy.deepcopy(ct)):
            self.assertIsInstance(restored, cpuKDTree)
            np.testing.assert_array_equal(restored.data, pts)
            np.testing.assert_array_equal(restored.query(q, 4)[1], ct.query(q, 4)[1])

        sk = SklearnCPUTree(pts, metric="l2")
        self.assertIn("cpuKDTree", repr(sk))
        for restored in (pickle.loads(pickle.dumps(sk)), copy.deepcopy(sk)):
            self.assertIsInstance(restored, SklearnCPUTree)
            self.assertEqual(restored.metric, "l2")
            np.testing.assert_array_equal(restored.query(q, 4)[1], sk.query(q, 4)[1])

        # Invalid arguments
        with self.assertRaises(ValueError):
            ct.query(q, k=4, walk="invalid")
        with self.assertRaises(ValueError):
            ct.query_radius(q, 0.2, walk="invalid")
        with self.assertRaises(ValueError):
            ct.query_length(q, 0.2, walk="invalid")
        with self.assertRaises(ValueError):
            ct.query(q, k=0)
        with self.assertRaises(ValueError):
            ct.query(q, k=4, p=1.0)
        with self.assertRaises(ValueError):
            ct.query(q, k=4, eps=-0.1)
        with self.assertRaises(ValueError):
            cpuKDTree(np.array([[1.0, np.nan, 0.0]], dtype=np.float32))
        with self.assertRaises(ValueError):
            sk.query(q, k=len(pts) + 1)
        with self.assertRaises(ValueError):
            sk.query_radius(q, 0.2, count_only=True, return_distance=True)
        with self.assertRaises(ValueError):
            sk.query_radius(q, 0.2, sort_results=True, return_distance=False)

    def test_zero_cuda_import_in_subprocess(self):
        """cpuKDTree and sklearn.cpuKDTree work with CUDA modules completely absent."""
        script = """
import importlib.abc, sys, warnings
import numba, numpy as np

class BlockCUDA(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        blocked = ("cuda", "numba_cuda_mlir")
        if fullname in blocked or fullname.startswith(("cuda.", "numba_cuda_mlir.")):
            raise ImportError(f"blocked: {fullname}")
        return None

sys.meta_path.insert(0, BlockCUDA())

with warnings.catch_warnings():
    warnings.simplefilter("error", numba.NumbaWarning)
    from gputree import KDTree, Rows, cpuKDTree, gpuKDTree
    from gputree.sklearn import cpuKDTree as SkCPU, gpuKDTree as SkGPU

    pts = np.random.default_rng(0).random((500, 3), dtype=np.float32)
    q = np.random.default_rng(1).random((100, 3), dtype=np.float32)

    t = cpuKDTree(pts)
    d, i, c = t.query(q, k=4)
    rows, cnt = t.query_radius(q, 0.2, return_sorted="index")
    assert len(rows) == 100 and np.array_equal(cnt, t.query_length(q, 0.2))

    sk = SkCPU(pts)
    sd, si = sk.query(q, k=4)
    assert np.array_equal(sd, d) and np.array_equal(si, i)

    @numba.njit
    def f(p, qq):
        tr = cpuKDTree(p)
        return tr.query(qq, 4)[1], tr.query_length(qq, 0.2)

    ni, nc = f(pts, q)
    assert np.array_equal(ni, i) and np.array_equal(nc, cnt)

    # Confirm CUDA packages were never imported
    assert not any(
        k in ("cuda", "numba_cuda_mlir") or k.startswith("cuda.") for k in sys.modules
    )

    # Confirm gpuKDTree fails cleanly with a helpful RuntimeError
    for cls in (gpuKDTree, KDTree, SkGPU):
        try:
            cls(pts)
        except RuntimeError as exc:
            assert "cpuKDTree" in str(exc)
        else:
            raise AssertionError(f"{cls} should have failed without CUDA")
print("OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"zero-CUDA subprocess failed:\n{proc.stdout}\n{proc.stderr}",
        )
        self.assertIn("OK", proc.stdout)

    @unittest.skipUnless(_has_gpu(), "requires CUDA GPU")
    def test_to_gpu_to_cpu_and_gpu_parity(self):
        """Zero-rebuild to_gpu() / to_cpu() conversions match GPU results exactly."""
        rng = np.random.default_rng(707)
        pts = rng.random((5000, 3), dtype=np.float32)
        q = rng.random((200, 3), dtype=np.float32)

        ct = cpuKDTree(pts)
        gt = ct.to_gpu()
        self.assertIsInstance(gt, gpuKDTree)
        ct2 = gt.to_cpu()
        self.assertIsInstance(ct2, cpuKDTree)

        d_c, i_c, c_c = ct.query(q, k=16)
        d_g, i_g, c_g = gt.query(q, k=16)
        d_c2, i_c2, c_c2 = ct2.query(q, k=16)
        np.testing.assert_array_equal(d_c, d_c2)
        np.testing.assert_array_equal(i_c, i_c2)
        np.testing.assert_allclose(d_c, d_g, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(c_c, c_g)

        r_c, rc_c = ct.query_radius(q, 0.1, return_sorted="index")
        r_g, rc_g = gt.query_radius(q, 0.1, return_sorted="index")
        self.assertLessEqual(int(np.abs(rc_c - rc_g).sum()), 2)

        # sklearn to_gpu() / to_cpu()
        sk_c = SklearnCPUTree(pts, metric="euclidean")
        sk_g = sk_c.to_gpu()
        self.assertIsInstance(sk_g, SklearnGPUTree)
        self.assertEqual(sk_g.metric, "euclidean")
        sk_c2 = sk_g.to_cpu()
        self.assertIsInstance(sk_c2, SklearnCPUTree)
        np.testing.assert_array_equal(sk_c.query(q, 8)[1], sk_c2.query(q, 8)[1])

        # Passing cpuKDTree to gputree.cuda raises clear TypeError suggesting to_gpu()
        from gputree import cuda as gpu

        with self.assertRaisesRegex(TypeError, "to_gpu"):
            gpu.device_view(ct)

    def test_int64_offsets_beyond_int32(self):
        """CSR prefix sums use int64 and support totals exceeding 2**31 - 1."""
        from gputree._cpu_search import _prefix_sum_offsets

        big_counts = np.array([1_500_000_000, 1_500_000_000], dtype=np.int32)
        offsets, total = _prefix_sum_offsets(big_counts)
        self.assertEqual(offsets.dtype, np.int64)
        self.assertEqual(int(total), 3_000_000_000)
        np.testing.assert_array_equal(
            offsets, np.array([0, 1_500_000_000, 3_000_000_000], dtype=np.int64)
        )
        if _has_gpu():
            from numba_cuda_mlir import cuda

            from gputree._primitives import exclusive_offsets

            d_counts = cuda.to_device(big_counts)
            d_offsets = cuda.device_array(3, dtype=np.int64)
            exclusive_offsets(d_counts, d_offsets)
            got = d_offsets.copy_to_host()
            self.assertEqual(got.dtype, np.int64)
            np.testing.assert_array_equal(got, offsets)

    def test_cross_process_cached_specializations(self):
        """Specializations compiled in separate processes load cleanly together."""
        with tempfile.TemporaryDirectory() as cache_dir:
            env = os.environ.copy()
            env["NUMBA_CACHE_DIR"] = cache_dir

            # Compile three distinct _make_cell_knn_runner specializations in
            # three separate processes (each starting with LLVM counter $1).
            for call in (
                "t.query(q, k=1)",
                "t.query(q, k=16, return_sorted=True)",
                "t.query(q, k=16, return_sorted=False)",
            ):
                script = (
                    "import numpy as np\n"
                    "from gputree import cpuKDTree\n"
                    "pts = np.random.default_rng(0).random((8000, 3), np.float32)\n"
                    "q = np.random.default_rng(1).random((5000, 3), np.float32)\n"
                    "t = cpuKDTree(pts)\n"
                    f"{call}\n"
                )
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # Fourth process must load all three warm with 100% cache hits and
            # exact parity (no LLVM symbol / NRT descriptor collision).
            verify = """
import numpy as np
from gputree import cpuKDTree
from gputree._cpu_search import _make_cell_knn_runner

pts = np.random.default_rng(0).random((8000, 3), np.float32)
q = np.random.default_rng(1).random((5000, 3), np.float32)
t = cpuKDTree(pts)
d1, i1, c1 = t.query(q, k=1)
ds, is_, cs = t.query(q, k=16, return_sorted=True)
du, iu, cu = t.query(q, k=16, return_sorted=False)
assert d1.shape == (5000, 1) and ds.shape == (5000, 16) and du.shape == (5000, 16)
assert np.array_equal(c1, np.ones(5000, np.int32))
assert np.array_equal(cs, np.full(5000, 16, np.int32))
assert np.array_equal(cu, cs)
assert np.array_equal(np.sort(du, axis=1), ds)
for spec in ((3, True, True), (3, False, True), (3, False, False)):
    fn = _make_cell_knn_runner(*spec)
    assert sum(fn.stats.cache_hits.values()) >= 1, (spec, fn.stats)
    assert sum(fn.stats.cache_misses.values()) == 0, (spec, fn.stats)
print("OK")
"""
            proc = subprocess.run(
                [sys.executable, "-c", verify],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            self.assertIn("OK", proc.stdout)

    def test_small_batch_adaptive_cutoff_and_threads(self):
        """Small-batch serial/parallel cutoffs and nogil threads agree exactly."""
        import threading

        rng = np.random.default_rng(19)
        pts = rng.random((4000, 3), dtype=np.float32)
        qs = rng.random((100, 3), dtype=np.float32)
        tree = cpuKDTree(pts)
        ref_d, ref_i, ref_c = tree.query(qs, k=16)
        ref_rows, ref_cnt = tree.query_radius(qs, 0.12, return_sorted="distance")
        ref_16_vals = ref_rows.values[: int(ref_rows.offsets[16])]

        for qn in (1, 16, 35, 36, 40, 48, 63, 64, 96):
            d, idx, cnt = tree.query(qs[:qn], k=16)
            np.testing.assert_array_equal(idx, ref_i[:qn])
            np.testing.assert_array_equal(d, ref_d[:qn])
            np.testing.assert_array_equal(cnt, ref_c[:qn])
            rows, rcnt = tree.query_radius(qs[:qn], 0.12, return_sorted="distance")
            np.testing.assert_array_equal(rcnt, ref_cnt[:qn])
            np.testing.assert_array_equal(
                rows.values, ref_rows.values[: int(ref_rows.offsets[qn])]
            )

        errors = []

        def worker():
            try:
                for _ in range(10):
                    _, idx, _ = tree.query(qs[:16], k=16)
                    np.testing.assert_array_equal(idx, ref_i[:16])
                    rows, _ = tree.query_radius(qs[:16], 0.12, return_sorted="distance")
                    np.testing.assert_array_equal(rows.values, ref_16_vals)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])

    def test_deferred_numba_import_and_cached_njit_reload(self):
        """Deferred Numba hook registers on reverse import and cached @njit reloads."""
        import os
        import tempfile
        import textwrap

        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "cached_cpu_njit.py")
            with open(script, "w") as handle:
                handle.write(
                    textwrap.dedent(
                        """
                        import sys
                        import numpy as np
                        import gputree
                        assert "numba" not in sys.modules
                        assert "llvmlite" not in sys.modules
                        from numba import njit
                        from gputree import cpuKDTree

                        @njit(cache=True)
                        def run_all(pts, qs):
                            tree = cpuKDTree(pts)
                            d, idx, cnt = tree.query(qs, k=4)
                            rows, rcnt = tree.query_radius(qs, 0.2, return_sorted=True)
                            lens = tree.query_length(qs, 0.2)
                            return d, idx, cnt, rows, rcnt, lens, tree.data.shape[0]

                        rng = np.random.default_rng(11)
                        pts = rng.random((500, 3), dtype=np.float32)
                        qs = rng.random((40, 3), dtype=np.float32)
                        d, idx, cnt, rows, rcnt, lens, n = run_all(pts, qs)
                        ref = cpuKDTree(pts)
                        rd, ri, _ = ref.query(qs, k=4)
                        np.testing.assert_array_equal(d, rd)
                        np.testing.assert_array_equal(idx, ri)
                        np.testing.assert_array_equal(rcnt, lens)
                        assert n == 500
                        hits = sum(run_all._cache_hits.values())
                        misses = sum(run_all._cache_misses.values())
                        print(f"HITS={hits} MISSES={misses}")
                        """
                    )
                )
            env = dict(os.environ, NUMBA_CACHE_DIR=os.path.join(tmp, "cache"))
            for expected in ("HITS=0 MISSES=1", "HITS=1 MISSES=0"):
                proc = subprocess.run(
                    [sys.executable, script],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
                self.assertIn(expected, proc.stdout)


if __name__ == "__main__":
    unittest.main()
