"""Zero-allocation ``gputree.cpu`` primitives inside ``@numba.njit`` functions."""

import subprocess
import sys
import unittest

import numpy as np
from numba import njit, prange
from numba.core.errors import TypingError
from numba.core.runtime import rtsys

import gputree
from _support import check_neighbors, tricky_points
from gputree import cpu as gcpu


@njit(parallel=True)
def _run_all_primitives(tree, queries, k, bound, r, cap):
    """Run every ``gputree.cpu`` primitive in parallel across ``queries``."""
    nq = queries.shape[0]
    n1_d2 = np.empty(nq, dtype=np.float32)
    n1_idx = np.empty(nq, dtype=np.int32)
    kn_d2 = np.empty((nq, k), dtype=np.float32)
    kn_idx = np.empty((nq, k), dtype=np.int32)
    kn_cnt = np.empty(nq, dtype=np.int32)
    r_cnt = np.empty(nq, dtype=np.int32)
    f_cnt = np.empty(nq, dtype=np.int32)
    f_ids = np.full((nq, cap), -7, dtype=np.int32)
    f_d2 = np.full((nq, cap), -1.0, dtype=np.float32)
    f_cnt_nodist = np.empty(nq, dtype=np.int32)
    f_ids_nodist = np.full((nq, cap), -7, dtype=np.int32)
    s_cnt = np.empty(nq, dtype=np.int32)
    s_ids = np.full((nq, cap), -7, dtype=np.int32)
    s_d2 = np.full((nq, cap), -1.0, dtype=np.float32)

    for q in prange(nq):
        pt = queries[q]
        d2, idx = gcpu.nearest(tree, pt, bound)
        n1_d2[q] = d2
        n1_idx[q] = idx
        kn_cnt[q] = gcpu.nearest_k(tree, pt, kn_d2[q], kn_idx[q], bound)
        r_cnt[q] = gcpu.radius_count(tree, pt, r)
        f_cnt[q] = gcpu.radius_fill(tree, pt, r, f_ids[q], f_d2[q])
        f_cnt_nodist[q] = gcpu.radius_fill(tree, pt, r, f_ids_nodist[q])

        # Stream with return_distance=True and verify match count & order.
        pos = np.int32(0)
        node = np.int32(0)
        prev = np.int32(-1)
        row = np.int32(0)
        while node >= 0:
            md2, mid, node, prev, row = gcpu.radius_next(
                tree, pt, r, node, prev, row, return_distance=True
            )
            if mid >= 0:
                if pos < cap:
                    s_ids[q, pos] = mid
                    s_d2[q, pos] = md2
                pos += np.int32(1)
        s_cnt[q] = pos

    return (
        n1_d2,
        n1_idx,
        kn_d2,
        kn_idx,
        kn_cnt,
        r_cnt,
        f_cnt,
        f_ids,
        f_d2,
        f_cnt_nodist,
        f_ids_nodist,
        s_cnt,
        s_ids,
        s_d2,
    )


@njit
def _stream_4tuple(tree, pt, r, out):
    """Exercise default 4-tuple ``radius_next(..., return_distance=False)``."""
    pos = np.int32(0)
    node = np.int32(0)
    prev = np.int32(-1)
    row = np.int32(0)
    while node >= 0:
        mid, node, prev, row = gcpu.radius_next(tree, pt, r, node, prev, row)
        if mid >= 0:
            if pos < out.shape[0]:
                out[pos] = mid
            pos += np.int32(1)
    return pos


@njit
def _zero_alloc_probe(tree, queries, r, scratch_d2, scratch_idx, scratch_r_idx):
    """Run all 5 primitives inside one loop with caller-owned scratch (0 NRT)."""
    acc = np.int64(0)
    for i in range(queries.shape[0]):
        pt = queries[i]
        _, idx1 = gcpu.nearest(tree, pt)
        acc += idx1
        acc += gcpu.nearest_k(tree, pt, scratch_d2, scratch_idx)
        acc += gcpu.radius_count(tree, pt, r)
        acc += gcpu.radius_fill(tree, pt, r, scratch_r_idx)
        node, prev, row = np.int32(0), np.int32(-1), np.int32(0)
        while node >= 0:
            mid, node, prev, row = gcpu.radius_next(tree, pt, r, node, prev, row)
            if mid >= 0:
                acc += mid
    return acc


class CpuNjitPrimitivesTests(unittest.TestCase):
    """Verify ``gputree.cpu`` zero-alloc ``@njit`` primitives."""

    def test_parity_across_dimensions_sizes_and_edge_cases(self):
        """Primitives match ``cpuKDTree`` across 1D-8D, sizes, bounds, and NaNs."""
        rng = np.random.default_rng(2026)
        for m in (1, 2, 3, 4, 6, 8):
            for n in (0, 1, 7, 8, 9, 100, 3000):
                if n == 0:
                    data = np.empty((0, m), dtype=np.float32)
                    queries = rng.random((8, m)).astype(np.float32)
                else:
                    data = tricky_points(rng, n, m)
                    queries = np.concatenate([rng.random((24, m)), data[:8]]).astype(
                        np.float32
                    )
                tree = gputree.cpuKDTree(data)
                radius = 0.25 if m < 5 else 0.7
                cases = [(5, np.inf, radius), (5, 0.2, 0.0)]
                if m == 3 and n == 100:
                    cases += [
                        (1, np.inf, radius),
                        (33, np.inf, -radius),
                        (5, -np.inf, radius),
                        (5, np.nan, radius),
                        (5, 0.3, np.nan),
                    ]
                for k, bound, r in cases:
                    with self.subTest(m=m, n=n, k=k, bound=bound, r=r):
                        cap = max(n, 16)
                        (
                            n1_d2,
                            n1_idx,
                            kn_d2,
                            kn_idx,
                            kn_cnt,
                            r_cnt,
                            f_cnt,
                            f_ids,
                            f_d2,
                            f_cnt_nd,
                            f_ids_nd,
                            s_cnt,
                            s_ids,
                            s_d2,
                        ) = _run_all_primitives(tree, queries, k, bound, r, cap)

                        if np.isnan(bound):
                            np.testing.assert_array_equal(n1_d2, np.inf)
                            np.testing.assert_array_equal(n1_idx, -1)
                            np.testing.assert_array_equal(kn_idx, -1)
                            np.testing.assert_array_equal(kn_cnt, 0)
                        else:
                            n1_cnt = (n1_idx >= 0).astype(np.int32)
                            if n > 0:
                                check_neighbors(
                                    self,
                                    data,
                                    queries,
                                    (n1_d2[:, None], n1_idx[:, None], n1_cnt),
                                    1,
                                    bound,
                                )
                                check_neighbors(
                                    self,
                                    data,
                                    queries,
                                    (kn_d2, kn_idx, kn_cnt),
                                    k,
                                    bound,
                                )
                            else:
                                np.testing.assert_array_equal(n1_d2, np.inf)
                                np.testing.assert_array_equal(n1_idx, -1)
                                np.testing.assert_array_equal(kn_d2, np.inf)
                                np.testing.assert_array_equal(kn_idx, -1)
                                np.testing.assert_array_equal(kn_cnt, 0)

                        if np.isnan(r):
                            np.testing.assert_array_equal(r_cnt, 0)
                            np.testing.assert_array_equal(f_cnt, 0)
                            np.testing.assert_array_equal(f_cnt_nd, 0)
                            np.testing.assert_array_equal(s_cnt, 0)
                        else:
                            from _support import brute_radius

                            want_rows, want_d2 = brute_radius(data, queries, r)["index"]
                            want_cnt = np.array(
                                [len(row) for row in want_rows], dtype=np.int32
                            )
                            np.testing.assert_array_equal(r_cnt, want_cnt)
                            np.testing.assert_array_equal(f_cnt, want_cnt)
                            np.testing.assert_array_equal(f_cnt_nd, want_cnt)
                            np.testing.assert_array_equal(s_cnt, want_cnt)
                            for q_i in range(len(queries)):
                                c = int(want_cnt[q_i])
                                np.testing.assert_array_equal(
                                    f_ids[q_i, :c], f_ids_nd[q_i, :c]
                                )
                                ord_f = np.argsort(f_ids[q_i, :c])
                                ord_s = np.argsort(s_ids[q_i, :c])
                                np.testing.assert_array_equal(
                                    f_ids[q_i, :c][ord_f], want_rows[q_i]
                                )
                                np.testing.assert_array_equal(
                                    s_ids[q_i, :c][ord_s], want_rows[q_i]
                                )
                                np.testing.assert_array_equal(
                                    f_d2[q_i, :c][ord_f], want_d2[q_i]
                                )
                                np.testing.assert_array_equal(
                                    s_d2[q_i, :c][ord_s], want_d2[q_i]
                                )

    def test_overflow_capacity_and_4tuple_stream(self):
        """``radius_fill`` truncates on overflow and returns the exact total count."""
        rng = np.random.default_rng(7)
        pts = rng.random((2000, 3)).astype(np.float32)
        tree = gputree.cpuKDTree(pts)
        q = pts[:5]
        # Deliberately tiny cap = 3 so every query overflows safely.
        res = _run_all_primitives(tree, q, 4, np.inf, 0.35, 3)
        r_cnt, f_cnt, f_ids, _, f_cnt_nd, f_ids_nd = res[5:11]
        self.assertTrue(np.all(r_cnt > 3))
        np.testing.assert_array_equal(f_cnt, r_cnt)
        np.testing.assert_array_equal(f_cnt_nd, r_cnt)
        np.testing.assert_array_equal(f_ids, f_ids_nd)

        # Verify 4-tuple radius_next matches full count.
        out = np.empty(int(r_cnt[0]) + 4, dtype=np.int32)
        got_c = _stream_4tuple(tree, q[0], 0.35, out)
        self.assertEqual(got_c, int(r_cnt[0]))

        # Verify r=inf (full-tree acceptance), OOD (root pruning), and NaN query point.
        q_special = np.array(
            [[0.5, 0.5, 0.5], [100.0, 100.0, 100.0], [np.nan, 0.5, 0.5]],
            dtype=np.float32,
        )
        res_inf = _run_all_primitives(tree, q_special, 4, np.inf, np.inf, len(pts))
        self.assertEqual(int(res_inf[5][0]), len(pts))
        self.assertEqual(int(res_inf[6][0]), len(pts))
        self.assertEqual(int(res_inf[9][0]), len(pts))
        self.assertEqual(int(res_inf[11][0]), len(pts))
        # NaN coordinate point matches nothing across all 5 primitives.
        self.assertTrue(np.isinf(res_inf[0][2]))
        self.assertEqual(int(res_inf[1][2]), -1)
        self.assertEqual(int(res_inf[4][2]), 0)
        self.assertTrue(np.all(res_inf[3][2] == -1))
        self.assertEqual(int(res_inf[5][2]), 0)
        self.assertEqual(int(res_inf[6][2]), 0)
        self.assertEqual(int(res_inf[11][2]), 0)
        # OOD point with finite radius returns 0 matches via root pruning.
        res_ood = _run_all_primitives(tree, q_special[1:2], 4, 0.1, 0.1, 8)
        self.assertEqual(int(res_ood[1][0]), -1)
        self.assertEqual(int(res_ood[4][0]), 0)
        self.assertEqual(int(res_ood[5][0]), 0)
        self.assertEqual(int(res_ood[6][0]), 0)
        self.assertEqual(int(res_ood[11][0]), 0)

        # Dimension mismatch raises ValueError cleanly.
        @njit
        def _bad_dim(tr, pt):
            return gcpu.radius_count(tr, pt, 0.1)

        with self.assertRaises(ValueError):
            _bad_dim(tree, np.zeros(2, dtype=np.float32))

    def test_zero_nrt_allocations_and_float64_points(self):
        """Inner loop performs 0 NRT heap allocations and accepts float64 points."""
        import os

        rng = np.random.default_rng(11)
        pts = rng.random((5000, 3)).astype(np.float32)
        tree = gputree.cpuKDTree(pts)
        q64 = pts[:200].astype(np.float64)
        sd2 = np.empty(8, dtype=np.float32)
        sidx = np.empty(8, dtype=np.int32)
        sr = np.empty(256, dtype=np.int32)
        # Warm up JIT and confirm zero NRT_MemInfo_alloc calls in compiled LLVM IR.
        _zero_alloc_probe(tree, q64[:2], 0.15, sd2, sidx, sr)
        llvm_ir = next(iter(_zero_alloc_probe.inspect_llvm().values()))
        self.assertNotIn("NRT_MemInfo_alloc", llvm_ir)

        try:
            s0 = rtsys.get_allocation_stats()
        except RuntimeError:
            # Verify exact runtime NRT counters in a subprocess when not enabled here.
            env = dict(os.environ, NUMBA_NRT_STATS="1")
            probe = """
import numpy as np
from numba import njit
from numba.core.runtime import rtsys
import gputree
from gputree import cpu as gcpu

@njit
def probe(tree, queries, r, sd2, sidx, sr):
    acc = np.int64(0)
    for i in range(queries.shape[0]):
        pt = queries[i]
        _, idx1 = gcpu.nearest(tree, pt)
        acc += idx1
        acc += gcpu.nearest_k(tree, pt, sd2, sidx)
        acc += gcpu.radius_count(tree, pt, r)
        acc += gcpu.radius_fill(tree, pt, r, sr)
        node, prev, row = np.int32(0), np.int32(-1), np.int32(0)
        while node >= 0:
            mid, node, prev, row = gcpu.radius_next(tree, pt, r, node, prev, row)
            if mid >= 0:
                acc += mid
    return acc

rng = np.random.default_rng(11)
pts = rng.random((2000, 3)).astype(np.float32)
tree = gputree.cpuKDTree(pts)
q64 = pts[:100].astype(np.float64)
sd2 = np.empty(8, dtype=np.float32)
sidx = np.empty(8, dtype=np.int32)
sr = np.empty(256, dtype=np.int32)
probe(tree, q64[:2], 0.15, sd2, sidx, sr)
s0 = rtsys.get_allocation_stats()
probe(tree, q64[:1], 0.15, sd2, sidx, sr)
s1 = rtsys.get_allocation_stats()
probe(tree, q64, 0.15, sd2, sidx, sr)
s2 = rtsys.get_allocation_stats()
assert (s1.alloc - s0.alloc) == (s2.alloc - s1.alloc), (
    s1.alloc - s0.alloc,
    s2.alloc - s1.alloc,
)
"""
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            return

        _zero_alloc_probe(tree, q64[:1], 0.15, sd2, sidx, sr)
        s1 = rtsys.get_allocation_stats()
        _zero_alloc_probe(tree, q64, 0.15, sd2, sidx, sr)
        s2 = rtsys.get_allocation_stats()
        self.assertEqual(s1.alloc - s0.alloc, s2.alloc - s1.alloc)

    def test_errors_and_cross_process_cache_reload(self):
        """Python calls raise TypeError, bad types raise TypingError, cache reloads."""
        pts = np.zeros((10, 3), dtype=np.float32)
        tree = gputree.cpuKDTree(pts)
        with self.assertRaises(TypeError):
            gcpu.nearest(tree, pts[0])
        with self.assertRaises(TypeError):
            gcpu.nearest_k(tree, pts[0], np.empty(1, np.float32), np.empty(1, np.int32))
        with self.assertRaises(TypeError):
            gcpu.radius_count(tree, pts[0], 0.1)
        with self.assertRaises(TypeError):
            gcpu.radius_fill(tree, pts[0], 0.1, np.empty(4, np.int32))
        with self.assertRaises(TypeError):
            gcpu.radius_next(tree, pts[0], 0.1)

        @njit
        def bad_tree(x, pt):
            return gcpu.nearest(x, pt)

        with self.assertRaises(TypingError):
            bad_tree(pts, pts[0])

        @njit
        def bad_flag(tr, pt, flag):
            return gcpu.radius_next(tr, pt, 0.1, 0, -1, 0, flag)

        with self.assertRaises(TypingError):
            bad_flag(tree, pts[0], True)

        # Verify zero CUDA import AND @njit(cache=True) reload in a fresh subprocess.
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            mod_code = """
import numpy as np
from numba import njit
import gputree
from gputree import cpu as gcpu

@njit(cache=True)
def cached_work(tree, queries, r):
    tot = np.int64(0)
    buf = np.empty(64, dtype=np.int32)
    for i in range(queries.shape[0]):
        pt = queries[i]
        _, idx = gcpu.nearest(tree, pt)
        tot += idx
        tot += gcpu.radius_fill(tree, pt, r, buf)
        node, prev, row = np.int32(0), np.int32(-1), np.int32(0)
        while node >= 0:
            mid, node, prev, row = gcpu.radius_next(tree, pt, r, node, prev, row)
            if mid >= 0:
                tot += mid
    return tot
"""
            mod_path = f"{tmpdir}/_cached_cpu_prim.py"
            with open(mod_path, "w") as f:
                f.write(mod_code)
            runner = f"""
import sys
sys.path.insert(0, {tmpdir!r})
import numpy as np
import gputree
from _cached_cpu_prim import cached_work
assert "numba_cuda_mlir" not in sys.modules
assert "cuda.core" not in sys.modules
rng = np.random.default_rng(3)
pts = rng.random((500, 3), dtype=np.float32)
tree = gputree.cpuKDTree(pts)
val = cached_work(tree, pts[:20], 0.2)
hits = sum(cached_work._cache_hits.values())
misses = sum(cached_work._cache_misses.values())
print(f"RESULT={{val}} HITS={{hits}} MISSES={{misses}}")
"""
            p1 = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, f"{p1.stdout}\n{p1.stderr}")
            p2 = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, f"{p2.stdout}\n{p2.stderr}")
            self.assertIn("HITS=1 MISSES=0", p2.stdout)

    def test_host_view_readonly_layout_and_nogil_chan_merge(self):
        """``host_view`` exposes zero-copy read-only boxes/leaves for nogil @njit."""
        import re
        import tempfile

        from gputree import sklearn as gsk

        rng = np.random.default_rng(77)
        pts = rng.random((1200, 3), dtype=np.float32)
        tree = gputree.cpuKDTree(pts)
        sk_tree = gsk.cpuKDTree(pts)

        view = gcpu.host_view(tree)
        sk_view = gcpu.host_view(sk_tree)
        self.assertIsInstance(view, gcpu.HostView)
        self.assertIsInstance(sk_view, gcpu.HostView)

        # Zero-copy sharing + runtime read-only enforcement in Python.
        for arr, backing in (
            (view.points, tree._points),
            (view.indices, tree._ids),
            (view.boxes, tree._boxes),
            (view.split_axes, tree._split_axes),
            (view.split_values, tree._split_values),
        ):
            self.assertTrue(np.shares_memory(arr, backing))
            self.assertFalse(arr.flags.writeable)
        with self.assertRaises(ValueError):
            view.boxes[1, 0, 0] = 0.0
        with self.assertRaises(ValueError):
            view.points[0, 0] = 0.0

        # Invalid types rejected with clear TypeError.
        with self.assertRaises(TypeError):
            gcpu.host_view(pts)

        # Exact layout invariants across every node 1..2*leaf_count(n)-1.
        n = pts.shape[0]
        leaves = gcpu.leaf_count(n)
        ld = gcpu.leaf_depth(n)
        self.assertEqual(view.boxes.shape, (2 * leaves, 2, 3))
        self.assertEqual(view.split_axes.shape, (gcpu.bucket_count(n),))
        self.assertEqual(view.split_values.shape, (gcpu.bucket_count(n),))
        self.assertEqual(leaves, 1 << ld)
        self.assertEqual(gcpu.bucket_count(n), 1 << gcpu.bucket_depth(n))
        for level in range(ld + 1):
            base = 1 << level
            for off in range(base):
                node = base + off
                s0, s1 = gcpu.node_rows(node, level, ld, n)
                np.testing.assert_array_equal(
                    view.boxes[node, 0], view.points[s0:s1].min(axis=0)
                )
                np.testing.assert_array_equal(
                    view.boxes[node, 1], view.points[s0:s1].max(axis=0)
                )
        for leaf in range(leaves):
            s0 = gcpu.leaf_start(leaf, n, ld)
            s1 = gcpu.leaf_start(leaf + 1, n, ld)
            self.assertEqual((s0, s1), gcpu.node_rows(leaves + leaf, ld, ld, n))

        # Compile-time read-only check inside @njit (Python view and in-njit).
        @njit
        def mutate_view(v):
            v.boxes[1, 0, 0] = np.float32(0.0)

        with self.assertRaises(TypingError):
            mutate_view(view)

        @njit
        def mutate_from_tree(tr):
            v = gcpu.host_view(tr)
            v.points[0, 0] = np.float32(0.0)

        with self.assertRaises(TypingError):
            mutate_from_tree(tree)

        # Calling host_view(tree) inside @njit(nogil=True) and returning to Python.
        @njit(nogil=True)
        def get_view_njit(tr):
            return gcpu.host_view(tr)

        v_back = get_view_njit(tree)
        self.assertIsInstance(v_back, gcpu.HostView)
        self.assertFalse(v_back.boxes.flags.writeable)
        self.assertTrue(np.shares_memory(v_back.boxes, tree._boxes))

        # End-to-end nogil parallel whole-subtree interior-box moment merge.
        @njit(nogil=True, parallel=True)
        def radius_coord0_sum(tr, queries, r):
            v = gcpu.host_view(tr)
            pts_v = v.points
            boxes_v = v.boxes
            n_pts = pts_v.shape[0]
            d = pts_v.shape[1]
            ld_v = gcpu.leaf_depth(n_pts)
            leaves_v = gcpu.leaf_count(n_pts)
            # Bottom-up subtree sum of coordinate 0 for O(1) interior-box merge.
            sub_sum = np.zeros(2 * leaves_v, dtype=np.float64)
            for leaf in range(leaves_v):
                s0 = gcpu.leaf_start(leaf, n_pts, ld_v)
                s1 = gcpu.leaf_start(leaf + 1, n_pts, ld_v)
                acc = 0.0
                for row in range(s0, s1):
                    acc += float(pts_v[row, 0])
                sub_sum[leaves_v + leaf] = acc
            for node in range(leaves_v - 1, 0, -1):
                sub_sum[node] = sub_sum[node << 1] + sub_sum[(node << 1) | 1]

            r2 = np.float32(r) * np.float32(r)
            n_q = queries.shape[0]
            out = np.zeros(n_q, dtype=np.float64)
            stacks = np.empty((n_q, 64), dtype=np.int32)
            for qi in prange(n_q):
                st = stacks[qi]
                st[0] = np.int32(1)
                top = 1
                total = 0.0
                while top > 0:
                    top -= 1
                    node = st[top]
                    min_d2 = np.float32(0.0)
                    max_d2 = np.float32(0.0)
                    for ax in range(d):
                        qv = queries[qi, ax]
                        lo = boxes_v[node, 0, ax]
                        hi = boxes_v[node, 1, ax]
                        g = max(np.float32(0.0), max(lo - qv, qv - hi))
                        f = max(abs(lo - qv), abs(qv - hi))
                        min_d2 = np.float32(min_d2 + g * g)
                        max_d2 = np.float32(max_d2 + f * f)
                    if min_d2 > r2:
                        continue
                    if max_d2 <= r2:
                        total += sub_sum[node]
                        continue
                    if node >= leaves_v:
                        leaf = node - leaves_v
                        s0 = gcpu.leaf_start(leaf, n_pts, ld_v)
                        s1 = gcpu.leaf_start(leaf + 1, n_pts, ld_v)
                        for row in range(s0, s1):
                            d2 = np.float32(0.0)
                            for ax in range(d):
                                df = pts_v[row, ax] - queries[qi, ax]
                                d2 = np.float32(d2 + df * df)
                            if d2 <= r2:
                                total += float(pts_v[row, 0])
                    else:
                        left = node << np.int32(1)
                        st[top] = left
                        top += 1
                        st[top] = left + np.int32(1)
                        top += 1
                out[qi] = total
            return out

        qs = rng.random((40, 3), dtype=np.float32)
        got = radius_coord0_sum(tree, qs, 0.35)
        rows, _ = tree.query_radius(qs, 0.35)
        expected = np.array(
            [pts[rows[i], 0].astype(np.float64).sum() for i in range(40)]
        )
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

        # Verify GIL release and 0 NRT allocs inside prange gufunc.
        ir_text = next(iter(radius_coord0_sum.inspect_llvm().values()))
        self.assertIn("PyEval_SaveThread", ir_text)
        self.assertNotIn("PyGILState_Ensure", ir_text)
        defs = re.findall(
            r"define\s+[^\n]*@([^\s(]+)\([^)]*\)[^{]*\{(.*?)\n\}", ir_text, re.DOTALL
        )
        parfors = [b for name, b in defs if "parfor" in name or "gufunc" in name]
        self.assertGreater(len(parfors), 0)
        for body in parfors:
            self.assertNotIn("NRT_MemInfo_alloc", body)

        # Verify 2-process @njit(nogil=True, cache=True) reload & zero CUDA imports.
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_code = """
import numpy as np
from numba import njit
from gputree import cpu as gcpu

@njit(nogil=True, cache=True)
def sum_root_from_view(v):
    return float(v.boxes[1, 0, 0] + v.boxes[1, 1, 0])

@njit(nogil=True, cache=True)
def sum_root_from_tree(tr):
    v = gcpu.host_view(tr)
    return float(v.boxes[1, 0, 0] + v.boxes[1, 1, 0])
"""
            with open(f"{tmpdir}/_cached_host_view.py", "w") as f:
                f.write(mod_code)
            runner = f"""
import sys
sys.path.insert(0, {tmpdir!r})
import numpy as np
import gputree
from gputree import cpu as gcpu
from _cached_host_view import sum_root_from_view, sum_root_from_tree
assert "numba_cuda_mlir" not in sys.modules
assert "cuda.core" not in sys.modules
pts = np.random.default_rng(5).random((400, 3), dtype=np.float32)
tr = gputree.cpuKDTree(pts)
v = gcpu.host_view(tr)
a = sum_root_from_view(v)
b = sum_root_from_tree(tr)
assert a == b
h1 = sum(sum_root_from_view._cache_hits.values())
m1 = sum(sum_root_from_view._cache_misses.values())
h2 = sum(sum_root_from_tree._cache_hits.values())
m2 = sum(sum_root_from_tree._cache_misses.values())
print(f"OK H1={{h1}} M1={{m1}} H2={{h2}} M2={{m2}}")
"""
            p1 = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p1.returncode, 0, f"{p1.stdout}\n{p1.stderr}")
            p2 = subprocess.run(
                [sys.executable, "-c", runner],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p2.returncode, 0, f"{p2.stdout}\n{p2.stderr}")
            self.assertIn("OK H1=1 M1=0 H2=1 M2=0", p2.stdout)


if __name__ == "__main__":
    unittest.main()
