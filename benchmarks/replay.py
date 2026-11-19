"""Replay Khulud's self-radius workload against CPU and GPU baselines."""

import argparse
import os
from pathlib import Path
import runpy
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import cupy as cp
import numpy as np


def measure(label, action, repeats, n=None, gpu=True):
    pool = cp.cuda.MemoryPool()
    peak = 0

    def allocate(size):
        nonlocal peak
        allocation = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return allocation

    action()
    if gpu:
        cp.cuda.get_current_stream().synchronize()
    elapsed = []
    with cp.cuda.using_allocator(allocate):
        for _ in range(repeats):
            start = perf_counter()
            action()
            if gpu:
                cp.cuda.get_current_stream().synchronize()
            elapsed.append(perf_counter() - start)
    seconds = median(elapsed)
    speed = f" | {n / seconds:,.0f} queries/s" if n else ""
    memory = f" | {peak / 1024**2:.3f} MiB peak CuPy allocations" if gpu else ""
    print(f"{label:33} {seconds * 1000:9.3f} ms{speed}{memory}", flush=True)


def tiled_brute(data, queries, radius=None):
    output = cp.empty(len(queries), dtype=cp.float64 if radius is None else cp.int64)
    for start in range(0, len(queries), 64):
        q = queries[start:start + 64]
        result = output[start:start + len(q)]
        result.fill(cp.inf if radius is None else 0)
        for i in range(0, len(data), 512):
            delta = q[:, None, :].astype(cp.float64) - data[None, i:i + 512, :]
            squared = cp.sum(delta * delta, axis=2)
            if radius is None:
                cp.minimum(result, squared.min(axis=1), out=result)
            else:
                result += (squared <= radius * radius).sum(axis=1)
    return cp.sqrt(output) if radius is None else output


def block_comparison(repeats):
    from variants import block_scan, block_search

    rng = cp.random.default_rng(17)
    points = rng.random((64, 128, 6), dtype=cp.float32)
    heap = cp.empty_like(points)
    ids = cp.empty((64, 128), dtype=cp.int64)
    axes = cp.empty((64, 8), dtype=cp.int64)
    for n in (1, 32, 128, 512):
        queries = rng.random((64, n, 6), dtype=cp.float32)
        actual, expected = cp.empty((64, n)), cp.empty((64, n))
        build_query = lambda: block_search[64, 128](points, heap, ids, axes, queries, actual)
        scan = lambda: block_scan[64, 128](points, queries, expected)
        build_query()
        scan()
        cp.testing.assert_allclose(actual, expected)
        measure(f"block build+query n={n}", build_query, repeats, 64 * n)
        measure(f"block direct scan n={n}", scan, repeats, 64 * n)


def replay(points, radius, repeats):
    from numba_kdtree import KDTree as CPUKDTree
    from gputree import cuda as gpu_api
    from gputree import KDTree
    from variants import bounded_count, bvh_count, cooperative_scan, morton_bvh, subtree_bounds

    owned = cp.asarray(points)
    gpu, cpu = KDTree(owned), CPUKDTree(points)
    stream = cp.cuda.get_current_stream()
    n = len(points)
    print(f"shape={points.shape} dtype={points.dtype} radius={radius}", flush=True)
    old = cpu.query_radius_parallel(points, radius, return_sorted=True)
    csr = gpu_api.query_radius_csr(gpu, owned, radius)
    offsets, indices = csr.offsets.get(), csr.indices.get()
    for i in range(n):
        np.testing.assert_array_equal(np.sort(indices[offsets[i]:offsets[i + 1]]), old[i])
    counts = np.diff(offsets)
    print(f"CPU row parity across {n} rows; {counts.sum()} matches; min/median/p95/max "
          f"{counts.min()}/{np.median(counts):g}/{np.percentile(counts, 95):g}/{counts.max()}")

    cp.testing.assert_array_equal(tiled_brute(owned, owned, radius), counts)
    cp.testing.assert_array_equal(tiled_brute(owned, owned), gpu_api.query_device(gpu, owned)[0].ravel())
    capacity = cp.empty(csr.indices.size, dtype=cp.int64)
    radii = cp.full(n, radius, dtype=cp.float64)

    def resident_build_and_radius():
        data = cp.asarray(points)
        tree = KDTree(data)
        return gpu_api.query_radius_csr(tree, data, radius)

    options = (
        ("numba-kdtree build", lambda: CPUKDTree(points), None, False),
        ("gputree device build", lambda: KDTree(owned), None, True),
        ("numba-kdtree host 1-NN", lambda: cpu.query_parallel(points), n, False),
        ("gputree device 1-NN", lambda: gpu_api.query_device(gpu, owned), n, True),
        ("tiled GPU brute-force 1-NN", lambda: tiled_brute(owned, owned), n, True),
        ("gputree host build + 1-NN", lambda: KDTree(points).query(points), n, True),
        ("numba-kdtree host radius", lambda: cpu.query_radius_parallel(points, radius), n, False),
        ("gputree preallocated radius CSR",
         lambda: gpu_api.query_radius_csr(gpu, owned, radius, indices=capacity), n, True),
        ("gputree split-plane radius CSR",
         lambda: gpu._engine._csr(owned, radii, 2.0, stream, None, capacity, cooperative=False), n, True),
        ("gputree host build + radius", lambda: KDTree(points).query_radius(points, radius), n, True),
        ("gputree host radius", lambda: gpu.query_radius(points, radius), n, True),
        ("gputree host radius counts",
         lambda: gpu.query_radius(points, radius, return_length=True), n, True),
        ("gputree resident build + CSR", resident_build_and_radius, n, True),
        ("tiled GPU brute-force count", lambda: tiled_brute(owned, owned, radius), n, True),
    )
    for label, operation, batch, use_gpu in options:
        measure(label, operation, repeats, batch, use_gpu)

    result = cp.empty(n, dtype=cp.int64)
    lo, hi = subtree_bounds(gpu._engine)
    bvh_points, bvh_lo, bvh_hi = morton_bvh(gpu._engine, owned)
    permutation = cp.argsort(owned[:, 0])
    ordered = owned[permutation]
    measure("subtree bounds extra build", lambda: subtree_bounds(gpu._engine), repeats)
    measure("Morton BVH prototype build", lambda: morton_bvh(gpu._engine, owned), repeats)
    for trial in (radius, radius * 10):
        radii.fill(trial)
        expected = gpu._engine._counts(owned, radii, 2.0, stream, cooperative=False)
        print(f"Radius-count variants at r={trial:g}, mean={expected.mean().item():.1f}")

        def ordered_count():
            order = cp.argsort(owned[:, 0])
            result[order] = gpu._engine._counts(owned[order], radii, 2.0, stream, cooperative=False)
            return result

        options = (
            ("split-plane tree", lambda: gpu._engine._counts(owned, radii, 2.0, stream, cooperative=False)),
            ("preordered queries", lambda: gpu._engine._counts(ordered, radii, 2.0, stream, cooperative=False)),
            ("order and restore", ordered_count),
            ("tree with subtree bounds",
             lambda: gpu._engine._launch(bounded_count, n, stream, *gpu._engine._view, lo, hi, owned, trial, result)),
            ("Morton BVH prototype",
             lambda: gpu._engine._launch(bvh_count, n, stream, bvh_points, bvh_lo, bvh_hi, owned, trial, result)),
            ("cooperative GPU direct scan",
             lambda: gpu._engine._launch(cooperative_scan, n * 32, stream, owned, owned, trial, result)),
        )
        for label, operation in options:
            observed = operation()
            cp.testing.assert_array_equal(
                expected[permutation] if label == "preordered queries" else expected,
                result if observed is None else observed,
            )
            measure(label, operation, repeats, n)


def cupy_baseline(points, radius, repeats):
    from cupyx.scipy.spatial import KDTree

    data = cp.asarray(points, dtype=cp.float64)
    tree = KDTree(data)
    n = len(points)
    distances, _ = tree.query(data)
    cp.testing.assert_array_equal(distances, cp.zeros(n))
    counts = tree.query_ball_point(data, radius, return_length=True)
    cp.testing.assert_array_equal(counts, tiled_brute(data, data, radius))
    measure("CuPy KDTree build", lambda: KDTree(data), repeats)
    measure("CuPy KDTree device 1-NN", lambda: tree.query(data), repeats, n)
    measure("CuPy KDTree radius", lambda: tree.query_ball_point(data, radius), repeats, n)


def replay_native(khulud, points, radius):
    from numba import jit
    from numba_kdtree import KDTree as CPUKDTree

    from gputree import KDTree

    module = khulud / "src/khulud/mbms/range_search.py"
    upstream = runpy.run_path(str(module))["_query_neighbors"]
    # A path-loaded module has no importable name for Numba disk-cache restores.
    query_neighbors = jit(**upstream.targetoptions)(upstream.py_func)
    # A minimum of 55 exercises the k-NN fallback on the helix_d6 fixture.
    options = (points, radius, len(points), points.shape[1], min(55, len(points)), True, True)
    cpu = query_neighbors(CPUKDTree(points), *options)
    gpu = query_neighbors(KDTree(points), *options)
    for expected, actual in zip(cpu, gpu):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
    print(f"Khulud compiled CSR and k-NN fallback match across {len(points)} rows "
          f"and {gpu[1][-1]} retained matches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, help="Khulud .npz dataset with an X array")
    parser.add_argument("--radius", type=float, default=0.8)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--dimensions", type=int, default=6)
    parser.add_argument("--cupy-python", type=Path, help="Python with the CuPy 14 KDTree")
    parser.add_argument("--khulud-root", type=Path, help="also verify Khulud's compiled CSR call")
    parser.add_argument("--cupy-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture:
        with np.load(args.fixture) as fixture:
            points = fixture["X"]
    else:
        points = np.random.default_rng(22).random((args.points, args.dimensions), dtype=np.float32)
    if args.cupy_only:
        cupy_baseline(points, args.radius, args.repeat)
        return
    from numba.core.errors import NumbaPerformanceWarning

    warnings.filterwarnings("ignore", message="Grid size .*", category=NumbaPerformanceWarning)
    replay(points, args.radius, args.repeat)
    block_comparison(args.repeat)
    if args.khulud_root:
        replay_native(args.khulud_root, points, args.radius)
    if args.cupy_python:
        cache = Path(".cache")
        cache.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=cache) as directory:
            fixture = Path(directory) / "points.npz"
            np.savez(fixture, X=points)
            executable = args.cupy_python.resolve()
            prefix = executable.parent.parent
            env = os.environ.copy()
            if (prefix / "conda-meta").is_dir():
                env["CONDA_PREFIX"] = str(prefix)
            subprocess.run([str(executable), __file__, "--cupy-only",
                            "--fixture", str(fixture), "--radius", str(args.radius),
                            "--repeat", str(args.repeat)], check=True, env=env)


if __name__ == "__main__":
    main()
