"""Measure synchronous compiled queries and the two Khulud replay paths."""

import argparse
import csv
from pathlib import Path
import runpy
from statistics import median
import sys
from time import perf_counter
import warnings

import numpy as np
from numba import jit, njit
from numba_kdtree import KDTree as CPUKDTree

from gputree import KDTree
from gputree.native import compile_queries


@njit
def nearest(tree, queries, k):
    return tree.query_parallel(queries, k)


@njit
def radius(tree, queries, r, count):
    return tree.query_radius_parallel(queries, r, return_sorted=True, return_length=count)


def timed(action, repeat):
    elapsed = []
    for _ in range(repeat):
        start = perf_counter()
        action()
        elapsed.append((perf_counter() - start) * 1000)
    return f"{median(elapsed):.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--khulud-root", type=Path, default=Path("../khulud"))
    parser.add_argument("--repeat", type=int, default=31)
    parser.add_argument("--points", type=int, default=65536)
    parser.add_argument("--batches", type=int, nargs="+", default=[8, 32, 2048])
    parser.add_argument("--only", choices=["synthetic", "khulud"])
    parser.add_argument("--workspace", choices=["on", "off"], help="override the private candidate selector")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Grid size .*")

    def native(tree):
        if args.workspace is None:
            return compile_queries(tree)
        from gputree.native import _compile_queries

        return _compile_queries(tree, reuse_workspace=args.workspace == "on")

    out = csv.writer(sys.stdout)
    out.writerow(("workload", "cold_ms", "warm_ms", "cpu_ms", "validation"))
    if args.only != "khulud":
        synthetic(args.points, args.batches, native, out, args.repeat)
    if args.only != "synthetic":
        khulud(args.khulud_root, native, out, args.repeat)


def synthetic(points, batches, native, out, repeat):
    rng = np.random.default_rng(75)
    data = rng.random((points, 6), dtype=np.float32)
    tree, cpu = KDTree(data), CPUKDTree(data)
    for n in batches:
        queries = rng.random((n, 6), dtype=np.float32)
        for operation, search in (
            ("knn1", lambda handle: nearest(handle, queries, 1)),
            ("knn16", lambda handle: nearest(handle, queries, 16)),
            ("counts", lambda handle: radius(handle, queries, 0.24, True)),
            ("lists", lambda handle: radius(handle, queries, 0.24, False)),
        ):
            owned = native(tree)
            expected, actual = search(cpu), search(owned.tree)
            for got, want in zip(actual, expected, strict=True):
                np.testing.assert_allclose(got, want, rtol=1e-6)

            def cold():
                fresh = native(tree)
                return search(fresh.tree)

            out.writerow((f"{operation}-{n}", timed(cold, repeat),
                          timed(lambda: search(owned.tree), repeat),
                          timed(lambda: search(cpu), repeat), "ok"))
            sys.stdout.flush()


def khulud(root, native, out, repeat):
    fixture = root / "tests/fixtures/datasets/helix_d6.npz"
    with np.load(fixture) as dataset:
        data = dataset["X"]
    r = 0.8
    gpu, cpu = KDTree(data), CPUKDTree(data)
    upstream = runpy.run_path(str(root / "src/khulud/mbms/range_search.py"))["_query_neighbors"]
    replay = jit(**upstream.targetoptions)(upstream.py_func)
    options = (data, r, len(data), data.shape[1], 55, True, True)
    gpu.__dict__["_native_queries"] = native(gpu)
    for actual, expected in zip(replay(gpu, *options), replay(cpu, *options), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def compiled_cold():
        fresh = KDTree(data)
        fresh.__dict__["_native_queries"] = native(fresh)
        return replay(fresh, *options)

    out.writerow(("khulud-compiled", timed(compiled_cold, repeat),
                  timed(lambda: replay(gpu, *options), repeat),
                  timed(lambda: replay(cpu, *options), repeat), "ok"))
    expected = cpu.query_radius_parallel(data, r, return_sorted=True)
    actual = gpu.query_radius_parallel(data, r, return_sorted=True)
    for row, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(row, reference)
    out.writerow(("khulud-python", timed(lambda: KDTree(data).query_radius(data, r, return_sorted=True), repeat),
                  timed(lambda: gpu.query_radius(data, r, return_sorted=True), repeat),
                  timed(lambda: cpu.query_radius_parallel(data, r, return_sorted=True), repeat), "ok"))


if __name__ == "__main__":
    main()
