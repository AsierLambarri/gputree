"""Compare gputree with CPU k-d tree libraries: build, k-NN and radius search.

Every library takes NumPy arrays and returns NumPy results, and the CPU
libraries use every core: scipy with ``workers=-1``, numba-kdtree with its
``*_parallel`` methods (``NUMBA_NUM_THREADS``) and pykdtree with OpenMP
(``OMP_NUM_THREADS``). Points and queries are uniform float32; the radius
gives about 32 matches per query. Run, for example::

    NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py > compare.jsonl

and every case prints one JSON line with the warm median in milliseconds.
"""

import json
import math
import os
import time

import numpy as np
import numba_kdtree
from numba import cuda
from pykdtree.kdtree import KDTree as PyKDTree
from scipy.spatial import cKDTree

import gputree
from gputree import cuda as gpu

CASES = ((100_000, 3), (1 << 20, 3), (10_000_000, 3), (1 << 20, 6))
QUERIES = 1 << 20
K = 16


def radius_for(n, m, matches=32):
    """Return the radius that holds about ``matches`` uniform points in ``m`` dimensions."""
    ball = math.pi ** (m / 2) / math.gamma(m / 2 + 1)
    return (matches / (n * ball)) ** (1 / m)


def median_ms(action, repeat):
    """Return the median time of ``repeat`` calls after one warm-up call, in ms."""
    action()
    cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return 1e3 * float(np.median(samples))


def emit(library, n, m, operation, ms):
    """Print one result as a JSON line."""
    print(json.dumps({"library": library, "n": n, "m": m, "op": operation, "ms": ms}), flush=True)


def main():
    rng = np.random.default_rng(0)
    print(json.dumps({"threads": os.cpu_count()}), flush=True)
    for n, m in CASES:
        points = rng.random((n, m), dtype=np.float32)
        queries = rng.random((QUERIES, m), dtype=np.float32)
        r = radius_for(n, m)
        repeat = 3 if n >= 10_000_000 else 5
        device_points, device_queries = cuda.to_device(points), cuda.to_device(queries)

        tree = gputree.KDTree(points)
        emit("gputree", n, m, "build", median_ms(lambda: gputree.KDTree(points), repeat))
        emit("gputree", n, m, "knn", median_ms(lambda: tree.query(queries, K), repeat))
        emit("gputree", n, m, "radius", median_ms(lambda: tree.query_radius(queries, r), repeat))

        device_tree = gputree.KDTree(device_points)
        emit("gputree device", n, m, "build", median_ms(lambda: gputree.KDTree(device_points), repeat))
        emit(
            "gputree device", n, m, "knn",
            median_ms(lambda: gpu.device_query(device_tree, device_queries, K), repeat),
        )
        emit(
            "gputree device", n, m, "radius",
            median_ms(lambda: gpu.device_query_radius(device_tree, device_queries, r), repeat),
        )
        del tree, device_tree, device_points, device_queries

        scipy_tree = cKDTree(points)
        emit("scipy", n, m, "build", median_ms(lambda: cKDTree(points), repeat))
        emit("scipy", n, m, "knn", median_ms(lambda: scipy_tree.query(queries, K, workers=-1), repeat))
        emit(
            "scipy", n, m, "radius",
            median_ms(lambda: scipy_tree.query_ball_point(queries, r, workers=-1), repeat),
        )
        del scipy_tree

        numba_tree = numba_kdtree.KDTree(points)
        emit("numba-kdtree", n, m, "build", median_ms(lambda: numba_kdtree.KDTree(points), repeat))
        emit("numba-kdtree", n, m, "knn", median_ms(lambda: numba_tree.query_parallel(queries, K), repeat))
        emit(
            "numba-kdtree", n, m, "radius",
            median_ms(lambda: numba_tree.query_radius_parallel(queries, r), repeat),
        )
        del numba_tree

        py_tree = PyKDTree(points)
        emit("pykdtree", n, m, "build", median_ms(lambda: PyKDTree(points), repeat))
        emit("pykdtree", n, m, "knn", median_ms(lambda: py_tree.query(queries, K), repeat))
        del py_tree


if __name__ == "__main__":
    main()
