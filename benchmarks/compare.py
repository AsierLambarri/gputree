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

import numba_kdtree
import numpy as np
from numba_cuda_mlir import cuda
from scipy.spatial import cKDTree

try:
    from pykdtree.kdtree import KDTree as PyKDTree
except ImportError:
    PyKDTree = None

import gputree
from gputree import cuda as gpu

CASES = ((100_000, 3), (1 << 20, 3), (10_000_000, 3), (1 << 20, 6))
QUERIES = 1 << 20
K = 16


def radius_for(n, m, matches=32):
    """Return the radius holding about ``matches`` uniform points in ``m`` dims."""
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
    record = {"library": library, "n": n, "m": m, "op": operation, "ms": ms}
    print(json.dumps(record), flush=True)


def main():
    """Run the CPU-vs-GPU comparison matrix and emit JSONL results."""
    rng = np.random.default_rng(0)
    print(json.dumps({"threads": os.cpu_count()}), flush=True)
    for n, m in CASES:
        points = rng.random((n, m), dtype=np.float32)
        queries = rng.random((QUERIES, m), dtype=np.float32)
        r = radius_for(n, m)
        repeat = 3 if n >= 10_000_000 else 5
        device_points = cuda.to_device(points)
        device_queries = cuda.to_device(queries)

        tree = gputree.KDTree(points)
        emit(
            "gputree",
            n,
            m,
            "build",
            median_ms(lambda pts=points: gputree.KDTree(pts), repeat),
        )
        emit(
            "gputree",
            n,
            m,
            "knn",
            median_ms(lambda t=tree, q=queries: t.query(q, K), repeat),
        )
        emit(
            "gputree",
            n,
            m,
            "radius",
            median_ms(lambda t=tree, q=queries, rad=r: t.query_radius(q, rad), repeat),
        )

        device_tree = gputree.KDTree(device_points)
        emit(
            "gputree device",
            n,
            m,
            "build",
            median_ms(lambda pts=device_points: gputree.KDTree(pts), repeat),
        )
        emit(
            "gputree device",
            n,
            m,
            "knn",
            median_ms(
                lambda t=device_tree, q=device_queries: gpu.device_query(t, q, K),
                repeat,
            ),
        )
        emit(
            "gputree device",
            n,
            m,
            "radius",
            median_ms(
                lambda t=device_tree, q=device_queries, rad=r: gpu.device_query_radius(
                    t, q, rad
                ),
                repeat,
            ),
        )
        del tree, device_tree, device_points, device_queries

        cpu_tree = gputree.cpuKDTree(points)
        emit(
            "gputree cpu",
            n,
            m,
            "build",
            median_ms(lambda pts=points: gputree.cpuKDTree(pts), repeat),
        )
        emit(
            "gputree cpu",
            n,
            m,
            "knn",
            median_ms(lambda t=cpu_tree, q=queries: t.query(q, K), repeat),
        )
        emit(
            "gputree cpu",
            n,
            m,
            "radius",
            median_ms(
                lambda t=cpu_tree, q=queries, rad=r: t.query_radius(q, rad), repeat
            ),
        )
        del cpu_tree

        scipy_tree = cKDTree(points)
        emit(
            "scipy",
            n,
            m,
            "build",
            median_ms(lambda pts=points: cKDTree(pts), repeat),
        )
        emit(
            "scipy",
            n,
            m,
            "knn",
            median_ms(
                lambda t=scipy_tree, q=queries: t.query(q, K, workers=-1), repeat
            ),
        )
        emit(
            "scipy",
            n,
            m,
            "radius",
            median_ms(
                lambda t=scipy_tree, q=queries, rad=r: t.query_ball_point(
                    q, rad, workers=-1
                ),
                repeat,
            ),
        )
        del scipy_tree

        numba_tree = numba_kdtree.KDTree(points)
        emit(
            "numba-kdtree",
            n,
            m,
            "build",
            median_ms(lambda pts=points: numba_kdtree.KDTree(pts), repeat),
        )
        emit(
            "numba-kdtree",
            n,
            m,
            "knn",
            median_ms(lambda t=numba_tree, q=queries: t.query_parallel(q, K), repeat),
        )
        emit(
            "numba-kdtree",
            n,
            m,
            "radius",
            median_ms(
                lambda t=numba_tree, q=queries, rad=r: t.query_radius_parallel(q, rad),
                repeat,
            ),
        )
        del numba_tree

        if PyKDTree is not None:
            py_tree = PyKDTree(points)
            emit(
                "pykdtree",
                n,
                m,
                "build",
                median_ms(lambda pts=points: PyKDTree(pts), repeat),
            )
            emit(
                "pykdtree",
                n,
                m,
                "knn",
                median_ms(lambda t=py_tree, q=queries: t.query(q, K), repeat),
            )
            del py_tree


if __name__ == "__main__":
    main()
