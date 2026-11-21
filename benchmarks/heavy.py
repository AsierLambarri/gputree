"""Time gputree self-queries, thread-route searches, float64 and clustered data.

The script measures self-queries of every point (radius and k-NN with
``k = 16``), thread-route searches with other norms and ``k = 100``, k-NN and
radius searches on a float64 tree, and searches and a build on clustered data.
Data are drawn from a fixed seed, and queries and results stay on the GPU. It
prints one JSON object that maps each case to its warmed median in milliseconds.

Examples
--------
Run the script::

    python benchmarks/heavy.py > heavy.json
"""

import json
import sys
import time

import numpy as np
from numba import cuda

import gputree
from gputree import cuda as gpu


def ms(action, repeat=5):
    """Return the warmed median wall time of ``action`` in milliseconds.

    Parameters
    ----------
    action : callable
        Operation to time; it is called once before timing.
    repeat : int, default=5
        Number of timed calls.

    Returns
    -------
    float
        Median time in milliseconds, rounded to three decimals.
    """
    action()
    cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return round(1e3 * float(np.median(samples)), 3)


def main():
    """Run every case and print the timings as one JSON object."""
    rng = np.random.default_rng(31)
    out = {}
    # Self-queries: every point of the tree is a query.
    for n, m, r in ((1 << 20, 3, 0.01), (1 << 20, 6, 0.08), (1 << 18, 2, 0.006)):
        data = rng.random((n, m)).astype(np.float32)
        device = cuda.to_device(data)
        tree = gputree.KDTree(device)
        out[f"self_radius_{n}_{m}"] = ms(
            lambda tree=tree, device=device, r=r: gpu.device_query_radius(
                tree, device, r
            )
        )
        out[f"self_knn16_{n}_{m}"] = ms(
            lambda tree=tree, device=device: gpu.device_query(tree, device, k=16)
        )
    # Thread-route searches: other norms and k > 64.
    data = rng.random((1 << 20, 6)).astype(np.float32)
    tree = gputree.KDTree(cuda.to_device(data))
    queries = cuda.to_device(rng.random((16384, 6)).astype(np.float32))
    out["thread_knn_p1_1M_6"] = ms(lambda: gpu.device_query(tree, queries, k=8, p=1.0))
    out["thread_knn_k100_1M_6"] = ms(lambda: gpu.device_query(tree, queries, k=100))
    out["thread_radius_pinf_1M_6"] = ms(
        lambda: gpu.device_query_radius(tree, queries, 0.15, p=np.inf)
    )
    # Float64 tree and queries.
    data64 = rng.random((1 << 20, 6))
    tree64 = gputree.KDTree(cuda.to_device(data64))
    queries64 = cuda.to_device(rng.random((16384, 6)))
    out["f64_knn16_1M_6"] = ms(lambda: gpu.device_query(tree64, queries64, k=16))
    out["f64_radius_1M_6"] = ms(
        lambda: gpu.device_query_radius(tree64, queries64, 0.18)
    )
    # Clustered data: 16 Gaussian clusters of 65,536 points; queries are points.
    clustered = np.concatenate(
        [rng.normal(c, 0.02, (1 << 16, 3)) for c in rng.random((16, 3))]
    ).astype(np.float32)
    tree_c = gputree.KDTree(cuda.to_device(clustered))
    queries_c = cuda.to_device(clustered[rng.integers(0, len(clustered), 16384)])
    out["clustered_knn16_1M_3"] = ms(lambda: gpu.device_query(tree_c, queries_c, k=16))
    out["clustered_radius_1M_3"] = ms(
        lambda: gpu.device_query_radius(tree_c, queries_c, 0.003)
    )
    out["build_clustered_1M_3"] = ms(lambda: gputree.KDTree(cuda.to_device(clustered)))
    print(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
