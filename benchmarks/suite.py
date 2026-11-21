"""Time gputree builds, resident queries, host calls and small-call latency.

The suite measures builds from device input, k-NN and radius queries with the
queries and results on the GPU, host API calls with NumPy input, and the latency
of small calls. Data are uniform and drawn from a fixed seed. It prints one JSON
object that maps each case to its warmed median in milliseconds.

Examples
--------
Run the suite::

    python benchmarks/suite.py > suite.json
"""

import json
import sys
import time

import numpy as np
from numba import cuda

import gputree
from gputree import cuda as gpu


def ms(action, repeat=9):
    """Return the warmed median wall time of ``action`` in milliseconds.

    Parameters
    ----------
    action : callable
        Operation to time; it is called once before timing.
    repeat : int, default=9
        Number of timed calls.

    Returns
    -------
    float
        Median time in milliseconds, rounded to four decimals.
    """
    action()
    cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return round(1e3 * float(np.median(samples)), 4)


def main():
    """Run every case and print the timings as one JSON object."""
    rng = np.random.default_rng(22)
    out = {}
    # Builds from device input (GPU builder).
    for n, m, dtype in (
        (65536, 3, np.float32),
        (65536, 6, np.float32),
        (1 << 20, 3, np.float32),
        (1 << 20, 6, np.float32),
        (1 << 20, 6, np.float64),
        (1 << 22, 3, np.float32),
    ):
        data = rng.random((n, m)).astype(dtype)
        device = cuda.to_device(data)
        out[f"build_dev_{n}_{m}_{np.dtype(dtype).name}"] = ms(
            lambda device=device: gputree.KDTree(device), 5
        )
    # A build that includes the upload of host data.
    with gputree.config_context(host_fallback=False):
        data = rng.random((1 << 20, 6)).astype(np.float32)
        out["build_upload_1M_6"] = ms(lambda: gputree.KDTree(cuda.to_device(data)), 5)
    # Resident queries.
    for n, m in ((65536, 6), (1 << 20, 6), (65536, 3)):
        data = rng.random((n, m)).astype(np.float32)
        tree = gputree.KDTree(cuda.to_device(data))
        for batch in (2048, 16384):
            q = cuda.to_device(rng.random((batch, m)).astype(np.float32))
            for k in (1, 16, 64):
                out[f"knn_{n}_{m}_{batch}_k{k}"] = ms(
                    lambda tree=tree, q=q, k=k: gpu.device_query(tree, q, k=k)
                )
            r = 0.18 if m == 6 else 0.03
            out[f"radius_{n}_{m}_{batch}"] = ms(
                lambda tree=tree, q=q, r=r: gpu.device_query_radius(tree, q, r)
            )
    # Host API and small-call latency (GPU forced and automatic).
    data = rng.random((65536, 6)).astype(np.float32)
    tree = gputree.KDTree(data)
    for batch in (1, 32, 512):
        q = rng.random((batch, 6)).astype(np.float32)
        dq = cuda.to_device(q)
        with gputree.config_context(host_fallback=False):
            out[f"small_host_gpu_q{batch}"] = ms(lambda q=q: tree.query(q, 4), 25)
            out[f"small_radius_gpu_q{batch}"] = ms(
                lambda q=q: tree.query_radius(q, 0.1), 25
            )
        out[f"small_host_auto_q{batch}"] = ms(lambda q=q: tree.query(q, 4), 25)
        out[f"small_device_q{batch}"] = ms(
            lambda dq=dq: gpu.device_query(tree, dq, k=4), 25
        )
    big = rng.random((8192, 6)).astype(np.float32)
    out["host_sorted_lists_8192"] = ms(
        lambda: tree.query_radius(big, 0.2, return_sorted=True), 5
    )
    print(json.dumps(out))


if __name__ == "__main__":
    sys.exit(main())
