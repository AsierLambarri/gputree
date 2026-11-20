"""Replay Khulud's radius workload with gputree and numba-kdtree.

Khulud rebuilds a tree on every iteration and queries all of its points at a
fixed radius, from Python and from its ``@njit(parallel=True)`` caller.
The script validates every result against numba-kdtree and prints warmed
medians in milliseconds.

Example::

    NUMBA_NUM_THREADS=24 python benchmarks/replay.py --khulud-root ../khulud
"""

import argparse
import runpy
import time
from pathlib import Path

import numpy as np
from numba import jit
from numba_kdtree import KDTree as UpstreamKDTree

import gputree


def median_ms(action, repeat):
    action()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        samples.append(time.perf_counter() - start)
    return 1e3 * float(np.median(samples))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--khulud-root", type=Path, default=Path("../khulud"))
    parser.add_argument("--fixture", default="helix_d6")
    parser.add_argument("--radius", type=float, default=0.8)
    parser.add_argument("--repeat", type=int, default=31)
    args = parser.parse_args(argv)

    with np.load(args.khulud_root / f"tests/fixtures/datasets/{args.fixture}.npz") as dataset:
        data = dataset["X"]
    radius = args.radius
    upstream = runpy.run_path(str(args.khulud_root / "src/khulud/mbms/range_search.py"))["_query_neighbors"]
    replay = jit(**{**upstream.targetoptions, "cache": False})(upstream.py_func)
    options = (data, radius, len(data), data.shape[1], 55, True, True)

    reference = UpstreamKDTree(data)
    expected_rows = reference.query_radius_parallel(data, radius, return_sorted=True)
    expected_replay = replay(reference, *options)
    print(f"{args.fixture}: {data.shape[0]} points, {data.shape[1]} dimensions, radius {radius}")
    print(f"{'workload':28} {'gputree':>10} {'GPU only':>10} {'numba-kdtree':>13}")
    for label, run_gpu, run_cpu in (
        ("build + sorted radius", lambda: gputree.KDTree(data).query_radius(data, radius, return_sorted=True),
         lambda: UpstreamKDTree(data).query_radius_parallel(data, radius, return_sorted=True)),
        ("compiled replay (prebuilt)", None, lambda: replay(reference, *options)),
    ):
        tree = gputree.KDTree(data)
        if run_gpu is None:
            def run_gpu(tree=tree):
                return replay(tree, *options)
        results = []
        for host_fallback in (True, False):
            with gputree.config_context(host_fallback=host_fallback):
                actual = run_gpu()
                expected = expected_replay if label.startswith("compiled") else expected_rows
                for got, want in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(got, want, rtol=1e-6)
                results.append(median_ms(run_gpu, args.repeat))
        print(f"{label:28} {results[0]:10.3f} {results[1]:10.3f} {median_ms(run_cpu, args.repeat):13.3f}")


if __name__ == "__main__":
    main()
