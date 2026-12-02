"""Benchmark gputree's public query APIs against numba-kdtree.

Every case builds float32 sources and queries from a fixed seed, checks the
GPU result against SciPy, and prints one CSV row with warmed medians in
milliseconds. Resident GPU timings start and finish on the device. Host
timings take NumPy input and return host results, like numba-kdtree.

Examples
--------
Run the default matrix::

    python benchmarks/bench.py > results.csv

Run only the k-NN cases at one size::

    python benchmarks/bench.py --operations knn --points 65536
"""

import argparse
import csv
import sys
import time
import warnings

import numpy as np
from numba_cuda_mlir import cuda
from scipy.spatial import cKDTree

import gputree
from gputree import cuda as gpu

DENSITIES = {"sparse": 8, "medium": 128, "dense": None}


def median_ms(action, repeat, *, sync=True):
    """Return the warmed median wall time of ``action`` in milliseconds."""
    action()
    if sync:
        cuda.synchronize()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        action()
        if sync:
            cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return 1e3 * float(np.median(samples))


def make_points(rng, n_points, n_dims, distribution):
    """Generate uniform, clustered or anisotropic float32 points."""
    if distribution == "uniform":
        points = rng.random((n_points, n_dims))
    elif distribution == "clustered":
        centers = rng.random((32, n_dims))
        labels = rng.integers(0, len(centers), n_points)
        points = centers[labels] + 0.02 * rng.standard_normal((n_points, n_dims))
    else:
        scale = np.geomspace(1.0, 1e-3, n_dims)
        points = rng.random((n_points, n_dims)) * scale
    return points.astype(np.float32)


def pilot_radius(reference, queries, density):
    """Median distance to the neighbor that sets the requested density."""
    rank = DENSITIES[density] or max(1, reference.n // 10)
    distances, _ = reference.query(queries[:32], k=min(rank, reference.n))
    return float(np.median(distances[:, -1]))


def knn_case(tree, reference, queries, k, repeat):
    """Benchmark and validate a resident k-NN query."""
    device_queries = cuda.to_device(queries)
    distances, indices, _ = gpu.device_query(tree, device_queries, k=k)
    expected_distances, expected_indices = reference.query(queries, k=k)
    expected_squared = expected_distances.reshape(len(queries), k) ** 2
    np.testing.assert_allclose(
        distances.copy_to_host(), expected_squared, rtol=1e-4, atol=1e-6
    )
    valid = np.mean(
        indices.copy_to_host() == np.asarray(expected_indices).reshape(len(queries), k)
    )
    elapsed = median_ms(lambda: gpu.device_query(tree, device_queries, k=k), repeat)
    return elapsed, f"ids={valid:.4f}"


def count_case(tree, reference, queries, radius, repeat):
    """Benchmark and validate a resident radius-count query."""
    device_queries = cuda.to_device(queries)
    counts = gpu.device_query_length(tree, device_queries, radius).copy_to_host()
    expected = reference.query_ball_point(queries, radius, return_length=True)
    mismatch = int(np.sum(counts != expected))
    elapsed = median_ms(
        lambda: gpu.device_query_length(tree, device_queries, radius), repeat
    )
    return elapsed, f"mean={counts.mean():.1f},diff={mismatch}"


def list_case(tree, reference, queries, radius, repeat):
    """Benchmark and validate a resident radius-list query."""
    device_queries = cuda.to_device(queries)
    _, counts, offsets = gpu.device_query_radius(tree, device_queries, radius)
    host_offsets = offsets.copy_to_host()
    np.testing.assert_array_equal(np.diff(host_offsets), counts.copy_to_host())
    elapsed = median_ms(
        lambda: gpu.device_query_radius(tree, device_queries, radius), repeat
    )
    return elapsed, f"total={int(host_offsets[-1])}"


def cpu_time(cpu_tree, operation, queries, argument, repeat):
    """Return the warmed median CPU time in milliseconds, or NaN if disabled."""
    if cpu_tree is None:
        return float("nan")
    if operation == "knn":
        return median_ms(
            lambda: cpu_tree.query_parallel(queries, argument), repeat, sync=False
        )
    if operation == "count":
        return median_ms(
            lambda: cpu_tree.query_radius_parallel(
                queries, argument, return_length=True
            ),
            repeat,
            sync=False,
        )
    return median_ms(
        lambda: cpu_tree.query_radius_parallel(queries, argument), repeat, sync=False
    )


def main(argv=None):
    """Run the benchmark matrix and print CSV rows to stdout."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--points", type=int, nargs="+", default=[4096, 65536, 1048576])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[3, 6])
    parser.add_argument(
        "--batches", type=int, nargs="+", default=[32, 2047, 2048, 8192]
    )
    parser.add_argument("--k", type=int, nargs="+", default=[1, 8, 16, 64])
    parser.add_argument(
        "--densities", nargs="+", default=list(DENSITIES), choices=list(DENSITIES)
    )
    parser.add_argument(
        "--distributions",
        nargs="+",
        default=["uniform"],
        choices=["uniform", "clustered", "anisotropic"],
    )
    parser.add_argument(
        "--operations",
        nargs="+",
        default=["knn", "count", "lists"],
        choices=["knn", "count", "lists", "self"],
    )
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--cpu", action="store_true", help="also time numba-kdtree")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", message="Grid size")

    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "operation",
            "distribution",
            "points",
            "dims",
            "batch",
            "parameter",
            "gpu_ms",
            "cpu_ms",
            "check",
        ]
    )
    for n_points in args.points:
        for n_dims in args.dimensions:
            for distribution in args.distributions:
                rng = np.random.default_rng(22)
                data = make_points(rng, n_points, n_dims, distribution)
                tree = gputree.KDTree(cuda.to_device(data))
                reference = cKDTree(data)
                cpu_tree = None
                if args.cpu:
                    from numba_kdtree import KDTree as CPUKDTree

                    cpu_tree = CPUKDTree(data)
                for batch in args.batches:
                    queries = make_points(rng, batch, n_dims, distribution)
                    cases = []
                    if "knn" in args.operations:
                        cases += [("knn", k, knn_case, queries) for k in args.k]
                    if "self" in args.operations:
                        cases += [("self-knn", 1, knn_case, data[:batch])]
                    for density in args.densities:
                        radius = pilot_radius(reference, queries, density)
                        if "count" in args.operations:
                            cases.append(
                                (f"count-{density}", radius, count_case, queries)
                            )
                        if "lists" in args.operations:
                            cases.append(
                                (f"lists-{density}", radius, list_case, queries)
                            )
                    for operation, parameter, case, batch_queries in cases:
                        gpu_ms, check = case(
                            tree, reference, batch_queries, parameter, args.repeat
                        )
                        kind = operation.split("-")[0].replace("self", "knn")
                        cpu_ms = cpu_time(
                            cpu_tree, kind, batch_queries, parameter, args.repeat
                        )
                        writer.writerow(
                            [
                                operation,
                                distribution,
                                n_points,
                                n_dims,
                                batch,
                                f"{parameter:.6g}",
                                f"{gpu_ms:.3f}",
                                f"{cpu_ms:.3f}",
                                check,
                            ]
                        )
                        sys.stdout.flush()


if __name__ == "__main__":
    main()
