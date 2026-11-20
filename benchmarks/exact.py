"""Compare exact k-d trees on independent queries and the Khulud replay."""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import warnings

import cupy as cp
import numpy as np
from scipy.spatial import cKDTree


def timed(action, repeats, gpu):
    pool = cp.cuda.MemoryPool()
    peak = 0

    def allocate(size):
        nonlocal peak
        memory = pool.malloc(size)
        peak = max(peak, pool.used_bytes())
        return memory

    def sync():
        if gpu:
            cp.cuda.get_current_stream().synchronize()

    result = action()
    sync()
    del result
    if gpu:
        # The warm-up uses the default pool. Release idle blocks before
        # measuring with the separate pool, especially for CuPy radius rows.
        cp.get_default_memory_pool().free_all_blocks()
    times = []
    with cp.cuda.using_allocator(allocate):
        for _ in range(repeats):
            begin = perf_counter()
            result = action()
            sync()
            times.append((perf_counter() - begin) * 1000)
            del result
    return f"{median(times):.3f},{peak / 2**20:.3f}" if gpu else f"{median(times):.3f},NA"


def workload(n, dimensions, dtype, distribution, seed=22):
    rng = np.random.default_rng(seed)

    def sample(size):
        if distribution == "uniform":
            return rng.random((size, dimensions)).astype(dtype)
        if distribution == "anisotropic":
            return (rng.normal(size=(size, dimensions)) * np.geomspace(1, .01, dimensions)).astype(dtype)
        return (centers[rng.integers(len(centers), size=size)]
                + rng.normal(0, .04, (size, dimensions))).astype(dtype)

    centers = rng.random((12, dimensions))
    return sample(n), sample(2048)


def brute(data, query, k, radius, lists):
    results = []
    for start in range(0, len(query), 64):
        q = query[start:start + 64]
        width = len(q)
        dist, ids = cp.empty((width, 0)), cp.empty((width, 0), cp.int64)
        count = cp.zeros(width, cp.int64)
        matches = []
        for first in range(0, len(data), 8192):
            tile = data[first:first + 8192]
            delta = q[:, None, :].astype(cp.float64) - tile[None, :, :]
            squared = (delta * delta).sum(axis=2)
            if k:
                # Stable sorting preserves ascending original IDs on exact ties.
                order = cp.argsort(squared, axis=1)[:, :k]
                candidates = cp.take_along_axis(squared, order, axis=1)
                dist = cp.concatenate((dist, candidates), axis=1)
                ids = cp.concatenate((ids, order + first), axis=1)
                # Earlier tiles contain smaller IDs, and each input run is
                # already ordered by ID within ties.
                order = cp.argsort(dist, axis=1)[:, :k]
                dist = cp.take_along_axis(dist, order, axis=1)
                ids = cp.take_along_axis(ids, order, axis=1)
            elif lists:
                rows, cols = cp.nonzero(cp.sqrt(squared) <= radius)
                matches.append(cp.stack((rows, cols + first)))
            else:
                count += (cp.sqrt(squared) <= radius).sum(axis=1)
        if k:
            results.append((cp.sqrt(dist), ids))
        elif lists:
            rows, cols = cp.concatenate(matches, axis=1)
            count = cp.bincount(rows, minlength=width)
            results.append((count, cols[cp.lexsort(cp.stack((cols, rows)))]))
        else:
            results.append(count)
    if k:
        dist, ids = (cp.concatenate(x) for x in zip(*results))
        return dist.astype(data.dtype), ids
    if lists:
        count, flat = (cp.concatenate(x) for x in zip(*results))
        return cp.concatenate((cp.zeros(1, cp.int64), cp.cumsum(count))), flat
    return cp.concatenate(results)


def host(array):
    return array.get() if isinstance(array, cp.ndarray) else np.asarray(array)


def validate(actual, expected, k, lists, data, queries, exact_ids):
    if k:
        shape = np.shape(expected[0])
        np.testing.assert_allclose(host(actual[0]).reshape(shape), expected[0], rtol=2e-6, atol=1e-13)
        ids = host(actual[1]).reshape(shape)
        if exact_ids:
            np.testing.assert_array_equal(ids, expected[1])
        else:
            # Backends may rank nearly tied float32 distances differently.
            points = queries[:, None, :] if ids.ndim == 2 else queries
            delta = data[ids].astype(np.float64) - points
            np.testing.assert_allclose(np.linalg.norm(delta, axis=-1), expected[0], rtol=2e-6, atol=1e-13)
    elif lists:
        if isinstance(actual, tuple):
            offsets, ids = map(host, actual)
            actual = (ids[a:b] for a, b in zip(offsets[:-1], offsets[1:]))
        for row, ref in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(np.sort(host(row)), ref)
    else:
        np.testing.assert_array_equal(np.asarray(host(actual)).reshape(-1), expected)


def compare(data, queries, label, args, replay_radius=None):
    n, dim = data.shape
    gpu_data, gpu_queries = cp.asarray(data), cp.asarray(queries)
    reference = cKDTree(data)
    if replay_radius is None:
        pilot = reference.query(queries[:32], k=[min(n, 8), min(n, 128), max(1, n // 10)])[0]
        radii = dict(zip(("sparse", "medium", "dense"), np.median(pilot, axis=0)))
    else:
        radii = {"replay": replay_radius}
    operations = [(f"k{k}", k, 0., False) for k in (1, 16, 64)]
    if "tiled" in args.backends:
        operations.append(("k1-finite", 1, float(radii["sparse"] if replay_radius is None else replay_radius), False))
    operations += [(f"{name}-{mode}", 0, rad, mode == "lists")
                   for name, rad in radii.items() for mode in ("count", "lists")]
    backends = []

    def scipy_query(tree, k, radius, lists):
        if k:
            return tree.query(queries, k, workers=args.scipy_workers)
        return tree.query_ball_point(queries, radius, workers=args.scipy_workers,
                                     return_sorted=args.sorted, return_length=not lists)

    if "scipy" in args.backends:
        backends.append(("scipy", False, lambda: cKDTree(data), scipy_query))
    if "numba" in args.backends:
        from numba_kdtree import KDTree
        backends.append(("numba-kdtree", False, lambda: KDTree(data),
                         lambda tree, k, r, lists: tree.query_parallel(queries, k) if k else
                         tree.query_radius_parallel(queries, r, return_sorted=args.sorted, return_length=not lists)))
    if "cupy" in args.backends:
        from cupyx.scipy.spatial import KDTree
        if cp.__version__ != "14.2.0":
            raise RuntimeError(f"Run the CuPy baseline in the CuPy 14.2.0 environment, found {cp.__version__}")
        backends.append(("cupy-14.2", True, lambda: KDTree(gpu_data),
                         lambda tree, k, r, lists: tree.query(gpu_queries, k) if k else
                         tree.query_ball_point(gpu_queries, r, return_sorted=args.sorted, return_length=not lists)))
    if "brute" in args.backends:
        backends.append(("tiled-brute", True, lambda: gpu_data,
                         lambda tree, k, r, lists: brute(tree, gpu_queries, k, r, lists)))
    if set(args.backends) & {"nearest-pruned", "nearest-widest"}:
        from _heap_nearest import NearestHeap, WidestLevelHeap

        if "nearest-pruned" in args.backends:
            for name, boxes in (("nearest-squared", False), ("nearest-top4", True)):
                backends.append((name, True, lambda boxes=boxes: NearestHeap(gpu_data, boxes, balanced=args.balanced),
                                 lambda tree, k, r, lists: tree.query_device(gpu_queries, k)[:2]))
        if "nearest-widest" in args.backends:
            backends.append(("nearest-widest", True, lambda: WidestLevelHeap(gpu_data, False, balanced=args.balanced),
                             lambda tree, k, r, lists: tree.query_device(gpu_queries, k)[:2]))
    if set(args.backends) & {"default", "previous", "heap", "heap-widest", "heap-adaptive", "split", "heap-split", "hybrid", "hybrid-bounded", "selective",
                             "selective-top4", "selective-all", "tiled"}:
        from gputree._engine import KDTree as Engine

        build_data = data if args.host_replay else gpu_data

        def heap_query(tree, k, radius, lists):
            if args.host_replay:
                if k:
                    return tree.query(queries, k, distance_upper_bound=radius or np.inf)[:2]
                return tree.query_radius(queries, radius, return_sorted=args.sorted, return_length=not lists)
            if k:
                return tree.query_device(gpu_queries, k, distance_upper_bound=radius or np.inf)[:2]
            stream = tree._use_stream(cp.cuda.get_current_stream())
            rr = tree._radii(radius, (len(gpu_queries),), 2.0)
            if not lists:
                return tree._counts(gpu_queries, rr, 2.0, stream)
            result = tree.query_radius_csr(gpu_queries, radius)
            return result.offsets, result.indices

        class QuerySplitHeap(Engine):
            _radius_bounds_levels = 0
            _radius_tile_height = 0
            _widest_levels = False
            _tiled_1nn = False
            _optimized_nearest = False
            _wide_search = False

        class PreviousHeap(Engine):
            _wide_search = False

        class SplitHeap(QuerySplitHeap):
            _subtree_capacity = 0

        class BoundedHeap(SplitHeap):
            _bounded = True

            def _cooperative(self, points, p):
                return False

        if "split" in args.backends:
            backends.append(("split-plane", True, lambda: SplitHeap(build_data, balanced=args.balanced), heap_query))
        if "heap-split" in args.backends:
            backends.append(("heap-split", True, lambda: QuerySplitHeap(build_data, balanced=args.balanced), heap_query))
        for name, policy in (("heap-widest", True), ("heap-adaptive", 4.0)):
            if name in args.backends:
                class WidestHeap(Engine):
                    _widest_levels = policy

                backends.append((name, True, lambda cls=WidestHeap: cls(build_data, balanced=args.balanced), heap_query))
        if "heap" in args.backends:
            backends.extend((name, True, lambda cls=cls: cls(build_data, balanced=args.balanced), heap_query)
                            for name, cls in (("heap-current", Engine), ("bounded", BoundedHeap)))
        elif "default" in args.backends:
            backends.append(("heap-current", True, lambda: Engine(build_data, balanced=args.balanced), heap_query))
        if "previous" in args.backends:
            backends.append(("heap-previous", True, lambda: PreviousHeap(build_data, balanced=args.balanced), heap_query))
        if dim in (3, 6):
            for levels, name in ((4, "selective-top4"), (-1, "selective-all")):
                if "selective" not in args.backends and name not in args.backends:
                    continue

                class SelectiveHeap(Engine):
                    _radius_bounds_levels = levels
                    _radius_tile_height = 0

                backends.append((name, True, lambda cls=SelectiveHeap: cls(build_data, balanced=args.balanced), heap_query))
        if "tiled" in args.backends and dim in (3, 6) and 4096 <= n <= 65536 and 1 <= len(queries) <= 32:
            class TiledHeap(Engine):
                _tiled_1nn = True

            backends.append(("tiled-1nn", True, lambda: TiledHeap(build_data, balanced=args.balanced), heap_query))
        for name, parent in (("hybrid", Engine), ("hybrid-bounded", BoundedHeap)):
            if name in args.backends:
                for capacity in (256, 512):
                    class Hybrid(parent):
                        _subtree_capacity = capacity

                    backends.append((f"{name}-{capacity}", True,
                                     lambda cls=Hybrid: cls(build_data, balanced=args.balanced), heap_query))
    if set(args.backends) & {"wide-count", "wide-count-axis-major"} and dim in (3, 6) and data.dtype == np.float32:
        from gputree._engine import KDTree as Engine
        import _dual_tree
        from gputree import _wide_radius, _wide_tree

        def wide_build(axis_major):
            tree = Engine(gpu_data, balanced=args.balanced)
            packed = _dual_tree.build(tree, cp.cuda.get_current_stream(), spatial=True, axis_major=axis_major)
            return _wide_tree.build(packed)

        def wide_count(layout, k, radius, lists):
            radii = cp.full(len(gpu_queries), radius, dtype=cp.float64)
            return _wide_radius.count(layout, gpu_queries, radii, 16, cp.cuda.get_current_stream())

        for name, axis_major in (("wide-count", False), ("wide-count-axis-major", True)):
            if name in args.backends:
                backends.append((name, True, lambda order=axis_major: wide_build(order), wide_count))
    if set(args.backends) & {"leaves", "leaves-warp", "gpu-leaves", "gpu-leaves-warp", "leaves-register"}:
        from leaves import GPULeafTree, LeafTree
        for name, cooperative, cls, source in (
            ("leaves", False, LeafTree, data),
            ("leaves-warp", True, LeafTree, data),
            ("gpu-leaves", False, GPULeafTree, gpu_data),
            ("gpu-leaves-warp", True, GPULeafTree, gpu_data),
            ("leaves-register", True, LeafTree, data),
        ):
            if name in args.backends:
                backends.extend((f"{name}-{capacity}", True,
                                 lambda capacity=capacity, coop=cooperative, cls=cls, source=source,
                                     registers=name == "leaves-register":
                                     cls(source, capacity, cooperative=coop, register_topk=registers),
                                 lambda tree, k, r, lists: tree.query(gpu_queries, k=k, radius=r, lists=lists))
                                for capacity in (8, 16, 32))
    if "morton-leaves" in args.backends and dim in (3, 6):
        from _morton_leaves import MortonLeafTree

        backends.extend((f"morton-leaves-{capacity}", True,
                         lambda capacity=capacity: MortonLeafTree(gpu_data, capacity, register_topk=True),
                         lambda tree, k, r, lists: tree.query(gpu_queries, k=k, radius=r, lists=lists))
                        for capacity in (8, 16, 32))
    if set(args.backends) & {"heap-leaves", "heap-leaves-widest"}:
        from _heap_leaves import PackedLeafHeap

        for name, widest in (("heap-leaves", False), ("heap-leaves-widest", True)):
            if name in args.backends:
                backends.extend((f"{name}-{height}", True,
                                 lambda height=height, widest=widest: PackedLeafHeap(
                                     gpu_data, height, widest=widest, balanced=args.balanced,
                                 ), lambda tree, k, r, lists: tree.query(gpu_queries, k))
                                for height in (5, 6, 7))
    if set(args.backends) & {"radius-tiles", "radius-tiles-f32", "radius-tiles-queue", "radius-tiles-groups",
                             "radius-tiles-screened", "radius-tiles-axis-major"}:
        from _radius_tiles import HeapTiles

        for name, specialize, queue in (("radius-tiles", False, False), ("radius-tiles-f32", True, False),
                                        ("radius-tiles-queue", True, True)):
            if name in args.backends:
                backends.extend((f"{name}-{height}", True,
                                 lambda height=height, specialize=specialize, queue=queue:
                                 HeapTiles(gpu_data, height, specialize=specialize, queue=queue),
                                 lambda tree, k, radius, lists: tree.query(gpu_queries, radius, lists))
                                for height in (8, 9, 10))
        if "radius-tiles-groups" in args.backends and dim in (3, 6):
            backends.extend((f"radius-tiles-groups-{group_size}", True,
                             lambda group_size=group_size: HeapTiles(
                                 gpu_data, 9 if dim == 3 else 8, specialize=True, group_size=group_size,
                             ), lambda tree, k, radius, lists: tree.query(gpu_queries, radius, lists))
                            for group_size in (4, 8))
        if "radius-tiles-screened" in args.backends and dim in (3, 6):
            heights = args.screened_heights or [9 if dim == 3 else 8]
            for height in heights:
                name = f"radius-tiles-screened-{height}" if args.screened_heights else "radius-tiles-screened"
                backends.append((name, True,
                                 lambda height=height: HeapTiles(gpu_data, height, specialize=True, queue=True,
                                                                 screen=True, adaptive=True),
                                 lambda tree, k, radius, lists: tree.query(gpu_queries, radius, lists)))
        if "radius-tiles-axis-major" in args.backends and dim in (3, 6):
            backends.append(("radius-tiles-axis-major", True,
                             lambda: HeapTiles(gpu_data, 9 if dim == 3 else 8, specialize=True, queue=True, screen=True,
                                               axis_major=True, adaptive=True),
                             lambda tree, k, radius, lists: tree.query(gpu_queries, radius, lists)))

    passed = True
    prefix = f"{label},{n},{dim},{data.dtype},{len(queries)},{args.balanced}"
    if args.operations == ["upload"]:
        uploads = [("source", (data,))]
        if set(args.backends) & {"leaves", "leaves-warp"}:
            uploads.extend((f"leaves-{capacity}", LeafTree.host_layout(data, capacity)) for capacity in (8, 16, 32))
        for name, arrays in uploads:
            stats = timed(lambda: tuple(map(cp.asarray, arrays)), args.repeat, True)
            print(f"{prefix},{name},upload,{stats},NA,NA,NA,NA,NA", flush=True)
        return True
    for name, gpu, build, query in backends:
        tree = build()
        build_stats = timed(build, args.repeat, gpu)
        if args.operations == ["build"]:
            print(f"{prefix},{name},build,{build_stats},NA,NA,NA,NA,NA", flush=True)
            continue
        for operation, k, radius, lists in operations:
            if args.operations and operation not in args.operations:
                continue
            if name.startswith("wide-count") and (k or lists):
                continue
            if k and name.startswith(("selective-", "radius-tiles-")):
                continue
            if not k and name.startswith("nearest-"):
                continue
            if not k and name.startswith("heap-leaves-"):
                continue
            if name == "tiled-1nn" and k != 1:
                continue
            if name.startswith("leaves-register-") and k not in (16, 64):
                continue
            if operation == "k1-finite" and name not in ("heap-current", "heap-split", "split-plane", "tiled-1nn"):
                continue
            if name == "cupy-14.2" and not k:
                cp.get_default_memory_pool().free_all_blocks()
                scratch_bytes = len(queries) * n * np.dtype(np.int64).itemsize
                if scratch_bytes > cp.cuda.Device().mem_info[0] / 4:
                    print(f"{prefix},{name},{operation},{build_stats},NA,NA,NA,NA,memory-limited", flush=True)
                    continue

            def run(tree):
                value = query(tree, k, radius, lists)
                if args.sorted and lists and name != "tiled-brute" and isinstance(value, tuple):
                    offsets, ids = value
                    rows = cp.repeat(cp.arange(len(queries)), cp.diff(offsets))
                    value = offsets, ids[cp.lexsort(cp.stack((ids, rows)))]
                return value
            if k:
                distances, ids = reference.query(queries, k, distance_upper_bound=radius or np.inf)
                expected = distances, np.where(ids == n, -1, ids)
            else:
                expected = reference.query_ball_point(queries, radius, return_sorted=True, return_length=not lists)
            try:
                actual = run(tree)
                status = "ok"
                try:
                    validate(actual, expected, k, lists, data, queries,
                             exact_ids=name not in ("numba-kdtree", "cupy-14.2"))
                except AssertionError as error:
                    label_with_operation = f"{prefix},{name},{operation}"
                    print(f"{label_with_operation} disagrees with SciPy\n{error}", file=sys.stderr)
                    status = "mismatch"
                    if name not in ("numba-kdtree", "cupy-14.2"):
                        passed = False
                del actual
                query_stats = timed(lambda: run(tree), args.repeat, gpu)
                combined_stats = timed(lambda: run(build()), args.repeat, gpu)
            except cp.cuda.memory.OutOfMemoryError:
                cp.get_default_memory_pool().free_all_blocks()
                print(f"{prefix},{name},{operation},{build_stats},NA,NA,NA,NA,allocation-failed", flush=True)
                if name != "cupy-14.2":
                    passed = False
                continue
            print(f"{prefix},{name},{operation},{build_stats},{query_stats},{combined_stats},{status}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", nargs="+", type=int, default=[4096, 65536, 1048576])
    parser.add_argument("--dimensions", nargs="+", type=int, default=[2, 3, 6, 16])
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 2048])
    parser.add_argument("--distributions", nargs="+", default=["uniform", "clustered", "anisotropic"])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--backends", nargs="+", default=["heap", "hybrid", "leaves", "scipy", "numba", "brute"])
    parser.add_argument("--operations", nargs="+")
    parser.add_argument("--screened-heights", type=int, nargs="+", choices=(7, 8, 9, 10))
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--sorted", action="store_true")
    parser.add_argument("--host-replay", action="store_true",
                        help="use the public host methods for heap runs with --fixture")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--scipy-workers", type=int, default=1)
    args = parser.parse_args()
    if args.host_replay and not args.fixture:
        parser.error("--host-replay requires --fixture")
    warnings.filterwarnings("ignore", message="Grid size .*")
    print("data,points,dimensions,dtype,queries,balanced,backend,operation,"
          "build_ms,build_MiB,query_ms,query_MiB,combined_ms,combined_MiB,validation", flush=True)
    if args.fixture:
        with np.load(args.fixture) as fixture:
            data = fixture["X"].astype(args.dtype)
        return compare(data, data, args.fixture.stem, args, replay_radius=0.8)
    passed = True
    for n in args.points:
        for d in args.dimensions:
            for distribution in args.distributions:
                data, queries = workload(n, d, args.dtype, distribution)
                for batch in args.batches:
                    passed = compare(data, queries[:batch], distribution, args) and passed
    return passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
