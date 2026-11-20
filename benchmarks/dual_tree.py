"""Compare exact resident k-NN with singleton and grouped tree traversal."""

import argparse
import csv
import sys
import warnings

import cupy as cp
import numpy as np
from numba_kdtree import KDTree as CPUKDTree
from scipy.spatial import cKDTree

from gputree._engine import KDTree

import _dual_tree
from gputree import _wide_tree
from exact import timed, validate, workload


class PreviousTree(KDTree):
    _wide_search = False


class AdaptiveTree(PreviousTree):
    _widest_levels = 4.0


def compare(writer, args, n, dimensions, distribution):
    host_data, host_queries = workload(n, dimensions, args.dtype, distribution)
    data, queries = cp.asarray(host_data), cp.asarray(host_queries)
    stream = cp.cuda.get_current_stream()
    tree = PreviousTree(data)
    layout = _dual_tree.build(tree, stream)
    reference, cpu_tree = cKDTree(host_data), CPUKDTree(host_data)
    stream.synchronize()
    np.testing.assert_array_equal(cp.sort(layout[1]).get(), np.arange(n))
    np.testing.assert_array_equal(layout[0].get(), host_data[layout[1].get()])

    variants = [("current" if width == 0 else "cpu24" if width == -1 else "grouped", width)
                for width in args.groups]
    variants.extend(("wide", width) for width in args.fanouts)
    variants.extend(("fused", width) for width in args.fused_fanouts)
    variants.extend(("spatial", width) for width in args.spatial_fanouts)
    variants.extend(("axis-major", width) for width in args.axis_major_fanouts)
    variants.extend(("adaptive", width) for width in args.adaptive_fanouts)
    variants.extend(("sparse-select", width) for width in args.sparse_fanouts)
    if args.production:
        variants.append(("production", 0))
        production = KDTree(data)
    variants.extend(("sharded", width) for width in args.shards)
    variants.extend(("block", width) for width in args.block_shards)
    partitioned = ("sharded", "block")
    axis_major = ("axis-major", "adaptive", "sparse-select")
    wide_variants = ("wide", "fused", "spatial", *axis_major, *partitioned)
    wide = _wide_tree.build(layout) if args.fanouts or args.fused_fanouts or args.shards else None
    spatial_layouts = {}
    for order in ("spatial", "axis-major"):
        enabled = (args.axis_major_fanouts or args.sparse_fanouts) if order == "axis-major" else (
            args.spatial_fanouts or args.block_shards
        )
        if enabled:
            packed = _dual_tree.build(tree, stream, spatial=True, axis_major=order == "axis-major")
            spatial_layouts[order] = _wide_tree.build(packed)
            spatial_ids = packed[1].get()
            np.testing.assert_array_equal(np.sort(spatial_ids), np.arange(n))
            np.testing.assert_array_equal(packed[0].get(), host_data[spatial_ids])

    def build(variant):
        if variant == "production":
            return KDTree(data), None
        built = (AdaptiveTree if variant == "adaptive" else PreviousTree)(data)
        if variant == "current":
            return built, None
        source = _dual_tree.build(
            built, stream, spatial=variant in ("spatial", "block", *axis_major), axis_major=variant in axis_major,
        )
        return built, _wide_tree.build(source) if variant in wide_variants else source

    if args.adaptive_fanouts:
        spatial_layouts["adaptive"] = build("adaptive")[1]

    sizes = {}
    for variant in dict.fromkeys(name for name, _ in variants):
        cpu = variant == "cpu24"
        action = (lambda: CPUKDTree(host_data)) if cpu else lambda: build(variant)
        sizes[variant] = timed(action, args.repeat, not cpu).split(",")

    for batch in args.batches:
        query = queries[:batch]
        host_query = host_queries[:batch]
        for k in args.k:
            ref = reference.query(host_query, k, workers=args.workers)
            for variant, width in variants:
                def wide_query(source, *, measure=False):
                    return _wide_tree.query(
                        source, query, k, args.shard_fanout if variant in partitioned else width, stream,
                        fused=variant in ("fused", "spatial", *axis_major),
                        shards=width if variant == "sharded" else 1,
                        block_shards=width if variant == "block" else 0, measure=measure, sparse=variant == "sparse-select",
                    )

                def evaluate(built, source):
                    if variant == "cpu24":
                        return built.query_parallel(host_query, k)
                    if variant in ("current", "production"):
                        return built.query_device(query, k)
                    if variant in wide_variants:
                        return wide_query(source)[0]
                    return _dual_tree.query(source, query, k, width, stream)[0]

                def combined():
                    if variant == "cpu24":
                        return evaluate(CPUKDTree(host_data), None)
                    return evaluate(*build(variant))

                is_gpu = variant != "cpu24"
                built = production if variant == "production" else tree if is_gpu else cpu_tree
                if variant in ("spatial", "block", *axis_major):
                    order = {"block": "spatial", "sparse-select": "axis-major"}.get(variant, variant)
                    source = spatial_layouts[order]
                else:
                    source = wide if variant in wide_variants else layout
                actual = evaluate(built, source)
                validate(actual, ref, k, False, host_data, host_query, is_gpu)
                if is_gpu:
                    np.testing.assert_array_equal(actual[2].get(), min(k, n))
                visits = leaves = points = refined = "NA"
                if variant == "grouped":
                    measured, (group_stats, point_stats) = _dual_tree.query(
                        source, query, k, width, stream, measure=True,
                    )
                    visits, leaves = group_stats.sum(axis=0).get()
                    points = int(point_stats.sum().item())
                    refined = points
                elif variant in wide_variants:
                    measured, stats = wide_query(source, measure=True)
                    visits, leaves, points, refined = stats.sum(axis=0).get()
                if variant == "grouped" or variant in wide_variants:
                    for first, second in zip(actual, measured, strict=True):
                        np.testing.assert_array_equal(first.get(), second.get())
                timings = timed(lambda: evaluate(built, source), args.repeat, is_gpu).split(",")
                total = timed(combined, args.repeat, is_gpu).split(",")
                writer.writerow((n, dimensions, distribution, args.dtype, batch, k, variant, width,
                                 *sizes[variant], *timings, *total, visits, leaves, points, refined))
                sys.stdout.flush()
    del tree, layout
    cp.get_default_memory_pool().free_all_blocks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", nargs="+", type=int, default=[65_536, 1_048_576])
    parser.add_argument("--dimensions", nargs="+", type=int, choices=(3, 6), default=[3, 6])
    parser.add_argument("--distributions", nargs="+", choices=("uniform", "clustered", "anisotropic"),
                        default=["uniform", "clustered", "anisotropic"])
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 2048])
    parser.add_argument("--k", nargs="+", type=int, choices=(1, 16, 64), default=[1, 16, 64])
    parser.add_argument("--groups", nargs="*", type=int, choices=(-1, 0, 1, 2, 4, 8), default=[0, 1, 4, -1],
                        help="query group width, 0 for current dispatch, -1 for CPU")
    parser.add_argument("--fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--fused-fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--spatial-fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--axis-major-fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--adaptive-fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--sparse-fanouts", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--shards", nargs="*", type=int, choices=(4, 8, 16, 32), default=[])
    parser.add_argument("--block-shards", nargs="*", type=int, choices=(4, 8, 16), default=[])
    parser.add_argument("--shard-fanout", type=int, choices=(4, 8, 16, 32), default=16)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--workers", type=int, default=24, help="SciPy reference workers")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Grid size .*")
    writer = csv.writer(sys.stdout)
    writer.writerow(("points", "dimensions", "distribution", "dtype", "queries", "k", "variant", "width",
                     "build_ms", "build_MiB", "query_ms", "query_MiB", "combined_ms", "combined_MiB",
                     "source_node_tests", "source_leaf_loads", "point_distance_tests", "exact_point_distances"))
    for n in args.points:
        for dimensions in args.dimensions:
            for distribution in args.distributions:
                compare(writer, args, n, dimensions, distribution)


if __name__ == "__main__":
    main()
