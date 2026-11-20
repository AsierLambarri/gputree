"""Check packed source coverage and exact IDs at ties and float32 extremes."""

import argparse
import warnings

import cupy as cp
import numpy as np

from gputree import _wide_radius, _wide_tree
from gputree._engine import KDTree

import _dual_tree


def expected(data, queries, k):
    coordinates = data.astype(np.float64)
    delta = coordinates[None, :, :] - queries[:, None, :]
    squared = np.zeros(delta.shape[:2], np.float64)
    for axis in range(data.shape[1]):
        squared += delta[:, :, axis] * delta[:, :, axis]
    distances = np.sqrt(squared)
    selected = np.argsort(distances, axis=1, kind="stable")[:, :k]
    result = np.take_along_axis(distances, selected, axis=1)
    if len(data) < k:
        padding = ((0, 0), (0, k - len(data)))
        result = np.pad(result, padding, constant_values=np.inf)
        selected = np.pad(selected, padding, constant_values=-1)
    with np.errstate(over="ignore"):
        return result.astype(data.dtype), selected, np.full(len(queries), min(k, len(data)))


def check(data, queries, *, fanouts):
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        tree = KDTree(cp.asarray(data))
        layout = _dual_tree.build(tree, stream)
        query = cp.asarray(queries)
        np.testing.assert_array_equal(cp.sort(layout[1]).get(), np.arange(len(data)))
        np.testing.assert_array_equal(layout[0].get(), data[layout[1].get()])
        if fanouts:
            wide = _wide_tree.build(layout)
            spatial = _wide_tree.build(_dual_tree.build(tree, stream, spatial=True))
            spatial_ids = spatial[1].get()
            np.testing.assert_array_equal(np.sort(spatial_ids), np.arange(len(data)))
            np.testing.assert_array_equal(spatial[0].get(), data[spatial_ids])
        for k in (1, 16, 64):
            ref = expected(data, queries.astype(np.float64), k)
            variants = [_dual_tree.query(layout, query, k, width, stream)[0] for width in (1, 4)]
            variants.extend(_wide_tree.query(wide, query, k, width, stream, fused=fused)[0]
                            for width in fanouts for fused in (False, True))
            variants.extend(_wide_tree.query(spatial, query, k, width, stream, fused=True)[0] for width in fanouts)
            if fanouts:
                variants.append(_wide_tree.query(spatial, query, k, 16, stream, fused=True, sparse=True)[0])
                variants.append(_wide_tree.query(wide, query, k, 16, stream, shards=32)[0])
                variants.append(_wide_tree.query(spatial, query, k, 16, stream, block_shards=8)[0])
            for result in variants:
                for actual, reference in zip(result, ref, strict=True):
                    np.testing.assert_array_equal(actual.get(), reference)
        if fanouts:
            delta = data[None, :, :].astype(np.float64) - queries[:, None, :]
            distances = np.sqrt((delta * delta).sum(axis=2))
            radii = distances[:, len(data) // 2].copy()
            radii[0] = 0.0
            radii[1] = np.inf
            counts = (distances <= radii[:, None]).sum(axis=1)
            np.testing.assert_array_equal(_wide_radius.count(spatial, query, cp.asarray(radii), 16, stream).get(), counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="exercise each kernel on one 6D case")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="Grid size .*")
    rng = np.random.default_rng(22)
    sizes = (4_099,) if args.quick else (1, 31, 64, 133, 4_099)
    fanouts = (16,) if args.quick else (4, 8, 16, 32)
    for size in sizes:
        data = rng.integers(-3, 4, (size, 6)).astype(np.float32)
        data[::3] = 0.0
        queries = rng.integers(-4, 5, (13, 6)).astype(np.float32)
        queries[0] = 0.0
        check(data, queries, fanouts=fanouts)
    if args.quick:
        print("Packed coverage, nondefault streams, ties and radius boundaries passed.")
        return
    coordinates = rng.choice([-1.0, 0.0, 1.0], (513, 3)).astype(np.float32)
    query = rng.choice([-1.0, 0.0, 1.0], (17, 3)).astype(np.float32)
    for scale in (np.float32(2.0**-145), np.float32(2.0**126)):
        check(coordinates * scale, query * scale, fanouts=(4, 8, 16, 32))
    check(coordinates.astype(np.float64), query.astype(np.float64), fanouts=())
    print("Packed coverage, nondefault streams, ties, missing neighbors, and float32 extremes passed.")


if __name__ == "__main__":
    main()
