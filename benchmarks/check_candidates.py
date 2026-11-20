"""Small exactness checks for benchmark-only CUDA layouts and kernels."""

import warnings

import cupy as cp
import numpy as np

from _heap_leaves import PackedLeafHeap
from _leaf_scan import AXIS, LEFT, PARENT, RIGHT, START, STOP
from _morton_leaves import MortonLeafTree
from _radius_tiles import HeapTiles
from gputree._engine import KDTree as Engine
from leaves import GPULeafTree, LeafTree


class ReferenceHeap(Engine):
    _radius_bounds_levels = 0
    _radius_tile_height = 0
    _widest_levels = False
    _tiled_1nn = False


def check_layout(tree, data, capacity):
    points, ids, lower, upper, nodes, pivots = (array.get() for array in tree.arrays)
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(data)))
    np.testing.assert_array_equal(points, data[ids])
    for i, (start, stop, parent, left, right, axis) in enumerate(nodes):
        if start < 0 or start == stop:
            continue
        if parent >= 0:
            assert i in (nodes[parent, LEFT], nodes[parent, RIGHT])
        subset = points[start:stop]
        np.testing.assert_array_equal(lower[i], subset.min(axis=0))
        np.testing.assert_array_equal(upper[i], subset.max(axis=0))
        if left < 0:
            assert stop - start <= capacity or np.array_equal(lower[i], upper[i])
        else:
            assert nodes[left, PARENT] == nodes[right, PARENT] == i
            if isinstance(tree, MortonLeafTree) and nodes[left, START] > nodes[right, START]:
                left, right = right, left
            mid = nodes[right, START]
            assert (start, mid, stop) == (nodes[left, START], nodes[left, STOP], nodes[right, STOP])
            if not isinstance(tree, MortonLeafTree):
                assert np.max(points[start:mid, axis]) <= pivots[i] <= np.min(points[mid:stop, axis])
            if isinstance(tree, GPULeafTree):
                assert axis == np.argmax(upper[i].astype(np.float64) - lower[i])
                assert mid - start == (stop - start) // 2
                assert nodes[i, AXIS] == axis


def check_radius(query, engine, queries, radii=(0., 1., np.sqrt(2.), 8., np.inf, np.nan)):
    for radius in radii:
        expected = engine.query_radius_csr(queries, radius)
        out_offsets, out_ids = query(radius, True)
        offsets = out_offsets.get()
        np.testing.assert_array_equal(offsets, expected.offsets.get())
        np.testing.assert_array_equal(query(radius, False).get(), np.diff(expected.offsets.get()))
        actual, reference = out_ids.get(), expected.indices.get()
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            np.testing.assert_array_equal(np.sort(actual[start:stop]), np.sort(reference[start:stop]))


def main():
    warnings.filterwarnings("ignore", message="Grid size .*")
    rng = np.random.default_rng(71)
    for dtype, dimensions in ((np.float32, 3), (np.float64, 6)):
        # Include an oversized identical-point leaf and ties across leaves.
        data = np.repeat(rng.integers(-4, 5, (17, dimensions)), 33, axis=0).astype(dtype)
        data = np.concatenate((data, np.zeros((1, dimensions), dtype=dtype)))
        queries = cp.asarray(np.concatenate((data[::63], np.zeros((1, dimensions), dtype=dtype))))
        for source in (data, data[:0]):
            engine = ReferenceHeap(source, balanced=True)
            for cls in (LeafTree, GPULeafTree, MortonLeafTree):
                for cooperative, registers in ((False, False), (True, False), (True, True)):
                    values = cp.asarray(source) if cls is MortonLeafTree else source
                    tree = cls(values, 32, cooperative=cooperative, register_topk=registers)
                    check_layout(tree, source, 32)
                    for k in (1, 16, 64):
                        expected = engine.query_device(queries, k)[:2]
                        for actual, reference in zip(tree.query(queries, k=k), expected, strict=True):
                            np.testing.assert_array_equal(actual.get(), reference.get())
                    check_radius(lambda radius, lists: tree.query(queries, radius=radius, lists=lists), engine, queries)
            for widest in (False, True):
                packed = PackedLeafHeap(cp.asarray(source), 6, widest=widest, balanced=True)
                for k in (1, 16, 64):
                    expected = engine.query_device(queries, k)[:2]
                    for actual, reference in zip(packed.query(queries, k), expected, strict=True):
                        np.testing.assert_array_equal(actual.get(), reference.get())

        source = cp.asarray(rng.integers(-5, 6, (4097, dimensions)).astype(dtype))
        engine = ReferenceHeap(source)
        for height in (8, 9, 10):
            for specialize, queue in ((False, False), (True, False), (True, True)):
                tree = HeapTiles(source, height, specialize=specialize, queue=queue)
                np.testing.assert_array_equal(cp.sort(tree.arrays[1]).get(), np.arange(len(source)))
                check_radius(lambda radius, lists: tree.query(queries, radius, lists), engine, queries)
        grouped = HeapTiles(source, 8, specialize=True, group_size=4)
        check_radius(lambda radius, lists: grouped.query(queries, radius, lists), engine, queries)
        screened = HeapTiles(source, 8, specialize=True, queue=True, screen=True)
        check_radius(lambda radius, lists: screened.query(queries, radius, lists), engine, queries)
        axes = HeapTiles(source, 8, specialize=True, queue=True, screen=True, axis_major=True)
        check_radius(lambda radius, lists: axes.query(queries, radius, lists), engine, queries)

    # Radius rounding near a point distance must take the float64 path.
    tiny = np.nextafter(np.float32(0), np.float32(1))
    huge = np.finfo(np.float32).max
    source = cp.asarray([[0., 0., 0.], [tiny, 0., 0.], [huge, 0., 0.], [-huge, 0., 0.],
                         [1., 1., 0.], [-1., 0., 1.]], dtype=np.float32)
    queries = source[[0, 2, 3]]
    exact = ReferenceHeap(source)
    tree = HeapTiles(source, 8, specialize=True, queue=True, screen=True, axis_major=True)
    boundary = np.sqrt(2.0)
    radii = (0., float(tiny), np.nextafter(boundary, 0.), boundary, np.nextafter(boundary, np.inf),
             float(huge), 2. * float(huge), np.inf)
    check_radius(lambda radius, lists: tree.query(queries, radius, lists), exact, queries, radii)
    print("CUDA candidate layouts and exact queries passed")


if __name__ == "__main__":
    main()
