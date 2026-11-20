"""Compare direct launch and compacted work for spatial radius tiles."""

from functools import lru_cache

import cupy as cp
from numba import cuda

from gputree import _radius_tiles
from gputree._bounds import _classify_box
from gputree._engine import KDTree as Engine


@lru_cache(maxsize=None)
def _make_scan(fill, float32_dimensions):
    visit = _radius_tiles._tile_operation(fill, float32_dimensions)

    @cuda.jit
    def scan(points, ids, bounds, lower, upper, queries, radius, tiles, offsets, flat):
        lane = cuda.threadIdx.x
        query = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
        if query >= len(queries):
            return
        tile = cuda.blockIdx.x
        if not radius >= 0.0:
            if not fill and lane == 0:
                tiles[query, tile] = 0
            return
        start, stop = bounds[tile, 0], bounds[tile, 1]
        slot = 0
        if fill:
            slot = offsets[query]
            if tile:
                slot += tiles[query, tile - 1]
        point = queries[query]
        relation = _classify_box(lower, upper, tile, point, radius, radius * radius, True, float32_dimensions)
        slot = visit(points, ids, start, stop, point, radius, relation, slot, flat)
        if not fill and lane == 0:
            tiles[query, tile] = slot

    return scan


class HeapTiles:
    def __init__(self, source, height, *, specialize=False, queue=False, group_size=0, screen=False,
                 axis_major=False, adaptive=False):
        class Heap(Engine):
            _widest_levels = 4.0 if adaptive else False

        tree = Heap(source)
        dimensions = source.shape[1]
        self.specialize = dimensions if specialize and source.dtype == cp.float32 and dimensions in (3, 6) else 0
        self.queue = queue or bool(group_size)
        self.group_size = group_size
        self.screen = bool(screen and self.specialize)
        self.axis_major = bool(axis_major and self.specialize)
        stream = cp.cuda.get_current_stream()
        self.arrays = _radius_tiles.build(tree._points, tree._ids, height, stream, axis_major=self.axis_major)
        tree._retain(stream, self.arrays)
        self.tree = tree

    def query(self, queries, radius, lists):
        count, tiles = len(queries), len(self.arrays[2])
        empty = cp.empty(0, cp.int64)
        if not count:
            return (cp.zeros(1, cp.int64), empty) if lists else empty
        stream = cp.cuda.get_current_stream()
        radius = abs(float(radius))
        if self.queue:
            radii = cp.broadcast_to(cp.asarray(radius, dtype=cp.float64), (count,))
            if self.group_size:
                from _grouped_radius import prepare

                work = prepare(self.arrays, queries, radii, lists, stream, self.specialize, self.group_size)
            else:
                work = _radius_tiles.prepare(self.arrays, queries, radii, lists, stream, self.specialize,
                                             self.screen, self.axis_major)
            groups = work[0]
        else:
            groups = cp.empty((count, tiles), cp.int32)
            grid, block = (tiles, (count + 3) // 4), (32, 4)
            packed = _radius_tiles._views(*self.arrays, queries)
            native_stream = _radius_tiles._stream(stream)
            _make_scan(False, self.specialize)[grid, block, native_stream](
                *packed, radius, *_radius_tiles._views(groups, empty, empty),
            )
        if not lists:
            return cp.sum(groups, axis=1, dtype=cp.int64)
        cp.cumsum(groups, axis=1, dtype=cp.int32, out=groups)
        offsets = cp.empty(count + 1, cp.int64)
        offsets[0] = 0
        cp.cumsum(groups[:, -1], dtype=cp.int64, out=offsets[1:])
        flat = cp.empty(int(offsets[-1].item()), cp.int64)
        if self.queue:
            _radius_tiles.fill(work, offsets, flat, stream, self.specialize, self.screen, self.axis_major)
        else:
            _make_scan(True, self.specialize)[grid, block, native_stream](
                *packed, radius, *_radius_tiles._views(groups, offsets, flat),
            )
        return offsets, flat
