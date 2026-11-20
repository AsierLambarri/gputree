"""Alternate heap geometry for the exact squared-cutoff nearest kernel."""

from numba import cuda

from gputree._build import build_top_bounds
from gputree._engine import KDTree as Engine
from gputree._query_filtered import query_kernel


class NearestHeap(Engine):
    _tiled_1nn = False

    def __init__(self, data, boxes, *, balanced=False):
        super().__init__(data, balanced=balanced)
        self._query_kernel = query_kernel(self.m, self._points.dtype == "float32", boxes)
        if boxes:
            stream = self._build_stream
            lower, upper = build_top_bounds(self._points, 4, stream, self._launch)
            self._search_arrays = self._search_arrays[:3] + tuple(
                cuda.as_cuda_array(a, sync=False) for a in (lower, upper)
            )
            self._ready = stream.record()


class WidestLevelHeap(NearestHeap):
    _widest_levels = True
