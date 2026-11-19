"""The numba-kdtree compatible public constructor and tree proxy."""
from functools import cached_property
from math import inf

from numba_kdtree import KDTree as _ReferenceTree

from ._adapter import Adapter


class KDTreeType(Adapter):
    @cached_property
    def _metadata(self):
        engine = self._engine
        return _ReferenceTree(self.data, self.leafsize, engine._compact,
                              engine._balanced, self.root_bbox)

    @property
    def idx(self):
        return self._metadata.idx

    @property
    def size(self):
        return self._metadata.size

    @property
    def root_bbox(self):
        return self._engine.root_bbox

    @cached_property
    def _native_queries(self):
        from .native import compile_queries
        return compile_queries(self, stream=self._engine._build_stream)

    @property
    def _native(self):
        return self._native_queries.tree

    def query(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf):
        return self._engine.query(X, k, p, eps, distance_upper_bound)

    query_parallel = query

    def query_radius(self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
        return self._engine.query_radius(X, r, p, eps, return_sorted, return_length)

    query_radius_parallel = query_radius


def KDTree(data, leafsize=10, compact=False, balanced=False, root_bbox=None):
    tree = KDTreeType()
    tree._engine = tree._engine_type(data, leafsize, compact, balanced, root_bbox)
    return tree
