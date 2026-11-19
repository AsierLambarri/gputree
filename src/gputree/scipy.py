"""SciPy-compatible nearest-neighbor and nonperiodic point-radius queries."""

from math import inf
from operator import index

import numpy as np

from ._adapter import Adapter
from ._engine import KDTree as _GPUKDTree
from ._engine import _array, _metric, _positive_int


def _workers(workers):
    if workers is not None and index(workers) != -1:
        _positive_int(workers, "workers")


class _ScipyEngine(_GPUKDTree):
    """GPU implementation of SciPy's nearest and point-radius APIs."""

    def __init__(self, data, leafsize=10, compact_nodes=True, copy_data=False,
                 balanced_tree=True, boxsize=None):
        if boxsize is not None:
            raise NotImplementedError("periodic KDTree construction is unsupported")
        self._build(data, np.float64, leafsize, compact_nodes, balanced_tree, None, validate=True)

    boxsize = None

    @property
    def mins(self):
        return self.root_bbox[0]

    @property
    def maxes(self):
        return self.root_bbox[1]

    @property
    def indices(self):
        return self.idx

    def _scipy_queries(self, x):
        array = _array(x, np.float64, validate=True)
        if array.ndim == 0 or array.shape[-1] != self.m:
            raise ValueError(f"x must have a final dimension of length {self.m}")
        return array.reshape(-1, self.m), array.shape[:-1]

    def query(self, x, k=1, eps=0, p=2, distance_upper_bound=inf, workers=1):
        _workers(workers)
        stream = self._use_stream(None)
        points, shape = self._scipy_queries(x)
        try:
            k = index(k)
        except TypeError:
            ranks = np.asarray(k)
            if ranks.ndim != 1 or ranks.size == 0 or ranks.dtype.kind not in "iu" or np.any(ranks < 1):
                raise ValueError("k must be a positive integer or a sequence of positive ranks") from None
            max_rank = int(ranks.max())
        else:
            max_rank = _positive_int(k, "k")
            ranks = None

        # Materialize requested ranks only, including when the rank exceeds n.
        search_k = max(1, min(max_rank, self.n))
        dist, ids, _ = self._query_arrays(points, search_k, p, eps, distance_upper_bound, stream, None)
        dist, ids = dist.get(), ids.get()
        if ranks is None and max_rank == 1:
            dist, ids = dist[:, 0].reshape(shape), ids[:, 0].reshape(shape)
        else:
            ranks = np.arange(1, max_rank + 1) if ranks is None else ranks
            valid = ranks <= search_k
            target = shape + (len(ranks),)
            cols = np.where(valid, ranks - 1, 0).astype(np.intp)
            dist = np.where(valid, dist[:, cols], inf).reshape(target)
            ids = np.where(valid, ids[:, cols], -1).reshape(target)
        ids = np.where(ids < 0, self.n, ids)
        return (dist[()], ids[()]) if not dist.ndim else (dist, ids)

    def query_ball_point(self, x, r, p=2.0, eps=0.0, workers=1,
                         return_sorted=None, return_length=False):
        _workers(workers)
        stream = self._use_stream(None)
        p = _metric(p, eps)
        points, shape = self._scipy_queries(x)
        radii = self._radii(r, shape, p)
        if return_length:
            return self._counts(points, radii, p, stream).get().reshape(shape)[()]
        result = self._csr(points, radii, p, stream, None, None)
        ids, offsets = result.indices.get(), result.offsets.get()
        output = np.empty(points.shape[0], dtype=object)
        sort = bool(shape) if return_sorted is None else return_sorted
        for row, (first, last) in enumerate(zip(offsets[:-1], offsets[1:])):
            items = ids[first:last].tolist()
            if sort:
                items.sort()
            output[row] = items
        return output.reshape(shape)[()]


class KDTree(Adapter):
    _engine_type = _ScipyEngine
    boxsize = None

    def __init__(self, data, leafsize=10, compact_nodes=True, copy_data=False,
                 balanced_tree=True, boxsize=None):
        self._engine = _ScipyEngine(data, leafsize, compact_nodes, copy_data, balanced_tree, boxsize)

    n = property(lambda self: self._engine.n)
    m = property(lambda self: self._engine.m)
    size = property(lambda self: self._engine.size)
    indices = property(lambda self: self._engine.indices)
    mins = property(lambda self: self._engine.mins)
    maxes = property(lambda self: self._engine.maxes)

    def query(self, x, k=1, eps=0, p=2, distance_upper_bound=inf, workers=1):
        return self._engine.query(x, k, eps, p, distance_upper_bound, workers)

    def query_ball_point(self, x, r, p=2., eps=0., workers=1, return_sorted=None, return_length=False):
        return self._engine.query_ball_point(x, r, p, eps, workers, return_sorted, return_length)
