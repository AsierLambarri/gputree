"""A GPU tree with the interface of :class:`scipy.spatial.KDTree`."""

from math import inf
from operator import index

import cupy as cp
import numpy as np

from ._adapter import TreeAdapter
from ._engine import Engine
from ._validation import as_queries, as_radii, check_eps, check_p, check_positive_int, check_upper_bound


def _check_workers(workers):
    """Validate SciPy's ``workers``; the GPU schedules the work itself."""
    if workers is not None and index(workers) != -1:
        check_positive_int(workers, "workers")


def _check_ranks(k):
    """Return ``(ranks, largest)`` for an integer ``k`` or a sequence of ranks."""
    try:
        return None, check_positive_int(index(k), "k")
    except TypeError:
        ranks = np.asarray(k)
        if ranks.ndim != 1 or ranks.size == 0 or ranks.dtype.kind not in "iu" or np.any(ranks < 1):
            raise ValueError("k must be a positive integer or a sequence of positive ranks") from None
        return ranks, int(ranks.max())


class KDTree(TreeAdapter):
    """Exact k-d tree on an NVIDIA GPU with the interface of :class:`scipy.spatial.KDTree`.

    Nearest-neighbor and point-radius queries are supported; tree-to-tree
    queries (``count_neighbors``, ``query_ball_tree``, ``query_pairs`` and
    ``sparse_distance_matrix``) and periodic boxes are not.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index, converted to float64. Coordinates must be finite.
    leafsize : int, default=10
        Accepted for compatibility; the GPU layout does not depend on it.
    compact_nodes : bool, default=True
        Cycle split axes in order of decreasing extent.
    copy_data : bool, default=False
        Accepted for compatibility; the tree always holds its own GPU copy.
    balanced_tree : bool, default=True
        Break equal coordinates by original index during construction.
    boxsize : None
        Periodic boundaries are not supported.

    Attributes
    ----------
    data : ndarray, shape (n, m)
        The indexed points.
    leafsize : int
        The ``leafsize`` given at construction.
    m, n : int
        Dimension and number of points.
    maxes, mins : ndarray, shape (m,)
        Bounding box of the points.
    size : int
        Number of tree nodes, equal to ``n``.
    indices : ndarray of int64, shape (n,)
        Original index of every heap node.
    """

    boxsize = None

    def __init__(self, data, leafsize=10, compact_nodes=True, copy_data=False, balanced_tree=True, boxsize=None):
        """Build the tree; see the class docstring for the parameters."""
        if boxsize is not None:
            raise NotImplementedError("periodic boundaries are not supported")
        self._engine = Engine(data, dtype=np.float64, leafsize=leafsize, compact=compact_nodes,
                              balanced=balanced_tree)

    @property
    def data(self):
        """ndarray, shape (n, m): the indexed points."""
        return self._engine.data

    @property
    def leafsize(self):
        """int: the ``leafsize`` given at construction."""
        return self._engine.leafsize

    @property
    def m(self):
        """int: the dimension of the points."""
        return self._engine.m

    @property
    def n(self):
        """int: the number of points."""
        return self._engine.n

    @property
    def size(self):
        """int: the number of tree nodes, equal to ``n``."""
        return self._engine.n

    @property
    def mins(self):
        """ndarray, shape (m,): the lower corner of the bounding box."""
        return self._engine.bbox[0].copy()

    @property
    def maxes(self):
        """ndarray, shape (m,): the upper corner of the bounding box."""
        return self._engine.bbox[1].copy()

    @property
    def indices(self):
        """ndarray of int64, shape (n,): the original index of every tree node."""
        return self._engine.host_arrays()[1].copy()

    def query(self, x, k=1, eps=0, p=2, distance_upper_bound=inf, workers=1):
        """Query the tree for nearest neighbors.

        Parameters
        ----------
        x : array_like, last dimension m
            Query points.
        k : int or sequence of ints, default=1
            Number of neighbors, or the 1-based ranks to return.
        eps : float, default=0
            Accepted for compatibility; the search is always exact.
        p : float, default=2
            Minkowski norm, ``1 <= p <= inf``.
        distance_upper_bound : float, default=inf
            Return only neighbors strictly closer than this.
        workers : int, default=1
            Accepted for compatibility; must be a valid SciPy value.

        Returns
        -------
        d : float or ndarray
            Distances, shaped like SciPy's. Missing neighbors are ``inf``.
        i : int or ndarray
            Indices; missing neighbors are ``n``.
        """
        _check_workers(workers)
        p = check_p(p)
        check_eps(eps)
        bound = check_upper_bound(distance_upper_bound, p)
        ranks, largest = _check_ranks(k)
        queries, batch_shape = as_queries(x, self.m, np.float64, flatten=False)
        # Search only as deep as the tree, but report every requested rank.
        depth = max(1, min(largest, self.n))
        distances, indices, _ = self._host_result(*self._engine.nearest(queries, depth, p, bound))
        if ranks is None and largest == 1:
            distances = distances[:, 0].reshape(batch_shape)
            indices = indices[:, 0].reshape(batch_shape)
        else:
            if ranks is None:
                ranks = np.arange(1, largest + 1)
            valid = ranks <= depth
            columns = np.where(valid, ranks - 1, 0)
            shape = batch_shape + (len(ranks),)
            distances = np.where(valid, distances[:, columns], inf).reshape(shape)
            indices = np.where(valid, indices[:, columns], -1).reshape(shape)
        indices = np.where(indices < 0, self.n, indices)
        return distances[()], indices[()]

    def query_ball_point(self, x, r, p=2.0, eps=0, workers=1, return_sorted=None, return_length=False):
        """Find all points within distance ``r`` of each query point.

        Parameters
        ----------
        x : array_like, last dimension m
            Query points.
        r : float or array_like
            Radius, broadcast against the query batch shape.
        p : float, default=2.0
            Minkowski norm, ``1 <= p <= inf``.
        eps : float, default=0
            Accepted for compatibility; the search is always exact.
        workers : int, default=1
            Accepted for compatibility.
        return_sorted : bool, optional
            Sort each list of indices. By default, multi-point queries are
            sorted and single-point queries are not, like SciPy.
        return_length : bool, default=False
            Return the number of matches instead of the matches.

        Returns
        -------
        list or ndarray
            For a single point, a list of indices (or a count). Otherwise an
            object array of lists (or an array of counts) with the batch shape.
        """
        _check_workers(workers)
        p = check_p(p)
        check_eps(eps)
        queries, batch_shape = as_queries(x, self.m, np.float64, flatten=False)
        radii = as_radii(r, batch_shape, p, device=isinstance(queries, cp.ndarray))
        if return_length:
            counts = cp.asnumpy(self._engine.radius_counts(queries, radii, p))
            return counts.reshape(batch_shape)[()]
        sort = bool(batch_shape) if return_sorted is None else bool(return_sorted)
        offsets, matches = self._engine.radius_lists(queries, radii, p, sort=sort)
        rows = np.empty(len(queries), dtype=object)
        for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
            rows[row] = matches[start:stop].tolist()
        return rows.reshape(batch_shape)[()]
