"""A GPU tree with the interface of :class:`sklearn.neighbors.KDTree`."""

from math import inf

import numpy as np

from ._adapter import TreeAdapter
from ._device import as_host
from ._engine import Engine
from ._validation import (
    as_queries,
    as_radii,
    check_p,
    check_positive_int,
    is_device_array,
)

_METRIC_NORMS = {
    "euclidean": 2.0,
    "l2": 2.0,
    "manhattan": 1.0,
    "cityblock": 1.0,
    "l1": 1.0,
    "chebyshev": inf,
    "infinity": inf,
}


def _metric_norm(metric, p):
    """Return the Minkowski norm of a scikit-learn metric name."""
    if metric in ("minkowski", "p"):
        return check_p(p)
    if metric not in _METRIC_NORMS:
        raise ValueError(
            f"metric {metric!r} is not supported; use one of {KDTree.valid_metrics}"
        )
    return check_p(_METRIC_NORMS[metric])


def _object_rows(offsets, values):
    """Split CSR rows into an object array of NumPy arrays."""
    rows = np.empty(len(offsets) - 1, dtype=object)
    for row in range(len(rows)):
        rows[row] = values[offsets[row] : offsets[row + 1]]
    return rows


class KDTree(TreeAdapter):
    """Exact k-d tree on an NVIDIA GPU with scikit-learn's interface.

    Follows :class:`sklearn.neighbors.KDTree`.

    Parameters
    ----------
    X : array_like or CUDA array, shape (n_samples, n_features)
        Points to index: finite float32 or float64 coordinates. The tree keeps
        this dtype, and queries must have the same one.
    metric : str, default="minkowski"
        One of :attr:`valid_metrics`. Only the Euclidean norm is supported for
        now: ``"euclidean"``, ``"l2"``, or ``"minkowski"`` and ``"p"`` with
        ``p = 2``; the others raise ``ValueError``.
    **kwargs
        ``p`` for the Minkowski metric (default 2).

    Attributes
    ----------
    data : ndarray, shape (n_samples, n_features)
        The indexed points.
    valid_metrics : tuple of str
        Supported metric names.
    """

    valid_metrics = (
        "euclidean",
        "l2",
        "minkowski",
        "p",
        "manhattan",
        "cityblock",
        "l1",
        "chebyshev",
        "infinity",
    )

    def __init__(self, X, metric="minkowski", **kwargs):
        """Build the tree; see the class docstring for the parameters."""
        p = kwargs.pop("p", 2)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.metric = metric
        self.p = _metric_norm(metric, p)
        self._engine = Engine(X)

    @property
    def data(self):
        """ndarray, shape (n_samples, n_features): the indexed points."""
        return self._engine.data

    def _queries(self, X):
        """Return validated 2-D query points."""
        queries, batch_shape = as_queries(
            X, self._engine.m, self._engine.dtype, flatten=False
        )
        if len(batch_shape) != 1:
            raise ValueError(
                f"X must be a 2-D array of shape (n_queries, {self._engine.m})"
            )
        return queries

    def query(
        self,
        X,
        k=1,
        return_distance=True,
        dualtree=False,
        breadth_first=False,
        sort_results=True,
        walk="auto",
    ):
        """Query the tree for the ``k`` nearest neighbors.

        Parameters
        ----------
        X : array_like, shape (n_queries, n_features)
            Query points.
        k : int, default=1
            Number of neighbors, at most the number of indexed points.
        return_distance : bool, default=True
            Also return the distances.
        dualtree, breadth_first : bool, default=False
            Accepted for compatibility.
        sort_results : bool, default=True
            Sort every row by distance, then index. Otherwise the neighbors of
            a row come in an unspecified order, which is faster.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree, as in :meth:`gputree.KDTree.query`.

        Returns
        -------
        distances : ndarray of the tree's dtype, shape (n_queries, k)
            Returned when ``return_distance`` is True.
        indices : ndarray of intp, shape (n_queries, k)
            Equal distances are ordered by index.
        """
        k = check_positive_int(k, "k")
        if k > self._engine.n:
            raise ValueError(
                "k must be less than or equal to the number of training points "
                f"({self._engine.n})"
            )
        queries = self._queries(X)
        distances, indices, _ = self._host_result(
            *self._engine.nearest(queries, k, inf, sort=bool(sort_results), walk=walk)
        )
        indices = indices.astype(np.intp, copy=False)
        return (distances, indices) if return_distance else indices

    def query_radius(
        self,
        X,
        r,
        return_distance=False,
        count_only=False,
        sort_results=False,
        walk="auto",
    ):
        """Find the points within distance ``r`` of each query point.

        Parameters
        ----------
        X : array_like, shape (n_queries, n_features)
            Query points.
        r : float or array_like of shape (n_queries,)
            Radius of each query.
        return_distance : bool, default=False
            Also return the distances.
        count_only : bool, default=False
            Return only the number of matches.
        sort_results : bool, default=False
            Sort each row by distance, then index. Requires ``return_distance``.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree, as in
            :meth:`gputree.KDTree.query_radius`.

        Returns
        -------
        counts : ndarray of intp, shape (n_queries,)
            When ``count_only`` is True.
        indices : ndarray of object, shape (n_queries,)
            Arrays of matching indices.
        distances : ndarray of object, shape (n_queries,)
            Arrays of distances, returned after ``indices`` when
            ``return_distance`` is True.
        """
        if count_only and return_distance:
            raise ValueError("count_only and return_distance cannot both be true")
        if sort_results and not return_distance:
            raise ValueError("return_distance must be True if sort_results is True")
        queries = self._queries(X)
        radii = as_radii(
            r,
            (len(queries),),
            self.p,
            device=is_device_array(queries),
            keep_sign=True,
        )
        if count_only:
            counts = self._engine.radius_counts(queries, radii, walk=walk)
            return as_host(counts).astype(np.intp)
        offsets, indices = self._engine.radius_lists(
            queries, radii, sort=True, walk=walk
        )
        index_rows = _object_rows(offsets, indices.astype(np.intp, copy=False))
        if not return_distance:
            return index_rows
        distances = self._engine.radius_distances(queries, offsets, indices)
        if sort_results:
            _sort_by_distance(offsets, indices, distances)
            index_rows = _object_rows(offsets, indices.astype(np.intp, copy=False))
        return index_rows, _object_rows(offsets, distances)


def _sort_by_distance(offsets, indices, distances):
    """Sort every CSR row by ``(distance, index)`` in place."""
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    order = np.lexsort((indices, distances, rows))
    indices[...] = indices[order]
    distances[...] = distances[order]
