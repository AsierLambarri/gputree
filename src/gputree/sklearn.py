"""A GPU tree with the interface of :class:`sklearn.neighbors.KDTree`."""

from math import inf
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._adapter import TreeAdapter
from ._engine import Engine
from ._rows import Rows
from ._validation import (
    as_queries,
    as_radii,
    check_p,
    check_positive_int,
    is_device_array,
)

Walk = Literal["auto", "stack", "warp"]
FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int32]
ObjectArray = NDArray[np.object_]

_METRIC_NORMS = {
    "euclidean": 2.0,
    "l2": 2.0,
    "manhattan": 1.0,
    "cityblock": 1.0,
    "l1": 1.0,
    "chebyshev": inf,
    "infinity": inf,
}


def _metric_norm(metric: str, p: float) -> float:
    """Return the Minkowski norm of a scikit-learn metric name."""
    if metric in ("minkowski", "p"):
        return check_p(p)
    if metric not in _METRIC_NORMS:
        raise ValueError(
            f"metric {metric!r} is not supported; use one of {KDTree.valid_metrics}"
        )
    return check_p(_METRIC_NORMS[metric])


def _object_rows(rows: Rows) -> ObjectArray:
    """Return :class:`gputree.Rows` as an object array of NumPy arrays."""
    result = np.empty(len(rows), dtype=object)
    for position, row in enumerate(rows):
        result[position] = row
    return result


class KDTree(TreeAdapter):
    """Exact k-d tree on an NVIDIA GPU with scikit-learn's interface.

    Follows :class:`sklearn.neighbors.KDTree`. Does not require scikit-learn
    to be installed.

    Parameters
    ----------
    X : array_like or CUDA array, shape (n_samples, n_features)
        Points to index: finite real coordinates, stored as float32. Queries
        and distances are float32 and indices and counts int32. Returned
        distances are **squared** Euclidean distances, unlike scikit-learn's.
    metric : str, default="minkowski"
        One of :attr:`valid_metrics`. Only the Euclidean norm is supported for
        now: ``"euclidean"``, ``"l2"``, or ``"minkowski"`` and ``"p"`` with
        ``p = 2``; other metrics raise ``ValueError``.
    **kwargs
        ``p`` for the Minkowski metric (default 2).

    Attributes
    ----------
    data : ndarray of float32, shape (n_samples, n_features)
        Cached indexed points in original order (do not mutate).
    metric : str
        Selected metric name.
    p : float
        Minkowski norm order (always ``2.0``).
    valid_metrics : tuple of str
        Supported metric names.

    Raises
    ------
    TypeError
        If unexpected keyword arguments are given or ``X`` has invalid types.
    ValueError
        If ``metric`` or ``p`` is unsupported, or ``X`` is invalid.
    OverflowError
        If ``X`` has more than ``2**31 - 1`` points.
    """

    valid_metrics: tuple[str, ...] = ("euclidean", "l2", "minkowski", "p")

    def __init__(
        self, X: ArrayLike | Any, metric: str = "minkowski", **kwargs: Any
    ) -> None:
        """Build the tree; see the class docstring for the parameters."""
        p = kwargs.pop("p", 2)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.metric = metric
        self.p = _metric_norm(metric, p)
        self._engine = Engine(X)

    def __getstate__(self) -> tuple[str, float, Any]:
        """Return the metric, norm and engine state for pickling."""
        return self.metric, self.p, self._engine.__getstate__()

    def __setstate__(self, state: Any) -> None:
        """Restore the tree from pickle state."""
        if len(state) == 3 and isinstance(state[0], str):
            self.metric, self.p, engine_state = state
        else:
            self.metric, self.p, engine_state = "minkowski", 2.0, state
        super().__setstate__(engine_state)

    @property
    def data(self) -> FloatArray:
        """ndarray of float32, shape (n_samples, n_features): cached indexed points.

        Do not mutate the returned array in place.
        """
        return self._engine.data

    def _queries(self, X: ArrayLike | Any) -> Any:
        """Return validated 2-D query points."""
        queries, batch_shape = as_queries(X, self._engine.m, flatten=False)
        if len(batch_shape) != 1:
            raise ValueError(
                f"X must be a 2-D array of shape (n_queries, {self._engine.m})"
            )
        return queries

    @overload
    def query(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        return_distance: Literal[True] = True,
        dualtree: bool = False,
        breadth_first: bool = False,
        sort_results: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray]: ...

    @overload
    def query(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        return_distance: Literal[False] = ...,
        dualtree: bool = False,
        breadth_first: bool = False,
        sort_results: bool = True,
        walk: Walk = "auto",
    ) -> IntArray: ...

    def query(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        return_distance: bool = True,
        dualtree: bool = False,
        breadth_first: bool = False,
        sort_results: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray] | IntArray:
        """Query the tree for the ``k`` nearest neighbors.

        Parameters
        ----------
        X : array_like or CUDA array, shape (n_queries, n_features)
            Query points.
        k : int, default=1
            Number of neighbors, at most the number of indexed points.
        return_distance : bool, default=True
            Also return the distances.
        dualtree, breadth_first : bool, default=False
            Accepted for compatibility.
        sort_results : bool, default=True
            Sort every row by squared distance (equal distances stay in tree
            order). Otherwise the neighbors of a row come in an unspecified
            order, which is faster.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree, as in :meth:`gputree.KDTree.query`.

        Returns
        -------
        distances : ndarray of float32, shape (n_queries, k)
            **Squared** distances, returned when ``return_distance`` is True.
        indices : ndarray of int32, shape (n_queries, k)
            Equal distances come in tree order.

        Raises
        ------
        TypeError
            If ``k`` is not an integer or ``X`` has invalid types.
        ValueError
            If ``k < 1``, ``k > len(self.data)``, ``walk`` is invalid, or
            ``X`` is not a valid 2-D array of width ``n_features``.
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
        return (distances, indices) if return_distance else indices

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        return_distance: Literal[False] = False,
        count_only: Literal[True] = ...,
        sort_results: Literal[False] = False,
        walk: Walk = "auto",
    ) -> IntArray: ...

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        return_distance: Literal[False] = False,
        count_only: Literal[False] = False,
        sort_results: Literal[False] = False,
        walk: Walk = "auto",
    ) -> ObjectArray: ...

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        return_distance: Literal[True] = ...,
        count_only: Literal[False] = False,
        sort_results: bool = False,
        walk: Walk = "auto",
    ) -> tuple[ObjectArray, ObjectArray]: ...

    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        return_distance: bool = False,
        count_only: bool = False,
        sort_results: bool = False,
        walk: Walk = "auto",
    ) -> IntArray | ObjectArray | tuple[ObjectArray, ObjectArray]:
        """Find the points within distance ``r`` of each query point.

        Parameters
        ----------
        X : array_like or CUDA array, shape (n_queries, n_features)
            Query points.
        r : float or floating array_like or CUDA array, shape (n_queries,)
            Radius of each query. Negative radii match no points, following
            scikit-learn.
        return_distance : bool, default=False
            Also return the distances.
        count_only : bool, default=False
            Return only the number of matches.
        sort_results : bool, default=False
            Sort each row by squared distance, then original index. Requires
            ``return_distance=True``. When False, matches in each row are
            ordered by original index.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree, as in
            :meth:`gputree.KDTree.query_radius`.

        Returns
        -------
        counts : ndarray of int32, shape (n_queries,)
            When ``count_only`` is True.
        indices : ndarray of object, shape (n_queries,)
            1-D int32 arrays of matching indices.
        distances : ndarray of object, shape (n_queries,)
            1-D float32 arrays of **squared** distances, returned after
            ``indices`` when ``return_distance`` is True.

        Raises
        ------
        TypeError
            If ``X`` or ``r`` has invalid element types.
        ValueError
            If ``count_only`` and ``return_distance`` are both True,
            ``sort_results`` is True without ``return_distance``, ``walk`` is
            invalid, or ``X`` / ``r`` shapes are invalid.
        OverflowError
            If the total number of matches exceeds ``2**31 - 2``.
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
            return self._host_result(counts)[0]
        found = self._engine.radius_rows(
            queries,
            radii,
            order="distance" if sort_results else "index",
            walk=walk,
            distances=bool(return_distance),
        )
        if not return_distance:
            return _object_rows(found[0])
        distances, indices, _ = found
        return _object_rows(indices), _object_rows(distances)


__all__ = ["KDTree"]
