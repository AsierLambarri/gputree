"""GPU and CPU k-d trees with the interface of :class:`sklearn.neighbors.KDTree`."""

from itertools import pairwise
from math import inf
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._adapter import TreeAdapter, _import_engine
from ._rows import Rows
from ._validation import (
    as_host_queries,
    as_queries,
    as_radii,
    check_p,
    check_positive_int,
    check_walk,
    is_device_array,
)
from .kd_tree import _get_cpu_build, _get_cpu_search
from .kd_tree import cpuKDTree as _BaseCPUKDTree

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

_VALID_METRICS: tuple[str, ...] = ("euclidean", "l2", "minkowski", "p")


def _metric_norm(metric: str, p: float) -> float:
    """Return the Minkowski norm of a scikit-learn metric name."""
    if metric in ("minkowski", "p"):
        return check_p(p)
    if metric not in _METRIC_NORMS:
        raise ValueError(
            f"metric {metric!r} is not supported; use one of {_VALID_METRICS}"
        )
    return check_p(_METRIC_NORMS[metric])


_OBJECT_ROWS_CAPI_MIN = 64


def _object_rows(rows: Rows) -> ObjectArray:
    """Return :class:`gputree.Rows` as an object array of NumPy views."""
    n_rows = len(rows)
    if n_rows == 0:
        return np.empty(0, dtype=object)
    if n_rows >= _OBJECT_ROWS_CAPI_MIN:
        from ._object_views import rows_to_object_array

        return rows_to_object_array(rows.values, rows.offsets)
    result = np.empty(n_rows, dtype=object)
    values = rows.values
    result[:] = [values[start:stop] for start, stop in pairwise(rows.offsets.tolist())]
    return result


class gpuKDTree(TreeAdapter):  # noqa: N801
    """Exact k-d tree on an NVIDIA GPU with scikit-learn's interface.

    Follows :class:`sklearn.neighbors.KDTree`. Does not require scikit-learn
    to be installed. Also exported as :class:`gputree.sklearn.KDTree`.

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
    """

    valid_metrics: tuple[str, ...] = _VALID_METRICS

    def __init__(
        self, X: ArrayLike | Any, metric: str = "minkowski", **kwargs: Any
    ) -> None:
        """Build the tree on the GPU; see the class docstring for the parameters."""
        p = kwargs.pop("p", 2)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.metric = metric
        self.p = _metric_norm(metric, p)
        engine_cls = _import_engine()
        self._engine = engine_cls(X)

    def to_cpu(self) -> "cpuKDTree":
        """Copy tree arrays to RAM as :class:`gputree.sklearn.cpuKDTree`."""
        points, ids, lower, upper, split_axes, split_values = self._engine.host_arrays()
        _, pack_boxes, _, _ = _get_cpu_build()
        boxes = pack_boxes(lower, upper)
        base = _BaseCPUKDTree._from_arrays(points, ids, split_axes, split_values, boxes)
        tree = cpuKDTree.__new__(cpuKDTree)
        tree.metric = self.metric
        tree.p = self.p
        tree._tree = base
        return tree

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
        """Query the GPU tree for the ``k`` nearest neighbors."""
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
        """Find the points within distance ``r`` of each query point on GPU."""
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


class cpuKDTree:  # noqa: N801
    """Exact parallel CPU k-d tree with scikit-learn's interface.

    Follows :class:`sklearn.neighbors.KDTree` with zero CUDA or scikit-learn
    dependencies. Uses the same parallel Numba box-tree engine as
    :class:`gputree.cpuKDTree`; thread count is controlled via
    :func:`numba.set_num_threads` or ``NUMBA_NUM_THREADS``.

    Parameters
    ----------
    X : array_like or CUDA array, shape (n_samples, n_features)
        Points to index: finite real coordinates, stored as float32. Returned
        distances are **squared** Euclidean distances, matching
        :class:`gputree.sklearn.gpuKDTree`.
    metric : str, default="minkowski"
        One of :attr:`valid_metrics`.
    **kwargs
        ``p`` for the Minkowski metric (default 2).
    """

    valid_metrics: tuple[str, ...] = _VALID_METRICS

    def __init__(
        self, X: ArrayLike | Any, metric: str = "minkowski", **kwargs: Any
    ) -> None:
        """Build the tree on the CPU; see the class docstring."""
        p = kwargs.pop("p", 2)
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        self.metric = metric
        self.p = _metric_norm(metric, p)
        self._tree = _BaseCPUKDTree(X)

    def to_gpu(self) -> gpuKDTree:
        """Upload tree arrays to GPU as :class:`gputree.sklearn.gpuKDTree`."""
        _, _, _, unpack_boxes = _get_cpu_build()
        lower, upper = unpack_boxes(self._tree._boxes)
        engine_cls = _import_engine()
        engine = engine_cls.__new__(engine_cls)
        engine._install(
            host=(
                self._tree._points,
                self._tree._ids,
                lower,
                upper,
                self._tree._split_axes,
                self._tree._split_values,
            )
        )
        engine.box_tree()
        tree = gpuKDTree.__new__(gpuKDTree)
        tree.metric = self.metric
        tree.p = self.p
        tree._engine = engine
        return tree

    def __getstate__(self) -> tuple[str, float, Any]:
        """Return the metric, norm and CPU tree state for pickling."""
        return self.metric, self.p, self._tree.__getstate__()

    def __setstate__(self, state: Any) -> None:
        """Restore the CPU tree from pickle state."""
        if len(state) == 3 and isinstance(state[0], str):
            self.metric, self.p, tree_state = state
        else:
            self.metric, self.p, tree_state = "minkowski", 2.0, state
        base = _BaseCPUKDTree.__new__(_BaseCPUKDTree)
        base.__setstate__(tree_state)
        self._tree = base

    def __repr__(self) -> str:
        """Return the class, size, dimension and dtype."""
        name = f"{type(self).__module__}.{type(self).__name__}"
        return (
            f"{name}(n={self._tree._n}, m={self._tree._m}, dtype={self._tree._dtype})"
        )

    @property
    def data(self) -> FloatArray:
        """ndarray of float32, shape (n_samples, n_features): cached indexed points."""
        return self._tree.data

    def _queries(self, X: ArrayLike | Any) -> FloatArray:
        """Return validated 2-D host query points."""
        queries, batch_shape = as_host_queries(X, self._tree._m, flatten=False)
        if len(batch_shape) != 1:
            raise ValueError(
                f"X must be a 2-D array of shape (n_queries, {self._tree._m})"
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
        """Query the CPU tree for the ``k`` nearest neighbors."""
        k = check_positive_int(k, "k")
        if k > self._tree._n:
            raise ValueError(
                "k must be less than or equal to the number of training points "
                f"({self._tree._n})"
            )
        check_walk(walk)
        queries = self._queries(X)
        query_cpu, _, _ = _get_cpu_search()
        distances, indices, _ = query_cpu(
            self._tree._points,
            self._tree._ids,
            self._tree._boxes,
            self._tree._split_axes,
            self._tree._split_values,
            queries,
            k,
            inf,
            sort=bool(sort_results),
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
        """Find the points within distance ``r`` of each query point on CPU."""
        if count_only and return_distance:
            raise ValueError("count_only and return_distance cannot both be true")
        if sort_results and not return_distance:
            raise ValueError("return_distance must be True if sort_results is True")
        check_walk(walk)
        queries = self._queries(X)
        radii = as_radii(
            r,
            (len(queries),),
            self.p,
            device=False,
            keep_sign=True,
        )
        if count_only:
            _, radius_counts_cpu, _ = _get_cpu_search()
            return radius_counts_cpu(
                self._tree._points,
                self._tree._boxes,
                self._tree._split_axes,
                self._tree._split_values,
                queries,
                radii,
            )
        _, _, radius_rows_cpu = _get_cpu_search()
        offsets, out_ids, out_d2, _ = radius_rows_cpu(
            self._tree._points,
            self._tree._ids,
            self._tree._boxes,
            self._tree._split_axes,
            self._tree._split_values,
            queries,
            radii,
            order="distance" if sort_results else "index",
            distances=bool(return_distance),
        )
        indices_rows = Rows(out_ids, offsets)
        if not return_distance:
            return _object_rows(indices_rows)
        return _object_rows(indices_rows), _object_rows(Rows(out_d2, offsets))


KDTree = gpuKDTree
"""Backward-compatible alias for :class:`gpuKDTree`."""

__all__ = ["KDTree", "cpuKDTree", "gpuKDTree"]
