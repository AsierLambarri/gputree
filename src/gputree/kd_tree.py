"""GPU and CPU k-d trees with the ``numba_kdtree.KDTree`` interface.

Both :class:`gpuKDTree` (aliased as :class:`KDTree`) and :class:`cpuKDTree`
share the exact same balanced box-tree layout and API, can be converted without
rebuilding via :meth:`~cpuKDTree.to_gpu` / :meth:`~gpuKDTree.to_cpu`, and can
be passed to, constructed in and returned from ``@numba.njit`` functions.
"""

import threading
from math import inf
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._adapter import TreeAdapter, _import_engine
from ._rows import Rows
from ._validation import (
    FLOAT,
    INDEX,
    as_host_points,
    as_host_queries,
    as_queries,
    as_radii,
    check_eps,
    check_p,
    check_positive_int,
    check_radius_order,
    check_upper_bound,
    check_walk,
    is_device_array,
)

Walk = Literal["auto", "stack", "warp"]
RadiusSort = bool | Literal["index", "distance"]
FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int32]

_PICKLE_VERSION = 2

_cpu_build_fns: tuple[Any, Any, Any, Any] | None = None
_cpu_search_fns: tuple[Any, Any, Any] | None = None


def _get_cpu_build() -> tuple[Any, Any, Any, Any]:
    """Lazily import CPU build helpers so GPU-only imports skip ``numba``."""
    global _cpu_build_fns
    if _cpu_build_fns is None:
        from ._cpu_build import (
            build_tree_cpu,
            pack_boxes,
            scatter_original_points,
            unpack_boxes,
        )

        _cpu_build_fns = (
            build_tree_cpu,
            pack_boxes,
            scatter_original_points,
            unpack_boxes,
        )
    return _cpu_build_fns


def _get_cpu_search() -> tuple[Any, Any, Any]:
    """Lazily import CPU search helpers so GPU-only imports skip ``numba``."""
    global _cpu_search_fns
    if _cpu_search_fns is None:
        from ._cpu_search import query_cpu, radius_counts_cpu, radius_rows_cpu

        _cpu_search_fns = (query_cpu, radius_counts_cpu, radius_rows_cpu)
    return _cpu_search_fns


class gpuKDTree(TreeAdapter):  # noqa: N801
    """Exact k-d tree on an NVIDIA GPU with the interface of ``numba_kdtree.KDTree``.

    Instances can be passed to, created in and returned from ``@numba.njit``
    functions, and passed to ``@numba_cuda_mlir.cuda.jit`` kernels (see
    :mod:`gputree.cuda`). Also exported as :class:`gputree.KDTree`.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite real coordinates. They are stored as float32,
        and every query, radius and distance is float32; indices and counts
        are int32.

    Raises
    ------
    TypeError
        If ``data`` has boolean, complex or non-numeric elements.
    ValueError
        If ``data`` is not 2-D, has zero columns, or contains non-finite
        coordinates (including values that overflow float32).
    OverflowError
        If ``data`` has more than ``2**31 - 1`` points.
    RuntimeError
        If CUDA dependencies (``numba-cuda-mlir`` / ``cuda-core``) are not
        installed or no compatible CUDA device is available.

    See Also
    --------
    cpuKDTree : Parallel CPU tree with the same API and zero CUDA requirement.
    gputree.sklearn.gpuKDTree : The same GPU tree with scikit-learn's interface.
    gputree.cuda : Device-resident queries and CUDA kernel device functions.

    Notes
    -----
    Every distance gputree returns is a **squared** Euclidean distance, unlike
    numba-kdtree, scipy and scikit-learn, which return distances; the inputs
    ``r`` and ``distance_upper_bound`` remain plain distances. Squared
    distances are evaluated in float32 with fused multiply-adds, which is
    what the searches compare, so results can differ from numba-kdtree's for
    points within rounding error of a radius or of a tie.
    """

    def __init__(self, data: ArrayLike | Any) -> None:
        """Build the tree on the GPU; see the class docstring for the parameters."""
        engine_cls = _import_engine()
        self._engine = engine_cls(data)

    @classmethod
    def _from_host_arrays(
        cls,
        points: FloatArray,
        ids: IntArray,
        lower: FloatArray,
        upper: FloatArray,
        split_axes: IntArray,
        split_values: FloatArray,
    ) -> "gpuKDTree":
        """Create a :class:`gpuKDTree` from host box-tree arrays without rebuilding."""
        engine_cls = _import_engine()
        engine = engine_cls.__new__(engine_cls)
        engine._install(host=(points, ids, lower, upper, split_axes, split_values))
        engine.box_tree()
        tree = cls.__new__(cls)
        tree._engine = engine
        return tree

    def to_cpu(self) -> "cpuKDTree":
        """Copy tree arrays to host RAM as :class:`cpuKDTree` without rebuilding."""
        points, ids, lower, upper, split_axes, split_values = self._engine.host_arrays()
        _, pack_boxes, _, _ = _get_cpu_build()
        boxes = pack_boxes(lower, upper)
        return cpuKDTree._from_arrays(points, ids, split_axes, split_values, boxes)

    @property
    def data(self) -> FloatArray:
        """ndarray of float32, shape (n, m): cached indexed points in original order.

        Do not mutate the returned array in place.
        """
        return self._engine.data

    @property
    def idx(self) -> IntArray:
        """ndarray of int32, shape (n,): the original index of every stored point."""
        return self._engine.host_arrays()[1].copy()

    @property
    def size(self) -> int:
        """int: the number of indexed points."""
        return self._engine.n

    def query(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        p: float = 2.0,
        eps: float = 0.0,
        distance_upper_bound: float = inf,
        return_sorted: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray, IntArray]:
        """Find the ``k`` nearest neighbors of every query point.

        Parameters
        ----------
        X : array_like or CUDA array
            Query points, converted to float32. Any array whose size is a
            multiple of ``m`` is read as rows of ``m`` coordinates.
        k : int, default=1
            Number of neighbors.
        p : float, default=2.0
            Minkowski norm. Only ``p = 2`` is supported for now.
        eps : float, default=0.0
            Accepted for compatibility; the search is always exact.
        distance_upper_bound : float, default=inf
            Return only neighbors strictly closer than this.
        return_sorted : bool, default=True
            Sort every row by squared distance (equal distances stay in tree
            order). Otherwise the neighbors of a row come in an unspecified
            order, which is faster.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the GPU walks the tree: one thread per query (``"stack"``)
            or one warp per query (``"warp"``, supporting ``k <= 64``; a
            larger ``k`` raises ``ValueError``).

        Returns
        -------
        distances : ndarray of float32, shape (queries, k)
            **Squared** distances; ``inf`` for missing neighbors.
        indices : ndarray of int32, shape (queries, k)
            Original indices; ``-1`` for missing neighbors. Equal distances
            come in tree order.
        counts : ndarray of int32, shape (queries,)
            Number of neighbors found.
        """
        k = check_positive_int(k, "k")
        p = check_p(p)
        check_eps(eps)
        bound = check_upper_bound(distance_upper_bound, p)
        queries, _ = as_queries(X, self._engine.m, flatten=True)
        results = self._engine.nearest(
            queries, k, bound, sort=bool(return_sorted), walk=walk
        )
        return self._host_result(*results)

    def query_parallel(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        p: float = 2.0,
        eps: float = 0.0,
        distance_upper_bound: float = inf,
        return_sorted: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray, IntArray]:
        """Same as :meth:`query`; every query runs in parallel."""
        return self.query(X, k, p, eps, distance_upper_bound, return_sorted, walk)

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[False] = False,
    ) -> tuple[Rows, IntArray]: ...

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[True] = ...,
    ) -> tuple[Rows, Rows, IntArray]: ...

    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: bool = False,
    ) -> tuple[Rows, IntArray] | tuple[Rows, Rows, IntArray]:
        """Find every point within distance ``r`` of each query point.

        See Also
        --------
        query_length : Only the counts, without listing the matches.
        """
        order = check_radius_order(return_sorted)
        p = check_p(p)
        check_eps(eps)
        queries, batch_shape = as_queries(X, self._engine.m, flatten=True)
        radii = as_radii(r, batch_shape, p, device=is_device_array(queries))
        return self._engine.radius_rows(
            queries,
            radii,
            order=order,
            walk=walk,
            distances=bool(return_distance),
        )

    @overload
    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[False] = False,
    ) -> tuple[Rows, IntArray]: ...

    @overload
    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[True] = ...,
    ) -> tuple[Rows, Rows, IntArray]: ...

    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: bool = False,
    ) -> tuple[Rows, IntArray] | tuple[Rows, Rows, IntArray]:
        """Same as :meth:`query_radius`; every query runs in parallel."""
        return self.query_radius(X, r, p, eps, return_sorted, walk, return_distance)

    def query_length(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        walk: Walk = "auto",
    ) -> IntArray:
        """Count the points within distance ``r`` of each query point."""
        p = check_p(p)
        check_eps(eps)
        queries, batch_shape = as_queries(X, self._engine.m, flatten=True)
        radii = as_radii(r, batch_shape, p, device=is_device_array(queries))
        counts = self._engine.radius_counts(queries, radii, walk=walk)
        return self._host_result(counts)[0]


class cpuKDTree:  # noqa: N801
    """Exact parallel CPU k-d tree with the exact same interface as :class:`gpuKDTree`.

    Built and searched purely with ``@numba.njit(parallel=True)`` over the
    identical balanced box-tree layout — zero CUDA drivers or GPU required,
    working on Linux, macOS and Windows. Thread count is controlled globally
    via :func:`numba.set_num_threads` or ``NUMBA_NUM_THREADS``.

    Instances can be passed to, constructed in and returned from
    ``@numba.njit`` functions **natively in nopython mode** (zero Python /
    object-mode transitions), making per-point or batched searches inside
    compiled loops fast.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite real coordinates, stored as float32.

    See Also
    --------
    gpuKDTree : GPU tree with the same interface.
    gputree.sklearn.cpuKDTree : The same CPU tree with scikit-learn's interface.

    Notes
    -----
    Every returned distance is a **squared** Euclidean distance in ``float32``,
    matching :class:`gpuKDTree`. The ``walk`` parameter is validated
    (``"auto"``, ``"stack"``, ``"warp"``) for full API parity with
    :class:`gpuKDTree` and always runs the optimal CPU traversal.
    """

    def __init__(self, data: ArrayLike | Any) -> None:
        """Build the box tree on the CPU; see the class docstring."""
        points = as_host_points(data)
        build_tree_cpu, _, _, _ = _get_cpu_build()
        packed, ids, split_axes, split_values, boxes = build_tree_cpu(points)
        self._install(packed, ids, split_axes, split_values, boxes)

    def _install(
        self,
        points: FloatArray,
        ids: IntArray,
        split_axes: IntArray,
        split_values: FloatArray,
        boxes: FloatArray,
    ) -> None:
        """Store validated C-contiguous host box-tree arrays."""
        self._points = points
        self._ids = ids
        self._split_axes = split_axes
        self._split_values = split_values
        self._boxes = boxes
        self._n = int(points.shape[0])
        self._m = int(points.shape[1])
        self._dtype = np.dtype(points.dtype)
        self._lock = threading.Lock()
        self._data: FloatArray | None = None

    @classmethod
    def _from_arrays(
        cls,
        points: FloatArray,
        ids: IntArray,
        split_axes: IntArray,
        split_values: FloatArray,
        boxes: FloatArray,
    ) -> "cpuKDTree":
        """Construct a :class:`cpuKDTree` directly from existing box-tree arrays."""
        tree = cls.__new__(cls)
        tree._install(points, ids, split_axes, split_values, boxes)
        return tree

    def to_gpu(self) -> gpuKDTree:
        """Upload tree arrays to GPU as :class:`gpuKDTree` without rebuilding."""
        _, _, _, unpack_boxes = _get_cpu_build()
        lower, upper = unpack_boxes(self._boxes)
        return gpuKDTree._from_host_arrays(
            self._points,
            self._ids,
            lower,
            upper,
            self._split_axes,
            self._split_values,
        )

    def __getstate__(self) -> tuple[int, tuple[Any, ...]]:
        """Return the six box-tree arrays for pickling (same format as gpuKDTree)."""
        _, _, _, unpack_boxes = _get_cpu_build()
        lower, upper = unpack_boxes(self._boxes)
        return (
            _PICKLE_VERSION,
            (
                self._points,
                self._ids,
                lower,
                upper,
                self._split_axes,
                self._split_values,
            ),
        )

    def __setstate__(self, state: Any) -> None:
        """Restore the CPU tree from pickle state."""
        if (
            isinstance(state, tuple)
            and len(state) == 2
            and state[0] == _PICKLE_VERSION
            and isinstance(state[1], tuple)
            and len(state[1]) == 6
        ):
            arrays = state[1]
        elif isinstance(state, tuple) and len(state) == 6:
            arrays = state
        else:
            raise ValueError("unrecognized cpuKDTree pickle format")
        points, ids, lower, upper, split_axes, split_values = arrays
        points = np.ascontiguousarray(points, dtype=FLOAT)
        ids = np.ascontiguousarray(ids, dtype=INDEX)
        lower = np.ascontiguousarray(lower, dtype=FLOAT)
        upper = np.ascontiguousarray(upper, dtype=FLOAT)
        split_axes = np.ascontiguousarray(split_axes, dtype=INDEX)
        split_values = np.ascontiguousarray(split_values, dtype=FLOAT)
        _, pack_boxes, _, _ = _get_cpu_build()
        boxes = pack_boxes(lower, upper)
        self._install(points, ids, split_axes, split_values, boxes)

    def __repr__(self) -> str:
        """Return the class, size, dimension and dtype."""
        name = f"{type(self).__module__}.{type(self).__name__}"
        return f"{name}(n={self._n}, m={self._m}, dtype={self._dtype})"

    @property
    def data(self) -> FloatArray:
        """ndarray of float32, shape (n, m): cached indexed points in original order.

        Do not mutate the returned array in place.
        """
        with self._lock:
            data = self._data
        if data is None:
            if self._n == 0:
                reconstructed = np.empty((0, self._m), dtype=FLOAT)
            else:
                _, _, scatter_original_points, _ = _get_cpu_build()
                reconstructed = scatter_original_points(self._points, self._ids)
            with self._lock:
                if self._data is None:
                    self._data = reconstructed
                data = self._data
        return data

    @property
    def idx(self) -> IntArray:
        """ndarray of int32, shape (n,): the original index of every stored point."""
        return self._ids.copy()

    @property
    def size(self) -> int:
        """int: the number of indexed points."""
        return self._n

    def query(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        p: float = 2.0,
        eps: float = 0.0,
        distance_upper_bound: float = inf,
        return_sorted: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray, IntArray]:
        """Find the ``k`` nearest neighbors of every query point on CPU."""
        k = check_positive_int(k, "k")
        p = check_p(p)
        check_eps(eps)
        check_walk(walk)
        bound = check_upper_bound(distance_upper_bound, p)
        queries, _ = as_host_queries(X, self._m, flatten=True)
        query_cpu, _, _ = _get_cpu_search()
        return query_cpu(
            self._points,
            self._ids,
            self._boxes,
            self._split_axes,
            self._split_values,
            queries,
            k,
            bound,
            sort=bool(return_sorted),
        )

    def query_parallel(
        self,
        X: ArrayLike | Any,
        k: int = 1,
        p: float = 2.0,
        eps: float = 0.0,
        distance_upper_bound: float = inf,
        return_sorted: bool = True,
        walk: Walk = "auto",
    ) -> tuple[FloatArray, IntArray, IntArray]:
        """Same as :meth:`query`; runs in parallel across active Numba threads."""
        return self.query(X, k, p, eps, distance_upper_bound, return_sorted, walk)

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[False] = False,
    ) -> tuple[Rows, IntArray]: ...

    @overload
    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[True] = ...,
    ) -> tuple[Rows, Rows, IntArray]: ...

    def query_radius(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: bool = False,
    ) -> tuple[Rows, IntArray] | tuple[Rows, Rows, IntArray]:
        """Find every point within distance ``r`` of each query point on CPU."""
        order = check_radius_order(return_sorted)
        p = check_p(p)
        check_eps(eps)
        check_walk(walk)
        queries, batch_shape = as_host_queries(X, self._m, flatten=True)
        radii = as_radii(r, batch_shape, p, device=False)
        _, _, radius_rows_cpu = _get_cpu_search()
        offsets, out_ids, out_d2, counts = radius_rows_cpu(
            self._points,
            self._ids,
            self._boxes,
            self._split_axes,
            self._split_values,
            queries,
            radii,
            order=order,
            distances=bool(return_distance),
        )
        indices_rows = Rows(out_ids, offsets)
        if return_distance:
            return Rows(out_d2, offsets), indices_rows, counts
        return indices_rows, counts

    @overload
    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[False] = False,
    ) -> tuple[Rows, IntArray]: ...

    @overload
    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: Literal[True] = ...,
    ) -> tuple[Rows, Rows, IntArray]: ...

    def query_radius_parallel(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        return_sorted: RadiusSort = False,
        walk: Walk = "auto",
        return_distance: bool = False,
    ) -> tuple[Rows, IntArray] | tuple[Rows, Rows, IntArray]:
        """Same as :meth:`query_radius`; runs in parallel on active Numba threads."""
        return self.query_radius(X, r, p, eps, return_sorted, walk, return_distance)

    def query_length(
        self,
        X: ArrayLike | Any,
        r: float | ArrayLike | Any,
        p: float = 2.0,
        eps: float = 0.0,
        walk: Walk = "auto",
    ) -> IntArray:
        """Count the points within distance ``r`` of each query point on CPU."""
        p = check_p(p)
        check_eps(eps)
        check_walk(walk)
        queries, batch_shape = as_host_queries(X, self._m, flatten=True)
        radii = as_radii(r, batch_shape, p, device=False)
        _, radius_counts_cpu, _ = _get_cpu_search()
        return radius_counts_cpu(
            self._points,
            self._boxes,
            self._split_axes,
            self._split_values,
            queries,
            radii,
        )


KDTree = gpuKDTree
"""Backward-compatible alias for :class:`gpuKDTree`."""

KDTreeType = gpuKDTree
"""Alias kept for numba-kdtree compatibility and version 1 pickles."""

__all__ = ["KDTree", "KDTreeType", "cpuKDTree", "gpuKDTree"]
