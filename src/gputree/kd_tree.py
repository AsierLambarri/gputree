"""The numba-kdtree compatible tree, usable from Python and ``@njit`` code."""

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
    check_eps,
    check_p,
    check_positive_int,
    check_radius_order,
    check_upper_bound,
    is_device_array,
)

Walk = Literal["auto", "stack", "warp"]
RadiusSort = bool | Literal["index", "distance"]
FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int32]


class KDTree(TreeAdapter):
    """Exact k-d tree on an NVIDIA GPU with the interface of ``numba_kdtree.KDTree``.

    Instances can be passed to, created in and returned from ``@numba.njit``
    functions, and passed to ``@numba_cuda_mlir.cuda.jit`` kernels (see
    :mod:`gputree.cuda`).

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

    See Also
    --------
    gputree.sklearn.KDTree : The same tree with scikit-learn's interface.
    gputree.cuda : Device-resident queries and CUDA kernel device functions.

    Notes
    -----
    Every distance gputree returns is a **squared** Euclidean distance, unlike
    numba-kdtree, scipy and scikit-learn, which return distances; the inputs
    ``r`` and ``distance_upper_bound`` remain plain distances. Squared
    distances are evaluated in float32 with fused multiply-adds, which is
    what the searches compare, so results can differ from numba-kdtree's for
    points within rounding error of a radius or of a tie.

    Examples
    --------
    >>> import numpy as np
    >>> from gputree import KDTree
    >>> points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    >>> tree = KDTree(points)
    >>> distances, indices, counts = tree.query(points[:1], k=2)
    >>> indices
    array([[0, 1]], dtype=int32)
    >>> distances
    array([[0., 1.]], dtype=float32)
    """

    def __init__(self, data: ArrayLike | Any) -> None:
        """Build the tree; see the class docstring for the parameters."""
        self._engine = Engine(data)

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
            How the search walks the tree: one thread per query (``"stack"``)
            or one warp per query (``"warp"``, supporting ``k <= 64``; a
            larger ``k`` raises ``ValueError``). ``"auto"`` picks ``"stack"``
            for ``k > 64``, ``"warp"`` for small batches (``<= 4,096``
            queries) or heavy trees (``m >= 5`` or ``n >= 2**21``, except
            large ``k = 1`` batches on light-count 5D+ trees), and ``"warp"``
            for ``16 <= k <= 64`` on light trees.

        Returns
        -------
        distances : ndarray of float32, shape (queries, k)
            **Squared** distances; ``inf`` for missing neighbors.
        indices : ndarray of int32, shape (queries, k)
            Original indices; ``-1`` for missing neighbors. Equal distances
            come in tree order.
        counts : ndarray of int32, shape (queries,)
            Number of neighbors found.

        Raises
        ------
        TypeError
            If ``k`` is not an integer or ``X`` has invalid element types.
        ValueError
            If ``k < 1``, ``p != 2``, ``eps < 0``, ``distance_upper_bound`` is
            NaN, ``walk`` is invalid (or ``"warp"`` with ``k > 64``), or ``X``
            has an incompatible shape or non-finite host values.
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

        Parameters
        ----------
        X : array_like or CUDA array
            Query points, read and converted as in :meth:`query`.
        r : float or floating array_like or CUDA array
            Radius, or one radius per query. The magnitude is used for
            ``p == 2``.
        p : float, default=2.0
            Minkowski norm. Only ``p = 2`` is supported for now.
        eps : float, default=0.0
            Accepted for compatibility; the search is always exact.
        return_sorted : {False, True, "index", "distance"}, default=False
            How to order the matches of every row. ``False`` leaves the order
            unspecified, which is fastest. ``True`` and ``"index"`` sort by
            original index. ``"distance"`` sorts by squared distance, equal
            distances by original index. Sorting runs on the GPU.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree: one thread per query (``"stack"``)
            or one warp per query (``"warp"``). ``"auto"`` chooses ``"warp"``
            for heavy trees (``m >= 5`` or ``n >= 2**21``) and ``"stack"``
            otherwise.
        return_distance : bool, default=False
            Also return the squared distance of every match.

        Returns
        -------
        distances : gputree.Rows of float32
            The **squared** distances of the matches, row by row in the order
            of ``indices``. Returned first, only when ``return_distance`` is
            True.
        indices : gputree.Rows of int32
            An ``(n,)`` sequence with one 1-D array per query: the original
            indices within the radius. ``indices[i]`` is a view of one flat
            array (``indices.values``) cut at ``indices.offsets``.
        counts : ndarray of int32, shape (n,)
            The number of matches of every query.

        Raises
        ------
        TypeError
            If ``X`` or ``r`` has invalid element types (e.g., booleans,
            complex numbers, or non-floating radius arrays).
        ValueError
            If ``p != 2``, ``eps < 0``, ``return_sorted`` or ``walk`` is
            invalid, or ``X`` / ``r`` shapes are incompatible.
        OverflowError
            If the total number of matches exceeds ``2**31 - 2``.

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
        """Count the points within distance ``r`` of each query point.

        The same search as :meth:`query_radius` without listing the matches,
        which makes it several times faster.

        Parameters
        ----------
        X, r, p, eps, walk
            As in :meth:`query_radius`.

        Returns
        -------
        counts : ndarray of int32, shape (n,)
            The number of matches of every query.

        Raises
        ------
        TypeError, ValueError
            On invalid inputs, as in :meth:`query_radius`.
        """
        p = check_p(p)
        check_eps(eps)
        queries, batch_shape = as_queries(X, self._engine.m, flatten=True)
        radii = as_radii(r, batch_shape, p, device=is_device_array(queries))
        counts = self._engine.radius_counts(queries, radii, walk=walk)
        return self._host_result(counts)[0]


KDTreeType = KDTree
"""Alias kept for numba-kdtree compatibility and version 1 pickles."""

__all__ = ["KDTree", "KDTreeType"]
