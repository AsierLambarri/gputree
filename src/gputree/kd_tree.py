"""The numba-kdtree compatible tree, usable from Python and ``@njit`` code."""

from math import inf

import numpy as np

from ._adapter import TreeAdapter
from ._config import get_config
from ._device import as_host
from ._engine import Engine
from ._routing import HOST_TREE_LIMIT
from ._thread_search import counts_to_list
from ._validation import (
    as_queries,
    as_radii,
    check_eps,
    check_p,
    check_positive_int,
    check_upper_bound,
    is_device_array,
)


class KDTree(TreeAdapter):
    """Exact k-d tree on an NVIDIA GPU with the interface of ``numba_kdtree.KDTree``.

    Instances can be passed to, created in and returned from ``@numba.njit``
    functions, and passed to ``@numba.cuda.jit`` kernels (see
    :mod:`gputree.cuda`).

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite float32 or float64 coordinates. The tree keeps
        this dtype everywhere; other dtypes raise ``TypeError``.
    leafsize : int, default=10
        Accepted for compatibility. The GPU layout uses fixed leaves of 32 to
        63 points regardless of this value.
    compact, balanced : bool, default=False
        Accepted for compatibility; they change nothing. Every node splits
        its widest axis at the median, equal coordinates are broken by
        original index, and search boxes are always tight.
    root_bbox : array_like, shape (2, m), optional
        A box that must enclose the data, reported by :attr:`root_bbox`.

    See Also
    --------
    gputree.sklearn.KDTree : The same tree with scikit-learn's interface.

    Notes
    -----
    Results are exact: distances are evaluated in float64 and equal distances
    are ordered by original index. numba-kdtree evaluates float32 trees in
    float32, so the two can disagree for points within rounding error of a
    radius or of a tie.

    Examples
    --------
    >>> import numpy as np
    >>> from gputree import KDTree
    >>> points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    >>> tree = KDTree(points)
    >>> distances, indices, counts = tree.query(points[:1], k=2)
    >>> indices
    array([[0, 1]])
    """

    def __init__(
        self, data, leafsize=10, compact=False, balanced=False, root_bbox=None
    ):
        """Build the tree; see the class docstring for the parameters."""
        self._engine = Engine(
            data,
            leafsize=leafsize,
            compact=compact,
            balanced=balanced,
            root_bbox=root_bbox,
        )

    @property
    def data(self):
        """ndarray, shape (n, m): the indexed points in their original order."""
        return self._engine.data

    @property
    def idx(self):
        """ndarray of int64, shape (n,): the original index of every stored point."""
        return self._engine.host_arrays()[1].copy()

    @property
    def size(self):
        """int: the number of indexed points."""
        return self._engine.n

    @property
    def leafsize(self):
        """int: the ``leafsize`` given at construction."""
        return self._engine.leafsize

    @property
    def root_bbox(self):
        """ndarray, shape (2, m): the bounding box given or computed at construction."""
        return self._engine.bbox.copy()

    def query(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf):
        """Find the ``k`` nearest neighbors of every query point.

        Parameters
        ----------
        X : array_like or CUDA array
            Query points with the tree's dtype. Any array whose size is a
            multiple of ``m`` is read as rows of ``m`` coordinates.
        k : int, default=1
            Number of neighbors.
        p : float, default=2.0
            Minkowski norm, ``1 <= p <= inf``.
        eps : float, default=0.0
            Accepted for compatibility; the search is always exact.
        distance_upper_bound : float, default=inf
            Return only neighbors strictly closer than this.

        Returns
        -------
        distances : ndarray, shape (queries, k)
            Sorted distances in the tree's dtype; ``inf`` for missing neighbors.
        indices : ndarray of int64, shape (queries, k)
            Original indices; ``-1`` for missing neighbors. Equal distances are
            ordered by index.
        counts : ndarray of int64, shape (queries,)
            Number of neighbors found.
        """
        k = check_positive_int(k, "k")
        p = check_p(p)
        check_eps(eps)
        bound = check_upper_bound(distance_upper_bound, p)
        queries, _ = as_queries(X, self._engine.m, self._engine.dtype, flatten=True)
        return self._host_result(*self._engine.nearest(queries, k, p, bound))

    def query_parallel(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf):
        """Same as :meth:`query`; every query runs in parallel."""
        return self.query(X, k, p, eps, distance_upper_bound)

    def query_radius(
        self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False
    ):
        """Find every point within distance ``r`` of each query point.

        Parameters
        ----------
        X : array_like or CUDA array
            Query points with the tree's dtype, read as in :meth:`query`.
        r : float or array_like
            Radius, or one radius per query. The magnitude is used for
            ``p == 2``.
        p : float, default=2.0
            Minkowski norm, ``1 <= p <= inf``.
        eps : float, default=0.0
            Accepted for compatibility; the search is always exact.
        return_sorted : bool, default=False
            Sort every row by original index. Otherwise the order within a
            row is unspecified and can change with the batch size, because
            different batch sizes may use different search routes.
        return_length : bool, default=False
            Return only the number of matches.

        Returns
        -------
        numba.typed.List of ndarray of int64
            The original indices within the radius of every query, or a
            one-element array with their number if ``return_length``.
        """
        p = check_p(p)
        check_eps(eps)
        queries, batch_shape = as_queries(
            X, self._engine.m, self._engine.dtype, flatten=True
        )
        radii = as_radii(r, batch_shape, p, device=is_device_array(queries))
        if return_length:
            counts = as_host(self._engine.radius_counts(queries, radii, p))
            return counts_to_list(counts)
        return self._engine.radius_rows(queries, radii, p, sort=return_sorted)

    def query_radius_parallel(
        self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False
    ):
        """Same as :meth:`query_radius`; every query runs in parallel."""
        return self.query_radius(X, r, p, eps, return_sorted, return_length)

    def _njit_arrays(self):
        """Return what ``@njit`` code needs to search on the CPU without the GIL.

        The tree arrays are only included for small trees while the host
        fallback is enabled; otherwise they are empty and compiled callers
        always use the GPU.
        """
        engine = self._engine
        config = get_config()
        if (
            engine.n
            and engine.n <= HOST_TREE_LIMIT
            and config["host_fallback"]
            and config["route"] in ("auto", "host")
        ):
            points, ids, lower, upper, split_axes, split_values = engine.host_arrays()
        else:
            points = np.empty((0, engine.m), dtype=engine.dtype)
            ids = np.empty(0, dtype=np.int64)
            lower = upper = np.empty((engine.m, 0), dtype=engine.dtype)
            split_axes = np.empty(0, dtype=np.int32)
            split_values = np.empty(0, dtype=engine.dtype)
        return (
            engine.n,
            engine.m,
            np.ascontiguousarray(points),
            ids,
            np.ascontiguousarray(lower),
            np.ascontiguousarray(upper),
            split_axes,
            split_values,
        )


KDTreeType = KDTree
"""Alias kept for numba-kdtree compatibility and version 1 pickles."""
