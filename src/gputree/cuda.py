"""CUDA interfaces: device-resident batches and functions for user kernels.

Batched queries
    :func:`device_query` and :func:`device_query_radius` take and return CUDA
    arrays on a stream, without host synchronization where possible.

Inside ``@numba.cuda.jit`` kernels
    Pass a tree with the :data:`tree_argument` launch extension, or pass
    :func:`device_view`, and call :func:`nearest`, :func:`nearest_k`,
    :func:`radius_count` and :func:`radius_next` per thread.
    :func:`build_block` builds a tree of up to 1,024 points with one thread
    block, and :func:`build_block_into` builds one of any size in
    caller-provided scratch memory. :func:`leaf_count` and
    :func:`bucket_count` give the sizes of the arrays a :class:`DeviceView`
    of ``n`` points needs.

The device functions are also callable from ``@numba.njit`` code on host
arrays, which makes them easy to test.
"""

from math import inf

from ._box_tree import DeviceView, bucket_count, leaf_count
from ._build import build_block, build_block_into
from ._cuda_support import tree_argument
from ._device import ensure_device
from ._routing import nearest_route, radius_route
from ._traversal import nearest, nearest_k, radius_count, radius_next
from ._validation import (
    as_queries,
    as_radii,
    check_eps,
    check_p,
    check_positive_int,
    check_upper_bound,
)

__all__ = [
    "DeviceView",
    "bucket_count",
    "build_block",
    "build_block_into",
    "device_view",
    "explain",
    "leaf_count",
    "nearest",
    "nearest_k",
    "device_query",
    "device_query_radius",
    "radius_count",
    "radius_next",
    "tree_argument",
]


def device_view(tree, stream=None):
    """Return the tree's device arrays for use as one kernel argument.

    Parameters
    ----------
    tree : gputree.KDTree or gputree.sklearn.KDTree
        The tree.
    stream : optional
        The stream of the kernel that will read the view. It is ordered after
        the tree's construction. Keep the tree alive until that work finishes.

    Returns
    -------
    DeviceView
    """
    engine = tree._engine
    engine.use_stream(stream)
    return engine.view


def _device_queries(engine, X, stream):
    """Return validated queries as a device array."""
    queries, _ = as_queries(X, engine.m, engine.dtype, flatten=True)
    return ensure_device(queries, stream)


def device_query(
    tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, *, stream=None, out=None
):
    """Find the ``k`` nearest neighbors of every query and keep the results on the GPU.

    Parameters
    ----------
    tree : gputree tree
        The tree.
    X : array_like or CUDA array
        Query points with the tree's dtype, read as rows of ``m`` coordinates.
        Device coordinates must be finite; they are not checked to avoid a
        synchronization.
    k, p, eps, distance_upper_bound
        As in :meth:`gputree.KDTree.query`.
    stream : optional
        Any stream object (Numba, CuPy, PyTorch, ``cuda.core``, or one with
        ``__cuda_stream__``) or a raw handle; the legacy default stream by
        default.
    out : tuple of CUDA arrays, optional
        Caller-owned ``(distances, indices, counts)`` of shapes ``(q, k)``,
        ``(q, k)`` and ``(q,)``, with the tree's dtype, int64 and int64. They
        must be writable, C-contiguous and must not overlap the queries.

    Returns
    -------
    distances, indices, counts : numba.cuda.devicearray.DeviceNDArray
        Convert with ``cupy.asarray`` or ``torch.as_tensor`` without copying.
    """
    engine = tree._engine
    k = check_positive_int(k, "k")
    p = check_p(p)
    check_eps(eps)
    bound = check_upper_bound(distance_upper_bound, p)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    return engine.nearest(queries, k, p, bound, stream=stream, out=out)


def device_query_radius(
    tree, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None, sort=False
):
    """Find every point within ``r`` of each query and return CSR arrays on the GPU.

    Parameters
    ----------
    tree : gputree tree
        The tree.
    X : array_like or CUDA array
        Query points with the tree's dtype, read as rows of ``m`` coordinates.
    r : float or floating array_like
        Radius, or one radius per query; the magnitude is used for ``p == 2``.
    p, eps
        As in :meth:`gputree.KDTree.query_radius`.
    stream : optional
        Stream for all work.
    offsets : CUDA array of int64, shape (q + 1,), optional
        Caller-owned offsets.
    indices : CUDA array of int64, optional
        Caller-owned output. Supplying it avoids reading the result size on
        the host. If it is too small, it is left untouched; ``offsets`` stays
        valid, and ``offsets[-1] > indices.size`` signals the overflow.
    sort : bool, default=False
        Sort each row by original index. Otherwise the order within a row is
        unspecified and can change with the batch size or search route.
        Sorting reads the result size on the host.

    Returns
    -------
    offsets : numba.cuda.devicearray.DeviceNDArray of int64, shape (q + 1,)
        Matches of query ``i`` are ``indices[offsets[i]:offsets[i + 1]]``;
        ``offsets[-1]`` is the total number of matches.
    indices : numba.cuda.devicearray.DeviceNDArray of int64
        Original indices of the matches.
    """
    engine = tree._engine
    p = check_p(p)
    check_eps(eps)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    radii = as_radii(r, (len(queries),), p, device=True, stream=stream)
    return engine.radius_csr(
        queries, radii, p, sort=sort, stream=stream, offsets=offsets, indices=indices
    )


def explain(tree, operation, n_queries, *, k=1, p=2.0, on_host=False):
    """Return the search route gputree would use for a call.

    Parameters
    ----------
    tree : gputree tree
        The tree.
    operation : {"nearest", "radius"}
        The kind of query.
    n_queries : int
        Batch size.
    k : int, default=1
        Number of neighbors for ``"nearest"``.
    p : float, default=2.0
        Minkowski norm.
    on_host : bool, default=False
        Whether queries and results live on the host.

    Returns
    -------
    {"host", "warp", "thread"}
        See :func:`gputree.set_config` for what each route does.
    """
    engine = tree._engine
    if operation == "nearest":
        return nearest_route(engine.n, n_queries, engine.m, k, p, on_host=on_host)
    if operation == "radius":
        return radius_route(engine.n, n_queries, engine.m, p, on_host=on_host)
    raise ValueError(f"operation must be 'nearest' or 'radius', got {operation!r}")
