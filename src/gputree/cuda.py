"""CUDA interfaces: device-resident batches and functions for user kernels.

Batched queries
    :func:`device_query`, :func:`device_query_radius` and
    :func:`device_query_length` take and return CUDA arrays on a stream,
    without host synchronization where possible.

Inside ``@numba.cuda.jit`` kernels
    Pass a tree with the :data:`tree_argument` launch extension, or pass
    :func:`device_view`, and call :func:`nearest`, :func:`nearest_k`,
    :func:`radius_count` and :func:`radius_next` per thread. They run the
    walks of the batched searches, in float32 with int32 indices and counts,
    so they return exactly what :func:`device_query` and
    :func:`device_query_length` return with ``walk="stack"``. They exist only
    for CUDA kernels; ``@njit`` code uses :class:`gputree.KDTree`.
    The type of a :class:`DeviceView` carries the tree's dimension, which the
    functions are compiled for: views from :func:`device_view`,
    :data:`tree_argument` or built on the host have it, and kernels construct
    views with ``DeviceView.for_dimensions(m)``.
    :func:`build_block` builds a tree of up to 1,024 points with one thread
    block, and :func:`build_block_into` builds one of any size in
    caller-provided scratch memory. :func:`leaf_count` and
    :func:`bucket_count` give the sizes of the arrays a :class:`DeviceView`
    of ``n`` points needs.
"""

from math import inf

from ._box_tree import DeviceView, bucket_count, leaf_count
from ._build import build_block, build_block_into
from ._cuda_support import tree_argument
from ._device import ensure_device
from ._device_functions import nearest, nearest_k, radius_count, radius_next
from ._validation import (
    as_queries,
    as_radii,
    check_eps,
    check_p,
    check_positive_int,
    check_radius_order,
    check_upper_bound,
)

__all__ = [
    "DeviceView",
    "bucket_count",
    "build_block",
    "build_block_into",
    "device_view",
    "leaf_count",
    "nearest",
    "nearest_k",
    "device_query",
    "device_query_length",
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
    queries, _ = as_queries(X, engine.m, flatten=True)
    return ensure_device(queries, stream)


def device_query(
    tree,
    X,
    k=1,
    p=2.0,
    eps=0.0,
    distance_upper_bound=inf,
    *,
    stream=None,
    out=None,
    return_sorted=True,
    walk="auto",
):
    """Find the ``k`` nearest neighbors of every query and keep the results on the GPU.

    Parameters
    ----------
    tree : gputree tree
        The tree.
    X : array_like or CUDA array
        Query points, read as rows of ``m`` coordinates and converted to
        float32. Device coordinates must be finite; they are not checked to
        avoid a synchronization.
    k, p, eps, distance_upper_bound
        As in :meth:`gputree.KDTree.query`.
    stream : optional
        Any stream object (Numba, CuPy, PyTorch, ``cuda.core``, or one with
        ``__cuda_stream__``) or a raw handle; the legacy default stream by
        default.
    out : tuple of CUDA arrays, optional
        Caller-owned ``(distances, indices, counts)`` of shapes ``(q, k)``,
        ``(q, k)`` and ``(q,)``, of float32, int32 and int32. They
        must be writable, C-contiguous and must not overlap the queries.
    return_sorted : bool, default=True
        Sort every row by distance, nearest first, as in
        :meth:`gputree.KDTree.query`. Otherwise the neighbors of a row come
        in an unspecified order, which is slightly faster.
    walk : {"auto", "stack", "warp"}, default="auto"
        As in :meth:`gputree.KDTree.query`.

    Returns
    -------
    distances, indices, counts : numba.cuda.devicearray.DeviceNDArray
        As in :meth:`gputree.KDTree.query`: **squared** distances, original
        indices and the number found. Convert with ``cupy.asarray`` or
        ``torch.as_tensor`` without copying.
    """
    engine = tree._engine
    k = check_positive_int(k, "k")
    p = check_p(p)
    check_eps(eps)
    bound = check_upper_bound(distance_upper_bound, p)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    return engine.nearest(
        queries, k, bound, sort=return_sorted, walk=walk, stream=stream, out=out
    )


def device_query_radius(
    tree,
    X,
    r,
    p=2.0,
    eps=0.0,
    *,
    stream=None,
    offsets=None,
    indices=None,
    return_sorted=False,
    walk="auto",
    return_distance=False,
    distances=None,
):
    """Find every point within ``r`` of each query and return CSR arrays on the GPU.

    Parameters
    ----------
    tree : gputree tree
        The tree.
    X : array_like or CUDA array
        Query points, read as rows of ``m`` coordinates and converted to
        float32.
    r : float or floating array_like
        Radius, or one radius per query; the magnitude is used for ``p == 2``.
    p, eps
        As in :meth:`gputree.KDTree.query_radius`.
    stream : optional
        Stream for all work.
    offsets : CUDA array of int32, shape (q + 1,), optional
        Caller-owned offsets.
    indices : CUDA array of int32, optional
        Caller-owned output. Supplying it avoids reading the result size on
        the host. If it is too small, it is left untouched; ``offsets`` stays
        valid, and ``offsets[-1] > indices.size`` signals the overflow.
    return_sorted : {False, True, "index", "distance"}, default=False
        The order of the matches of every row, as in
        :meth:`gputree.KDTree.query_radius`: unspecified (``False``), by
        original index (``True`` or ``"index"``) or by squared distance, then
        index (``"distance"``). Sorting runs on the GPU, does not wait for it
        and needs a temporary int64 buffer of the size of the indices.
    walk : {"auto", "stack", "warp"}, default="auto"
        As in :meth:`gputree.KDTree.query_radius`.
    return_distance : bool, default=False
        Also return the squared distance of every match.
    distances : CUDA array of float32, optional
        Caller-owned output for the distances, with the shape of
        ``indices``; requires ``return_distance`` and ``indices``. It is left
        untouched together with ``indices`` when they are too small.

    Returns
    -------
    distances : numba.cuda.devicearray.DeviceNDArray of float32
        The **squared** distance of every match, in the order of
        ``indices``. Returned first, only when ``return_distance``.
    indices : numba.cuda.devicearray.DeviceNDArray of int32
        Original indices of the matches, query after query.
    counts : numba.cuda.devicearray.DeviceNDArray of int32, shape (q,)
        The number of matches of every query.
    offsets : numba.cuda.devicearray.DeviceNDArray of int32, shape (q + 1,)
        Matches of query ``i`` are ``indices[offsets[i]:offsets[i + 1]]``;
        ``offsets[-1]`` is the total number of matches.

    See Also
    --------
    device_query_length : Only the counts, without listing the matches.
    """
    order = check_radius_order(return_sorted)
    if distances is not None and not (return_distance and indices is not None):
        raise ValueError("a distances buffer needs return_distance and indices")
    engine = tree._engine
    p = check_p(p)
    check_eps(eps)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    radii = as_radii(r, (len(queries),), p, device=True, stream=stream)
    offsets, indices, counts, distances = engine.radius_csr(
        queries,
        radii,
        order=order,
        walk=walk,
        stream=stream,
        offsets=offsets,
        indices=indices,
        distances=distances,
        with_distances=bool(return_distance),
    )
    if return_distance:
        return distances, indices, counts, offsets
    return indices, counts, offsets


def device_query_length(tree, X, r, p=2.0, eps=0.0, *, stream=None, walk="auto"):
    """Count the points within ``r`` of each query and keep the counts on the GPU.

    The same search as :func:`device_query_radius` without listing the
    matches, which makes it several times faster.

    Parameters
    ----------
    tree, X, r, p, eps, stream, walk
        As in :func:`device_query_radius`.

    Returns
    -------
    counts : numba.cuda.devicearray.DeviceNDArray of int32, shape (q,)
        The number of matches of every query.
    """
    engine = tree._engine
    p = check_p(p)
    check_eps(eps)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    radii = as_radii(r, (len(queries),), p, device=True, stream=stream)
    return engine.radius_counts(queries, radii, walk=walk, stream=stream)
