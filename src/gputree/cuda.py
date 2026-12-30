"""CUDA interfaces: device-resident batches and functions for user kernels.

Batched queries
    :func:`device_query`, :func:`device_query_radius` and
    :func:`device_query_length` take and return CUDA arrays on a stream,
    without host synchronization where possible.

Inside ``@numba_cuda_mlir.cuda.jit`` kernels
    Pass a tree with the :data:`tree_argument` launch extension, or pass
    :func:`device_view`, and call :func:`nearest`, :func:`nearest_k`,
    :func:`radius_count`, :func:`radius_fill` and :func:`radius_next` per
    thread. They run the walks of the batched searches, in float32 with int32
    indices and counts, so they return exactly what :func:`device_query` and
    :func:`device_query_length` return with ``walk="stack"``. They exist only
    for CUDA kernels; ``@njit`` code uses :class:`gputree.KDTree` or
    :mod:`gputree.cpu`.
    The type of a :class:`DeviceView` carries the tree's dimension, which the
    functions are compiled for: views from :func:`device_view`,
    :data:`tree_argument` or built on the host have it, and kernels construct
    views with ``DeviceView.for_dimensions(m)``.
    :func:`build_block` builds a tree of up to 1,024 points with one thread
    block, and :func:`build_block_into` builds one of any size in
    caller-provided scratch memory. :func:`leaf_count`, :func:`bucket_count`,
    :func:`leaf_depth`, :func:`bucket_depth`, :func:`leaf_start` and
    :func:`node_rows` describe the implicit balanced box-tree layout of a
    :class:`DeviceView` of ``n`` points.
"""

from math import inf
from typing import TYPE_CHECKING, Any, Literal, overload

from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from ._build import build_block, build_block_into
    from ._cuda_support import tree_argument
    from ._device_functions import (
        nearest,
        nearest_k,
        radius_count,
        radius_fill,
        radius_next,
    )

from ._adapter import TreeAdapter
from ._box_tree import (
    DeviceView,
    bucket_count,
    bucket_depth,
    leaf_count,
    leaf_depth,
    leaf_start,
    node_rows,
)
from ._device import (
    ensure_device,
    set_default_pool_release_threshold,
    trim_default_pool,
)
from ._engine import Engine
from ._jit import ensure_cuda_registered
from ._validation import (
    as_queries,
    as_radii,
    check_eps,
    check_p,
    check_positive_int,
    check_radius_order,
    check_upper_bound,
)

Walk = Literal["auto", "stack", "warp"]
RadiusSort = bool | Literal["index", "distance"]

_KERNEL_EXPORTS = frozenset(
    {
        "build_block",
        "build_block_into",
        "nearest",
        "nearest_k",
        "radius_count",
        "radius_fill",
        "radius_next",
        "tree_argument",
    }
)

__all__ = [
    "DeviceView",
    "bucket_count",
    "bucket_depth",
    "build_block",
    "build_block_into",
    "device_query",
    "device_query_length",
    "device_query_radius",
    "device_view",
    "leaf_count",
    "leaf_depth",
    "leaf_start",
    "nearest",
    "nearest_k",
    "node_rows",
    "radius_count",
    "radius_fill",
    "radius_next",
    "set_pool_release_threshold",
    "tree_argument",
    "trim_pool",
]


def __getattr__(name: str) -> Any:
    """Lazily load custom ``@cuda.jit`` kernel helpers and register overloads."""
    if name not in _KERNEL_EXPORTS:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    ensure_cuda_registered()
    if name in ("build_block", "build_block_into"):
        from . import _build

        value = getattr(_build, name)
    elif name == "tree_argument":
        from ._cuda_support import tree_argument

        value = tree_argument
    else:
        from . import _device_functions

        value = getattr(_device_functions, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazily exported kernel symbols in ``dir(gputree.cuda)``."""
    return sorted(set(globals()) | set(__all__))


def _engine_of(tree: TreeAdapter) -> Engine:
    """Return the :class:`~gputree._engine.Engine` of a public GPU tree."""
    if not isinstance(tree, TreeAdapter):
        hint = (
            "; call tree.to_gpu() first" if type(tree).__name__ == "cpuKDTree" else ""
        )
        raise TypeError(
            f"expected a gputree.gpuKDTree or gputree.sklearn.gpuKDTree, "
            f"got {type(tree).__name__}{hint}"
        )
    return tree._engine


def device_view(tree: TreeAdapter, stream: Any = None) -> DeviceView:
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
    gputree.cuda.DeviceView

    Raises
    ------
    TypeError
        If ``tree`` is not a :class:`gputree.KDTree` or
        :class:`gputree.sklearn.KDTree`.
    """
    engine = _engine_of(tree)
    ensure_cuda_registered()
    engine.use_stream(stream)
    return engine.view


def _device_queries(engine: Engine, X: ArrayLike | Any, stream: Any) -> Any:
    """Return validated queries as a device array and retain any host source."""
    queries, _ = as_queries(X, engine.m, flatten=True, stream=stream)
    device_queries = ensure_device(queries, stream)
    if device_queries is not queries:
        engine.retain(stream, queries)
    return device_queries


def device_query(
    tree: TreeAdapter,
    X: ArrayLike | Any,
    k: int = 1,
    p: float = 2.0,
    eps: float = 0.0,
    distance_upper_bound: float = inf,
    *,
    stream: Any = None,
    out: tuple[Any, Any, Any] | None = None,
    return_sorted: bool = True,
    walk: Walk = "auto",
) -> tuple[Any, Any, Any]:
    """Find the ``k`` nearest neighbors of every query and keep results on the GPU.

    Parameters
    ----------
    tree : gputree.KDTree or gputree.sklearn.KDTree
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
        ``(q, k)`` and ``(q,)``, of float32, int32 and int32. They must be
        writable, C-contiguous, and must not overlap ``X`` or each other.
    return_sorted : bool, default=True
        Sort every row by squared distance (equal distances stay in tree
        order), as in :meth:`gputree.KDTree.query`. Otherwise the neighbors of
        a row come in an unspecified order, which is slightly faster.
    walk : {"auto", "stack", "warp"}, default="auto"
        As in :meth:`gputree.KDTree.query` (``"warp"`` supports ``k <= 64``).

    Returns
    -------
    distances, indices, counts : numba_cuda_mlir.cuda.DeviceNDArray
        As in :meth:`gputree.KDTree.query`: **squared** distances, original
        indices and the number found. Convert with ``cupy.asarray`` or
        ``torch.as_tensor`` without copying.

    Raises
    ------
    TypeError
        If ``tree`` is not a gputree tree, ``k`` is not an integer, or ``out``
        elements are not CUDA arrays.
    ValueError
        If ``k < 1``, ``p != 2``, ``eps < 0``, ``distance_upper_bound`` is
        NaN, ``walk`` is invalid (or ``"warp"`` with ``k > 64``), or ``out``
        has wrong length, shape, dtype, contiguity, writability or overlaps.

    Notes
    -----
    Work runs asynchronously on ``stream`` without synchronizing the host.
    """
    engine = _engine_of(tree)
    k = check_positive_int(k, "k")
    p = check_p(p)
    check_eps(eps)
    bound = check_upper_bound(distance_upper_bound, p)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    return engine.nearest(
        queries, k, bound, sort=bool(return_sorted), walk=walk, stream=stream, out=out
    )


@overload
def device_query_radius(
    tree: TreeAdapter,
    X: ArrayLike | Any,
    r: float | ArrayLike | Any,
    p: float = 2.0,
    eps: float = 0.0,
    *,
    stream: Any = None,
    offsets: Any = None,
    indices: Any = None,
    counts: Any = None,
    return_sorted: RadiusSort = False,
    walk: Walk = "auto",
    return_distance: Literal[False] = False,
    distances: None = None,
) -> tuple[Any, Any, Any]: ...


@overload
def device_query_radius(
    tree: TreeAdapter,
    X: ArrayLike | Any,
    r: float | ArrayLike | Any,
    p: float = 2.0,
    eps: float = 0.0,
    *,
    stream: Any = None,
    offsets: Any = None,
    indices: Any = None,
    counts: Any = None,
    return_sorted: RadiusSort = False,
    walk: Walk = "auto",
    return_distance: Literal[True] = ...,
    distances: Any = None,
) -> tuple[Any, Any, Any, Any]: ...


def device_query_radius(
    tree: TreeAdapter,
    X: ArrayLike | Any,
    r: float | ArrayLike | Any,
    p: float = 2.0,
    eps: float = 0.0,
    *,
    stream: Any = None,
    offsets: Any = None,
    indices: Any = None,
    counts: Any = None,
    return_sorted: RadiusSort = False,
    walk: Walk = "auto",
    return_distance: bool = False,
    distances: Any = None,
) -> tuple[Any, Any, Any] | tuple[Any, Any, Any, Any]:
    """Find every point within ``r`` of each query and return CSR arrays on the GPU.

    Parameters
    ----------
    tree : gputree.KDTree or gputree.sklearn.KDTree
        The tree.
    X : array_like or CUDA array
        Query points, read as rows of ``m`` coordinates and converted to
        float32.
    r : float or floating array_like or CUDA array
        Radius, or one radius per query; the magnitude is used for ``p == 2``.
    p, eps
        As in :meth:`gputree.KDTree.query_radius`.
    stream : optional
        Stream for all work.
    offsets : CUDA array of int64, shape (q + 1,), optional
        Caller-owned offsets (writable, C-contiguous, disjoint from other
        inputs and outputs).
    indices : CUDA array of int32, optional
        Caller-owned output. Supplying it avoids reading the result size on
        the host. If it is too small, it is left untouched; ``offsets`` stays
        valid, and ``offsets[-1] > indices.size`` signals the overflow.
    counts : CUDA array of int32, shape (q,), optional
        Caller-owned per-query match counts buffer (writable, C-contiguous,
        disjoint from other inputs and outputs). Supplying ``offsets``,
        ``indices`` and ``counts`` (plus ``distances`` when requested) runs
        tiled searches with zero device allocations and zero host syncs.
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
    distances : numba_cuda_mlir.cuda.DeviceNDArray of float32
        The **squared** distance of every match, in the order of
        ``indices``. Returned first, only when ``return_distance`` is True.
    indices : numba_cuda_mlir.cuda.DeviceNDArray of int32
        Original indices of the matches, query after query.
    counts : numba_cuda_mlir.cuda.DeviceNDArray of int32, shape (q,)
        The number of matches of every query.
    offsets : numba_cuda_mlir.cuda.DeviceNDArray of int64, shape (q + 1,)
        Matches of query ``i`` are ``indices[offsets[i]:offsets[i + 1]]``;
        ``offsets[-1]`` is the total number of matches.

    Raises
    ------
    TypeError
        If ``tree`` is not a gputree tree, ``X`` / ``r`` have invalid element
        types, or caller buffers are not CUDA arrays.
    ValueError
        If ``p != 2``, ``eps < 0``, ``return_sorted`` or ``walk`` is invalid,
        ``distances`` is supplied without ``return_distance`` and ``indices``,
        or buffer shapes/dtypes/overlaps are invalid.
    OverflowError
        If the total number of matches exceeds ``2**63 - 2`` (checked when
        allocating ``indices``).

    Notes
    -----
    Fully asynchronous on ``stream`` when ``indices`` is provided; otherwise
    synchronizes ``stream`` once to read the total match count and allocate
    the output arrays.

    See Also
    --------
    device_query_length : Only the counts, without listing the matches.
    """
    order = check_radius_order(return_sorted)
    if distances is not None and not (return_distance and indices is not None):
        raise ValueError("a distances buffer needs return_distance and indices")
    engine = _engine_of(tree)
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
        counts=counts,
        with_distances=bool(return_distance),
    )
    if return_distance:
        return distances, indices, counts, offsets
    return indices, counts, offsets


def device_query_length(
    tree: TreeAdapter,
    X: ArrayLike | Any,
    r: float | ArrayLike | Any,
    p: float = 2.0,
    eps: float = 0.0,
    *,
    stream: Any = None,
    out: Any = None,
    walk: Walk = "auto",
) -> Any:
    """Count the points within ``r`` of each query and keep the counts on the GPU.

    The same search as :func:`device_query_radius` without listing the
    matches, which makes it several times faster.

    Parameters
    ----------
    tree, X, r, p, eps, stream, walk
        As in :func:`device_query_radius`.
    out : CUDA array of int32, shape (q,), optional
        Caller-owned output buffer (writable, C-contiguous, disjoint from
        ``X`` and ``r``) to write counts in place without allocating.

    Returns
    -------
    counts : numba_cuda_mlir.cuda.DeviceNDArray of int32, shape (q,)
        The number of matches of every query.

    Raises
    ------
    TypeError, ValueError
        On invalid inputs, as in :func:`device_query_radius`.

    Notes
    -----
    Work runs asynchronously on ``stream`` without synchronizing the host.
    """
    engine = _engine_of(tree)
    p = check_p(p)
    check_eps(eps)
    stream = engine.use_stream(stream)
    queries = _device_queries(engine, X, stream)
    radii = as_radii(r, (len(queries),), p, device=True, stream=stream)
    return engine.radius_counts(queries, radii, walk=walk, stream=stream, out=out)


def trim_pool(min_bytes_to_keep: int = 0, *, device: int | None = None) -> None:
    """Release retired unused VRAM from the CUDA default memory pool.

    Non-blocking: never synchronizes streams, never frees live or in-flight
    stream-ordered allocations, and leaves custom ``cuda.core`` memory
    resources untouched. Call at the end of a pipeline or before handing the
    GPU to another library to return idle pooled slabs to the OS.

    Parameters
    ----------
    min_bytes_to_keep : int, default=0
        Minimum idle bytes to retain in the default pool.
    device : int, optional
        CUDA device ordinal; defaults to the current device.

    Raises
    ------
    TypeError
        If ``min_bytes_to_keep`` or ``device`` is not an integer.
    ValueError
        If ``min_bytes_to_keep`` or ``device`` is negative.

    Notes
    -----
    Stream-ordered frees only become eligible for trimming once their stream
    retires. Synchronize the relevant stream(s) after dropping device arrays
    before calling ``trim_pool`` to guarantee immediate reclamation.
    """
    trim_default_pool(device_id=device, min_bytes_to_keep=min_bytes_to_keep)


def set_pool_release_threshold(threshold: int, *, device: int | None = None) -> None:
    """Set ``CU_MEMPOOL_ATTR_RELEASE_THRESHOLD`` on the CUDA default pool.

    Controls how much idle pooled VRAM CUDA retains across stream
    synchronizations before returning excess slabs to the OS. By default
    gputree caps an unmodified ``UINT64_MAX`` threshold to
    ``max(256 MiB, total_vram // 8)`` on first context use; calling this
    function overrides that policy for the chosen device.

    Parameters
    ----------
    threshold : int
        Byte threshold (``0`` releases all idle slabs on every sync).
    device : int, optional
        CUDA device ordinal; defaults to the current device.

    Raises
    ------
    TypeError
        If ``threshold`` or ``device`` is not an integer.
    ValueError
        If ``threshold`` or ``device`` is negative or exceeds ``uint64``.
    RuntimeError
        If the CUDA driver rejects the attribute update.
    """
    set_default_pool_release_threshold(threshold, device_id=device)
