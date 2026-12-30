"""Device functions for ``numba_cuda_mlir`` CUDA kernels: one thread per query.

:func:`nearest`, :func:`nearest_k`, :func:`radius_count`, :func:`radius_fill`
and :func:`radius_next` are stubs that carry the documentation. Their
implementations are registered below as Numba overloads for the CUDA target,
built from the pieces of the batched searches in :mod:`gputree._stack_search`:

* the first four run the same stack walk with the same result objects as
  ``device_query(..., walk="stack")`` and ``device_query_length(...,
  walk="stack")``, so they return identical results at the same speed. The
  ``k`` nearest points are kept in a max-heap of the same int64 keys, spread
  over the caller's two arrays; :func:`radius_fill` writes up to the caller's
  buffer capacity in a single pass and returns the exact total match count;
* :func:`radius_next` returns one match per call, so it cannot keep a stack
  between calls. It runs the stack-free walk, which remembers only ``(node,
  previous)``, and also the row it stopped at inside a bucket.

The walks are compiled per dimension, which the type of the view carries (see
:class:`~gputree._box_tree.DeviceView`), and per coordinate type. The tree's
shape is computed from the number of points at every call.
"""

import math
from functools import cache
from typing import Any, Literal, NoReturn
from typing import overload as typing_overload

from numba_cuda_mlir import cuda, extending, types
from numba_cuda_mlir.cuda import libdevice
from numba_cuda_mlir.errors import TypingError
from numba_cuda_mlir.extending import overload
from numba_cuda_mlir.types import float32, int32, int64

from ._arithmetic import coordinate_squared_distance
from ._box_tree import bucket_depth, leaf_count, leaf_start
from ._jit import ensure_cuda_registered
from ._stack_search import (
    _closest_process,
    _count_process,
    _decode_row,
    _decode_squared,
    _encode,
    _make_heap_process,
    _make_sort_heap,
    _make_stack_free_move,
    _make_stack_traversal,
)

ensure_cuda_registered()

# Stubs -----------------------------------------------------------------------------


def _device_function(name: str) -> NoReturn:
    """Raise the error of a device function called from Python."""
    raise TypeError(
        f"gputree.cuda.{name} is a device function: call it from a "
        "numba_cuda_mlir.cuda.jit kernel"
    )


def nearest(
    view: Any, point: Any, distance_upper_bound: float = math.inf
) -> tuple[float, int]:
    """Return the nearest point to ``point`` as ``(squared distance, index)``.

    A device function for ``@numba_cuda_mlir.cuda.jit`` kernels, run by one thread. It
    uses the stack walk of :func:`gputree.cuda.device_query`, ranks candidates
    by float32 squared Euclidean distance, and returns the same result as
    ``device_query(tree, point[None], k=1, walk="stack")``.

    Parameters
    ----------
    view : gputree.cuda.DeviceView
        The tree. Its type must carry the dimension; see
        :class:`gputree.cuda.DeviceView`.
    point : array, shape (m,)
        Query coordinates: a row of a global array or a local array, of
        any real dtype. They are converted to the tree's dtype.
    distance_upper_bound : float, default=math.inf
        Return only a point strictly closer than this. The default accepts
        every point. Its magnitude is used.

    Returns
    -------
    distance : float32
        **Squared** distance to the nearest point, or ``inf`` if there is
        none.
    index : int32
        Original index of that point, or ``-1``. Equal distances are broken
        by the position in the tree, not by the original index.

    Raises
    ------
    TypeError
        If called from Python.
    numba_cuda_mlir.errors.TypingError
        At compile time, if the type of ``view`` carries no dimension.

    Examples
    --------
    >>> @cuda.jit(extensions=[gpu.tree_argument])
    ... def kernel(tree, queries, found):
    ...     i = cuda.grid(1)
    ...     if i < queries.shape[0]:
    ...         _, found[i] = gpu.nearest(tree, queries[i])
    """
    _device_function("nearest")


def nearest_k(
    view: Any,
    point: Any,
    distances: Any,
    indices: Any,
    distance_upper_bound: float = math.inf,
) -> int:
    """Find the ``k`` nearest points to ``point``, with ``k = len(distances)``.

    A device function for ``@numba_cuda_mlir.cuda.jit`` kernels, run by one thread. It
    uses the stack walk of :func:`gputree.cuda.device_query`, ranks candidates
    by float32 squared Euclidean distance, and fills the row that
    ``device_query(tree, point[None], k=k, walk="stack")`` returns. ``k`` is
    not limited: the heap of candidates lives in ``distances`` and
    ``indices``.

    Parameters
    ----------
    view : gputree.cuda.DeviceView
        The tree. Its type must carry the dimension; see
        :class:`gputree.cuda.DeviceView`.
    point : array, shape (m,)
        Query coordinates, as in :func:`nearest`.
    distances : float32 array, shape (k,)
        Output **squared** distances, sorted in ascending order. Unused slots
        hold ``inf``.
    indices : int32 array, shape (k,)
        Output original indices, in the order of ``distances``. Unused slots
        hold ``-1``. Equal distances are ordered by the position in the tree.
        Both arrays are used as scratch space, so they must not alias each
        other or ``point``; if they differ in length, ``k`` is the shorter.
    distance_upper_bound : float, default=math.inf
        Return only points strictly closer than this. Its magnitude is used.

    Returns
    -------
    int32
        Number of neighbors found.

    Raises
    ------
    TypeError
        If called from Python.
    numba_cuda_mlir.errors.TypingError
        At compile time, if the type of ``view`` carries no dimension or the
        dtypes of ``distances`` and ``indices`` are not float32 and int32.

    Notes
    -----
    For ``k = 1``, :func:`nearest` and ``nearest_k`` both break equal
    distances by smallest tree row and agree with ``device_query(..., k=1)``;
    :func:`nearest` is faster because it avoids heap bookkeeping.

    Examples
    --------
    >>> @cuda.jit(extensions=[gpu.tree_argument])
    ... def kernel(tree, queries, neighbors):
    ...     i = cuda.grid(1)
    ...     if i < queries.shape[0]:
    ...         distances = cuda.local.array(5, np.float32)
    ...         indices = cuda.local.array(5, np.int32)
    ...         gpu.nearest_k(tree, queries[i], distances, indices)
    ...         for slot in range(5):
    ...             neighbors[i, slot] = indices[slot]
    """
    _device_function("nearest_k")


def radius_count(view: Any, point: Any, r: float) -> int:
    """Return the number of points within distance ``r`` of ``point``.

    A device function for ``@numba_cuda_mlir.cuda.jit`` kernels, run by one thread. It
    uses the stack walk of :func:`gputree.cuda.device_query_length` and
    returns the same count.

    Parameters
    ----------
    view : gputree.cuda.DeviceView
        The tree. Its type must carry the dimension; see
        :class:`gputree.cuda.DeviceView`.
    point : array, shape (m,)
        Query coordinates, as in :func:`nearest`.
    r : float
        Radius. Its magnitude is used; a NaN radius matches nothing.

    Returns
    -------
    int32
        Number of points ``p`` with ``squared(p, point) <= r * r``, with the
        squared distance and the square of ``r`` in float32.

    Raises
    ------
    TypeError
        If called from Python.
    numba_cuda_mlir.errors.TypingError
        At compile time, if the type of ``view`` carries no dimension.

    Examples
    --------
    >>> @cuda.jit(extensions=[gpu.tree_argument])
    ... def kernel(tree, queries, r, counts):
    ...     i = cuda.grid(1)
    ...     if i < queries.shape[0]:
    ...         counts[i] = gpu.radius_count(tree, queries[i], r)
    """
    _device_function("radius_count")


def radius_fill(
    view: Any,
    point: Any,
    r: float,
    indices: Any,
    distances: Any = None,
) -> int:
    """Write points within distance ``r`` of ``point`` into caller buffers.

    A device function for ``@numba_cuda_mlir.cuda.jit`` kernels, run by one
    thread. It runs the stack walk of :func:`gputree.cuda.device_query_radius`
    once, writing original indices into ``indices[:min(count, cap)]`` (and
    squared float32 distances into ``distances`` when provided) in the order
    of an unsorted ``walk="stack"`` search, and always returning the **total**
    match count.

    Parameters
    ----------
    view : gputree.cuda.DeviceView
        The tree. Its type must carry the dimension; see
        :class:`gputree.cuda.DeviceView`.
    point : array, shape (m,)
        Query coordinates, as in :func:`nearest`.
    r : float
        Radius. Its magnitude is used; a NaN radius matches nothing.
    indices : writable int32 array, shape (cap,)
        Caller-owned destination buffer (local, shared, or global) for
        original point indices.
    distances : writable float32 array, shape (cap,), optional
        Optional destination buffer for **squared** Euclidean distances. When
        provided, capacity is ``min(len(indices), len(distances))``.

    Returns
    -------
    count : int32
        Total number of matches within ``r``. If ``count > cap``, the first
        ``cap`` matches were written safely without out-of-bounds access and
        ``count`` gives the exact capacity needed to retry.

    Raises
    ------
    TypeError
        If called from Python.
    numba_cuda_mlir.errors.TypingError
        At compile time, if the type of ``view`` carries no dimension or
        ``indices`` / ``distances`` are not writable 1-D int32 / float32
        arrays.

    Examples
    --------
    >>> @cuda.jit(extensions=[gpu.tree_argument])
    ... def kernel(tree, queries, r, out_idx, out_counts):
    ...     i = cuda.grid(1)
    ...     if i < queries.shape[0]:
    ...         out_counts[i] = gpu.radius_fill(tree, queries[i], r, out_idx[i])
    """
    _device_function("radius_fill")


@typing_overload
def radius_next(
    view: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: Literal[False] = False,
) -> tuple[int, int, int, int]: ...


@typing_overload
def radius_next(
    view: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: Literal[True] = ...,
) -> tuple[float, int, int, int, int]: ...


def radius_next(
    view: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: bool = False,
) -> tuple[int, int, int, int] | tuple[float, int, int, int, int]:
    """Return the next point within ``r`` of ``point`` and the walk's state.

    A device function for ``@numba_cuda_mlir.cuda.jit`` kernels, run by one thread. It
    visits the matches of :func:`radius_count` one at a time, in the order in
    which ``device_query_radius(..., walk="stack", return_sorted=False)``
    lists them (depth first, nearer child first). Start with ``node=0,
    previous=-1, row=0`` and pass the returned state back to continue; the
    search is over when the returned ``node`` is negative.

    Parameters
    ----------
    view : gputree.cuda.DeviceView
        The tree. Its type must carry the dimension; see
        :class:`gputree.cuda.DeviceView`.
    point : array, shape (m,)
        Query coordinates, as in :func:`nearest`.
    r : float
        Radius, as in :func:`radius_count`.
    node : int, default=0
        Tree node returned by the previous call (``0`` to start).
    previous : int, default=-1
        Previous tree node returned by the previous call (``-1`` to start).
    row : int, default=0
        Next row inside the current bucket (``0`` to start).
    return_distance : bool, default=False
        Compile-time constant; when True, also return the match's float32
        **squared** distance as the first tuple element.

    Returns
    -------
    distance : float32
        **Squared** distance to ``index`` (or ``inf`` when done). Returned
        first, only when ``return_distance`` is True.
    index : int32
        Original index of the next match, or ``-1`` when the search is done.
    node, previous, row : int32
        State for the next call. ``node`` is ``-1`` once the search is done.

    Raises
    ------
    TypeError
        If called from Python.
    numba_cuda_mlir.errors.TypingError
        At compile time, if the type of ``view`` carries no dimension or
        ``return_distance`` is not a compile-time constant bool.

    Notes
    -----
    The walk is stack-free, so the state is three integers. After a match,
    ``node`` is the parent of the bucket that holds it, ``previous`` the
    bucket, and ``row`` the next row to scan inside it, or 0 when the bucket
    is finished. The last call returns ``index = -1``, so a loop must skip
    that index.

    Examples
    --------
    Inside a kernel:

    >>> node, previous, row = 0, -1, 0
    >>> while node >= 0:
    ...     match, node, previous, row = gpu.radius_next(
    ...         tree, point, r, node, previous, row
    ...     )
    ...     if match >= 0:
    ...         pass  # use match
    """
    _device_function("radius_next")


# Typing ----------------------------------------------------------------------------


def _tree_type(view):
    """Return ``(dimensions, element)`` of a tree from the Numba type of its view."""
    dimensions = getattr(getattr(view, "instance_class", None), "dimensions", None)
    if dimensions is None:
        raise TypingError(
            "the type of the view must carry the tree's dimension. Pass a view "
            "made on the host (a tree argument, device_view(tree) or "
            "DeviceView(...)), or construct it in the kernel with "
            "DeviceView.for_dimensions(m), bound to a module-level name"
        )
    points = view.types[0]
    if not isinstance(points, types.Array) or points.ndim != 2:
        raise TypingError(f"view.points must be a 2-D array, not {points}")
    if points.dtype not in (types.float32, types.float64):
        raise TypingError(f"view.points must be float32 or float64, not {points}")
    return dimensions, points.dtype


def _check_point(point):
    """Raise a ``TypingError`` unless ``point`` is a 1-D array of numbers."""
    if not (
        isinstance(point, types.Array)
        and point.ndim == 1
        and isinstance(point.dtype, types.Float | types.Integer)
    ):
        raise TypingError(f"point must be a 1-D array of real numbers, not {point}")


def _check_output(array, dtype, name):
    """Raise a ``TypingError`` unless ``array`` is a writable 1-D ``dtype`` array."""
    if not (
        isinstance(array, types.Array)
        and array.ndim == 1
        and array.dtype == dtype
        and array.mutable
    ):
        raise TypingError(f"{name} must be a writable 1-D {dtype} array, not {array}")


def _const_bool(value, name):
    """Resolve a compile-time boolean flag or raise ``TypingError``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, types.Omitted) and isinstance(value.value, bool):
        return value.value
    if isinstance(value, types.BooleanLiteral):
        return bool(value.literal_value)
    raise TypingError(f"{name} must be a compile-time constant bool, not {value}")


@cuda.jit(device=True, inline=True)
def _copy_point(point, query, dimensions):
    """Copy the coordinates of ``point`` into the local array ``query``."""
    for axis in range(dimensions):
        query[axis] = point[axis]


# Implementations -------------------------------------------------------------------


@overload(nearest, typing_registry=extending.typing_registry)
def _nearest(view, point, distance_upper_bound=math.inf):
    """Compile :func:`nearest`: the stack walk around the closest-point result."""
    dimensions, element = _tree_type(view)
    _check_point(point)
    traverse = _make_stack_traversal(dimensions, element, _closest_process)

    def implementation(view, point, distance_upper_bound=math.inf):
        """Mirror ``_stack_search._closest_kernel`` for one query."""
        points, ids, lower, upper, split_axes, split_values = view
        n = ids.shape[0]
        depth = bucket_depth(n)
        query = cuda.local.array(dimensions, element)
        _copy_point(point, query, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        bound = float32(distance_upper_bound)
        values[0] = bound * bound
        rows[0] = int32(-1)
        traverse(
            query,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            2 * leaf_count(n),
            1 << depth,
            depth,
            values[0],
            values,
            rows,
            keys,
            ids,
        )
        found = rows[0] >= 0
        squared = values[0] if found else float32(math.inf)
        index = int32(ids[rows[0]]) if found else int32(-1)
        return squared, index

    return implementation


@cuda.jit(device=True, inline=True)
def _load_pair(keys, slot):
    """Return the key of heap slot ``slot``, held by the pair ``(distances, rows)``."""
    distances, rows = keys
    return _encode(distances[slot], rows[slot])


@cuda.jit(device=True, inline=True)
def _store_pair(keys, slot, key):
    """Write ``key`` to heap slot ``slot`` of the pair ``(distances, rows)``."""
    distances, rows = keys
    distances[slot] = _decode_squared(key)
    rows[slot] = _decode_row(key)


_pair_heap_process = _make_heap_process(_load_pair, _store_pair)
_sort_pair_heap = _make_sort_heap(_load_pair, _store_pair)


@overload(nearest_k, typing_registry=extending.typing_registry)
def _nearest_k(view, point, distances, indices, distance_upper_bound=math.inf):
    """Compile :func:`nearest_k`: the stack walk around a heap in two arrays."""
    dimensions, element = _tree_type(view)
    _check_point(point)
    _check_output(distances, types.float32, "distances")
    _check_output(indices, types.int32, "indices")
    traverse = _make_stack_traversal(dimensions, element, _pair_heap_process)

    def implementation(view, point, distances, indices, distance_upper_bound=math.inf):
        """Mirror ``_stack_search._k_nearest_kernel`` for one query."""
        points, ids, lower, upper, split_axes, split_values = view
        k = min(distances.shape[0], indices.shape[0])
        if k == 0:
            return int32(0)
        n = ids.shape[0]
        depth = bucket_depth(n)
        query = cuda.local.array(dimensions, element)
        _copy_point(point, query, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        # Until the walk ends, ``indices`` hold rows of the tree; -1 is empty.
        heap = (distances, indices)
        limit = float32(distance_upper_bound)
        cutoff = limit * limit
        if not (cutoff > float32(0.0)):
            for rank in range(k):
                distances[rank] = float32(math.inf)
                indices[rank] = int32(-1)
            return int32(0)
        empty = _encode(cutoff, int32(-1))
        for slot in range(k):
            _store_pair(heap, slot, empty)
        values[0] = cutoff
        rows[1] = k
        traverse(
            query,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            2 * leaf_count(n),
            1 << depth,
            depth,
            cutoff,
            values,
            rows,
            heap,
            ids,
        )
        _sort_pair_heap(heap, k)
        # Read the entries out in order; points at a finite bound do not count.
        infinite = abs(distance_upper_bound) == math.inf
        found = 0
        for slot in range(k):
            key = _load_pair(heap, slot)
            row = _decode_row(key)
            squared = _decode_squared(key)
            if row >= 0 and (squared < cutoff or infinite):
                distances[found] = squared
                indices[found] = ids[row]
                found += 1
        for rank in range(found, k):
            distances[rank] = math.inf
            indices[rank] = -1
        return int32(found)

    return implementation


@overload(radius_count, typing_registry=extending.typing_registry)
def _radius_count(view, point, r):
    """Compile :func:`radius_count`: the stack walk around the count result."""
    dimensions, element = _tree_type(view)
    _check_point(point)
    traverse = _make_stack_traversal(dimensions, element, _count_process)

    def implementation(view, point, r):
        """Mirror ``_stack_search._count_kernel`` for one query."""
        points, ids, lower, upper, split_axes, split_values = view
        n = ids.shape[0]
        depth = bucket_depth(n)
        query = cuda.local.array(dimensions, element)
        _copy_point(point, query, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        radius = float32(r)
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        rows[0] = int32(0)
        traverse(
            query,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            2 * leaf_count(n),
            1 << depth,
            depth,
            values[1],
            values,
            rows,
            keys,
            ids,
        )
        return rows[0]

    return implementation


@cuda.jit(device=True, inline=True)
def _bounded_fill_process(values, rows, keys, output, ids, row, squared):
    """Write up to ``rows[1]`` matches into ``output`` and count all matches."""
    if squared <= values[0]:
        pos = rows[0]
        if pos < rows[1]:
            output[pos] = ids[row]
        rows[0] = pos + int32(1)
    return values[1]


@cuda.jit(device=True, inline=True)
def _bounded_fill_distance_process(values, rows, keys, output, ids, row, squared):
    """Write up to ``rows[1]`` matches and squared distances and count all."""
    if squared <= values[0]:
        pos = rows[0]
        if pos < rows[1]:
            indices, distances = output
            indices[pos] = ids[row]
            distances[pos] = squared
        rows[0] = pos + int32(1)
    return values[1]


@cache
def _make_radius_fill_runner(dimensions, element, with_distances):
    """Return the device runner for :func:`radius_fill`."""
    process = (
        _bounded_fill_distance_process if with_distances else _bounded_fill_process
    )
    traverse = _make_stack_traversal(dimensions, element, process)

    @cuda.jit(device=True, inline=True)
    def run(view, point, r, cap, output):
        """Walk the tree, write up to ``cap`` matches, and return total count."""
        points, ids, lower, upper, split_axes, split_values = view
        n = ids.shape[0]
        radius = float32(r)
        if n == 0 or math.isnan(radius):
            return int32(0)
        depth = bucket_depth(n)
        query = cuda.local.array(dimensions, element)
        _copy_point(point, query, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        rows[0] = int32(0)
        rows[1] = int32(cap)
        traverse(
            query,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            2 * leaf_count(n),
            1 << depth,
            depth,
            values[1],
            values,
            rows,
            keys,
            output,
        )
        return rows[0]

    return run


@overload(radius_fill, typing_registry=extending.typing_registry)
def _radius_fill(view, point, r, indices, distances=None):
    """Compile :func:`radius_fill`: single-pass stack walk into caller buffers."""
    dimensions, element = _tree_type(view)
    _check_point(point)
    _check_output(indices, types.int32, "indices")
    has_distances = not (
        distances is None
        or isinstance(distances, types.NoneType)
        or (isinstance(distances, types.Omitted) and distances.value is None)
    )
    if has_distances:
        _check_output(distances, types.float32, "distances")
        run = _make_radius_fill_runner(dimensions, element, True)

        def impl_dist(view, point, r, indices, distances=None):
            """Fill ``indices`` and ``distances`` up to capacity."""
            cap = min(indices.shape[0], distances.shape[0])
            return run(view, point, r, cap, (indices, distances))

        return impl_dist

    run = _make_radius_fill_runner(dimensions, element, False)

    def impl_nodist(view, point, r, indices, distances=None):
        """Fill ``indices`` up to capacity."""
        return run(view, point, r, indices.shape[0], indices)

    return impl_nodist


@cache
def _make_radius_next_step(dimensions, element):
    """Return the stack-free step yielding ``(d2, index, node, previous, row)``."""
    move = _make_stack_free_move(dimensions)

    @cuda.jit(device=True, inline=True)
    def step(view, point, r, node, previous, row):
        """Walk on from ``(node, previous, row)`` to the next match."""
        points, ids, lower, upper, split_axes, split_values = view
        n = ids.shape[0]
        if n == 0 or node < 0:
            return float32(math.inf), int32(-1), int32(-1), int32(-1), int32(0)
        depth = bucket_depth(n)
        buckets = 1 << depth
        boxed = 2 * leaf_count(n)
        query = cuda.local.array(dimensions, element)
        _copy_point(point, query, dimensions)
        radius = float32(r)
        if math.isnan(radius):
            return float32(math.inf), int32(-1), int32(-1), int32(-1), int32(0)
        squared_radius = radius * radius
        cull = libdevice.nextafterf(squared_radius, float32(math.inf))
        # ``at`` is the node the walk is at, ``came_from`` where it came from.
        # ``current`` and ``stop`` bound the rows of the bucket being scanned.
        at = int32(node)
        came_from = int32(previous)
        current = int32(row)
        stop = int32(0)
        if at == 0 and came_from == -1:
            at = int32(1)
            came_from = int32(0)
        elif current > 0:
            stop = int32(leaf_start(came_from - buckets + 1, n, depth))
        remaining = int64(buckets) * 6 + 2
        while remaining > 0:
            remaining -= 1
            while current < stop:
                candidate = current
                current += int32(1)
                squared = float32(
                    coordinate_squared_distance(points, candidate, query, dimensions)
                )
                if squared <= squared_radius:
                    resume = int32(current) if current < stop else int32(0)
                    return (
                        squared,
                        int32(ids[candidate]),
                        int32(at),
                        int32(came_from),
                        resume,
                    )
            if at == 0:
                return float32(math.inf), int32(-1), int32(-1), int32(-1), int32(0)
            if at >= buckets:
                bucket = at - buckets
                current = int32(leaf_start(bucket, n, depth))
                stop = int32(leaf_start(bucket + 1, n, depth))
                came_from = at
                at = at >> int32(1)
            else:
                following = move(
                    query,
                    lower,
                    upper,
                    split_axes,
                    split_values,
                    boxed,
                    at,
                    came_from,
                    cull,
                )
                came_from = at
                at = following
        return float32(math.inf), int32(-1), int32(-1), int32(-1), int32(0)

    return step


@overload(radius_next, prefer_literal=True, typing_registry=extending.typing_registry)
def _radius_next(
    view,
    point,
    r,
    node=0,
    previous=-1,
    row=0,
    return_distance=False,
):
    """Compile :func:`radius_next`: the stack-free walk, resumable inside a bucket."""
    dimensions, element = _tree_type(view)
    _check_point(point)
    ret_dist = _const_bool(return_distance, "return_distance")
    step = _make_radius_next_step(dimensions, element)
    if ret_dist:

        def impl_dist(
            view, point, r, node=0, previous=-1, row=0, return_distance=False
        ):
            """Return ``(squared_distance, index, node, previous, row)``."""
            return step(view, point, r, node, previous, row)

        return impl_dist

    def impl_nodist(view, point, r, node=0, previous=-1, row=0, return_distance=False):
        """Return ``(index, node, previous, row)``."""
        _, idx, at, came_from, resume = step(view, point, r, node, previous, row)
        return idx, at, came_from, resume

    return impl_nodist


__all__ = ["nearest", "nearest_k", "radius_count", "radius_fill", "radius_next"]
