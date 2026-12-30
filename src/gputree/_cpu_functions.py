"""Zero-allocation per-query CPU primitives for ``@numba.njit`` functions.

:func:`nearest`, :func:`nearest_k`, :func:`radius_count`, :func:`radius_fill`
and :func:`radius_next` mirror the device functions in :mod:`gputree.cuda`,
operating directly on :class:`gputree.cpuKDTree` inside ``@numba.njit`` and
``@numba.njit(parallel=True)`` ``prange`` loops with **zero NRT heap
allocations per query** and full cross-process ``@njit(cache=True)`` support.
"""

import math
from collections import namedtuple
from typing import Any, Literal, NoReturn
from typing import overload as typing_overload

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.core.errors import TypingError
from numba.core.imputils import impl_ret_borrowed, impl_ret_untracked
from numba.extending import intrinsic, overload

from ._adapter import TreeAdapter
from ._arithmetic import fused_multiply_add_in_type
from ._box_tree import (
    bucket_count,
    bucket_depth,
    leaf_count,
    leaf_depth,
    leaf_start,
    node_level,
    node_rows,
)
from ._jit import ensure_cpu_registered
from ._numba_support import CPUKDTreeNumbaType
from .kd_tree import cpuKDTree

ensure_cpu_registered()

_STACK_DEPTH = 64

HostView = namedtuple(
    "HostView",
    "points indices boxes split_axes split_values",
)
HostView.__doc__ = """Read-only host arrays of a CPU box tree.

Mirrors :class:`~gputree.cuda.DeviceView` with zero-copy views into a
:class:`~gputree.cpuKDTree`'s internal arrays. Safe to inspect from Python or
pass directly into ``@numba.njit(nogil=True)`` and
``@numba.njit(parallel=True)`` kernels (enforced read-only at runtime in NumPy
and at compile time in Numba).

Attributes
----------
points : read-only float32 ndarray of shape (n, m)
    Point coordinates packed in tree/leaf order.
indices : read-only int32 ndarray of shape (n,)
    Original input index of every packed row.
boxes : read-only float32 ndarray of shape (2 * leaf_count(n), 2, m)
    Tight per-node bounding boxes numbered from 1: ``boxes[node, 0, ax]`` is
    the lower corner and ``boxes[node, 1, ax]`` is the upper corner. Node
    ``v`` at level ``l`` covers the packed rows ``node_rows(v, l, leaf_depth(n), n)``.
split_axes : read-only int32 ndarray of shape (bucket_count(n),)
    Split axis of every inner node ``1 <= v < bucket_count(n)``.
split_values : read-only float32 ndarray of shape (bucket_count(n),)
    Split coordinate of every inner node ``1 <= v < bucket_count(n)``.

Notes
-----
Keep the owning :class:`~gputree.cpuKDTree` alive (or hold references to the
view arrays) while reading. Use :func:`leaf_count`, :func:`bucket_count`,
:func:`leaf_depth`, :func:`bucket_depth`, :func:`leaf_start`, and
:func:`node_rows` to map tree nodes and leaves to packed row slices.
"""


def _readonly_view(array: np.ndarray) -> np.ndarray:
    """Return a zero-copy read-only NumPy view of ``array``."""
    view = array.view()
    view.flags.writeable = False
    return view


def host_view(tree: Any) -> HostView:
    """Return zero-copy read-only host arrays of a CPU box tree.

    Mirrors :func:`gputree.cuda.device_view` for :class:`gputree.cpuKDTree` and
    :class:`gputree.sklearn.cpuKDTree`. Callable both from Python and directly
    inside ``@numba.njit`` / ``@numba.njit(nogil=True)`` functions.

    Parameters
    ----------
    tree : gputree.cpuKDTree or gputree.sklearn.cpuKDTree
        The CPU tree.

    Returns
    -------
    gputree.cpu.HostView
        Named tuple ``(points, indices, boxes, split_axes, split_values)`` of
        zero-copy read-only arrays sharing the tree's buffers.

    Raises
    ------
    TypeError
        If ``tree`` is not a :class:`gputree.cpuKDTree` or
        :class:`gputree.sklearn.cpuKDTree`.

    Examples
    --------
    >>> view = gputree.cpu.host_view(tree)
    >>> root_lower = view.boxes[1, 0]
    >>> root_upper = view.boxes[1, 1]
    """
    if isinstance(tree, cpuKDTree):
        target = tree
    else:
        inner = getattr(tree, "_tree", None)
        if isinstance(inner, cpuKDTree):
            target = inner
        else:
            hint = "; call tree.to_cpu() first" if isinstance(tree, TreeAdapter) else ""
            msg = (
                f"expected a gputree.cpuKDTree or gputree.sklearn.cpuKDTree, "
                f"got {type(tree).__name__}{hint}"
            )
            raise TypeError(msg)
    return HostView(
        _readonly_view(target._points),
        _readonly_view(target._ids),
        _readonly_view(target._boxes),
        _readonly_view(target._split_axes),
        _readonly_view(target._split_values),
    )


# Stubs (documentation + clear Python-call error) -----------------------------------


def _njit_function(name: str) -> NoReturn:
    """Raise the error of an ``@njit``-only primitive called from Python."""
    raise TypeError(
        f"gputree.cpu.{name} is a Numba @njit function: call it from inside "
        "a @numba.njit function"
    )


def nearest(
    tree: Any, point: Any, distance_upper_bound: float = math.inf
) -> tuple[float, int]:
    """Return the nearest point to ``point`` as ``(squared_distance, index)``.

    Zero-allocation primitive for ``@numba.njit`` (and ``prange``) loops,
    mirroring :func:`gputree.cuda.nearest`. Evaluates float32 squared Euclidean
    distances and matches ``tree.query(point[None], k=1)`` bit for bit.

    Parameters
    ----------
    tree : gputree.cpuKDTree
        The CPU k-d tree.
    point : 1-D array of shape (m,)
        Query coordinates of any real dtype (converted to float32).
    distance_upper_bound : float, default=math.inf
        Return only a point strictly closer than this. Its magnitude is used.

    Returns
    -------
    distance : float32
        **Squared** distance to the nearest point, or ``inf`` if none found.
    index : int32
        Original index of that point, or ``-1``. Equal distances are broken by
        smallest tree row, matching :meth:`gputree.cpuKDTree.query`.

    Raises
    ------
    TypeError
        If called from Python instead of ``@numba.njit``.
    numba.core.errors.TypingError
        At compile time if ``tree`` is not a :class:`~gputree.cpuKDTree` or
        ``point`` is not a 1-D real array.

    Examples
    --------
    >>> @njit(parallel=True)
    ... def find_nearest(tree, queries, out_idx):
    ...     for i in prange(queries.shape[0]):
    ...         _, out_idx[i] = gputree.cpu.nearest(tree, queries[i])
    """
    _njit_function("nearest")


def nearest_k(
    tree: Any,
    point: Any,
    distances: Any,
    indices: Any,
    distance_upper_bound: float = math.inf,
) -> int:
    """Find the ``k`` nearest points to ``point`` into caller-owned arrays.

    Zero-allocation primitive for ``@numba.njit`` (and ``prange``) loops,
    mirroring :func:`gputree.cuda.nearest_k`. Uses ``distances`` and
    ``indices`` directly as the candidate max-heap (supporting any ``k`` with
    zero heap allocations) and sorts the results in ascending squared distance.

    Parameters
    ----------
    tree : gputree.cpuKDTree
        The CPU k-d tree.
    point : 1-D array of shape (m,)
        Query coordinates of any real dtype.
    distances : writable float32 array of shape (k,)
        Output **squared** distances, sorted ascending. Unused slots hold
        ``inf``.
    indices : writable int32 array of shape (k,)
        Output original indices matching ``distances``. Unused slots hold
        ``-1``. Must not alias ``distances`` or ``point``; if lengths differ,
        ``k = min(len(distances), len(indices))``.
    distance_upper_bound : float, default=math.inf
        Return only points strictly closer than this. Its magnitude is used.

    Returns
    -------
    found : int32
        Number of neighbors found.

    Raises
    ------
    TypeError
        If called from Python instead of ``@numba.njit``.
    numba.core.errors.TypingError
        At compile time if argument types or dtypes are invalid.
    """
    _njit_function("nearest_k")


def radius_count(tree: Any, point: Any, r: float) -> int:
    """Return the number of points within distance ``r`` of ``point``.

    Zero-allocation primitive for ``@numba.njit`` (and ``prange``) loops,
    mirroring :func:`gputree.cuda.radius_count`.

    Parameters
    ----------
    tree : gputree.cpuKDTree
        The CPU k-d tree.
    point : 1-D array of shape (m,)
        Query coordinates of any real dtype.
    r : float
        Radius. Its magnitude is used; a NaN radius matches nothing.

    Returns
    -------
    count : int32
        Number of points ``p`` with ``squared(p, point) <= float32(r) ** 2``.

    Raises
    ------
    TypeError
        If called from Python instead of ``@numba.njit``.
    """
    _njit_function("radius_count")


def radius_fill(
    tree: Any,
    point: Any,
    r: float,
    indices: Any,
    distances: Any = None,
) -> int:
    """Write points within distance ``r`` of ``point`` into caller buffers.

    Zero-allocation single-pass primitive for ``@numba.njit`` (and ``prange``)
    loops (e.g., flat arena caches or pre-allocated per-thread scratch). Walks
    the tree once, writing original indices into ``indices[:min(count, cap)]``
    (and squared float32 distances into ``distances`` when provided) and always
    returning the **total** match count.

    Parameters
    ----------
    tree : gputree.cpuKDTree
        The CPU k-d tree.
    point : 1-D array of shape (m,)
        Query coordinates of any real dtype.
    r : float
        Radius. Its magnitude is used; a NaN radius matches nothing.
    indices : writable int32 array of shape (cap,)
        Caller-owned destination buffer for original point indices.
    distances : writable float32 array of shape (cap,), optional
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
        If called from Python instead of ``@numba.njit``.
    """
    _njit_function("radius_fill")


@typing_overload
def radius_next(
    tree: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: Literal[False] = False,
) -> tuple[int, int, int, int]: ...


@typing_overload
def radius_next(
    tree: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: Literal[True] = ...,
) -> tuple[float, int, int, int, int]: ...


def radius_next(
    tree: Any,
    point: Any,
    r: float,
    node: int = 0,
    previous: int = -1,
    row: int = 0,
    return_distance: bool = False,
) -> tuple[int, int, int, int] | tuple[float, int, int, int, int]:
    """Stream the next point within ``r`` of ``point`` using 3-int state.

    Zero-allocation, stack-free streaming iterator for ``@numba.njit`` (and
    ``prange``) loops, mirroring :func:`gputree.cuda.radius_next`. Enables
    ``O(1)``-memory streaming consumers (e.g., union-find, force accumulation,
    kernel density estimation) without materializing CSR arrays.

    Start with ``node=0, previous=-1, row=0`` and feed the returned state back
    until ``node < 0``.

    Parameters
    ----------
    tree : gputree.cpuKDTree
        The CPU k-d tree.
    point : 1-D array of shape (m,)
        Query coordinates of any real dtype.
    r : float
        Radius. Its magnitude is used; a NaN radius matches nothing.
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
        State for the next call; ``node`` is ``-1`` once done.

    Raises
    ------
    TypeError
        If called from Python instead of ``@numba.njit``.

    Examples
    --------
    >>> @njit
    ... def sum_neighbors(tree, point, r):
    ...     acc = 0
    ...     node, prev, row = 0, -1, 0
    ...     while node >= 0:
    ...         idx, node, prev, row = gputree.cpu.radius_next(
    ...             tree, point, r, node, prev, row
    ...         )
    ...         if idx >= 0:
    ...             acc += idx
    ...     return acc
    """
    _njit_function("radius_next")


# Zero-allocation LLVM stack-alloca intrinsics --------------------------------------


def _emit_untracked_copy(context, builder, arr_ty, val):
    """Return an LLVM array descriptor copying ``val`` with null ``meminfo``."""
    src = context.make_array(arr_ty)(context, builder, value=val)
    dst = context.make_array(arr_ty)(context, builder)
    dst.meminfo = cgutils.get_null_value(dst.meminfo.type)
    dst.parent = cgutils.get_null_value(dst.parent.type)
    dst.nitems = src.nitems
    dst.itemsize = src.itemsize
    dst.data = src.data
    dst.shape = src.shape
    dst.strides = src.strides
    return dst._getvalue()


def _emit_stack_array(context, builder, arr_ty, elem_ir):
    """Return a non-owning ``_STACK_DEPTH`` array backed by an entry-block alloca."""
    i64 = ir.IntType(64)
    with builder.goto_entry_block():
        buf = builder.alloca(ir.ArrayType(elem_ir, _STACK_DEPTH))
    ary = context.make_array(arr_ty)(context, builder)
    ary.meminfo = cgutils.get_null_value(ary.meminfo.type)
    ary.parent = cgutils.get_null_value(ary.parent.type)
    ary.nitems = ir.Constant(i64, _STACK_DEPTH)
    ary.itemsize = ir.Constant(i64, 4)
    ary.data = builder.bitcast(buf, elem_ir.as_pointer())
    ary.shape = cgutils.pack_array(builder, [ir.Constant(i64, _STACK_DEPTH)])
    ary.strides = cgutils.pack_array(builder, [ir.Constant(i64, 4)])
    return impl_ret_untracked(context, builder, arr_ty, ary._getvalue())


@intrinsic
def _borrow_array(typingctx, arr):
    """Return a non-owning view of ``arr`` with null ``meminfo`` (0 refcounts)."""
    if not isinstance(arr, types.Array):
        return None
    sig = arr(arr)

    def codegen(context, builder, signature, args):
        src_ty = signature.args[0]
        return impl_ret_untracked(
            context,
            builder,
            src_ty,
            _emit_untracked_copy(context, builder, src_ty, args[0]),
        )

    return sig, codegen


@intrinsic
def _borrow_tree(typingctx, tree):
    """Extract the 5 tree arrays with null ``meminfo`` (0 atomic refcounts)."""
    if not isinstance(tree, CPUKDTreeNumbaType):
        return None
    arr_tys = (
        types.Array(types.float32, 2, "C"),
        types.Array(types.int32, 1, "C"),
        types.Array(types.float32, 3, "C"),
        types.Array(types.int32, 1, "C"),
        types.Array(types.float32, 1, "C"),
    )
    ret_ty = types.Tuple(arr_tys)
    sig = ret_ty(tree)

    def codegen(context, builder, signature, args):
        proxy = cgutils.create_struct_proxy(tree)(context, builder, value=args[0])
        raw_fields = (
            proxy.points,
            proxy.ids,
            proxy.boxes,
            proxy.split_axes,
            proxy.split_values,
        )
        borrowed = [
            _emit_untracked_copy(context, builder, ty, val)
            for ty, val in zip(arr_tys, raw_fields, strict=True)
        ]
        tup = context.make_tuple(builder, ret_ty, borrowed)
        return impl_ret_untracked(context, builder, ret_ty, tup)

    return sig, codegen


@intrinsic
def _null_f32_1d(typingctx):
    """Return an empty non-owning 1-D float32 view (zero stack, zero heap)."""
    arr_ty = types.Array(types.float32, 1, "C")
    sig = arr_ty()

    def codegen(context, builder, signature, args):
        i64 = ir.IntType(64)
        ary = context.make_array(arr_ty)(context, builder)
        ary.meminfo = cgutils.get_null_value(ary.meminfo.type)
        ary.parent = cgutils.get_null_value(ary.parent.type)
        ary.nitems = ir.Constant(i64, 0)
        ary.itemsize = ir.Constant(i64, 4)
        ary.data = cgutils.get_null_value(ary.data.type)
        ary.shape = cgutils.pack_array(builder, [ir.Constant(i64, 0)])
        ary.strides = cgutils.pack_array(builder, [ir.Constant(i64, 4)])
        return impl_ret_untracked(context, builder, arr_ty, ary._getvalue())

    return sig, codegen


@intrinsic
def _stack_i32_64(typingctx):
    """Return a non-owning 64-element int32 array backed by stack ``alloca``."""
    arr_ty = types.Array(types.int32, 1, "C")

    def codegen(context, builder, signature, args):
        return _emit_stack_array(context, builder, arr_ty, ir.IntType(32))

    return arr_ty(), codegen


@intrinsic
def _stack_f32_64(typingctx):
    """Return a non-owning 64-element float32 array backed by stack ``alloca``."""
    arr_ty = types.Array(types.float32, 1, "C")

    def codegen(context, builder, signature, args):
        return _emit_stack_array(context, builder, arr_ty, ir.FloatType())

    return arr_ty(), codegen


# Internal @njit helpers (no cache=True per Rule CPU-1; zero heap allocations) ------


@njit
def _raise_dim_mismatch():
    """Raise ValueError out-of-line so inlined primitives keep ``prange`` parallel."""
    raise ValueError("point length does not match tree dimension")


@njit(inline="always")
def _pt_d2(points, row, point, m):
    """Float32 FMA squared Euclidean distance from ``points[row]`` to ``point``."""
    z0 = np.float32(0.0)
    if m == 3:
        d0 = np.float32(point[0]) - points[row, 0]
        d1 = np.float32(point[1]) - points[row, 1]
        d2 = np.float32(point[2]) - points[row, 2]
        acc = fused_multiply_add_in_type(d0, d0, z0)
        acc = fused_multiply_add_in_type(d1, d1, acc)
        return fused_multiply_add_in_type(d2, d2, acc)
    if m == 2:
        d0 = np.float32(point[0]) - points[row, 0]
        d1 = np.float32(point[1]) - points[row, 1]
        acc = fused_multiply_add_in_type(d0, d0, z0)
        return fused_multiply_add_in_type(d1, d1, acc)
    acc = z0
    for ax in range(m):
        diff = np.float32(point[ax]) - points[row, ax]
        acc = fused_multiply_add_in_type(diff, diff, acc)
    return acc


@njit(inline="always")
def _box_min_d2_pt(boxes, node, point, m):
    """Float32 FMA squared min distance from 1-D ``point`` to ``boxes[node]``."""
    z0 = np.float32(0.0)
    if m == 3:
        q0 = np.float32(point[0])
        lo0 = boxes[node, 0, 0]
        hi0 = boxes[node, 1, 0]
        d0 = lo0 - q0 if q0 < lo0 else (q0 - hi0 if q0 > hi0 else z0)
        q1 = np.float32(point[1])
        lo1 = boxes[node, 0, 1]
        hi1 = boxes[node, 1, 1]
        d1 = lo1 - q1 if q1 < lo1 else (q1 - hi1 if q1 > hi1 else z0)
        q2 = np.float32(point[2])
        lo2 = boxes[node, 0, 2]
        hi2 = boxes[node, 1, 2]
        d2 = lo2 - q2 if q2 < lo2 else (q2 - hi2 if q2 > hi2 else z0)
        acc = fused_multiply_add_in_type(d0, d0, z0)
        acc = fused_multiply_add_in_type(d1, d1, acc)
        return fused_multiply_add_in_type(d2, d2, acc)
    if m == 2:
        q0 = np.float32(point[0])
        lo0 = boxes[node, 0, 0]
        hi0 = boxes[node, 1, 0]
        d0 = lo0 - q0 if q0 < lo0 else (q0 - hi0 if q0 > hi0 else z0)
        q1 = np.float32(point[1])
        lo1 = boxes[node, 0, 1]
        hi1 = boxes[node, 1, 1]
        d1 = lo1 - q1 if q1 < lo1 else (q1 - hi1 if q1 > hi1 else z0)
        acc = fused_multiply_add_in_type(d0, d0, z0)
        return fused_multiply_add_in_type(d1, d1, acc)
    acc = z0
    for ax in range(m):
        qv = np.float32(point[ax])
        lo = boxes[node, 0, ax]
        hi = boxes[node, 1, ax]
        diff = lo - qv if qv < lo else (qv - hi if qv > hi else z0)
        acc = fused_multiply_add_in_type(diff, diff, acc)
    return acc


@njit(inline="always")
def _box_minmax_d2_pt(boxes, node, point, m):
    """Return ``(min_d2, max_d2)`` from 1-D ``point`` to ``boxes[node]`` (FMA)."""
    z0 = np.float32(0.0)
    if m == 3:
        q0 = np.float32(point[0])
        lo0 = boxes[node, 0, 0]
        hi0 = boxes[node, 1, 0]
        mn0 = lo0 - q0 if q0 < lo0 else (q0 - hi0 if q0 > hi0 else z0)
        a0 = abs(q0 - lo0)
        b0 = abs(hi0 - q0)
        mx0 = a0 if a0 > b0 else b0
        q1 = np.float32(point[1])
        lo1 = boxes[node, 0, 1]
        hi1 = boxes[node, 1, 1]
        mn1 = lo1 - q1 if q1 < lo1 else (q1 - hi1 if q1 > hi1 else z0)
        a1 = abs(q1 - lo1)
        b1 = abs(hi1 - q1)
        mx1 = a1 if a1 > b1 else b1
        q2 = np.float32(point[2])
        lo2 = boxes[node, 0, 2]
        hi2 = boxes[node, 1, 2]
        mn2 = lo2 - q2 if q2 < lo2 else (q2 - hi2 if q2 > hi2 else z0)
        a2 = abs(q2 - lo2)
        b2 = abs(hi2 - q2)
        mx2 = a2 if a2 > b2 else b2
        mn = fused_multiply_add_in_type(mn0, mn0, z0)
        mn = fused_multiply_add_in_type(mn1, mn1, mn)
        mn = fused_multiply_add_in_type(mn2, mn2, mn)
        mx = fused_multiply_add_in_type(mx0, mx0, z0)
        mx = fused_multiply_add_in_type(mx1, mx1, mx)
        mx = fused_multiply_add_in_type(mx2, mx2, mx)
        return mn, mx
    mn = z0
    mx = z0
    for ax in range(m):
        qv = np.float32(point[ax])
        lo = boxes[node, 0, ax]
        hi = boxes[node, 1, ax]
        d_mn = lo - qv if qv < lo else (qv - hi if qv > hi else z0)
        a = abs(qv - lo)
        b = abs(hi - qv)
        d_mx = a if a > b else b
        mn = fused_multiply_add_in_type(d_mn, d_mn, mn)
        mx = fused_multiply_add_in_type(d_mx, d_mx, mx)
    return mn, mx


@njit(inline="always")
def _emit_subtree_fill(
    points, ids, point, m, s0, s1, count, cap, out_ids, out_d2, write_d2
):
    """Append every point in ``[s0, s1)`` to ``radius_fill`` outputs."""
    span = np.int32(s1 - s0)
    avail = cap - count
    if avail > 0:
        take = span if span < avail else avail
        if write_d2:
            for k in range(take):
                row = s0 + k
                out_ids[count + k] = ids[row]
                out_d2[count + k] = _pt_d2(points, row, point, m)
        else:
            for k in range(take):
                out_ids[count + k] = ids[s0 + k]
    return count + span


@njit(inline="always")
def _has_nan(point, m):
    """Return True if any coordinate of ``point[:m]`` is NaN."""
    for ax in range(m):  # noqa: SIM110 — Numba @njit has no generator expressions
        if math.isnan(point[ax]):
            return True
    return False


@njit(inline="always")
def _heap_better(d_a, r_a, d_b, r_b):
    """Return True if candidate ``(d_a, r_a)`` ranks strictly closer than ``b``."""
    if d_a < d_b:
        return True
    if d_a == d_b:
        # Empty slots use row == -1, which always loses to any real row >= 0.
        if r_b < 0:
            return r_a >= 0
        if r_a < 0:
            return False
        return r_a < r_b
    return False


@njit(inline="always")
def _heap_sift_down(distances, indices, size, start):
    """Restore max-heap property on ``(distances, indices)`` of length ``size``."""
    pos = start
    d_val = distances[pos]
    r_val = indices[pos]
    left = (pos << 1) + 1
    while left < size:
        worst = left
        right = left + 1
        if right < size and _heap_better(
            distances[left], indices[left], distances[right], indices[right]
        ):
            worst = right
        if not _heap_better(d_val, r_val, distances[worst], indices[worst]):
            break
        distances[pos] = distances[worst]
        indices[pos] = indices[worst]
        pos = worst
        left = (pos << 1) + 1
    distances[pos] = d_val
    indices[pos] = r_val


@njit(inline="always")
def _stack_free_move_cpu(boxes, sa, sv, boxed, node, previous, point, m, r2):
    """Return the next node in the stack-free walk from ``node`` via ``previous``."""
    parent = node >> np.int32(1)
    coordinate = np.float32(point[sa[node]])
    split = sv[node]
    close = node << np.int32(1)
    if not (coordinate < split):
        close += np.int32(1)
    far = close ^ np.int32(1)
    if previous == close:
        offset = coordinate - split
        return far if offset * offset <= r2 else parent
    if previous == far or (node < boxed and _box_min_d2_pt(boxes, node, point, m) > r2):
        return parent
    return close


@njit
def _nearest_impl(points, ids, boxes, sa, sv, point, bound):
    """Zero-allocation exact 1-NN search for a single 1-D query ``point``."""
    points = _borrow_array(points)
    ids = _borrow_array(ids)
    boxes = _borrow_array(boxes)
    sa = _borrow_array(sa)
    sv = _borrow_array(sv)
    point = _borrow_array(point)
    n = points.shape[0]
    m = points.shape[1]
    if point.shape[0] != m:
        _raise_dim_mismatch()
    inf32 = np.float32(math.inf)
    if n == 0 or math.isnan(bound) or _has_nan(point, m):
        return inf32, np.int32(-1)
    lim = np.float32(abs(bound))
    infinite = math.isinf(bound)
    cutoff = lim * lim
    if not infinite and not (cutoff > np.float32(0.0)):
        return inf32, np.int32(-1)
    ld = leaf_depth(n)
    bd = bucket_depth(n)
    boxed = np.int32(2 << ld)
    buckets = np.int32(1 << bd)

    best_d2 = cutoff
    best_row = np.int32(-1)
    sn = _stack_i32_64()
    sd = _stack_f32_64()
    sn[0] = np.int32(1)
    sd[0] = np.float32(0.0)
    top = 1
    while top > 0:
        top -= 1
        if sd[top] > best_d2 or (not infinite and sd[top] == best_d2 and best_row < 0):
            continue
        node = sn[top]
        while node < buckets:
            ax = sa[node]
            qv = np.float32(point[ax])
            sv_n = sv[node]
            left = node << np.int32(1)
            if qv < sv_n:
                near, far = left, left + np.int32(1)
            else:
                near, far = left + np.int32(1), left
            if far < boxed:
                fd = _box_min_d2_pt(boxes, far, point, m)
                nd = _box_min_d2_pt(boxes, near, point, m)
            else:
                diff = qv - sv_n
                fd = diff * diff
                nd = np.float32(0.0)
            if fd <= best_d2 and (fd < cutoff or infinite):
                sn[top] = far
                sd[top] = fd
                top += 1
            if near < boxed and (nd > best_d2 or (not infinite and nd >= cutoff)):
                node = np.int32(-1)
                break
            node = near
        if node < buckets:
            continue
        b = np.int64(node - buckets)
        s0 = leaf_start(b, n, bd)
        s1 = leaf_start(b + np.int64(1), n, bd)
        for row in range(s0, s1):
            d2 = _pt_d2(points, row, point, m)
            if not infinite and d2 >= cutoff:
                continue
            r32 = np.int32(row)
            if d2 < best_d2 or (d2 == best_d2 and (best_row < 0 or r32 < best_row)):
                best_d2 = d2
                best_row = r32
    if best_row < 0:
        return inf32, np.int32(-1)
    return best_d2, ids[best_row]


@njit
def _nearest_k_impl(points, ids, boxes, sa, sv, point, distances, indices, bound):
    """Zero-allocation exact k-NN search using caller arrays as the max-heap."""
    points = _borrow_array(points)
    ids = _borrow_array(ids)
    boxes = _borrow_array(boxes)
    sa = _borrow_array(sa)
    sv = _borrow_array(sv)
    point = _borrow_array(point)
    distances = _borrow_array(distances)
    indices = _borrow_array(indices)
    n = points.shape[0]
    m = points.shape[1]
    if point.shape[0] != m:
        _raise_dim_mismatch()
    k = distances.shape[0]
    if indices.shape[0] < k:
        k = indices.shape[0]
    if k == 0:
        return np.int32(0)
    inf32 = np.float32(math.inf)
    if n == 0 or math.isnan(bound) or _has_nan(point, m):
        for i in range(k):
            distances[i] = inf32
            indices[i] = np.int32(-1)
        return np.int32(0)
    lim = np.float32(abs(bound))
    infinite = math.isinf(bound)
    cutoff = lim * lim
    if not infinite and not (cutoff > np.float32(0.0)):
        for i in range(k):
            distances[i] = inf32
            indices[i] = np.int32(-1)
        return np.int32(0)
    for i in range(k):
        distances[i] = cutoff
        indices[i] = np.int32(-1)

    ld = leaf_depth(n)
    bd = bucket_depth(n)
    boxed = np.int32(2 << ld)
    buckets = np.int32(1 << bd)

    sn = _stack_i32_64()
    sd = _stack_f32_64()
    sn[0] = np.int32(1)
    sd[0] = np.float32(0.0)
    top = 1
    while top > 0:
        top -= 1
        cull = distances[0]
        if sd[top] > cull:
            continue
        node = sn[top]
        while node < buckets:
            ax = sa[node]
            qv = np.float32(point[ax])
            sv_n = sv[node]
            left = node << np.int32(1)
            if qv < sv_n:
                near, far = left, left + np.int32(1)
            else:
                near, far = left + np.int32(1), left
            if far < boxed:
                fd = _box_min_d2_pt(boxes, far, point, m)
                nd = _box_min_d2_pt(boxes, near, point, m)
            else:
                diff = qv - sv_n
                fd = diff * diff
                nd = np.float32(0.0)
            if fd <= cull:
                sn[top] = far
                sd[top] = fd
                top += 1
            if nd <= cull:
                node = near
            else:
                node = np.int32(-1)
                break
        if node < buckets:
            continue
        b = np.int64(node - buckets)
        s0 = leaf_start(b, n, bd)
        s1 = leaf_start(b + np.int64(1), n, bd)
        for row in range(s0, s1):
            d2 = _pt_d2(points, row, point, m)
            r32 = np.int32(row)
            if _heap_better(d2, r32, distances[0], indices[0]) and (
                d2 < cutoff or infinite
            ):
                distances[0] = d2
                indices[0] = r32
                _heap_sift_down(distances, indices, k, 0)

    # In-place heapsort of the max-heap into ascending (distance, tree_row) order.
    for end in range(k - 1, 0, -1):
        d_top = distances[0]
        r_top = indices[0]
        distances[0] = distances[end]
        indices[0] = indices[end]
        distances[end] = d_top
        indices[end] = r_top
        _heap_sift_down(distances, indices, end, 0)

    found = np.int32(0)
    for slot in range(k):
        row = indices[slot]
        d2 = distances[slot]
        if row >= 0 and (d2 < cutoff or infinite):
            distances[found] = d2
            indices[found] = ids[row]
            found += np.int32(1)
    for slot in range(found, k):
        distances[slot] = inf32
        indices[slot] = np.int32(-1)
    return found


@njit
def _radius_count_impl(points, boxes, sa, sv, point, r):
    """Zero-allocation radius match count for a single 1-D query ``point``."""
    points = _borrow_array(points)
    boxes = _borrow_array(boxes)
    sa = _borrow_array(sa)
    sv = _borrow_array(sv)
    point = _borrow_array(point)
    n = points.shape[0]
    m = points.shape[1]
    if point.shape[0] != m:
        _raise_dim_mismatch()
    rad = np.float32(r)
    if n == 0 or math.isnan(rad) or _has_nan(point, m):
        return np.int32(0)
    rad = abs(rad)
    r2 = rad * rad
    rmin, rmax = _box_minmax_d2_pt(boxes, np.int32(1), point, m)
    if rmax <= r2:
        return np.int32(n)
    if rmin > r2:
        return np.int32(0)
    ld = leaf_depth(n)
    bd = bucket_depth(n)
    boxed = np.int32(2 << ld)
    buckets = np.int32(1 << bd)

    sn = _stack_i32_64()
    sn[0] = np.int32(1)
    top = 1
    count = np.int32(0)
    while top > 0:
        top -= 1
        node = sn[top]
        while node < buckets:
            ax = sa[node]
            qv = np.float32(point[ax])
            sv_n = sv[node]
            left = node << np.int32(1)
            if qv < sv_n:
                near, far = left, left + np.int32(1)
            else:
                near, far = left + np.int32(1), left
            if far < boxed:
                fd_min, fd_max = _box_minmax_d2_pt(boxes, far, point, m)
                nd_min, nd_max = _box_minmax_d2_pt(boxes, near, point, m)
                if fd_max <= r2:
                    s0, s1 = node_rows(far, node_level(far), ld, n)
                    count += np.int32(s1 - s0)
                elif fd_min <= r2:
                    sn[top] = far
                    top += 1
                if nd_max <= r2:
                    s0, s1 = node_rows(near, node_level(near), ld, n)
                    count += np.int32(s1 - s0)
                    node = np.int32(-1)
                    break
                if nd_min <= r2:
                    node = near
                else:
                    node = np.int32(-1)
                    break
            else:
                diff = qv - sv_n
                if diff * diff <= r2:
                    sn[top] = far
                    top += 1
                node = near
        if node < buckets:
            continue
        b = np.int64(node - buckets)
        s0 = leaf_start(b, n, bd)
        s1 = leaf_start(b + np.int64(1), n, bd)
        for row in range(s0, s1):
            if _pt_d2(points, row, point, m) <= r2:
                count += np.int32(1)
    return count


@njit
def _radius_fill_impl(points, ids, boxes, sa, sv, point, r, out_ids, out_d2, write_d2):
    """Zero-allocation single-pass radius fill into caller-owned buffers."""
    points = _borrow_array(points)
    ids = _borrow_array(ids)
    boxes = _borrow_array(boxes)
    sa = _borrow_array(sa)
    sv = _borrow_array(sv)
    point = _borrow_array(point)
    out_ids = _borrow_array(out_ids)
    out_d2 = _borrow_array(out_d2)
    n = points.shape[0]
    m = points.shape[1]
    if point.shape[0] != m:
        _raise_dim_mismatch()
    rad = np.float32(r)
    if n == 0 or math.isnan(rad) or _has_nan(point, m):
        return np.int32(0)
    rad = abs(rad)
    r2 = rad * rad
    cap = np.int32(out_ids.shape[0])
    if write_d2 and out_d2.shape[0] < cap:
        cap = np.int32(out_d2.shape[0])
    rmin, rmax = _box_minmax_d2_pt(boxes, np.int32(1), point, m)
    if rmax <= r2:
        return _emit_subtree_fill(
            points, ids, point, m, 0, n, np.int32(0), cap, out_ids, out_d2, write_d2
        )
    if rmin > r2:
        return np.int32(0)
    ld = leaf_depth(n)
    bd = bucket_depth(n)
    boxed = np.int32(2 << ld)
    buckets = np.int32(1 << bd)

    sn = _stack_i32_64()
    sn[0] = np.int32(1)
    top = 1
    count = np.int32(0)
    while top > 0:
        top -= 1
        node = sn[top]
        while node < buckets:
            ax = sa[node]
            qv = np.float32(point[ax])
            sv_n = sv[node]
            left = node << np.int32(1)
            if qv < sv_n:
                near, far = left, left + np.int32(1)
            else:
                near, far = left + np.int32(1), left
            if far < boxed:
                fd_min, fd_max = _box_minmax_d2_pt(boxes, far, point, m)
                nd_min, nd_max = _box_minmax_d2_pt(boxes, near, point, m)
                if fd_max <= r2:
                    s0, s1 = node_rows(far, node_level(far), ld, n)
                    count = _emit_subtree_fill(
                        points,
                        ids,
                        point,
                        m,
                        s0,
                        s1,
                        count,
                        cap,
                        out_ids,
                        out_d2,
                        write_d2,
                    )
                elif fd_min <= r2:
                    sn[top] = far
                    top += 1
                if nd_max <= r2:
                    s0, s1 = node_rows(near, node_level(near), ld, n)
                    count = _emit_subtree_fill(
                        points,
                        ids,
                        point,
                        m,
                        s0,
                        s1,
                        count,
                        cap,
                        out_ids,
                        out_d2,
                        write_d2,
                    )
                    node = np.int32(-1)
                    break
                if nd_min <= r2:
                    node = near
                else:
                    node = np.int32(-1)
                    break
            else:
                diff = qv - sv_n
                if diff * diff <= r2:
                    sn[top] = far
                    top += 1
                node = near
        if node < buckets:
            continue
        b = np.int64(node - buckets)
        s0 = leaf_start(b, n, bd)
        s1 = leaf_start(b + np.int64(1), n, bd)
        for row in range(s0, s1):
            d2 = _pt_d2(points, row, point, m)
            if d2 <= r2:
                if count < cap:
                    out_ids[count] = ids[row]
                    if write_d2:
                        out_d2[count] = d2
                count += np.int32(1)
    return count


@njit(inline="always")
def _radius_next_impl(points, ids, boxes, sa, sv, point, r, node, previous, row):
    """Stack-free resumable radius step returning ``(d2, idx, node, prev, row)``."""
    points = _borrow_array(points)
    ids = _borrow_array(ids)
    boxes = _borrow_array(boxes)
    sa = _borrow_array(sa)
    sv = _borrow_array(sv)
    point = _borrow_array(point)
    n = points.shape[0]
    m = points.shape[1]
    if point.shape[0] != m:
        _raise_dim_mismatch()
    inf32 = np.float32(math.inf)
    if n == 0 or node < 0:
        return inf32, np.int32(-1), np.int32(-1), np.int32(-1), np.int32(0)
    rad = np.float32(r)
    if math.isnan(rad) or _has_nan(point, m):
        return inf32, np.int32(-1), np.int32(-1), np.int32(-1), np.int32(0)
    rad = abs(rad)
    r2 = rad * rad
    bd = bucket_depth(n)
    buckets = np.int32(1 << bd)
    boxed = np.int32(2 * leaf_count(n))

    at = np.int32(node)
    came_from = np.int32(previous)
    current = np.int32(row)
    stop = np.int32(0)
    if at == 0 and came_from == -1:
        at = np.int32(1)
        came_from = np.int32(0)
    elif current > 0:
        stop = np.int32(leaf_start(np.int64(came_from - buckets + 1), n, bd))

    remaining = np.int64(buckets) * 6 + 2
    while remaining > 0:
        remaining -= 1
        while current < stop:
            candidate = current
            current += np.int32(1)
            d2 = _pt_d2(points, candidate, point, m)
            if d2 <= r2:
                resume = current if current < stop else np.int32(0)
                return d2, ids[candidate], at, came_from, resume
        if at == 0:
            return inf32, np.int32(-1), np.int32(-1), np.int32(-1), np.int32(0)
        if at >= buckets:
            bucket = np.int64(at - buckets)
            current = np.int32(leaf_start(bucket, n, bd))
            stop = np.int32(leaf_start(bucket + np.int64(1), n, bd))
            came_from = at
            at = at >> np.int32(1)
        else:
            following = _stack_free_move_cpu(
                boxes, sa, sv, boxed, at, came_from, point, m, r2
            )
            came_from = at
            at = following
    return inf32, np.int32(-1), np.int32(-1), np.int32(-1), np.int32(0)


# Typing helpers & Numba @overload registrations ------------------------------------


def _check_cpu_tree(tree):
    """Raise ``TypingError`` unless ``tree`` is a :class:`~gputree.cpuKDTree`."""
    if not isinstance(tree, CPUKDTreeNumbaType):
        raise TypingError(f"tree must be a gputree.cpuKDTree, got {tree}")


def _check_point(point):
    """Raise ``TypingError`` unless ``point`` is a 1-D array of real numbers."""
    if not (
        isinstance(point, types.Array)
        and point.ndim == 1
        and isinstance(point.dtype, types.Float | types.Integer)
        and not isinstance(point.dtype, types.Boolean)
    ):
        raise TypingError(f"point must be a 1-D array of real numbers, got {point}")


def _check_real_scalar(value, name):
    """Raise ``TypingError`` unless ``value`` is a real scalar (not bool)."""
    if isinstance(value, types.Omitted):
        return
    if isinstance(value, bool | np.bool_ | types.Boolean | types.BooleanLiteral):
        raise TypingError(f"{name} must be a real number, got {value}")
    if isinstance(value, int | float | np.floating | np.integer):
        return
    if not isinstance(value, types.Float | types.Integer):
        raise TypingError(f"{name} must be a real number, got {value}")


def _check_writable_1d(array, dtype, name):
    """Raise ``TypingError`` unless ``array`` is a writable 1-D ``dtype`` array."""
    if not (
        isinstance(array, types.Array)
        and array.ndim == 1
        and array.dtype == dtype
        and array.mutable
    ):
        raise TypingError(f"{name} must be a writable 1-D {dtype} array, got {array}")


def _const_bool(value, name):
    """Resolve compile-time boolean flag or raise ``TypingError``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, types.Omitted) and isinstance(value.value, bool):
        return value.value
    if isinstance(value, types.BooleanLiteral):
        return value.literal_value
    raise TypingError(f"{name} must be a compile-time constant bool, got {value}")


@overload(nearest, inline="always")
def _ol_nearest(tree, point, distance_upper_bound=math.inf):
    """Compile :func:`nearest` natively in nopython mode."""
    _check_cpu_tree(tree)
    _check_point(point)
    _check_real_scalar(distance_upper_bound, "distance_upper_bound")

    def impl(tree, point, distance_upper_bound=math.inf):
        pts, ids, boxes, sa, sv = _borrow_tree(tree)
        return _nearest_impl(
            pts, ids, boxes, sa, sv, _borrow_array(point), float(distance_upper_bound)
        )

    return impl


@overload(nearest_k, inline="always")
def _ol_nearest_k(tree, point, distances, indices, distance_upper_bound=math.inf):
    """Compile :func:`nearest_k` natively in nopython mode."""
    _check_cpu_tree(tree)
    _check_point(point)
    _check_writable_1d(distances, types.float32, "distances")
    _check_writable_1d(indices, types.int32, "indices")
    _check_real_scalar(distance_upper_bound, "distance_upper_bound")

    def impl(tree, point, distances, indices, distance_upper_bound=math.inf):
        pts, ids, boxes, sa, sv = _borrow_tree(tree)
        return _nearest_k_impl(
            pts,
            ids,
            boxes,
            sa,
            sv,
            _borrow_array(point),
            _borrow_array(distances),
            _borrow_array(indices),
            float(distance_upper_bound),
        )

    return impl


@overload(radius_count, inline="always")
def _ol_radius_count(tree, point, r):
    """Compile :func:`radius_count` natively in nopython mode."""
    _check_cpu_tree(tree)
    _check_point(point)
    _check_real_scalar(r, "r")

    def impl(tree, point, r):
        pts, _, boxes, sa, sv = _borrow_tree(tree)
        return _radius_count_impl(pts, boxes, sa, sv, _borrow_array(point), float(r))

    return impl


@overload(radius_fill, inline="always")
def _ol_radius_fill(tree, point, r, indices, distances=None):
    """Compile :func:`radius_fill` natively in nopython mode."""
    _check_cpu_tree(tree)
    _check_point(point)
    _check_real_scalar(r, "r")
    _check_writable_1d(indices, types.int32, "indices")
    has_dist = not (
        distances is None
        or isinstance(distances, types.NoneType)
        or (isinstance(distances, types.Omitted) and distances.value is None)
    )
    if has_dist:
        _check_writable_1d(distances, types.float32, "distances")

        def impl_dist(tree, point, r, indices, distances=None):
            pts, ids, boxes, sa, sv = _borrow_tree(tree)
            return _radius_fill_impl(
                pts,
                ids,
                boxes,
                sa,
                sv,
                _borrow_array(point),
                float(r),
                _borrow_array(indices),
                _borrow_array(distances),
                True,
            )

        return impl_dist

    def impl_nodist(tree, point, r, indices, distances=None):
        pts, ids, boxes, sa, sv = _borrow_tree(tree)
        return _radius_fill_impl(
            pts,
            ids,
            boxes,
            sa,
            sv,
            _borrow_array(point),
            float(r),
            _borrow_array(indices),
            _null_f32_1d(),
            False,
        )

    return impl_nodist


@overload(radius_next, prefer_literal=True, inline="always")
def _ol_radius_next(
    tree,
    point,
    r,
    node=0,
    previous=-1,
    row=0,
    return_distance=False,
):
    """Compile :func:`radius_next` natively in nopython mode."""
    _check_cpu_tree(tree)
    _check_point(point)
    _check_real_scalar(r, "r")
    ret_dist = _const_bool(return_distance, "return_distance")

    if ret_dist:

        def impl_dist(
            tree,
            point,
            r,
            node=0,
            previous=-1,
            row=0,
            return_distance=False,
        ):
            pts, ids, boxes, sa, sv = _borrow_tree(tree)
            return _radius_next_impl(
                pts,
                ids,
                boxes,
                sa,
                sv,
                _borrow_array(point),
                float(r),
                np.int32(node),
                np.int32(previous),
                np.int32(row),
            )

        return impl_dist

    def impl_nodist(
        tree,
        point,
        r,
        node=0,
        previous=-1,
        row=0,
        return_distance=False,
    ):
        pts, ids, boxes, sa, sv = _borrow_tree(tree)
        _, idx, nxt, prev, r_next = _radius_next_impl(
            pts,
            ids,
            boxes,
            sa,
            sv,
            _borrow_array(point),
            float(r),
            np.int32(node),
            np.int32(previous),
            np.int32(row),
        )
        return idx, nxt, prev, r_next

    return impl_nodist


@intrinsic
def _tree_host_view(typingctx, tree):
    """Return a zero-copy read-only :class:`HostView` of a ``cpuKDTree``."""
    if not isinstance(tree, CPUKDTreeNumbaType):
        return None
    ro_tys = (
        types.Array(types.float32, 2, "C", readonly=True),
        types.Array(types.int32, 1, "C", readonly=True),
        types.Array(types.float32, 3, "C", readonly=True),
        types.Array(types.int32, 1, "C", readonly=True),
        types.Array(types.float32, 1, "C", readonly=True),
    )
    ret_ty = types.NamedTuple(ro_tys, HostView)
    sig = ret_ty(tree)

    def codegen(context, builder, signature, args):
        proxy = cgutils.create_struct_proxy(tree)(context, builder, value=args[0])
        raw_fields = (
            proxy.points,
            proxy.ids,
            proxy.boxes,
            proxy.split_axes,
            proxy.split_values,
        )
        # Clear ``parent`` while preserving ``meminfo`` so boxing back to Python
        # builds a fresh zero-copy read-only NumPy wrapper (matching readonly=True).
        views = []
        for ty, val in zip(ro_tys, raw_fields, strict=True):
            src = context.make_array(ty)(context, builder, value=val)
            dst = context.make_array(ty)(context, builder)
            dst.meminfo = src.meminfo
            dst.parent = cgutils.get_null_value(dst.parent.type)
            dst.nitems = src.nitems
            dst.itemsize = src.itemsize
            dst.data = src.data
            dst.shape = src.shape
            dst.strides = src.strides
            views.append(dst._getvalue())
        tup = context.make_tuple(builder, ret_ty, views)
        return impl_ret_borrowed(context, builder, ret_ty, tup)

    return sig, codegen


@overload(host_view, inline="always")
def _ol_host_view(tree):
    """Compile :func:`host_view` natively inside ``@numba.njit`` functions."""
    _check_cpu_tree(tree)
    return lambda tree: _tree_host_view(tree)


__all__ = [
    "HostView",
    "bucket_count",
    "bucket_depth",
    "host_view",
    "leaf_count",
    "leaf_depth",
    "leaf_start",
    "nearest",
    "nearest_k",
    "node_rows",
    "radius_count",
    "radius_fill",
    "radius_next",
]
