"""Use :class:`gputree.KDTree` inside ``@numba.njit`` functions.

A compiled tree value holds

* a reference to the Python tree, so the tree can be returned to Python and
  its GPU memory stays alive, and
* host copies of the tree for small trees, so small searches run natively on
  the CPU without the GIL.

Searches that do not qualify for the CPU call back into the Python tree in
object mode, which uses exactly the same routes as a Python call. Building a
tree and reading ``data``, ``idx`` and ``root_bbox`` also use object mode,
because the tree owns device arrays, which are Python objects.
"""

from functools import cache

import numpy as np
from numba import from_dtype, njit, objmode, types
from numba.core import cgutils
from numba.core.errors import TypingError
from numba.extending import (
    NativeValue,
    box,
    make_attribute_wrapper,
    models,
    overload,
    overload_attribute,
    overload_method,
    register_model,
    typeof_impl,
    unbox,
)

from ._routing import prefers_host
from ._thread_search import count_host, counts_to_list, nearest_host, radius_rows_host
from .kd_tree import KDTree


class KDTreeNumbaType(types.Type):
    """Numba type of :class:`gputree.KDTree` with float32 or float64 coordinates."""

    def __init__(self, dtype):
        """Create the type for coordinates of Numba type ``dtype``."""
        self.dtype = dtype
        super().__init__(name=f"gputree.KDTree({dtype})")

    def __reduce__(self):
        """Pickle the type by its dtype so cached kernels can be reloaded."""
        return tree_type, (self.dtype,)


@cache
def tree_type(dtype):
    """Return the Numba type for trees with coordinates of Numba type ``dtype``."""
    return KDTreeNumbaType(dtype)


@typeof_impl.register(KDTree)
def _typeof_tree(tree, context):
    """Give :class:`gputree.KDTree` instances their Numba type."""
    return tree_type(from_dtype(tree._engine.dtype))


@register_model(KDTreeNumbaType)
class _TreeModel(models.StructModel):
    def __init__(self, manager, fe_type):
        """Create the type for coordinates of Numba type ``dtype``."""
        members = [
            ("owner", types.MemInfoPointer(types.voidptr)),
            ("size", types.int64),
            ("dimensions", types.int64),
            ("points", types.Array(fe_type.dtype, 2, "C")),
            ("ids", types.Array(types.int64, 1, "C")),
            ("lower", types.Array(fe_type.dtype, 2, "C")),
            ("upper", types.Array(fe_type.dtype, 2, "C")),
            ("split_axes", types.Array(types.int32, 1, "C")),
            ("split_values", types.Array(fe_type.dtype, 1, "C")),
        ]
        super().__init__(manager, fe_type, members)


_TREE_ARRAYS = ("points", "ids", "lower", "upper", "split_axes", "split_values")

for _member in ("size", "dimensions", *_TREE_ARRAYS):
    make_attribute_wrapper(KDTreeNumbaType, _member, f"_{_member}")


@unbox(KDTreeNumbaType)
def _unbox_tree(typ, obj, c):
    """Unbox a Python tree into its owner reference and host tree arrays."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    member_types = (
        types.int64,
        types.int64,
        types.Array(typ.dtype, 2, "C"),
        types.Array(types.int64, 1, "C"),
        types.Array(typ.dtype, 2, "C"),
        types.Array(typ.dtype, 2, "C"),
        types.Array(types.int32, 1, "C"),
        types.Array(typ.dtype, 1, "C"),
    )
    arrays = c.pyapi.call_method(obj, "_njit_arrays", ())
    failed = cgutils.alloca_once_value(c.builder, cgutils.is_null(c.builder, arrays))
    with c.builder.if_then(c.builder.not_(c.builder.load(failed))):
        values = []
        for position, member_type in enumerate(member_types):
            item = c.pyapi.tuple_getitem(arrays, position)
            native = c.unbox(member_type, item)
            values.append(native.value)
            with c.builder.if_then(native.is_error):
                c.builder.store(cgutils.true_bit, failed)
        (
            tree.size,
            tree.dimensions,
            tree.points,
            tree.ids,
            tree.lower,
            tree.upper,
            tree.split_axes,
            tree.split_values,
        ) = values
        tree.owner = c.pyapi.nrt_meminfo_new_from_pyobject(obj, obj)
        c.pyapi.decref(arrays)
    return NativeValue(tree._getvalue(), is_error=c.builder.load(failed))


@box(KDTreeNumbaType)
def _box_tree(typ, value, c):
    """Box a compiled tree back into the Python object it came from."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    obj = c.context.nrt.meminfo_data(c.builder, tree.owner)
    c.pyapi.incref(obj)
    c.context.nrt.decref(c.builder, typ, value)
    return obj


def _require_coordinates(value, name, dtype=None):
    """Raise ``TypingError`` unless ``value`` is an array of float32 or float64.

    With ``dtype``, the array must have exactly that dtype.
    """
    allowed = (types.float32, types.float64) if dtype is None else (dtype,)
    if not isinstance(value, types.Array) or value.dtype not in allowed:
        expected = " or ".join(str(item) for item in allowed)
        raise TypingError(f"{name} must be an array of {expected}, got {value}")


def _require_radii(r):
    """Raise ``TypingError`` unless ``r`` is a number or a floating array."""
    if isinstance(r, types.Array):
        valid = isinstance(r.dtype, types.Float)
    else:
        valid = isinstance(r, types.Number) and not isinstance(r, types.Boolean)
    if not valid:
        raise TypingError(f"r must be a float or a floating array, got {r}")


@overload(KDTree)
def _construct(data, leafsize=10, compact=False, balanced=False, root_bbox=None):
    """Compile ``KDTree(...)`` inside ``@njit`` code as an object-mode call."""
    _require_coordinates(data, "data")
    result_type = tree_type(data.dtype)

    def implementation(
        data, leafsize=10, compact=False, balanced=False, root_bbox=None
    ):
        """Build the tree in object mode."""
        with objmode(tree=result_type):
            tree = KDTree(data, leafsize, compact, balanced, root_bbox)
        return tree  # noqa: RET504  (objmode needs a named result)

    return implementation


@njit
def _host_queries(X, dimensions):
    """Reshape and check query points for the native CPU search.

    The dtype was already checked when the caller was compiled.
    """
    queries = np.ascontiguousarray(X)
    if queries.size % dimensions:
        raise ValueError("query size is not a multiple of the tree dimension")
    queries = queries.reshape(-1, dimensions)
    if not np.isfinite(queries).all():
        raise ValueError("queries must contain only finite coordinates")
    return queries


@njit
def _check_options(p, eps):
    """Validate the Minkowski norm and the approximation tolerance."""
    if not p >= 1.0:
        raise ValueError("p must be in [1, inf]")
    if not eps >= 0.0:
        raise ValueError("eps must be nonnegative")


@njit
def _on_host(tree, n_queries, p):
    """Whether this call qualifies for the native CPU search."""
    if tree._points.shape[0] != tree._size or not tree._size:
        return False
    if p != 1.0 and p != 2.0 and p != np.inf:
        return False
    return prefers_host(tree._size, n_queries, tree._dimensions)


@overload_method(KDTreeNumbaType, "query")
@overload_method(KDTreeNumbaType, "query_parallel")
def _query(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
    """Compile ``tree.query`` for ``@njit`` callers."""
    _require_coordinates(X, "queries", tree.dtype)
    dtype = np.float32 if tree.dtype == types.float32 else np.float64
    distance_type = types.Array(tree.dtype, 2, "C")
    index_type = types.Array(types.int64, 2, "C")
    count_type = types.Array(types.int64, 1, "C")

    def implementation(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
        """Search on the CPU when the routing rule allows, else call the Python tree."""
        queries = _host_queries(X, tree._dimensions)
        _check_options(p, eps)
        if k < 1:
            raise ValueError("k must be positive")
        if np.isnan(distance_upper_bound):
            raise ValueError("distance_upper_bound must not be NaN")
        if _on_host(tree, queries.shape[0], p):
            bound = abs(distance_upper_bound) if p == 2.0 else distance_upper_bound
            distances, indices, counts = nearest_host(
                tree._points,
                tree._ids,
                tree._lower,
                tree._upper,
                tree._split_axes,
                tree._split_values,
                queries,
                k,
                bound,
                p,
            )
            return distances.astype(dtype), indices, counts
        with objmode(distances=distance_type, indices=index_type, counts=count_type):
            distances, indices, counts = tree.query(
                queries, k, p, eps, distance_upper_bound
            )
        return distances, indices, counts

    return implementation


@overload_method(KDTreeNumbaType, "query_radius")
@overload_method(KDTreeNumbaType, "query_radius_parallel")
def _query_radius(tree, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
    """Compile ``tree.query_radius`` for ``@njit`` callers."""
    _require_coordinates(X, "queries", tree.dtype)
    _require_radii(r)
    rows_type = types.ListType(types.Array(types.int64, 1, "C"))

    def implementation(
        tree, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False
    ):
        """Search on the CPU when the routing rule allows, else call the Python tree."""
        queries = _host_queries(X, tree._dimensions)
        _check_options(p, eps)
        radii = np.broadcast_to(
            np.asarray(r, dtype=np.float64), (queries.shape[0],)
        ).copy()
        if p == 2.0:
            radii = np.abs(radii)
        if _on_host(tree, queries.shape[0], p):
            if return_length:
                return counts_to_list(
                    count_host(
                        tree._points,
                        tree._ids,
                        tree._lower,
                        tree._upper,
                        tree._split_axes,
                        tree._split_values,
                        queries,
                        radii,
                        p,
                    )
                )
            return radius_rows_host(
                tree._points,
                tree._ids,
                tree._lower,
                tree._upper,
                tree._split_axes,
                tree._split_values,
                queries,
                radii,
                p,
                return_sorted,
            )
        with objmode(rows=rows_type):
            rows = tree.query_radius(
                queries, radii, p, eps, return_sorted, return_length
            )
        return rows  # noqa: RET504  (objmode needs a named result)

    return implementation


@overload_attribute(KDTreeNumbaType, "size")
def _size(tree):
    """Compile the ``tree.size`` attribute."""
    return lambda tree: tree._size


def _object_mode_attribute(name, result_type):
    """Register an attribute that is read from the Python tree in object mode."""

    @overload_attribute(KDTreeNumbaType, name)
    def getter(tree):
        """Compile the attribute read for one tree type."""
        typ = result_type(tree)

        def implementation(tree):
            """Read the attribute from the Python tree in object mode."""
            with objmode(value=typ):
                value = getattr(tree, name)
            return value  # noqa: RET504  (objmode needs a named result)

        return implementation


_object_mode_attribute("data", lambda tree: types.Array(tree.dtype, 2, "C"))
_object_mode_attribute("root_bbox", lambda tree: types.Array(tree.dtype, 2, "C"))
_object_mode_attribute("idx", lambda tree: types.Array(types.int64, 1, "C"))
_object_mode_attribute("leafsize", lambda tree: types.int64)
