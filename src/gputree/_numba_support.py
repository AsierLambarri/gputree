"""Use :class:`gputree.KDTree` inside ``@numba.njit`` functions.

A compiled tree value holds a reference to the Python tree, so the tree can
be returned to Python and its GPU memory stays alive, and its size. Building
a tree, searching it and reading ``data`` and ``idx`` call back into the
Python tree in object mode, because the tree owns device arrays, which are
Python objects. Argument types are checked when the caller is compiled; the
Python tree validates the values.
"""

from functools import cache

import numpy as np
from numba import from_dtype, objmode, types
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
        ]
        super().__init__(manager, fe_type, members)


make_attribute_wrapper(KDTreeNumbaType, "size", "_size")


@unbox(KDTreeNumbaType)
def _unbox_tree(typ, obj, c):
    """Unbox a Python tree into a reference to it and its size."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    size = c.pyapi.object_getattr_string(obj, "size")
    failed = cgutils.alloca_once_value(c.builder, cgutils.is_null(c.builder, size))
    with c.builder.if_then(c.builder.not_(c.builder.load(failed))):
        native = c.unbox(types.int64, size)
        c.pyapi.decref(size)
        with c.builder.if_then(native.is_error):
            c.builder.store(cgutils.true_bit, failed)
        tree.size = native.value
        tree.owner = c.pyapi.nrt_meminfo_new_from_pyobject(obj, obj)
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
def _construct(data):
    """Compile ``KDTree(...)`` inside ``@njit`` code as an object-mode call."""
    _require_coordinates(data, "data")
    result_type = tree_type(data.dtype)

    def implementation(data):
        """Build the tree in object mode."""
        with objmode(tree=result_type):
            tree = KDTree(data)
        return tree  # noqa: RET504  (objmode needs a named result)

    return implementation


@overload_method(KDTreeNumbaType, "query")
@overload_method(KDTreeNumbaType, "query_parallel")
def _query(
    tree,
    X,
    k=1,
    p=2.0,
    eps=0.0,
    distance_upper_bound=np.inf,
    return_sorted=True,
    walk="auto",
):
    """Compile ``tree.query`` for ``@njit`` callers as an object-mode call."""
    _require_coordinates(X, "queries", tree.dtype)
    distance_type = types.Array(tree.dtype, 2, "C")
    index_type = types.Array(types.int64, 2, "C")
    count_type = types.Array(types.int64, 1, "C")

    def implementation(
        tree,
        X,
        k=1,
        p=2.0,
        eps=0.0,
        distance_upper_bound=np.inf,
        return_sorted=True,
        walk="auto",
    ):
        """Search with the Python tree in object mode."""
        with objmode(distances=distance_type, indices=index_type, counts=count_type):
            distances, indices, counts = tree.query(
                X, k, p, eps, distance_upper_bound, return_sorted, walk
            )
        return distances, indices, counts

    return implementation


@overload_method(KDTreeNumbaType, "query_radius")
@overload_method(KDTreeNumbaType, "query_radius_parallel")
def _query_radius(
    tree, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False, walk="auto"
):
    """Compile ``tree.query_radius`` for ``@njit`` callers as an object-mode call."""
    _require_coordinates(X, "queries", tree.dtype)
    _require_radii(r)
    rows_type = types.ListType(types.Array(types.int64, 1, "C"))

    def implementation(
        tree,
        X,
        r,
        p=2.0,
        eps=0.0,
        return_sorted=False,
        return_length=False,
        walk="auto",
    ):
        """Search with the Python tree in object mode."""
        with objmode(rows=rows_type):
            rows = tree.query_radius(X, r, p, eps, return_sorted, return_length, walk)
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
_object_mode_attribute("idx", lambda tree: types.Array(types.int64, 1, "C"))
