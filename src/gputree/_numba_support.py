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

from ._rows import rows_type
from .kd_tree import KDTree


class KDTreeNumbaType(types.Type):
    """Numba type of :class:`gputree.KDTree`, whose coordinates are float32."""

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


def _require_coordinates(value, name):
    """Raise ``TypingError`` unless ``value`` is an array of real numbers.

    The tree converts them to float32.
    """
    if not isinstance(value, types.Array) or not isinstance(
        value.dtype, types.Float | types.Integer
    ):
        raise TypingError(f"{name} must be an array of real numbers, got {value}")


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
    result_type = tree_type(types.float32)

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
    _require_coordinates(X, "queries")
    distance_type = types.Array(types.float32, 2, "C")
    index_type = types.Array(types.int32, 2, "C")
    count_type = types.Array(types.int32, 1, "C")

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


def _constant_flag(value, name):
    """Return the compile-time value of a boolean flag argument.

    The result type of ``query_radius`` depends on its flags, so in ``@njit``
    code they must be constants (or left out).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, types.Omitted):
        return bool(value.value)
    if isinstance(value, types.BooleanLiteral | types.IntegerLiteral):
        return bool(value.literal_value)
    raise TypingError(f"{name} must be a constant True or False in @njit code")


@overload_method(KDTreeNumbaType, "query_radius")
@overload_method(KDTreeNumbaType, "query_radius_parallel")
def _query_radius(
    tree,
    X,
    r,
    p=2.0,
    eps=0.0,
    return_sorted=False,
    return_length=False,
    walk="auto",
    return_distance=False,
):
    """Compile ``tree.query_radius`` for ``@njit`` callers as an object-mode call."""
    _require_coordinates(X, "queries")
    _require_radii(r)
    length = _constant_flag(return_length, "return_length")
    distance = _constant_flag(return_distance, "return_distance")
    if length and distance:
        raise TypingError("return_length and return_distance cannot both be true")
    index_rows = rows_type(types.int32)
    distance_rows = rows_type(types.float32)
    count_type = types.Array(types.int32, 1, "C")

    if length:

        def implementation(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            return_length=False,
            walk="auto",
            return_distance=False,
        ):
            """Count with the Python tree in object mode."""
            with objmode(counts=count_type):
                counts = tree.query_radius(X, r, p, eps, return_sorted, True, walk)
            return counts  # noqa: RET504  (objmode needs a named result)

    elif distance:

        def implementation(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            return_length=False,
            walk="auto",
            return_distance=False,
        ):
            """List matches and distances with the Python tree in object mode."""
            with objmode(indices=index_rows, distances=distance_rows):
                indices, distances = tree.query_radius(
                    X, r, p, eps, return_sorted, False, walk, True
                )
            return indices, distances

    else:

        def implementation(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            return_length=False,
            walk="auto",
            return_distance=False,
        ):
            """List matches with the Python tree in object mode."""
            with objmode(indices=index_rows):
                indices = tree.query_radius(X, r, p, eps, return_sorted, False, walk)
            return indices  # noqa: RET504  (objmode needs a named result)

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


_object_mode_attribute("data", lambda tree: types.Array(types.float32, 2, "C"))
_object_mode_attribute("idx", lambda tree: types.Array(types.int32, 1, "C"))
