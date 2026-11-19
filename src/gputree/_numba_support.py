"""Keep the Python tree alive while nopython queries use its native handle."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import objmode, types
from numba.core import cgutils
from numba.extending import (
    NativeValue, box, make_attribute_wrapper, models, overload, overload_attribute,
    overload_method, register_model, typeof_impl, unbox,
)

from .kd_tree import KDTree, KDTreeType
from .native import _native_tree


class TreeType(types.Type):
    def __init__(self, dtype, handle):
        self.dtype = dtype
        self.handle = handle
        super().__init__(name=f"gputree.KDTreeType({dtype})")


    def __reduce__(self):
        return _type, (self.dtype,)


@lru_cache(maxsize=2)
def _type(dtype):
    scalar = np.float32 if dtype == types.float32 else np.float64
    handle = _native_tree(scalar, str(Path(".cache/native").resolve())).class_type.instance_type
    return TreeType(dtype, handle)


@typeof_impl.register(KDTreeType)
def _typeof(tree, context):
    return _type(types.float32 if tree._engine._points.dtype == np.float32 else types.float64)


@register_model(TreeType)
class TreeModel(models.StructModel):
    def __init__(self, manager, typ):
        super().__init__(manager, typ, [
            ("owner", types.MemInfoPointer(types.voidptr)), ("handle", typ.handle),
        ])


make_attribute_wrapper(TreeType, "handle", "_handle")


@unbox(TreeType)
def _unbox(typ, obj, c):
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    native = c.pyapi.object_getattr_string(obj, "_native")
    failed = cgutils.is_null(c.builder, native)
    with c.builder.if_then(c.builder.not_(failed)):
        tree.handle = c.unbox(typ.handle, native).value
        c.pyapi.decref(native)
        tree.owner = c.pyapi.nrt_meminfo_new_from_pyobject(obj, obj)
    return NativeValue(tree._getvalue(), is_error=failed)


@box(TreeType)
def _box(typ, value, c):
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    obj = c.context.nrt.meminfo_data(c.builder, tree.owner)
    c.pyapi.incref(obj)
    c.context.nrt.decref(c.builder, typ, value)
    return obj


@overload(KDTree)
def _construct(data, leafsize=10, compact=False, balanced=False, root_bbox=None):
    result_type = _type(types.float32 if data.dtype == types.float32 else types.float64)

    def impl(data, leafsize=10, compact=False, balanced=False, root_bbox=None):
        with objmode(result=result_type):
            result = KDTree(data, leafsize, compact, balanced, root_bbox)
        return result
    return impl


@overload_method(TreeType, "query")
@overload_method(TreeType, "query_parallel")
def _query(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
    def impl(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
        return tree._handle.query(X, k, p, eps, distance_upper_bound)
    return impl


@overload_method(TreeType, "query_radius")
@overload_method(TreeType, "query_radius_parallel")
def _radius(tree, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
    def impl(tree, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
        return tree._handle.query_radius(X, r, p, eps, return_sorted, return_length)
    return impl


def _register_attribute(name):
    @overload_attribute(TreeType, name)
    def getter(tree):
        if name in ("size", "leafsize"):
            result_type = types.int64
        elif name == "idx":
            result_type = types.int64[::1]
        else:
            result_type = types.Array(tree.dtype, 2, "C")

        def impl(tree):
            with objmode(result=result_type):
                result = getattr(tree, name)
            return result
        return impl


for _name in ("data", "idx", "size", "leafsize", "root_bbox"):
    _register_attribute(_name)
