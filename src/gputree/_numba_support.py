"""Use :class:`gpuKDTree`, :class:`cpuKDTree` and :class:`Rows` in ``@numba.njit``.

* :class:`gputree.Rows` unboxes its ``values`` and ``offsets`` arrays into a
  native ``StructModel`` so ``len(rows)``, ``rows[i]`` and ``rows.counts``
  compile natively.
* :class:`gputree.gpuKDTree` (aliased as :class:`gputree.KDTree`) holds a
  reference to the Python GPU tree and calls back in object mode so GPU
  searches run at full speed while keeping device memory alive.
* :class:`gputree.cpuKDTree` unboxes its five NumPy arrays directly into a
  native ``StructModel`` and dispatches construction, ``query``,
  ``query_radius``, ``query_length``, ``data``, ``idx`` and ``size`` **100%
  natively in nopython mode** via pre-compiled external native symbols,
  eliminating redundant LLVM bitcode linking and re-optimization inside user
  ``@njit`` functions while remaining cache-safe across processes.
"""

import math
import operator
import threading
from functools import cache

import llvmlite.binding as ll
import numpy as np
from llvmlite import ir
from numba import from_dtype, objmode, types
from numba.core import cgutils
from numba.core.errors import TypingError
from numba.core.imputils import impl_ret_new_ref
from numba.extending import (
    NativeValue,
    box,
    intrinsic,
    make_attribute_wrapper,
    models,
    overload,
    overload_attribute,
    overload_method,
    register_model,
    typeof_impl,
    unbox,
)

from ._jit import ensure_cpu_registered
from ._rows import Rows
from ._validation import OFFSET
from .kd_tree import cpuKDTree, gpuKDTree

ensure_cpu_registered()

_INDEX_MAX_I64 = np.int64(2_147_483_647)
_ORDER_NONE = 0
_ORDER_INDEX = 1
_ORDER_DISTANCE = 2


# Rows Numba support ---------------------------------------------------------------


class RowsType(types.Type):
    """Numba type of :class:`Rows` whose values have Numba type ``dtype``."""

    def __init__(self, dtype):
        """Create the type for values of Numba type ``dtype``."""
        self.dtype = dtype
        self.values_type = types.Array(dtype, 1, "C")
        self.offsets_type = types.Array(from_dtype(OFFSET), 1, "C")
        super().__init__(name=f"gputree.Rows({dtype})")

    def __reduce__(self):
        """Pickle the type by its dtype so cached ``@njit`` functions reload."""
        return rows_type, (self.dtype,)


@cache
def rows_type(dtype):
    """Return the Numba type of rows with values of Numba type ``dtype``."""
    return RowsType(dtype)


@typeof_impl.register(Rows)
def _typeof_rows(rows, context):
    """Give :class:`Rows` instances their Numba type."""
    return rows_type(from_dtype(rows.values.dtype))


@register_model(RowsType)
class _RowsModel(models.StructModel):
    """Numba data model storing the flat ``values`` and ``offsets`` arrays."""

    def __init__(self, manager, fe_type):
        """Store the values and offsets arrays."""
        members = [("values", fe_type.values_type), ("offsets", fe_type.offsets_type)]
        super().__init__(manager, fe_type, members)


make_attribute_wrapper(RowsType, "values", "values")
make_attribute_wrapper(RowsType, "offsets", "offsets")


@unbox(RowsType)
def _unbox_rows(typ, obj, c):
    """Unbox the values and offsets arrays of a Python :class:`Rows`."""
    rows = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    failed = cgutils.alloca_once_value(c.builder, cgutils.false_bit)
    for name, kind in (("values", typ.values_type), ("offsets", typ.offsets_type)):
        attribute = c.pyapi.object_getattr_string(obj, name)
        with c.builder.if_else(cgutils.is_null(c.builder, attribute)) as (
            missing,
            present,
        ):
            with missing:
                c.builder.store(cgutils.true_bit, failed)
            with present:
                native = c.unbox(kind, attribute)
                c.pyapi.decref(attribute)
                with c.builder.if_then(native.is_error):
                    c.builder.store(cgutils.true_bit, failed)
                setattr(rows, name, native.value)
    return NativeValue(rows._getvalue(), is_error=c.builder.load(failed))


@box(RowsType)
def _box_rows(typ, value, c):
    """Box native rows into a Python :class:`Rows` of the same arrays."""
    rows = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    values = c.box(typ.values_type, rows.values)
    offsets = c.box(typ.offsets_type, rows.offsets)
    constructor = c.pyapi.unserialize(c.pyapi.serialize_object(Rows))
    result = c.pyapi.call_function_objargs(constructor, (values, offsets))
    for item in (values, offsets, constructor):
        c.pyapi.decref(item)
    return result


@overload(len)
def _len_rows(rows):
    """Compile ``len(rows)``."""
    if isinstance(rows, RowsType):
        return lambda rows: len(rows.offsets) - 1
    return None


@overload(operator.getitem)
def _getitem_rows(rows, item):
    """Compile ``rows[i]`` for an integer ``i``, negative from the end."""
    if not isinstance(rows, RowsType) or not isinstance(item, types.Integer):
        return None

    def implementation(rows, item):
        """Return row ``item`` as a slice of the values."""
        n = len(rows.offsets) - 1
        # As int64: an unsigned index (a prange variable) plus a signed count
        # would be typed float64.
        index = np.int64(item)
        row = index + n if index < 0 else index
        if row < 0 or row >= n:
            raise IndexError("row index out of range")
        return rows.values[rows.offsets[row] : rows.offsets[row + 1]]

    return implementation


@overload_attribute(RowsType, "counts")
def _counts_rows(rows):
    """Compile ``rows.counts``."""
    return lambda rows: rows.offsets[1:] - rows.offsets[:-1]


@intrinsic
def _make_rows(typingctx, values, offsets):
    """Construct a native :class:`Rows` struct in ``@njit`` nopython mode."""
    if (
        not isinstance(values, types.Array)
        or values.ndim != 1
        or values.layout != "C"
        or not isinstance(offsets, types.Array)
        or offsets.ndim != 1
        or offsets.layout != "C"
        or offsets.dtype != from_dtype(OFFSET)
    ):
        return None
    rt = rows_type(values.dtype)
    sig = rt(values, offsets)

    def codegen(context, builder, signature, args):
        vals_arg, offs_arg = args
        vals_ty, offs_ty = signature.args
        context.nrt.incref(builder, vals_ty, vals_arg)
        context.nrt.incref(builder, offs_ty, offs_arg)
        rows = cgutils.create_struct_proxy(rt)(context, builder)
        rows.values = vals_arg
        rows.offsets = offs_arg
        return rows._getvalue()

    return sig, codegen


# Shared compile-time argument checks ----------------------------------------------


def _require_coordinates(value, name):
    """Raise ``TypingError`` unless ``value`` is an array of real numbers."""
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


def _constant_flag(value, name):
    """Return the compile-time value of a boolean flag argument."""
    if isinstance(value, bool):
        return value
    if isinstance(value, types.Omitted):
        return bool(value.value)
    if isinstance(value, types.BooleanLiteral | types.IntegerLiteral):
        return bool(value.literal_value)
    raise TypingError(f"{name} must be a constant True or False in @njit code")


# gpuKDTree (KDTree) Numba support (object-mode bridge to GPU engine) --------------


class KDTreeNumbaType(types.Type):
    """Numba type of :class:`gputree.gpuKDTree`, whose coordinates are float32."""

    def __init__(self, dtype):
        """Create the type for coordinates of Numba type ``dtype``."""
        self.dtype = dtype
        super().__init__(name=f"gputree.gpuKDTree({dtype})")

    def __reduce__(self):
        """Pickle the type by its dtype so cached kernels can be reloaded."""
        return tree_type, (self.dtype,)


@cache
def tree_type(dtype):
    """Return the Numba type for GPU trees with coordinates of Numba type ``dtype``."""
    return KDTreeNumbaType(dtype)


@typeof_impl.register(gpuKDTree)
def _typeof_tree(tree, context):
    """Give :class:`gputree.gpuKDTree` instances their Numba type."""
    return tree_type(from_dtype(tree._engine.dtype))


@register_model(KDTreeNumbaType)
class _TreeModel(models.StructModel):
    """Numba data model storing a reference to the Python GPU tree and its size."""

    def __init__(self, manager, fe_type):
        """Register the Python owner reference and point count."""
        members = [
            ("owner", types.MemInfoPointer(types.voidptr)),
            ("size", types.int64),
        ]
        super().__init__(manager, fe_type, members)


make_attribute_wrapper(KDTreeNumbaType, "size", "_size")


@unbox(KDTreeNumbaType)
def _unbox_tree(typ, obj, c):
    """Unbox a Python GPU tree into a reference to it and its size."""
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
    """Box a compiled GPU tree back into the Python object it came from."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    obj = c.context.nrt.meminfo_data(c.builder, tree.owner)
    c.pyapi.incref(obj)
    c.context.nrt.decref(c.builder, typ, value)
    return obj


@overload(gpuKDTree)
def _construct(data):
    """Compile ``gpuKDTree(...)`` / ``KDTree(...)`` inside ``@njit`` in object mode."""
    _require_coordinates(data, "data")
    result_type = tree_type(types.float32)

    def implementation(data):
        """Build the GPU tree in object mode."""
        with objmode(tree=result_type):
            tree = gpuKDTree(data)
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
    """Compile ``gpu_tree.query`` for ``@njit`` callers as an object-mode call."""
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
        """Search with the Python GPU tree in object mode."""
        with objmode(distances=distance_type, indices=index_type, counts=count_type):
            distances, indices, counts = tree.query(
                X, k, p, eps, distance_upper_bound, return_sorted, walk
            )
        return distances, indices, counts

    return implementation


@overload_method(KDTreeNumbaType, "query_radius")
@overload_method(KDTreeNumbaType, "query_radius_parallel")
def _query_radius(
    tree,
    X,
    r,
    p=2.0,
    eps=0.0,
    return_sorted=False,
    walk="auto",
    return_distance=False,
):
    """Compile ``gpu_tree.query_radius`` for ``@njit`` callers in object mode."""
    _require_coordinates(X, "queries")
    _require_radii(r)
    distance = _constant_flag(return_distance, "return_distance")
    index_rows = rows_type(types.int32)
    distance_rows = rows_type(types.float32)
    count_type = types.Array(types.int32, 1, "C")

    if distance:

        def implementation(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            walk="auto",
            return_distance=False,
        ):
            """List matches and distances with the Python GPU tree in object mode."""
            with objmode(
                distances=distance_rows, indices=index_rows, counts=count_type
            ):
                distances, indices, counts = tree.query_radius(
                    X, r, p, eps, return_sorted, walk, True
                )
            return distances, indices, counts

    else:

        def implementation(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            walk="auto",
            return_distance=False,
        ):
            """List matches with the Python GPU tree in object mode."""
            with objmode(indices=index_rows, counts=count_type):
                indices, counts = tree.query_radius(
                    X, r, p, eps, return_sorted, walk, False
                )
            return indices, counts

    return implementation


@overload_method(KDTreeNumbaType, "query_length")
def _query_length(tree, X, r, p=2.0, eps=0.0, walk="auto"):
    """Compile ``gpu_tree.query_length`` for ``@njit`` callers in object mode."""
    _require_coordinates(X, "queries")
    _require_radii(r)
    count_type = types.Array(types.int32, 1, "C")

    def implementation(tree, X, r, p=2.0, eps=0.0, walk="auto"):
        """Count with the Python GPU tree in object mode."""
        with objmode(counts=count_type):
            counts = tree.query_length(X, r, p, eps, walk)
        return counts  # noqa: RET504  (objmode needs a named result)

    return implementation


@overload_attribute(KDTreeNumbaType, "size")
def _size(tree):
    """Compile the ``gpu_tree.size`` attribute."""
    return lambda tree: tree._size


def _object_mode_attribute(name, result_type):
    """Register an attribute that is read from the Python GPU tree in object mode."""

    @overload_attribute(KDTreeNumbaType, name)
    def getter(tree):
        """Compile the attribute read for one GPU tree type."""
        typ = result_type(tree)

        def implementation(tree):
            """Read the attribute from the Python GPU tree in object mode."""
            with objmode(value=typ):
                value = getattr(tree, name)
            return value  # noqa: RET504  (objmode needs a named result)

        return implementation


_object_mode_attribute("data", lambda tree: types.Array(types.float32, 2, "C"))
_object_mode_attribute("idx", lambda tree: types.Array(types.int32, 1, "C"))


# Precompiled external-symbol dispatch for heavy cpuKDTree kernels -----------------

_F32_1D = types.Array(types.float32, 1, "C")
_F32_2D = types.Array(types.float32, 2, "C")
_F32_3D = types.Array(types.float32, 3, "C")
_I32_1D = types.Array(types.int32, 1, "C")

_KERNEL_LOCK = threading.Lock()
_KERNEL_REGISTRY = {}


class _ReloadKernel:
    """Picklable Numba ``reload_init`` hook registering a precompiled CPU kernel."""

    def __init__(self, kind, spec):
        """Store kernel ``kind`` and specialization ``spec``."""
        self.kind = kind
        self.spec = spec

    def __call__(self):
        """Ensure the precompiled external symbol is registered in LLVM JIT."""
        _ensure_kernel_symbol(self.kind, self.spec)

    def __hash__(self):
        """Hash by ``(kind, spec)`` so ``library._reload_init`` deduplicates hooks."""
        return hash((self.kind, self.spec))

    def __eq__(self, other):
        """Compare equality by ``(kind, spec)``."""
        return (
            isinstance(other, _ReloadKernel)
            and self.kind == other.kind
            and self.spec == other.spec
        )

    def __reduce__(self):
        """Pickle cleanly for cached user ``@njit(cache=True)`` functions."""
        return _ReloadKernel, (self.kind, self.spec)


def _resolve_kernel_spec(kind, spec):
    """Return ``(dispatcher, arg_sig, symbol_name)`` for one CPU kernel."""
    if kind == "build":
        from ._cpu_build import build_tree_cpu_njit

        return build_tree_cpu_njit, (_F32_2D,), "gputree_njit_build_f32"
    if kind == "scatter":
        from ._cpu_build import scatter_original_points

        return scatter_original_points, (_F32_2D, _I32_1D), "gputree_njit_scatter_f32"
    if kind == "knn":
        from ._cpu_search import njit_knn_kernel

        k_mode = spec
        sig = (
            _F32_2D,
            _I32_1D,
            _F32_3D,
            _I32_1D,
            _F32_1D,
            _F32_2D,
            types.int64,
            types.float64,
            types.boolean,
        )
        return njit_knn_kernel(k_mode), sig, f"gputree_njit_knn_m{k_mode}"
    if kind == "rcnt":
        from ._cpu_search import njit_radius_counts_kernel

        is_scalar = spec
        r_ty = types.float64 if is_scalar else _F32_1D
        sig = (_F32_2D, _F32_3D, _I32_1D, _F32_1D, _F32_2D, r_ty)
        return (
            njit_radius_counts_kernel(is_scalar),
            sig,
            f"gputree_njit_rcnt_s{int(is_scalar)}",
        )
    if kind == "rfill":
        from ._cpu_search import njit_radius_fill_kernel

        is_scalar, order_code, write_d2 = spec
        r_ty = types.float64 if is_scalar else _F32_1D
        sig = (
            _F32_2D,
            _I32_1D,
            _F32_3D,
            _I32_1D,
            _F32_1D,
            _F32_2D,
            r_ty,
            _I32_1D,
            types.int64,
        )
        tag = "dyn" if order_code < 0 else str(order_code)
        sym = f"gputree_njit_rfill_s{int(is_scalar)}_o{tag}_w{int(write_d2)}"
        return njit_radius_fill_kernel(is_scalar, order_code, write_d2), sig, sym
    raise ValueError(f"unknown precompiled kernel kind: {kind!r}")


def _ensure_kernel_symbol(kind, spec):
    """Load/compile one cached CPU kernel and bind its stable LLVM JIT symbol."""
    key = (kind, spec)
    entry = _KERNEL_REGISTRY.get(key)
    if entry is not None:
        return entry
    with _KERNEL_LOCK:
        entry = _KERNEL_REGISTRY.get(key)
        if entry is not None:
            return entry
        dispatcher, arg_sig, sym = _resolve_kernel_spec(kind, spec)
        cres = dispatcher.overloads.get(arg_sig)
        if cres is None:
            dispatcher.compile(arg_sig)
            cres = dispatcher.overloads[arg_sig]
        addr = cres.library.get_pointer_to_function(cres.fndesc.llvm_func_name)
        if addr == 0:
            raise RuntimeError(f"failed to resolve native symbol for {sym}")
        ll.add_symbol(sym, addr)
        entry = (sym, cres)
        _KERNEL_REGISTRY[key] = entry
        return entry


def _emit_precompiled_call(kind, spec, sym, context, builder, signature, args):
    """Emit a native Numba ABI call to precompiled external symbol ``sym``."""
    fnty = context.call_conv.get_function_type(signature.return_type, signature.args)
    module = builder.module
    fn = module.globals.get(sym)
    if fn is None:
        fn = ir.Function(module, fnty, name=sym)
    lib = getattr(context, "active_code_library", None)
    if lib is not None:
        lib._reload_init.add(_ReloadKernel(kind, spec))
    status, retval = context.call_conv.call_function(
        builder, fn, signature.return_type, signature.args, args
    )
    with cgutils.if_unlikely(builder, status.is_error):
        context.call_conv.return_status_propagate(builder, status)
    return impl_ret_new_ref(context, builder, signature.return_type, retval)


@intrinsic
def _call_build_cpu_njit(typingctx, points):
    """Call precompiled ``build_tree_cpu_njit`` without linking its LLVM bitcode."""
    sym, cres = _ensure_kernel_symbol("build", None)

    def codegen(context, builder, signature, args):
        return _emit_precompiled_call(
            "build", None, sym, context, builder, signature, args
        )

    return cres.signature, codegen


@intrinsic
def _call_scatter_cpu_njit(typingctx, points, ids):
    """Call precompiled ``scatter_original_points`` without linking bitcode."""
    sym, cres = _ensure_kernel_symbol("scatter", None)

    def codegen(context, builder, signature, args):
        return _emit_precompiled_call(
            "scatter", None, sym, context, builder, signature, args
        )

    return cres.signature, codegen


@cache
def _knn_call_intrinsic(k_mode: int):
    """Return a cached intrinsic calling precompiled ``njit_knn_kernel(k_mode)``."""

    @intrinsic
    def _call_knn(typingctx, pts, ids, boxes, sa, sv, q, k, bound, sort):
        sym, cres = _ensure_kernel_symbol("knn", k_mode)

        def codegen(context, builder, signature, args):
            return _emit_precompiled_call(
                "knn", k_mode, sym, context, builder, signature, args
            )

        return cres.signature, codegen

    return _call_knn


@cache
def _rcnt_call_intrinsic(is_scalar: bool):
    """Return a cached intrinsic calling precompiled ``njit_radius_counts_kernel``."""

    @intrinsic
    def _call_rcnt(typingctx, pts, boxes, sa, sv, q, radii):
        sym, cres = _ensure_kernel_symbol("rcnt", is_scalar)

        def codegen(context, builder, signature, args):
            return _emit_precompiled_call(
                "rcnt", is_scalar, sym, context, builder, signature, args
            )

        return cres.signature, codegen

    return _call_rcnt


@cache
def _rfill_call_intrinsic(is_scalar: bool, order_code: int, write_d2: bool):
    """Return a cached intrinsic calling precompiled ``njit_radius_fill_kernel``."""
    spec = (is_scalar, order_code, write_d2)

    @intrinsic
    def _call_rfill(typingctx, pts, ids, boxes, sa, sv, q, radii, counts, order):
        sym, cres = _ensure_kernel_symbol("rfill", spec)

        def codegen(context, builder, signature, args):
            return _emit_precompiled_call(
                "rfill", spec, sym, context, builder, signature, args
            )

        return cres.signature, codegen

    return _call_rfill


# cpuKDTree Numba support (100% native nopython mode — zero objmode) ---------------

_CPU_FIELDS = (
    ("_points", "points", _F32_2D),
    ("_ids", "ids", _I32_1D),
    ("_split_axes", "split_axes", _I32_1D),
    ("_split_values", "split_values", _F32_1D),
    ("_boxes", "boxes", _F32_3D),
)


class CPUKDTreeNumbaType(types.Type):
    """Native nopython Numba type of :class:`gputree.cpuKDTree`."""

    def __init__(self, dtype):
        """Create the type for coordinates of Numba type ``dtype``."""
        self.dtype = dtype
        super().__init__(name=f"gputree.cpuKDTree({dtype})")

    def __reduce__(self):
        """Pickle the type by its dtype so cached ``@njit`` functions reload."""
        return cpu_tree_type, (self.dtype,)


@cache
def cpu_tree_type(dtype):
    """Return the Numba type for CPU trees with coordinates of Numba type ``dtype``."""
    return CPUKDTreeNumbaType(dtype)


@typeof_impl.register(cpuKDTree)
def _typeof_cpu_tree(tree, context):
    """Give :class:`gputree.cpuKDTree` instances their native Numba type."""
    return cpu_tree_type(from_dtype(tree._dtype))


@register_model(CPUKDTreeNumbaType)
class _CPUTreeModel(models.StructModel):
    """Native Numba struct holding the five host arrays of a :class:`cpuKDTree`."""

    def __init__(self, manager, fe_type):
        """Store all box-tree arrays and point count natively."""
        members = [
            ("points", _F32_2D),
            ("ids", _I32_1D),
            ("split_axes", _I32_1D),
            ("split_values", _F32_1D),
            ("boxes", _F32_3D),
            ("size", types.int64),
        ]
        super().__init__(manager, fe_type, members)


for _py_attr, _struct_attr, _ in _CPU_FIELDS:
    make_attribute_wrapper(CPUKDTreeNumbaType, _struct_attr, _py_attr)
make_attribute_wrapper(CPUKDTreeNumbaType, "size", "_size")


@unbox(CPUKDTreeNumbaType)
def _unbox_cpu_tree(typ, obj, c):
    """Unbox a Python :class:`cpuKDTree` directly into its native arrays."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder)
    failed = cgutils.alloca_once_value(c.builder, cgutils.false_bit)
    for py_attr, struct_attr, kind in _CPU_FIELDS:
        attr = c.pyapi.object_getattr_string(obj, py_attr)
        with c.builder.if_else(cgutils.is_null(c.builder, attr)) as (missing, present):
            with missing:
                c.builder.store(cgutils.true_bit, failed)
            with present:
                native = c.unbox(kind, attr)
                c.pyapi.decref(attr)
                with c.builder.if_then(native.is_error):
                    c.builder.store(cgutils.true_bit, failed)
                setattr(tree, struct_attr, native.value)
    size_attr = c.pyapi.object_getattr_string(obj, "size")
    with c.builder.if_else(cgutils.is_null(c.builder, size_attr)) as (
        missing,
        present,
    ):
        with missing:
            c.builder.store(cgutils.true_bit, failed)
        with present:
            native = c.unbox(types.int64, size_attr)
            c.pyapi.decref(size_attr)
            with c.builder.if_then(native.is_error):
                c.builder.store(cgutils.true_bit, failed)
            tree.size = native.value
    return NativeValue(tree._getvalue(), is_error=c.builder.load(failed))


@box(CPUKDTreeNumbaType)
def _box_cpu_tree(typ, value, c):
    """Box native CPU tree arrays into a Python :class:`cpuKDTree`."""
    tree = cgutils.create_struct_proxy(typ)(c.context, c.builder, value=value)
    boxed = [
        c.box(kind, getattr(tree, struct_attr)) for _, struct_attr, kind in _CPU_FIELDS
    ]
    cls_obj = c.pyapi.unserialize(c.pyapi.serialize_object(cpuKDTree))
    factory = c.pyapi.object_getattr_string(cls_obj, "_from_arrays")
    result = c.pyapi.call_function_objargs(factory, tuple(boxed))
    for item in boxed:
        c.pyapi.decref(item)
    c.pyapi.decref(factory)
    c.pyapi.decref(cls_obj)
    return result


@intrinsic
def _make_cpu_tree(typingctx, points, ids, split_axes, split_values, boxes, size):
    """Construct a native :class:`CPUKDTreeNumbaType` struct in nopython mode."""
    rt = cpu_tree_type(types.float32)
    sig = rt(_F32_2D, _I32_1D, _I32_1D, _F32_1D, _F32_3D, types.int64)

    def codegen(context, builder, signature, args):
        arr_args = args[:5]
        arr_tys = signature.args[:5]
        for ty, val in zip(arr_tys, arr_args, strict=True):
            context.nrt.incref(builder, ty, val)
        tree = cgutils.create_struct_proxy(rt)(context, builder)
        tree.points = args[0]
        tree.ids = args[1]
        tree.split_axes = args[2]
        tree.split_values = args[3]
        tree.boxes = args[4]
        tree.size = args[5]
        return tree._getvalue()

    return sig, codegen


def _as_points_f32_njit(data):
    """Convert a 2-D real array to C-contiguous float32 in nopython mode."""
    raise NotImplementedError


@overload(_as_points_f32_njit)
def _ol_as_points_f32_njit(data):
    if data.ndim != 2:
        raise TypingError(f"data must be 2-D, got {data.ndim}-D array")
    if data.dtype == types.float32 and data.layout == "C":

        def impl_fast(data):
            n, m = data.shape
            if m <= 0:
                raise ValueError("data must have shape (n, m) with m > 0")
            if n > _INDEX_MAX_I64:
                raise OverflowError("trees hold at most 2**31 - 1 points")
            return data

        return impl_fast

    def impl_copy(data):
        n, m = data.shape
        if m <= 0:
            raise ValueError("data must have shape (n, m) with m > 0")
        if n > _INDEX_MAX_I64:
            raise OverflowError("trees hold at most 2**31 - 1 points")
        out = np.empty((n, m), dtype=np.float32)
        for i in range(n):
            for d in range(m):
                out[i, d] = np.float32(data[i, d])
        return out

    return impl_copy


def _as_queries_f32_njit(X, m):
    """Validate and convert query coordinates to C-contiguous ``(q, m)`` float32."""
    raise NotImplementedError


@overload(_as_queries_f32_njit)
def _ol_as_queries_f32_njit(X, m):
    _require_coordinates(X, "queries")
    if X.ndim == 2 and X.dtype == types.float32 and X.layout == "C":

        def impl_2d_fast(X, m):
            if X.size % m != 0:
                raise ValueError("query size is not a multiple of the dimension")
            q = X if X.shape[1] == m else X.reshape(-1, m)
            nq = q.shape[0]
            for i in range(nq):
                for d in range(m):
                    if not math.isfinite(q[i, d]):
                        raise ValueError("queries must contain only finite coordinates")
            return q

        return impl_2d_fast

    if X.ndim == 1:

        def impl_1d(X, m):
            n_el = X.shape[0]
            if n_el % m != 0:
                raise ValueError("query size is not a multiple of the dimension")
            nq = n_el // m
            out = np.empty((nq, m), dtype=np.float32)
            idx = 0
            for i in range(nq):
                for d in range(m):
                    v = np.float32(X[idx])
                    if not math.isfinite(v):
                        raise ValueError("queries must contain only finite coordinates")
                    out[i, d] = v
                    idx += 1
            return out

        return impl_1d

    if X.ndim == 2:

        def impl_2d_copy(X, m):
            r0, c0 = X.shape
            n_el = r0 * c0
            if n_el % m != 0:
                raise ValueError("query size is not a multiple of the dimension")
            nq = n_el // m
            out = np.empty((nq, m), dtype=np.float32)
            if c0 == m:
                for i in range(nq):
                    for d in range(m):
                        v = np.float32(X[i, d])
                        if not math.isfinite(v):
                            raise ValueError(
                                "queries must contain only finite coordinates"
                            )
                        out[i, d] = v
            else:
                k = 0
                for i in range(r0):
                    for j in range(c0):
                        v = np.float32(X[i, j])
                        if not math.isfinite(v):
                            raise ValueError(
                                "queries must contain only finite coordinates"
                            )
                        out[k // m, k % m] = v
                        k += 1
            return out

        return impl_2d_copy

    def impl_nd(X, m):
        n_el = X.size
        if n_el % m != 0:
            raise ValueError("query size is not a multiple of the dimension")
        nq = n_el // m
        flat = np.ascontiguousarray(X).reshape(n_el)
        out = np.empty((nq, m), dtype=np.float32)
        idx = 0
        for i in range(nq):
            for d in range(m):
                v = np.float32(flat[idx])
                if not math.isfinite(v):
                    raise ValueError("queries must contain only finite coordinates")
                out[i, d] = v
                idx += 1
        return out

    return impl_nd


def _literal_str(value):
    """Return a compile-time string value when ``value`` is omitted or literal."""
    if isinstance(value, str):
        return value
    if isinstance(value, types.Omitted) and isinstance(value.value, str):
        return value.value
    if isinstance(value, types.StringLiteral):
        return value.literal_value
    return None


def _literal_float(value):
    """Return a compile-time float value when ``value`` is omitted or literal."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, types.Omitted) and isinstance(value.value, int | float):
        return float(value.value)
    if isinstance(value, types.IntegerLiteral):
        return float(value.literal_value)
    return None


def _literal_int(value):
    """Return a compile-time int value when ``value`` is omitted or literal."""
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, types.Omitted) and isinstance(value.value, int):
        return int(value.value)
    if isinstance(value, types.IntegerLiteral):
        return int(value.literal_value)
    return None


def _literal_order_code(value):
    """Resolve compile-time ``return_sorted`` to ``_ORDER_*`` or ``-1`` if dynamic."""
    if isinstance(value, bool | str):
        raw = value
    elif isinstance(value, types.Omitted):
        raw = value.value
    elif isinstance(value, types.BooleanLiteral | types.StringLiteral):
        raw = value.literal_value
    else:
        return -1
    if isinstance(raw, bool):
        return _ORDER_INDEX if raw else _ORDER_NONE
    if raw == "index":
        return _ORDER_INDEX
    if raw == "distance":
        return _ORDER_DISTANCE
    return -1


def _are_valid_literal_params(p, eps, walk):
    """Return True when ``p``, ``eps``, and ``walk`` are known-valid constants."""
    p_lit = _literal_float(p)
    eps_lit = _literal_float(eps)
    walk_lit = _literal_str(walk)
    return (
        p_lit == 2.0
        and eps_lit is not None
        and eps_lit >= 0.0
        and walk_lit in ("auto", "stack", "warp")
    )


def _check_search_params_njit(p, eps, walk):
    """Validate common search parameters in nopython mode."""
    raise NotImplementedError


@overload(_check_search_params_njit, prefer_literal=True)
def _ol_check_search_params_njit(p, eps, walk):
    p_lit = _literal_float(p)
    eps_lit = _literal_float(eps)
    walk_lit = _literal_str(walk)

    if walk_lit is not None and walk_lit not in ("auto", "stack", "warp"):

        def impl_bad_walk(p, eps, walk):
            raise ValueError("walk must be one of ('auto', 'stack', 'warp')")

        return impl_bad_walk

    if p_lit is not None:
        if not (p_lit >= 1.0):

            def impl_bad_p_range(p, eps, walk):
                raise ValueError("p must be in [1, inf]")

            return impl_bad_p_range
        if p_lit != 2.0:

            def impl_bad_p_val(p, eps, walk):
                raise ValueError("only the Euclidean norm (p = 2) is supported for now")

            return impl_bad_p_val

    if eps_lit is not None and not (eps_lit >= 0.0):

        def impl_bad_eps(p, eps, walk):
            raise ValueError("eps must be nonnegative")

        return impl_bad_eps

    if p_lit is not None and eps_lit is not None and walk_lit is not None:

        def impl_noop(p, eps, walk):
            return None

        return impl_noop

    if walk_lit is not None:

        def impl_numeric_only(p, eps, walk):
            pf = float(p)
            if not (pf >= 1.0):
                raise ValueError("p must be in [1, inf]")
            if pf != 2.0:
                raise ValueError("only the Euclidean norm (p = 2) is supported for now")
            if not (float(eps) >= 0.0):
                raise ValueError("eps must be nonnegative")

        return impl_numeric_only

    def impl_full(p, eps, walk):
        pf = float(p)
        if not (pf >= 1.0):
            raise ValueError("p must be in [1, inf]")
        if pf != 2.0:
            raise ValueError("only the Euclidean norm (p = 2) is supported for now")
        if not (float(eps) >= 0.0):
            raise ValueError("eps must be nonnegative")
        if walk != "auto" and walk != "stack" and walk != "warp":
            raise ValueError("walk must be one of ('auto', 'stack', 'warp')")

    return impl_full


def _radius_order_njit(return_sorted):
    """Map ``return_sorted`` to integer order constant in nopython mode."""
    raise NotImplementedError


@overload(_radius_order_njit, prefer_literal=True)
def _ol_radius_order_njit(return_sorted):
    lit = _literal_order_code(return_sorted)
    if lit >= 0:

        def impl_const(return_sorted):
            return lit

        return impl_const
    if isinstance(return_sorted, types.Boolean | types.BooleanLiteral):

        def impl_bool(return_sorted):
            return _ORDER_INDEX if return_sorted else _ORDER_NONE

        return impl_bool
    if isinstance(return_sorted, types.UnicodeType | types.StringLiteral):

        def impl_str(return_sorted):
            if return_sorted == "index":
                return _ORDER_INDEX
            if return_sorted == "distance":
                return _ORDER_DISTANCE
            raise ValueError("return_sorted must be False, True, 'index' or 'distance'")

        return impl_str
    raise TypingError(f"return_sorted must be bool or str, got {return_sorted}")


def _norm_radii_array_njit(r, n_q):
    """Normalize a floating radius array to 1-D C-contiguous float32."""
    raise NotImplementedError


@overload(_norm_radii_array_njit)
def _ol_norm_radii_array_njit(r, n_q):
    if r.ndim == 0:

        def impl_0d(r, n_q):
            val = abs(np.float32(r.item()))
            out = np.empty(n_q, dtype=np.float32)
            for i in range(n_q):
                out[i] = val
            return out

        return impl_0d

    if r.ndim == 1:

        def impl_1d(r, n_q):
            rn = r.shape[0]
            if rn == n_q:
                out = np.empty(n_q, dtype=np.float32)
                for i in range(n_q):
                    out[i] = abs(np.float32(r[i]))
                return out
            if rn == 1:
                val = abs(np.float32(r[0]))
                out = np.empty(n_q, dtype=np.float32)
                for i in range(n_q):
                    out[i] = val
                return out
            raise ValueError("radii shape cannot be broadcast to queries")

        return impl_1d

    def impl_nd(r, n_q):
        if r.size == 1:
            flat = np.ascontiguousarray(r).reshape(1)
            val = abs(np.float32(flat[0]))
            out = np.empty(n_q, dtype=np.float32)
            for i in range(n_q):
                out[i] = val
            return out
        raise ValueError("radii shape cannot be broadcast to queries")

    return impl_nd


@overload(cpuKDTree)
def _construct_cpu(data):
    """Compile ``cpuKDTree(data)`` 100% natively in nopython mode."""
    _require_coordinates(data, "data")
    if data.ndim != 2:
        raise TypingError(f"data must have shape (n, m), got {data.ndim}-D array")

    def implementation(data):
        pts_in = _as_points_f32_njit(data)
        pts, ids, sa, sv, boxes = _call_build_cpu_njit(pts_in)
        return _make_cpu_tree(pts, ids, sa, sv, boxes, np.int64(pts.shape[0]))

    return implementation


@overload_attribute(CPUKDTreeNumbaType, "size")
def _cpu_size(tree):
    """Compile ``cpu_tree.size`` natively."""
    return lambda tree: tree._size


@overload_attribute(CPUKDTreeNumbaType, "idx")
def _cpu_idx(tree):
    """Compile ``cpu_tree.idx`` natively."""
    return lambda tree: tree._ids.copy()


@overload_attribute(CPUKDTreeNumbaType, "data")
def _cpu_data(tree):
    """Compile ``cpu_tree.data`` natively."""

    def implementation(tree):
        if tree._size == 0:
            return np.empty((0, tree._points.shape[1]), dtype=np.float32)
        return _call_scatter_cpu_njit(tree._points, tree._ids)

    return implementation


@overload_method(CPUKDTreeNumbaType, "query", prefer_literal=True)
@overload_method(CPUKDTreeNumbaType, "query_parallel", prefer_literal=True)
def _cpu_query(
    tree,
    X,
    k=1,
    p=2.0,
    eps=0.0,
    distance_upper_bound=np.inf,
    return_sorted=True,
    walk="auto",
):
    """Compile ``cpu_tree.query`` natively in nopython mode."""
    _require_coordinates(X, "queries")
    if isinstance(k, types.Boolean | types.BooleanLiteral):
        raise TypingError("k must be an integer, not bool")
    if not isinstance(k, types.Integer | types.Omitted):
        raise TypingError(f"k must be an integer, got {k}")
    k_lit = _literal_int(k)
    k_mode = 1 if k_lit == 1 else (2 if (k_lit is not None and k_lit > 1) else 0)
    knn_call = _knn_call_intrinsic(k_mode)
    skip_checks = _are_valid_literal_params(p, eps, walk)

    if skip_checks:

        def impl_fast(
            tree,
            X,
            k=1,
            p=2.0,
            eps=0.0,
            distance_upper_bound=np.inf,
            return_sorted=True,
            walk="auto",
        ):
            ki = np.int64(k)
            if ki < 1:
                raise ValueError("k must be positive")
            bound = float(distance_upper_bound)
            if math.isnan(bound):
                raise ValueError("distance_upper_bound must not be NaN")
            bound = abs(bound)
            q = _as_queries_f32_njit(X, tree._points.shape[1])
            return knn_call(
                tree._points,
                tree._ids,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                ki,
                bound,
                bool(return_sorted),
            )

        return impl_fast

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
        ki = np.int64(k)
        if ki < 1:
            raise ValueError("k must be positive")
        _check_search_params_njit(p, eps, walk)
        bound = float(distance_upper_bound)
        if math.isnan(bound):
            raise ValueError("distance_upper_bound must not be NaN")
        bound = abs(bound)
        q = _as_queries_f32_njit(X, tree._points.shape[1])
        return knn_call(
            tree._points,
            tree._ids,
            tree._boxes,
            tree._split_axes,
            tree._split_values,
            q,
            ki,
            bound,
            bool(return_sorted),
        )

    return implementation


@overload_method(CPUKDTreeNumbaType, "query_length", prefer_literal=True)
def _cpu_query_length(tree, X, r, p=2.0, eps=0.0, walk="auto"):
    """Compile ``cpu_tree.query_length`` natively in nopython mode."""
    _require_coordinates(X, "queries")
    _require_radii(r)
    is_array = isinstance(r, types.Array)
    count_call = _rcnt_call_intrinsic(not is_array)
    skip_checks = _are_valid_literal_params(p, eps, walk)

    if is_array:

        def impl_arr(tree, X, r, p=2.0, eps=0.0, walk="auto"):
            if not skip_checks:
                _check_search_params_njit(p, eps, walk)
            q = _as_queries_f32_njit(X, tree._points.shape[1])
            radii = _norm_radii_array_njit(r, q.shape[0])
            return count_call(
                tree._points,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                radii,
            )

        return impl_arr

    def impl_scalar(tree, X, r, p=2.0, eps=0.0, walk="auto"):
        if not skip_checks:
            _check_search_params_njit(p, eps, walk)
        q = _as_queries_f32_njit(X, tree._points.shape[1])
        rad = abs(float(np.float32(r)))
        return count_call(
            tree._points,
            tree._boxes,
            tree._split_axes,
            tree._split_values,
            q,
            rad,
        )

    return impl_scalar


@overload_method(CPUKDTreeNumbaType, "query_radius", prefer_literal=True)
@overload_method(CPUKDTreeNumbaType, "query_radius_parallel", prefer_literal=True)
def _cpu_query_radius(
    tree,
    X,
    r,
    p=2.0,
    eps=0.0,
    return_sorted=False,
    walk="auto",
    return_distance=False,
):
    """Compile ``cpu_tree.query_radius`` natively in nopython mode."""
    _require_coordinates(X, "queries")
    _require_radii(r)
    distance = _constant_flag(return_distance, "return_distance")
    is_array = isinstance(r, types.Array)
    order_code = _literal_order_code(return_sorted)
    count_call = _rcnt_call_intrinsic(not is_array)
    fill_call = _rfill_call_intrinsic(not is_array, order_code, distance)
    skip_checks = _are_valid_literal_params(p, eps, walk)

    if is_array and distance:

        def impl_ad(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            walk="auto",
            return_distance=False,
        ):
            if not skip_checks:
                _check_search_params_njit(p, eps, walk)
            order = np.int64(
                order_code if order_code >= 0 else _radius_order_njit(return_sorted)
            )
            q = _as_queries_f32_njit(X, tree._points.shape[1])
            radii = _norm_radii_array_njit(r, q.shape[0])
            counts = count_call(
                tree._points,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                radii,
            )
            offsets, out_ids, out_d2 = fill_call(
                tree._points,
                tree._ids,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                radii,
                counts,
                order,
            )
            return _make_rows(out_d2, offsets), _make_rows(out_ids, offsets), counts

        return impl_ad

    if is_array:

        def impl_a(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            walk="auto",
            return_distance=False,
        ):
            if not skip_checks:
                _check_search_params_njit(p, eps, walk)
            order = np.int64(
                order_code if order_code >= 0 else _radius_order_njit(return_sorted)
            )
            q = _as_queries_f32_njit(X, tree._points.shape[1])
            radii = _norm_radii_array_njit(r, q.shape[0])
            counts = count_call(
                tree._points,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                radii,
            )
            offsets, out_ids, _ = fill_call(
                tree._points,
                tree._ids,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                radii,
                counts,
                order,
            )
            return _make_rows(out_ids, offsets), counts

        return impl_a

    if distance:

        def impl_sd(
            tree,
            X,
            r,
            p=2.0,
            eps=0.0,
            return_sorted=False,
            walk="auto",
            return_distance=False,
        ):
            if not skip_checks:
                _check_search_params_njit(p, eps, walk)
            order = np.int64(
                order_code if order_code >= 0 else _radius_order_njit(return_sorted)
            )
            q = _as_queries_f32_njit(X, tree._points.shape[1])
            rad = abs(float(np.float32(r)))
            counts = count_call(
                tree._points,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                rad,
            )
            offsets, out_ids, out_d2 = fill_call(
                tree._points,
                tree._ids,
                tree._boxes,
                tree._split_axes,
                tree._split_values,
                q,
                rad,
                counts,
                order,
            )
            return _make_rows(out_d2, offsets), _make_rows(out_ids, offsets), counts

        return impl_sd

    def impl_s(
        tree,
        X,
        r,
        p=2.0,
        eps=0.0,
        return_sorted=False,
        walk="auto",
        return_distance=False,
    ):
        if not skip_checks:
            _check_search_params_njit(p, eps, walk)
        order = np.int64(
            order_code if order_code >= 0 else _radius_order_njit(return_sorted)
        )
        q = _as_queries_f32_njit(X, tree._points.shape[1])
        rad = abs(float(np.float32(r)))
        counts = count_call(
            tree._points,
            tree._boxes,
            tree._split_axes,
            tree._split_values,
            q,
            rad,
        )
        offsets, out_ids, _ = fill_call(
            tree._points,
            tree._ids,
            tree._boxes,
            tree._split_axes,
            tree._split_values,
            q,
            rad,
            counts,
            order,
        )
        return _make_rows(out_ids, offsets), counts

    return impl_s


__all__ = [
    "CPUKDTreeNumbaType",
    "KDTreeNumbaType",
    "RowsType",
    "_make_rows",
    "cpu_tree_type",
    "rows_type",
    "tree_type",
]
