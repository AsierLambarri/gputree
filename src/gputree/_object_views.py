"""Fast C-API materialization of CSR ``(values, offsets)`` into NumPy object arrays.

Avoids per-row Python slicing, ``offsets.tolist()`` boxing, and generator
overhead in :func:`gputree.sklearn._object_rows` by constructing 1-D NumPy
views directly via NumPy's frozen C-API table (``PyArray_NewFromDescr`` and
``PyArray_SetBaseObject``) inside a cached LLVM-compiled helper, with a runtime
ABI self-check and pure-Python fallback.
"""

from __future__ import annotations

import ctypes
from itertools import pairwise
from typing import Any

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

_NPY_ARRAY_C_CONTIGUOUS = 0x0001
_NPY_ARRAY_ALIGNED = 0x0100
_NPY_ARRAY_WRITEABLE = 0x0400

_SLOT_C_VERSION = 0
_SLOT_ARRAY_TYPE = 2
_SLOT_NEW_FROM_DESCR = 94
_SLOT_SET_BASE_OBJECT = 282
_MIN_NUMPY_C_VERSION = 0x01000009

_CAPI_PROBED = False
_CAPI_PTRS: tuple[int, int, int] | None = None


@intrinsic
def _fill_views_capi(
    typingctx,
    out_data_ptr,
    offsets,
    vals_data_ptr,
    vals_size,
    itemsize,
    flags,
    subtype_ptr,
    descr_ptr,
    base_ptr,
    fn_new_ptr,
    fn_setbase_ptr,
):
    """Populate an object ndarray's ``PyObject**`` slots with 1-D NumPy views."""
    sig = types.int32(
        types.uintp,
        types.Array(types.int64, 1, "C"),
        types.uintp,
        types.int64,
        types.int64,
        types.int32,
        types.uintp,
        types.uintp,
        types.uintp,
        types.uintp,
        types.uintp,
    )

    def codegen(context, builder, signature, args):
        (
            out_ptr_i,
            off_val,
            vals_ptr_i,
            vals_size_v,
            itemsize_v,
            flags_v,
            subtype_i,
            descr_i,
            base_i,
            fn_new_i,
            fn_setbase_i,
        ) = args
        i8p = ir.IntType(8).as_pointer()
        i8pp = i8p.as_pointer()
        i32 = ir.IntType(32)
        i64 = ir.IntType(64)
        i64p = i64.as_pointer()

        fn_new_ty = ir.FunctionType(
            i8p, [i8p, i8p, i32, i64p, i64p, i8p, i32, i8p]
        ).as_pointer()
        fn_new = builder.inttoptr(fn_new_i, fn_new_ty)
        fn_sb_ty = ir.FunctionType(i32, [i8p, i8p]).as_pointer()
        fn_sb = builder.inttoptr(fn_setbase_i, fn_sb_ty)

        out_slots = builder.inttoptr(out_ptr_i, i8pp)
        subtype = builder.inttoptr(subtype_i, i8p)
        descr = builder.inttoptr(descr_i, i8p)
        base = builder.inttoptr(base_i, i8p)
        null_p = ir.Constant(i8p, None)

        off_ary = context.make_array(signature.args[1])(context, builder, off_val)
        n_off = builder.extract_value(off_ary.shape, 0)
        n_rows = builder.sub(n_off, ir.Constant(i64, 1))
        off_data = off_ary.data

        dim_slot = cgutils.alloca_once(builder, i64)
        stride_slot = cgutils.alloca_once(builder, i64)
        builder.store(itemsize_v, stride_slot)
        rc_slot = cgutils.alloca_once_value(builder, ir.Constant(i32, 0))
        pyapi = context.get_python_api(builder)
        zero64 = ir.Constant(i64, 0)
        one64 = ir.Constant(i64, 1)

        with cgutils.for_range(builder, n_rows) as loop:
            idx = loop.index
            start = builder.load(builder.gep(off_data, [idx]))
            stop = builder.load(builder.gep(off_data, [builder.add(idx, one64)]))
            bad_lo = builder.icmp_signed("<", start, zero64)
            bad_ord = builder.icmp_signed("<", stop, start)
            bad_hi = builder.icmp_signed(">", stop, vals_size_v)
            bad = builder.or_(builder.or_(bad_lo, bad_ord), bad_hi)
            with builder.if_then(bad):
                builder.store(ir.Constant(i32, -3), rc_slot)
                loop.do_break()
            length = builder.sub(stop, start)
            builder.store(length, dim_slot)
            byte_off = builder.mul(start, itemsize_v)
            data_p = builder.inttoptr(builder.add(vals_ptr_i, byte_off), i8p)

            pyapi.incref(descr)
            arr_obj = builder.call(
                fn_new,
                [
                    subtype,
                    descr,
                    ir.Constant(i32, 1),
                    dim_slot,
                    stride_slot,
                    data_p,
                    flags_v,
                    null_p,
                ],
            )
            with builder.if_then(cgutils.is_null(builder, arr_obj)):
                builder.store(ir.Constant(i32, -1), rc_slot)
                loop.do_break()
            pyapi.incref(base)
            sb_rc = builder.call(fn_sb, [arr_obj, base])
            with builder.if_then(builder.icmp_signed("!=", sb_rc, ir.Constant(i32, 0))):
                pyapi.decref(arr_obj)
                builder.store(ir.Constant(i32, -2), rc_slot)
                loop.do_break()
            builder.store(arr_obj, builder.gep(out_slots, [idx]))

        return builder.load(rc_slot)

    return sig, codegen


@njit(cache=True)
def _fill_views_runner(
    out_ptr,
    offsets,
    vals_ptr,
    vals_size,
    itemsize,
    flags,
    subtype_ptr,
    descr_ptr,
    base_ptr,
    fn_new_ptr,
    fn_sb_ptr,
):
    """Run :func:`_fill_views_capi` from Python with warm disk caching."""
    return _fill_views_capi(
        out_ptr,
        offsets,
        vals_ptr,
        vals_size,
        itemsize,
        flags,
        subtype_ptr,
        descr_ptr,
        base_ptr,
        fn_new_ptr,
        fn_sb_ptr,
    )


def _resolve_capi() -> tuple[int, int, int] | None:
    """Resolve and validate NumPy C-API pointers once, or return None on mismatch."""
    global _CAPI_PROBED, _CAPI_PTRS
    if _CAPI_PROBED:
        return _CAPI_PTRS
    _CAPI_PROBED = True
    try:
        from numpy._core import _multiarray_umath as mu

        capsule = getattr(mu, "_ARRAY_API", None)
        if capsule is None:
            return None
        get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
        get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
        get_ptr.restype = ctypes.c_void_p
        api_ptr = get_ptr(capsule, None)
        if not api_ptr:
            return None
        table = ctypes.cast(api_ptr, ctypes.POINTER(ctypes.c_void_p))
        if int(table[_SLOT_ARRAY_TYPE]) != id(np.ndarray):
            return None
        c_ver_fn = ctypes.CFUNCTYPE(ctypes.c_uint)(int(table[_SLOT_C_VERSION]))
        if int(c_ver_fn()) < _MIN_NUMPY_C_VERSION:
            return None
        ptrs = (
            int(table[_SLOT_ARRAY_TYPE]),
            int(table[_SLOT_NEW_FROM_DESCR]),
            int(table[_SLOT_SET_BASE_OBJECT]),
        )
        # Smoke-test one tiny view to guarantee ABI & refcount parity.
        probe_vals = np.array([7, 11], dtype=np.int32)
        probe_off = np.array([0, 2], dtype=np.int64)
        probe_out = np.empty(1, dtype=object)
        flags = _NPY_ARRAY_C_CONTIGUOUS | _NPY_ARRAY_ALIGNED | _NPY_ARRAY_WRITEABLE
        rc = _fill_views_runner(
            np.uintp(probe_out.ctypes.data),
            probe_off,
            np.uintp(probe_vals.ctypes.data),
            np.int64(probe_vals.size),
            np.int64(probe_vals.dtype.itemsize),
            np.int32(flags),
            np.uintp(ptrs[0]),
            np.uintp(id(probe_vals.dtype)),
            np.uintp(id(probe_vals)),
            np.uintp(ptrs[1]),
            np.uintp(ptrs[2]),
        )
        if (
            rc != 0
            or probe_out[0] is None
            or not np.array_equal(probe_out[0], probe_vals)
            or not np.shares_memory(probe_out[0], probe_vals)
        ):
            return None
        _CAPI_PTRS = ptrs
    except Exception:
        _CAPI_PTRS = None
    return _CAPI_PTRS


def _python_object_rows(
    values: np.ndarray, offsets: np.ndarray
) -> np.ndarray[Any, np.dtype[np.object_]]:
    """Pure-Python fallback materializing 1-D views into an object array."""
    n_rows = len(offsets) - 1
    result = np.empty(n_rows, dtype=object)
    if n_rows > 0:
        result[:] = [values[start:stop] for start, stop in pairwise(offsets.tolist())]
    return result


def rows_to_object_array(
    values: np.ndarray, offsets: np.ndarray
) -> np.ndarray[Any, np.dtype[np.object_]]:
    """Materialize CSR ``(values, offsets)`` as an object array of 1-D views.

    Parameters
    ----------
    values : ndarray, shape (total,)
        C-contiguous 1-D flat values array.
    offsets : ndarray of int64, shape (n_rows + 1,)
        C-contiguous non-decreasing row boundaries into ``values``.

    Returns
    -------
    result : ndarray of object, shape (n_rows,)
        Object array where ``result[i]`` is the writable view
        ``values[offsets[i]:offsets[i + 1]]`` sharing memory with ``values``.
    """
    n_rows = len(offsets) - 1
    if n_rows == 0:
        return np.empty(0, dtype=object)
    ptrs = _resolve_capi()
    if ptrs is None or not values.flags.c_contiguous or not offsets.flags.c_contiguous:
        return _python_object_rows(values, offsets)
    result = np.empty(n_rows, dtype=object)
    base = values.base if values.base is not None else values
    flags = _NPY_ARRAY_C_CONTIGUOUS | _NPY_ARRAY_ALIGNED
    if values.flags.writeable:
        flags |= _NPY_ARRAY_WRITEABLE
    rc = _fill_views_runner(
        np.uintp(result.ctypes.data),
        offsets,
        np.uintp(values.ctypes.data),
        np.int64(values.size),
        np.int64(values.dtype.itemsize),
        np.int32(flags),
        np.uintp(ptrs[0]),
        np.uintp(id(values.dtype)),
        np.uintp(id(base)),
        np.uintp(ptrs[1]),
        np.uintp(ptrs[2]),
    )
    if rc == 0:
        return result
    if rc == -1:
        raise MemoryError("failed to allocate NumPy view in _object_rows")
    return _python_object_rows(values, offsets)


__all__ = ["rows_to_object_array"]
