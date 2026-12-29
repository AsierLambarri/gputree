"""Fast CUDA kernel launches via CUDA driver API, bypassing Numba dispatch.

:func:`launch_kernel` caches compiled Numba ``CUfunction`` handles and their
``ctypes`` ABI parameter signatures keyed by the active CUDA context and
argument layout, flattening device arrays and :class:`LaunchArrays` groups
directly into the raw scalar ABI arguments expected by Numba-compiled CUDA
kernels and invoking ``cuLaunchKernel`` with minimal GIL overhead.
"""

import ctypes
import struct
import sys
import threading

from cuda.bindings import driver
from numba_cuda_mlir import types
from numba_cuda_mlir.cuda import DeviceNDArray

from ._device import _check, context_key, numba_stream
from ._jit import ensure_cuda_registered

BLOCK = 128
"""Default threads per block of the helper kernels."""

_launchers = {}

_ARRAY = object()
"""Marks a device array in the layout of a launch."""

_ARRAYS = object()
"""Marks a :class:`LaunchArrays` group in the layout of a launch."""

_SCALAR = object()
"""Marks a plain scalar argument in the layout of a launch."""

_SCALARS = {
    types.int32: ctypes.c_int32,
    types.int64: ctypes.c_int64,
    types.uint32: ctypes.c_uint32,
    types.uint64: ctypes.c_uint64,
    types.float32: ctypes.c_float,
    types.float64: ctypes.c_double,
}

_SCALAR_PACKERS = {
    types.int32: struct.Struct("<i").pack_into,
    types.int64: struct.Struct("<q").pack_into,
    types.uint32: struct.Struct("<I").pack_into,
    types.uint64: struct.Struct("<Q").pack_into,
    types.float32: struct.Struct("<f").pack_into,
    types.float64: struct.Struct("<d").pack_into,
}

_PACK_1D = struct.Struct("<QQqqq").pack_into
_PACK_2D = struct.Struct("<QQqqqqq").pack_into
_PACK_HDR = struct.Struct("<QQq").pack_into
_PACK_I64 = struct.Struct("<q").pack_into
_LITTLE_ENDIAN = sys.byteorder == "little"

_OP_ARRAY_1D = 0
_OP_ARRAY_2D = 1
_OP_ARRAY_ND = 2
_OP_ARRAYS = 3
_OP_SCALAR = 4

_cu_launch = driver.cuLaunchKernel
_SUCCESS = driver.CUresult.CUDA_SUCCESS

_tls = threading.local()


def _param_buffer(n_params):
    """Return a thread-local ``(buf, mv, ptrs_addr)`` wired for ``n_params`` slots.

    Each parameter occupies an 8-byte slot in ``buf`` and ``ptrs[i]`` points to
    ``addressof(buf) + 8 * i``. On little-endian hosts every 4-byte or 8-byte
    scalar sits at the exact address ``ptrs[i]`` expected by ``cuLaunchKernel``,
    bypassing per-call Python ``ctypes`` tuple marshaling.
    """
    state = getattr(_tls, "state", None)
    if state is None or state[4] < n_params:
        cap = max(n_params, 64)
        buf = (ctypes.c_ubyte * (cap * 8))()
        mv = memoryview(buf).cast("B")
        base = ctypes.addressof(buf)
        ptrs = (ctypes.c_void_p * cap)(*(base + 8 * i for i in range(cap)))
        state = (buf, mv, ptrs, ctypes.addressof(ptrs), cap)
        _tls.state = state
    return state[0], state[1], state[3]


class LaunchArrays:
    """Device arrays that many launches pass together, prepared once.

    :func:`launch_kernel` works out, for every array argument, which compiled
    kernel it needs and the numbers the kernel receives (data pointer, shape,
    strides, ...). A tree passes the same six arrays to every search, so doing
    that again on every launch is wasted time on a call of one query. Wrap
    such arrays in one ``LaunchArrays`` and pass it as a single argument: it
    stands for the arrays, in order, as separate arguments of the kernel.

    The arrays must stay as they are: a device array never changes its
    pointer, shape or strides, and this object keeps the arrays alive.
    """

    __slots__ = ("arrays", "key", "flat", "raw_bytes")

    def __init__(self, *arrays):
        """Prepare the Numba device ``arrays``."""
        self.arrays = arrays
        self.key = tuple(_arg_key(arr) for arr in arrays)
        flat = tuple(_flatten((_ARRAY,) * len(arrays), arrays))
        self.flat = flat
        if _LITTLE_ENDIAN:
            parts = []
            offset = 0
            for arr in arrays:
                n_fields = 3 + 2 * arr.ndim
                parts.append(
                    struct.pack(
                        f"<QQ{'q' * (n_fields - 2)}",
                        *flat[offset : offset + n_fields],
                    )
                )
                offset += n_fields
            self.raw_bytes = b"".join(parts)
        else:
            self.raw_bytes = b""


def _arg_key(value):
    """Return a hashable key that determines the Numba type of ``value``."""
    vtype = type(value)
    if vtype is DeviceNDArray:
        flags = value._dummy.flags
        itemsize = value.dtype.itemsize
        mask = itemsize - 1
        ptr = int(value.gpu_data.device_pointer)
        strides = value.strides
        ndim = len(strides)
        if itemsize & mask:
            aligned = ptr % itemsize == 0 and all(s % itemsize == 0 for s in strides)
        elif ndim == 1:
            aligned = (ptr & mask) == 0 and (strides[0] & mask) == 0
        elif ndim == 2:
            aligned = (
                (ptr & mask) == 0
                and (strides[0] & mask) == 0
                and (strides[1] & mask) == 0
            )
        else:
            aligned = (ptr & mask) == 0 and all((s & mask) == 0 for s in strides)
        return (
            value.dtype,
            ndim,
            flags["C_CONTIGUOUS"],
            flags["F_CONTIGUOUS"],
            aligned,
        )
    if vtype is LaunchArrays:
        return value.key
    if isinstance(value, DeviceNDArray):
        flags = value._dummy.flags
        itemsize = value.dtype.itemsize
        ptr = int(value.gpu_data.device_pointer)
        aligned = ptr % itemsize == 0 and all(s % itemsize == 0 for s in value.strides)
        return (
            value.dtype,
            value.ndim,
            flags["C_CONTIGUOUS"],
            flags["F_CONTIGUOUS"],
            aligned,
        )
    return vtype


def _flatten(layout, args):
    """Flatten ``args`` into raw MLIR memref and scalar values for ``cuLaunchKernel``.

    ``layout`` holds, for every argument, :data:`_ARRAY`, :data:`_ARRAYS` or
    :data:`_SCALAR`. Matching ``ctypes`` types are precomputed once in
    :func:`_build_layout`.
    """
    flat = []
    extend = flat.extend
    append = flat.append
    for kind, value in zip(layout, args, strict=True):
        if kind is _ARRAY:
            ptr = int(value.gpu_data.device_pointer)
            itemsize = value.dtype.itemsize
            shape = value.shape
            strides = value.strides
            ndim = len(shape)
            if ndim == 1:
                extend((ptr, ptr, 0, shape[0], strides[0] // itemsize))
            elif ndim == 2:
                extend(
                    (
                        ptr,
                        ptr,
                        0,
                        shape[0],
                        shape[1],
                        strides[0] // itemsize,
                        strides[1] // itemsize,
                    )
                )
            else:
                extend((ptr, ptr, 0))
                extend(shape)
                for s in strides:
                    append(s // itemsize)
        elif kind is _ARRAYS:
            extend(value.flat)
        else:
            append(value)
    return tuple(flat)


def _expand(args):
    """Return ``args`` with every :class:`LaunchArrays` replaced by its arrays."""
    expanded = []
    for arg in args:
        if isinstance(arg, LaunchArrays):
            expanded += arg.arrays
        else:
            expanded.append(arg)
    return expanded


def _has_element_strides(array):
    """Return True when every byte stride of ``array`` is a multiple of itemsize."""
    itemsize = array.dtype.itemsize
    return all(s % itemsize == 0 for s in array.strides)


def _array_ctypes(array):
    """Return the ``ctypes`` tuple for one MLIR memref descriptor."""
    return (
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int64,
        *((ctypes.c_int64,) * (2 * array.ndim)),
    )


def _build_layout(args, arg_types):
    """Return ``(layout, c_types, pack_ops, n_params)`` or a None 4-tuple."""
    kinds = iter(arg_types)
    layout = []
    c_types = []
    pack_ops = []
    slot = 0
    for arg in args:
        if isinstance(arg, LaunchArrays):
            group = [next(kinds) for _ in arg.arrays]
            n_fields = 0
            for kind, arr in zip(group, arg.arrays, strict=True):
                if not (isinstance(kind, types.Array) and _has_element_strides(arr)):
                    return None, None, None, 0
                ct = _array_ctypes(arr)
                c_types.extend(ct)
                n_fields += len(ct)
            layout.append(_ARRAYS)
            pack_ops.append((_OP_ARRAYS, slot * 8, n_fields * 8))
            slot += n_fields
            continue
        kind = next(kinds)
        if isinstance(kind, types.Array):
            if not _has_element_strides(arg):
                return None, None, None, 0
            ct = _array_ctypes(arg)
            layout.append(_ARRAY)
            c_types.extend(ct)
            ndim = arg.ndim
            if ndim == 1:
                pack_ops.append((_OP_ARRAY_1D, slot * 8, 0))
            elif ndim == 2:
                pack_ops.append((_OP_ARRAY_2D, slot * 8, 0))
            else:
                pack_ops.append((_OP_ARRAY_ND, slot * 8, ndim))
            slot += len(ct)
        elif kind in _SCALARS:
            layout.append(_SCALAR)
            c_types.append(_SCALARS[kind])
            pack_ops.append((_OP_SCALAR, slot * 8, _SCALAR_PACKERS[kind]))
            slot += 1
        else:
            return None, None, None, 0
    return tuple(layout), tuple(c_types), tuple(pack_ops), slot


def _pack_params(pack_ops, args, buf, mv):
    """Pack ``args`` directly into the 8-byte-slotted thread-local ``buf``."""
    for (op, off, extra), value in zip(pack_ops, args, strict=True):
        if op == _OP_ARRAY_1D:
            ptr = int(value.gpu_data.device_pointer)
            itemsize = value.dtype.itemsize
            _PACK_1D(
                buf,
                off,
                ptr,
                ptr,
                0,
                value.shape[0],
                value.strides[0] // itemsize,
            )
        elif op == _OP_ARRAY_2D:
            ptr = int(value.gpu_data.device_pointer)
            itemsize = value.dtype.itemsize
            shape = value.shape
            strides = value.strides
            _PACK_2D(
                buf,
                off,
                ptr,
                ptr,
                0,
                shape[0],
                shape[1],
                strides[0] // itemsize,
                strides[1] // itemsize,
            )
        elif op == _OP_ARRAYS:
            mv[off : off + extra] = value.raw_bytes
        elif op == _OP_SCALAR:
            extra(buf, off, value)
        else:
            ptr = int(value.gpu_data.device_pointer)
            itemsize = value.dtype.itemsize
            _PACK_HDR(buf, off, ptr, ptr, 0)
            pos = off + 24
            for s in value.shape:
                _PACK_I64(buf, pos, s)
                pos += 8
            for st in value.strides:
                _PACK_I64(buf, pos, st // itemsize)
                pos += 8


def _load_cached_kernel(kernel, sig, args):
    """Load a cached CUBIN directly via ``cuModuleLoadData`` without MLIR lowering.

    Returns ``(cufunc, layout, c_types, pack_ops, n_params, module)`` on a
    clean warm disk-cache hit, or ``None`` when compilation is needed or
    NRT/dynamic shared mem is used.
    """
    cache = getattr(kernel, "_cache", None)
    tc = getattr(getattr(kernel, "targetdescr", None), "target_context", None)
    if cache is None or tc is None:
        return None
    cached = cache.load_overload(sig, tc)
    if cached is None:
        return None
    meta = getattr(cached, "metadata", None)
    if not isinstance(meta, dict):
        return None
    cubin = meta.get("cubin")
    func_name = meta.get("func_name")
    if (
        not cubin
        or not func_name
        or meta.get("needs_nrt")
        or meta.get("has_runtime_sized_shared_memory")
    ):
        return None
    layout, c_types, pack_ops, n_params = _build_layout(args, cached.signature.args)
    if layout is None:
        return None
    module = _check(driver.cuModuleLoadData(cubin))
    cufunc = _check(driver.cuModuleGetFunction(module, func_name.encode()))
    cache_hits = getattr(kernel, "_cache_hits", None)
    if cache_hits is not None:
        cache_hits[sig] += 1
    return cufunc, layout, c_types, pack_ops, n_params, module


def _launch_layout(kernel, args):
    """Compile or warm-load ``kernel`` and return its cached launch descriptor.

    ``layout`` says how arguments are passed, or is None when some argument
    must go through the dispatcher's own launch.
    """
    expanded = _expand(args)
    sig = tuple(kernel.typeof_pyval(arg) for arg in expanded)
    compiled = kernel.overloads.get(sig)
    if compiled is None:
        loaded = _load_cached_kernel(kernel, sig, args)
        if loaded is not None:
            return loaded
        ensure_cuda_registered()
        compiled = kernel.compile(sig)
    cufunc = driver.CUfunction(int(compiled._codelibrary.get_cufunc()._handle))
    layout, c_types, pack_ops, n_params = _build_layout(
        args, compiled.cres.signature.args
    )
    return cufunc, layout, c_types, pack_ops, n_params, compiled


def _dims3(spec):
    """Normalize a 1-D int or 1..3-tuple launch dimension to ``(x, y, z)``."""
    if type(spec) is int:
        return spec, 1, 1
    if isinstance(spec, tuple):
        if len(spec) == 1:
            return int(spec[0]), 1, 1
        if len(spec) == 2:
            return int(spec[0]), int(spec[1]), 1
        return int(spec[0]), int(spec[1]), int(spec[2])
    return int(spec), 1, 1


def launch_kernel(kernel, grid, block, stream, *args):
    """Launch the ``cuda.jit`` ``kernel`` on the ``cuda.core`` ``stream``.

    This reproduces ``numba-cuda-mlir``'s own launch (compile once per argument
    types, then pass every array as its MLIR memref descriptor: allocated and
    aligned pointers, offset, shape and element strides) while caching the
    compiled ``CUfunction`` handle and packing parameters directly into a
    thread-local ``void*[]`` table to invoke ``cuLaunchKernel`` with minimal
    Python and GIL overhead.
    Arguments must be device arrays, :class:`LaunchArrays` groups and plain
    numbers; anything else takes the dispatcher's normal path.
    """
    # A compiled kernel is loaded once per CUDA context, so its handle belongs
    # to the active context (and becomes invalid after ``cuda.close()``).
    key = (context_key(), kernel, tuple(map(_arg_key, args)))
    entry = _launchers.get(key)
    if entry is None:
        entry = _launchers[key] = _launch_layout(kernel, args)
    cufunc, layout, c_types, pack_ops, n_params, _ = entry
    if layout is None:
        kernel[grid, block, numba_stream(stream)](*_expand(args))
        return
    if type(grid) is int:
        gx, gy, gz = grid, 1, 1
    else:
        gx, gy, gz = _dims3(grid)
    if type(block) is int:
        bx, by, bz = block, 1, 1
    else:
        bx, by, bz = _dims3(block)
    if _LITTLE_ENDIAN:
        buf, mv, kernel_params = _param_buffer(n_params)
        _pack_params(pack_ops, args, buf, mv)
    else:
        kernel_params = (_flatten(layout, args), c_types)
    status = _cu_launch(
        cufunc,
        gx,
        gy,
        gz,
        bx,
        by,
        bz,
        0,
        int(stream.handle),
        kernel_params,
        0,
    )[0]
    if status != _SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {status!r}")


def launch(kernel, threads, stream, *args, block=BLOCK):
    """Launch ``kernel`` over ``threads`` threads in blocks of ``block``.

    The grid is capped; kernels loop with a grid stride. Nothing is launched
    when ``threads`` is zero.
    """
    if threads <= 0:
        return
    blocks = min((threads + block - 1) // block, 65535)
    launch_kernel(kernel, blocks, block, stream, *args)
