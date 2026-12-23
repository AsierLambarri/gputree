"""Fast CUDA kernel launches via ``cuda.core``, bypassing Numba's per-call dispatch.

:func:`launch_kernel` caches compiled Numba ``CUfunction`` handles keyed by the
active CUDA context and argument layout, flattening device arrays and
:class:`LaunchArrays` groups directly into the scalar ABI arguments expected by
Numba-compiled CUDA kernels.
"""

import ctypes

import cuda.core as core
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

    __slots__ = ("arrays", "key", "flat")

    def __init__(self, *arrays):
        """Prepare the Numba device ``arrays``."""
        self.arrays = arrays
        self.key = tuple(map(_arg_key, arrays))
        self.flat = tuple(_flatten((_ARRAY,) * len(arrays), arrays))


def _arg_key(value):
    """Return a hashable key that determines the Numba type of ``value``."""
    if isinstance(value, DeviceNDArray):
        layout = value._dummy.flags
        itemsize = value.dtype.itemsize
        ptr = int(value.gpu_data.device_pointer)
        aligned = ptr % itemsize == 0 and all(s % itemsize == 0 for s in value.strides)
        return (
            value.dtype,
            value.ndim,
            layout["C_CONTIGUOUS"],
            layout["F_CONTIGUOUS"],
            aligned,
        )
    if isinstance(value, LaunchArrays):
        return value.key
    return type(value)


def _flatten(layout, args):
    """Flatten ``args`` into the MLIR memref and scalar ABI arguments of a kernel.

    ``layout`` holds, for every argument, how to pass it: as an array, as a
    :class:`LaunchArrays` group, or as the ``ctypes`` scalar to convert it to.
    """
    flat = []
    for kind, value in zip(layout, args, strict=True):
        if kind is _ARRAY:
            ptr = int(value.gpu_data.device_pointer)
            itemsize = value.dtype.itemsize
            flat += (ptr, ptr, 0)
            flat += value.shape
            flat += tuple(s // itemsize for s in value.strides)
        elif kind is _ARRAYS:
            flat += value.flat
        else:
            flat.append(kind(value))
    return flat


_SCALARS = {
    types.int32: ctypes.c_int32,
    types.int64: ctypes.c_int64,
    types.uint32: ctypes.c_uint32,
    types.uint64: ctypes.c_uint64,
    types.float32: ctypes.c_float,
    types.float64: ctypes.c_double,
}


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


def _build_layout(args, arg_types):
    """Return the flattening layout for ``args`` and ``arg_types``, or None."""
    kinds = iter(arg_types)
    layout = []
    for arg in args:
        if isinstance(arg, LaunchArrays):
            group = [next(kinds) for _ in arg.arrays]
            if not all(
                isinstance(kind, types.Array) and _has_element_strides(arr)
                for kind, arr in zip(group, arg.arrays, strict=True)
            ):
                return None
            layout.append(_ARRAYS)
            continue
        kind = next(kinds)
        if isinstance(kind, types.Array):
            if not _has_element_strides(arg):
                return None
            layout.append(_ARRAY)
        elif kind in _SCALARS:
            layout.append(_SCALARS[kind])
        else:
            return None
    return layout


def _load_cached_kernel(kernel, sig, args):
    """Load a cached CUBIN directly via ``cuModuleLoadData`` without MLIR lowering.

    Returns ``(handle, layout, module)`` on a clean warm disk-cache hit, or
    ``None`` when compilation is needed or the entry uses NRT/dynamic shared mem.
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
    layout = _build_layout(args, cached.signature.args)
    if layout is None:
        return None
    module = _check(driver.cuModuleLoadData(cubin))
    cufunc = _check(driver.cuModuleGetFunction(module, func_name.encode()))
    cache_hits = getattr(kernel, "_cache_hits", None)
    if cache_hits is not None:
        cache_hits[sig] += 1
    return core.Kernel.from_handle(int(cufunc)), layout, module


def _launch_layout(kernel, args):
    """Compile or warm-load ``kernel`` and return ``(handle, layout, owner)``.

    ``layout`` says how :func:`_flatten` passes every argument, or is None when
    some argument must go through the dispatcher's own launch.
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
    cufunc = compiled._codelibrary.get_cufunc()
    handle = core.Kernel.from_handle(int(cufunc._handle))
    layout = _build_layout(args, compiled.cres.signature.args)
    return handle, layout, compiled


def launch_kernel(kernel, grid, block, stream, *args):
    """Launch the ``cuda.jit`` ``kernel`` on the ``cuda.core`` ``stream``.

    This reproduces ``numba-cuda-mlir``'s own launch (compile once per argument
    types, then pass every array as its MLIR memref descriptor: allocated and
    aligned pointers, offset, shape and element strides) while caching the
    compiled kernel handle and skipping per-launch Python dispatch overhead.
    Arguments must be device arrays, :class:`LaunchArrays` groups and plain
    numbers; anything else takes the dispatcher's normal path.
    """
    # A compiled kernel is loaded once per CUDA context, so its handle belongs
    # to the active context (and becomes invalid after ``cuda.close()``).
    key = (context_key(), kernel, tuple(map(_arg_key, args)))
    entry = _launchers.get(key)
    if entry is None:
        entry = _launchers[key] = _launch_layout(kernel, args)
    handle, layout, _ = entry
    if layout is None:
        kernel[grid, block, numba_stream(stream)](*_expand(args))
        return
    config = core.LaunchConfig(grid=grid, block=block)
    core.launch(stream, config, handle, *_flatten(layout, args))


def launch(kernel, threads, stream, *args, block=BLOCK):
    """Launch ``kernel`` over ``threads`` threads in blocks of ``block``.

    The grid is capped; kernels loop with a grid stride. Nothing is launched
    when ``threads`` is zero.
    """
    if threads <= 0:
        return
    blocks = min((threads + block - 1) // block, 65535)
    launch_kernel(kernel, blocks, block, stream, *args)
