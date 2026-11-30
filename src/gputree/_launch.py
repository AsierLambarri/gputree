"""Fast CUDA kernel launches via ``cuda.core``, bypassing Numba's per-call dispatch.

:func:`launch_kernel` caches compiled Numba ``CUfunction`` handles keyed by the
active CUDA context and argument layout, flattening device arrays and
:class:`LaunchArrays` groups directly into the scalar ABI arguments expected by
Numba-compiled CUDA kernels.
"""

import ctypes

import cuda.core as core
from numba import types
from numba.cuda.cudadrv.devicearray import DeviceNDArray

from ._device import context_key, numba_stream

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
        layout = value._dummy.flags  # what Numba derives the array type's layout from
        return value.dtype, value.ndim, layout["C_CONTIGUOUS"], layout["F_CONTIGUOUS"]
    if isinstance(value, LaunchArrays):
        return value.key
    return type(value)


def _flatten(layout, args):
    """Flatten ``args`` into the scalar arguments of a Numba kernel.

    ``layout`` holds, for every argument, how to pass it: as an array, as a
    :class:`LaunchArrays` group, or as the ``ctypes`` scalar to convert it to.
    """
    flat = []
    for kind, value in zip(layout, args, strict=True):
        if kind is _ARRAY:
            flat += (
                0,
                0,
                value.size,
                value.dtype.itemsize,
                int(value.gpu_data.device_pointer),
            )
            flat += value.shape
            flat += value.strides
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


def _launch_layout(kernel, args):
    """Compile ``kernel`` for ``args`` and return ``(handle, layout)``.

    ``layout`` says how :func:`_flatten` passes every argument, or is None when
    some argument must go through Numba's own launch.
    """
    expanded = _expand(args)
    compiled = kernel.compile(tuple(kernel.typeof_pyval(arg) for arg in expanded))
    handle = compiled._codelibrary.get_cufunc().kernel
    kinds = iter(compiled.argument_types)
    layout = []
    for arg in args:
        if isinstance(arg, LaunchArrays):
            group = [next(kinds) for _ in arg.arrays]
            if not all(isinstance(kind, types.Array) for kind in group):
                return handle, None
            layout.append(_ARRAYS)
            continue
        kind = next(kinds)
        if isinstance(kind, types.Array):
            layout.append(_ARRAY)
        elif kind in _SCALARS:
            layout.append(_SCALARS[kind])
        else:
            return handle, None
    return handle, layout


def launch_kernel(kernel, grid, block, stream, *args):
    """Launch the ``cuda.jit`` ``kernel`` on the ``cuda.core`` ``stream``.

    This reproduces Numba's own launch (compile once per argument types, then
    pass every array as meminfo, parent, size, itemsize, data pointer, shape and
    strides) but caches the compiled kernel and skips Numba's per-launch type
    dispatch, which costs more than the launch itself on small calls. Arguments
    must be Numba device arrays, :class:`LaunchArrays` groups and plain numbers;
    anything else takes Numba's normal path.
    """
    # A compiled kernel is loaded once per CUDA context, so its handle belongs
    # to the active context (and becomes invalid after ``cuda.close()``).
    key = (context_key(), kernel, tuple(map(_arg_key, args)))
    entry = _launchers.get(key)
    if entry is None:
        entry = _launchers[key] = _launch_layout(kernel, args)
    handle, layout = entry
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
