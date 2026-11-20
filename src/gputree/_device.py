"""Device memory, streams and small GPU primitives, built on numba-cuda and cuda.core.

* Device arrays are Numba ``DeviceNDArray`` views of buffers allocated from
  the CUDA stream-ordered memory pool through ``cuda.core``. Allocation takes
  under a microsecond; the buffer returns to the pool when the array is
  garbage-collected.
* Streams are ``cuda.core.Stream`` objects internally. :func:`as_stream`
  accepts ``None``, Numba, CuPy, PyTorch or ``cuda.core`` streams, objects
  with ``__cuda_stream__`` and raw handles. ``None`` selects the legacy
  default stream (handle 0), which synchronizes with every blocking stream.
* Radix sorts come from CCCL (``cuda.compute``). Every call uses ``uint64``
  keys and ``int64`` values, so the sort is compiled once per process.
* Everything else (fill, gather, scatter, prefix sum, ...) is a small Numba
  kernel, so no other GPU library is needed. Any object that implements the
  CUDA Array Interface is accepted as input.
"""

import contextlib
import ctypes
import threading

import cuda.core as core
import numpy as np
from cuda.bindings import driver
from numba import cuda, types
from numba.cuda.cudadrv.devicearray import DeviceNDArray
from numba.cuda.cudadrv.driver import MemoryPointer

LEGACY_HANDLES = (0, 1)
"""Handles that both denote the legacy default stream."""

PER_THREAD_HANDLE = 2
"""Handle of CUDA's per-thread default stream."""

BLOCK = 128
"""Default threads per block of the helper kernels."""

SCAN_THREADS = 256
SCAN_ITEMS = 4
SCAN_TILE = SCAN_THREADS * SCAN_ITEMS
"""Elements scanned by one block of the prefix sum."""

# Streams ---------------------------------------------------------------------------


def default_stream():
    """Return the legacy default stream used when the caller passes none."""
    return core.LEGACY_DEFAULT_STREAM


def as_stream(stream=None):
    """Return ``stream`` as a ``cuda.core.Stream`` without taking ownership.

    Parameters
    ----------
    stream : None, stream object or int, optional
        ``None`` selects :func:`default_stream`. A ``cuda.core`` stream is
        returned as is. Other objects are wrapped through their
        ``__cuda_stream__`` protocol, a ``ptr`` attribute (CuPy), a ``handle``
        attribute (Numba) or the integer handle itself.
    """
    if stream is None:
        return default_stream()
    if isinstance(stream, core.Stream):
        return stream
    if hasattr(stream, "__cuda_stream__"):
        handle = stream.__cuda_stream__()[1]
    else:
        handle = getattr(stream, "ptr", None)
        if handle is None:
            handle = getattr(stream, "handle", stream)
            handle = getattr(handle, "value", handle)
    handle = int(handle or 0)
    if handle in LEGACY_HANDLES:
        return default_stream()
    if handle == PER_THREAD_HANDLE:
        return core.PER_THREAD_DEFAULT_STREAM
    return core.Stream.from_handle(handle)


_numba_streams = {}


def numba_stream(stream):
    """Return the Numba stream that launches kernels on ``stream``."""
    handle = int(stream.handle)
    result = _numba_streams.get(handle)
    if result is None:
        if handle in LEGACY_HANDLES:
            result = cuda.default_stream()
        else:
            result = cuda.external_stream(handle)
        _numba_streams[handle] = result
    return result


def record(stream):
    """Record and return an event on ``stream``."""
    return stream.record()


def wait_for(stream, event):
    """Make ``stream`` wait for ``event`` unless the event already completed.

    Returns
    -------
    bool
        True when the event is known to be complete.
    """
    if event.is_done:
        return True
    stream.wait(event)
    return False


def check_device(device_id):
    """Raise unless ``cuda.core`` and Numba both target CUDA device ``device_id``."""
    numba_device = cuda.current_context().device.id
    current = core.Device().device_id
    if current != device_id:
        raise ValueError(
            f"the tree lives on CUDA device {device_id}, "
            f"but the current CUDA device is {current}"
        )
    if numba_device != device_id:
        raise ValueError(
            f"the tree lives on CUDA device {device_id}, "
            f"but Numba's current device is {numba_device}; select it with "
            f"numba.cuda.select_device({device_id}) or numba.cuda.gpus[{device_id}]"
        )


# Pooled allocation -----------------------------------------------------------------


class _PooledBlock:
    """Owner of one pooled ``cuda.core`` buffer, returned to the pool on collection."""

    __slots__ = ("buffer",)

    def __init__(self, buffer):
        """Own ``buffer``."""
        self.buffer = buffer

    def __del__(self):
        """Free the buffer on the default stream.

        The allocation stream may be destroyed by now, the default stream never is.
        """
        with contextlib.suppress(Exception):  # interpreter shutdown: nothing to free
            self.buffer.close(default_stream())


def _check(result):
    """Raise on a failed CUDA driver call and return its value, if any."""
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {status!r}")
    return values[0] if values else None


def current_device():
    """Return the current ``cuda.core`` device, creating Numba's context if needed."""
    cuda.current_context()
    return core.Device()


def _memory_resource():
    """Return the current device's default stream-ordered memory pool."""
    return current_device().memory_resource


def empty(shape, dtype, order="C", *, stream=None):
    """Return an uninitialized pooled device array.

    Parameters
    ----------
    shape : int or tuple of int
    dtype : dtype-like
    order : {"C", "F"}, default="C"
    stream : optional
        The allocation is ordered on this stream (the default stream if None).
    """
    shape = (shape,) if isinstance(shape, int | np.integer) else tuple(shape)
    shape = tuple(int(extent) for extent in shape)
    dtype = np.dtype(dtype)
    size = int(np.prod(shape, dtype=np.int64))
    nbytes = size * dtype.itemsize
    buffer = _memory_resource().allocate(max(nbytes, 8), stream=as_stream(stream))
    pointer = MemoryPointer(
        cuda.current_context(), int(buffer.handle), nbytes, owner=_PooledBlock(buffer)
    )
    return DeviceNDArray(shape, _strides(shape, dtype, order), dtype, gpu_data=pointer)


def _strides(shape, dtype, order):
    """Return the byte strides of a contiguous array in ``order``."""
    strides = []
    step = dtype.itemsize
    for extent in shape if order == "F" else reversed(shape):
        strides.append(step)
        step *= max(extent, 1)
    return tuple(strides if order == "F" else reversed(strides))


def empty_like(array, *, stream=None):
    """Return an uninitialized device array of the shape and dtype of ``array``."""
    return empty(array.shape, array.dtype, stream=stream)


def full(shape, value, dtype, *, stream=None):
    """Return a pooled device array filled with ``value``."""
    result = empty(shape, dtype, stream=stream)
    fill(result, value, stream)
    return result


def zeros(shape, dtype, *, stream=None):
    """Return a pooled device array of zeros."""
    return full(shape, 0, dtype, stream=stream)


def arange(n, dtype=np.int64, *, stream=None):
    """Return the device array ``[0, 1, ..., n - 1]``."""
    result = empty(n, dtype, stream=stream)
    launch(_arange_kernel, n, as_stream(stream), result)
    return result


def as_device_array(obj):
    """Return a Numba device array that views ``obj`` without copying.

    ``obj`` is any object that implements the CUDA Array Interface (Numba,
    CuPy, PyTorch, ...). Numba device arrays are returned unchanged.
    """
    if isinstance(obj, cuda.cudadrv.devicearray.DeviceNDArray):
        return obj
    return cuda.as_cuda_array(obj, sync=False)


def as_numba(*arrays):
    """Return Numba device views of CUDA arrays without copying."""
    return tuple(as_device_array(array) for array in arrays)


def is_device_array(value):
    """Return True for objects that implement the CUDA Array Interface."""
    return hasattr(value, "__cuda_array_interface__")


def pointer(array):
    """Return the device address of the first element of ``array``."""
    if isinstance(array, DeviceNDArray):
        return int(array.gpu_data.device_pointer)
    return array.__cuda_array_interface__["data"][0]


def to_device(host, stream=None):
    """Copy a host array to a new pooled device array on ``stream``."""
    stream = as_stream(stream)
    host = np.ascontiguousarray(host)
    result = empty(host.shape, host.dtype, stream=stream)
    if host.size:
        _check(
            driver.cuMemcpyHtoDAsync(
                pointer(result), host.ctypes.data, host.nbytes, int(stream.handle)
            )
        )
    return result


def ensure_device(array, stream=None):
    """Return ``array`` as a device array, uploading host arrays."""
    if is_device_array(array):
        return as_device_array(array)
    return to_device(array, stream)


_staging = threading.local()


def pinned_staging(dtype, count):
    """Return a reusable pinned host array of ``count`` items per thread.

    The same memory is handed out on every call, so copy results out before
    asking for it again.
    """
    nbytes = max(int(count) * np.dtype(dtype).itemsize, 1)
    buffer = getattr(_staging, "buffer", None)
    if buffer is None or buffer.nbytes < nbytes:
        grown = 0 if buffer is None else 2 * buffer.nbytes
        buffer = cuda.pinned_array(max(nbytes, grown), np.uint8)
        _staging.buffer = buffer
    return buffer[: int(count) * np.dtype(dtype).itemsize].view(dtype)


def to_host(array, stream=None, out=None, *, sync=True):
    """Copy a device array to the host.

    Parameters
    ----------
    array : CUDA array
    stream : optional
    out : numpy.ndarray, optional
        Destination of the same shape and dtype, for example from
        :func:`pinned_staging`; a new array by default.
    sync : bool, default=True
        Wait for the copy. Otherwise the result is valid once ``stream`` is
        synchronized.
    """
    stream = as_stream(stream)
    array = as_device_array(array)
    if out is None:
        out = np.empty(array.shape, array.dtype)
    if array.size:
        if array.is_c_contiguous() and out.flags.c_contiguous:
            _check(
                driver.cuMemcpyDtoHAsync(
                    out.ctypes.data, pointer(array), out.nbytes, int(stream.handle)
                )
            )
        else:
            array.copy_to_host(out, stream=numba_stream(stream))
    if sync:
        stream.sync()
    return out


def last_item(array, stream=None):
    """Return the last element of the non-empty contiguous 1-D device ``array``.

    Reads eight bytes or fewer straight from the device pointer, which is much
    cheaper than slicing the array, and waits for ``stream``.
    """
    stream = as_stream(stream)
    value = np.empty(1, array.dtype)
    address = pointer(array) + (array.size - 1) * array.dtype.itemsize
    _check(
        driver.cuMemcpyDtoHAsync(
            value.ctypes.data, address, value.nbytes, int(stream.handle)
        )
    )
    stream.sync()
    return value[0]


def as_host(array):
    """Return a NumPy array for host or CUDA arrays (device arrays are copied)."""
    if is_device_array(array):
        return to_host(array)
    return np.asarray(array)


# Kernels ---------------------------------------------------------------------------


_launchers = {}


def _arg_key(value):
    """Return a hashable key that determines the Numba type of ``value``."""
    if isinstance(value, DeviceNDArray):
        dummy = value._dummy
        return value.dtype, len(value.shape), dummy.is_c_contig, dummy.is_f_contig
    return type(value)


def _flatten(types_, args):
    """Flatten ``args`` into the scalar arguments of a Numba kernel."""
    flat = []
    for kind, value in zip(types_, args, strict=True):
        if kind == "array":
            flat += (
                0,
                0,
                value.size,
                value.dtype.itemsize,
                int(value.gpu_data.device_pointer),
            )
            flat += value.shape
            flat += value.strides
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


def launch_kernel(kernel, grid, block, stream, *args):
    """Launch the ``cuda.jit`` ``kernel`` on the ``cuda.core`` ``stream``.

    This reproduces Numba's own launch (compile once per argument types, then
    pass every array as meminfo, parent, size, itemsize, data pointer, shape and
    strides) but caches the compiled kernel and skips Numba's per-launch type
    dispatch, which costs more than the launch itself on small calls. Arguments
    must be Numba device arrays and plain numbers; anything else takes Numba's
    normal path.
    """
    key = (kernel, tuple(map(_arg_key, args)))
    entry = _launchers.get(key)
    if entry is None:
        argument_types = tuple(kernel.typeof_pyval(arg) for arg in args)
        compiled = kernel.compile(argument_types)
        kinds = []
        for kind in compiled.argument_types:
            if isinstance(kind, types.Array):
                kinds.append("array")
            elif kind in _SCALARS:
                kinds.append(_SCALARS[kind])
            else:
                kinds = None
                break
        entry = (compiled._codelibrary.get_cufunc().kernel, kinds)
        _launchers[key] = entry
    handle, kinds = entry
    if kinds is None:
        kernel[grid, block, numba_stream(stream)](*args)
        return
    config = core.LaunchConfig(grid=grid, block=block)
    core.launch(stream, config, handle, *_flatten(kinds, args))


def launch(kernel, threads, stream, *args, block=BLOCK):
    """Launch ``kernel`` over ``threads`` threads in blocks of ``block``.

    The grid is capped; kernels loop with a grid stride. Nothing is launched
    when ``threads`` is zero.
    """
    if threads <= 0:
        return
    blocks = min((threads + block - 1) // block, 65535)
    launch_kernel(kernel, blocks, block, stream, *args)


@cuda.jit(cache=True)
def _fill_kernel(out, value):
    """Set every element of the 1-D array ``out`` to ``value``."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = value


@cuda.jit(cache=True)
def _arange_kernel(out):
    """Write ``0, 1, 2, ...`` into the 1-D array ``out``."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = position


@cuda.jit(cache=True)
def _gather_kernel(source, ids, out):
    """Compute ``out[i] = source[ids[i]]`` for 1-D arrays."""
    for position in range(cuda.grid(1), ids.size, cuda.gridsize(1)):
        out[position] = source[ids[position]]


@cuda.jit(cache=True)
def _gather_rows_kernel(source, ids, out):
    """Compute ``out[i, :] = source[ids[i], :]``."""
    columns = source.shape[1]
    for item in range(cuda.grid(1), ids.size * columns, cuda.gridsize(1)):
        row = item // columns
        column = item - row * columns
        out[row, column] = source[ids[row], column]


@cuda.jit(cache=True)
def _scatter_rows_kernel(points, ids, out):
    """Compute ``out[ids[i], :] = points[i, :]``."""
    columns = points.shape[1]
    for item in range(cuda.grid(1), ids.size * columns, cuda.gridsize(1)):
        row = item // columns
        column = item - row * columns
        out[ids[row], column] = points[row, column]


@cuda.jit(cache=True)
def _copy_1d_kernel(source, out):
    """Copy a strided 1-D array."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        out[position] = source[position]


@cuda.jit(cache=True)
def _copy_2d_kernel(source, out):
    """Copy a strided 2-D array."""
    columns = out.shape[1]
    for item in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        row = item // columns
        column = item - row * columns
        out[row, column] = source[row, column]


def fill(array, value, stream=None):
    """Set every element of the contiguous device ``array`` to ``value``."""
    launch(_fill_kernel, array.size, as_stream(stream), array.reshape(-1), value)


def gather(source, ids, stream=None):
    """Return ``source[ids]`` for a 1-D or 2-D device array and int64 ``ids``."""
    stream = as_stream(stream)
    out = empty((len(ids), *source.shape[1:]), source.dtype, stream=stream)
    if source.ndim == 1:
        launch(_gather_kernel, len(ids), stream, source, ids, out)
    else:
        launch(
            _gather_rows_kernel, len(ids) * source.shape[1], stream, source, ids, out
        )
    return out


def scatter_rows(points, ids, out, stream=None):
    """Write ``out[ids[i]] = points[i]`` for 2-D device arrays."""
    stream = as_stream(stream)
    launch(_scatter_rows_kernel, len(ids) * points.shape[1], stream, points, ids, out)


def copy(source, out, stream=None):
    """Copy the 1-D device array ``source`` into ``out``."""
    launch(_copy_1d_kernel, out.size, as_stream(stream), source, out)


def ascontiguous(array, stream=None):
    """Return ``array`` itself if C-contiguous, else a contiguous device copy."""
    array = as_device_array(array)
    if array.is_c_contiguous() or array.size == 0:
        return array
    stream = as_stream(stream)
    out = empty(array.shape, array.dtype, stream=stream)
    if array.ndim == 1:
        launch(_copy_1d_kernel, array.size, stream, array, out)
    elif array.ndim == 2:
        launch(_copy_2d_kernel, array.size, stream, array, out)
    else:
        raise ValueError("non-contiguous device arrays must have at most 2 dimensions")
    return out


# Prefix sum ------------------------------------------------------------------------


@cuda.jit(device=True)
def _scan_tile(values, out, totals, store_total, shift):
    """Inclusive-scan one tile of ``SCAN_TILE`` items of the calling block.

    Every thread scans ``SCAN_ITEMS`` consecutive items in registers, the
    threads' totals are scanned in shared memory, and the tile total goes to
    ``totals[block]`` if ``store_total``. ``values`` and ``out`` may be the
    same array. Results are stored ``shift`` items after the inputs.
    """
    shared = cuda.shared.array(SCAN_THREADS, types.int64)
    local = cuda.local.array(SCAN_ITEMS, types.int64)
    thread = cuda.threadIdx.x
    first = cuda.blockIdx.x * SCAN_TILE + thread * SCAN_ITEMS
    running = types.int64(0)
    for item in range(SCAN_ITEMS):
        if first + item < values.size:
            running += values[first + item]
        local[item] = running
    shared[thread] = running
    cuda.syncthreads()
    stride = 1
    while stride < SCAN_THREADS:
        addend = shared[thread - stride] if thread >= stride else types.int64(0)
        cuda.syncthreads()
        shared[thread] += addend
        cuda.syncthreads()
        stride *= 2
    before = shared[thread] - running
    for item in range(SCAN_ITEMS):
        if first + item < values.size:
            out[first + item + shift] = local[item] + before
    if thread == 0 and store_total:
        totals[cuda.blockIdx.x] = shared[SCAN_THREADS - 1]


@cuda.jit(cache=True)
def _scan_tiles(values, out, totals, shift):
    """Inclusive-scan one tile per block into ``out``, storing tile totals.

    With ``shift`` of one, ``out`` also gets a leading zero (CSR offsets).
    """
    if shift and cuda.blockIdx.x == 0 and cuda.threadIdx.x == 0:
        out[0] = 0
    _scan_tile(values, out, totals, True, shift)


@cuda.jit(cache=True)
def _scan_single_tile(values, out):
    """Inclusive-scan ``values`` of at most one tile into ``out``."""
    _scan_tile(values, out, out, False, 0)


@cuda.jit(cache=True)
def _scan_offsets_single_tile(values, offsets):
    """Write ``offsets[0] = 0`` and the inclusive scan of ``values`` after it."""
    if cuda.threadIdx.x == 0:
        offsets[0] = 0
    _scan_tile(values, offsets[1:], offsets, False, 0)


@cuda.jit(cache=True)
def _add_tile_offsets(out, scanned_totals, shift):
    """Add the scanned total of all previous tiles to every tile after the first."""
    tile = cuda.blockIdx.x + 1
    base = scanned_totals[cuda.blockIdx.x]
    for item in range(cuda.threadIdx.x, SCAN_TILE, cuda.blockDim.x):
        position = tile * SCAN_TILE + item
        if position + shift < out.size:
            out[position + shift] += base


def inclusive_scan(values, out, stream=None, *, shift=0):
    """Write the inclusive prefix sum of integer ``values`` into ``out``.

    Sums are accumulated in int64. ``out`` may alias ``values`` and may be a
    slice, for example ``offsets[1:]`` to build CSR offsets. The scan runs as
    a block scan of tiles, a recursive scan of the tile totals and a
    correction pass. With ``shift=1``, ``out`` must have one more item than
    ``values``: its first item is set to zero and the sums follow it.
    """
    stream = as_stream(stream)
    n = values.size
    if not n:
        return
    numba = numba_stream(stream)
    if n <= SCAN_TILE and not shift:
        _scan_single_tile[1, SCAN_THREADS, numba](values, out)
        return
    tiles = (n + SCAN_TILE - 1) // SCAN_TILE
    totals = empty(tiles, np.int64, stream=stream)
    _scan_tiles[tiles, SCAN_THREADS, numba](values, out, totals, shift)
    if tiles > 1:
        inclusive_scan(totals, totals, stream)
        _add_tile_offsets[tiles - 1, SCAN_THREADS, numba](out, totals, shift)


def exclusive_offsets(counts, offsets, stream=None):
    """Write CSR ``offsets`` (length ``len(counts) + 1``) from integer ``counts``.

    ``offsets[0]`` is zero and ``offsets[i + 1]`` the sum of ``counts[:i + 1]``.
    Up to one tile of counts takes a single kernel launch.
    """
    stream = as_stream(stream)
    if 0 < counts.size <= SCAN_TILE:
        _scan_offsets_single_tile[1, SCAN_THREADS, numba_stream(stream)](
            counts, offsets
        )
        return
    inclusive_scan(counts, offsets, stream, shift=1)


# Radix sort ------------------------------------------------------------------------


def radix_sort_pairs(keys, values, out_keys, out_values, stream=None, *, end_bit=64):
    """Stably sort ``uint64`` ``keys`` with their ``int64`` ``values`` ascending.

    Only the lowest ``end_bit`` bits of the keys are compared. The CCCL sort
    compiles on its first call in a process, which takes about two seconds.
    """
    if not keys.size:
        return
    import cuda.compute as cc  # noqa: PLC0415 - imported on first use

    cc.radix_sort(
        d_in_keys=keys,
        d_out_keys=out_keys,
        d_in_values=values,
        d_out_values=out_values,
        num_items=keys.size,
        order=cc.SortOrder.ASCENDING,
        begin_bit=0,
        end_bit=end_bit,
        stream=as_stream(stream),
    )


class RadixSorter:
    """Reusable stable radix sort of ``uint64`` keys with ``int64`` values.

    The CCCL sorter and its temporary storage are created once for arrays of
    ``keys.size`` items, so repeated sorts of that size allocate nothing.

    Parameters
    ----------
    keys, values : device arrays
        Prototype ``uint64`` keys and ``int64`` values; only size and dtype matter.
    stream : cuda.core.Stream, optional
        Stream that allocates the temporary storage.
    """

    def __init__(self, keys, values, stream=None):
        """Compile the sorter and allocate its temporary storage."""
        import cuda.compute as cc  # noqa: PLC0415 - imported on first use

        self.size = keys.size
        self._sorter = cc.make_radix_sort(
            d_in_keys=keys,
            d_out_keys=keys,
            d_in_values=values,
            d_out_values=values,
            order=cc.SortOrder.ASCENDING,
        )
        nbytes = self._sorter(
            temp_storage=None,
            d_in_keys=keys,
            d_out_keys=keys,
            d_in_values=values,
            d_out_values=values,
            num_items=self.size,
        )
        self._temp = empty(max(int(nbytes), 1), np.uint8, stream=as_stream(stream))

    def sort(self, keys, values, out_keys, out_values, stream=None, *, end_bit=64):
        """Sort into ``out_keys`` and ``out_values`` by the lowest ``end_bit`` bits."""
        self._sorter(
            temp_storage=self._temp,
            d_in_keys=keys,
            d_out_keys=out_keys,
            d_in_values=values,
            d_out_values=out_values,
            num_items=self.size,
            begin_bit=0,
            end_bit=end_bit,
            stream=as_stream(stream),
        )
