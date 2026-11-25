"""Device memory, streams and small GPU primitives, built on numba-cuda and cuda.core.

* Device arrays are Numba ``DeviceNDArray`` views of buffers allocated from
  the CUDA stream-ordered memory pool through ``cuda.core``. Allocation takes
  under a microsecond; the buffer returns to the pool when the array is
  garbage-collected.
* Streams are ``cuda.core.Stream`` objects internally. :func:`as_stream`
  accepts ``None``, Numba, CuPy, PyTorch or ``cuda.core`` streams, objects
  with ``__cuda_stream__`` and raw handles. ``None`` selects the legacy
  default stream (handle 0), which synchronizes with every blocking stream.
* Host results that are large come in pinned memory lent by a pool
  (:func:`download`); a block is reused only after every array viewing it
  has been freed.
* Everything else (gather, scatter, prefix sum, ...) is a small Numba kernel,
  cached on disk, so no other GPU library is needed. Any object that
  implements the CUDA Array Interface is accepted as input. Fills of zeros
  and of 32-bit values are the driver's memset.
* Small calls are dominated by Python, so the helpers here keep their work
  to a minimum: the current device's Numba context is looked up in a cache
  (:func:`numba_context`), kernels launch without Numba's type dispatch
  (:func:`launch_kernel`), and a tree's arrays are prepared once for launches
  (:class:`LaunchArrays`).
"""

import ctypes
import math
import threading
import weakref
from functools import cache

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


_in_flight = []
_in_flight_lock = threading.Lock()


def release_after(stream, *buffers):
    """Keep ``buffers`` alive until the work queued on ``stream`` so far completes.

    For temporaries that a function drops while its kernels may still use
    them: freed buffers return to the pool ordered on the legacy default
    stream, which does not wait for non-blocking streams. Completed entries
    are forgotten on later calls.
    """
    event = record(stream)
    with _in_flight_lock:
        _in_flight[:] = [entry for entry in _in_flight if not entry[0].is_done]
        _in_flight.append((event, buffers))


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
    numba_device = numba_context().device.id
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


# The current device -------------------------------------------------------------------

_contexts = {}
"""Numba's context of every CUDA context that was current on some thread."""


def numba_context():
    """Return Numba's context for the CUDA context that is current on this thread.

    This is ``numba.cuda.current_context()``, which also makes Numba's context
    of the device current on a thread that has none (a new thread, or one whose
    context stack was emptied), but answered from a cache: Numba spends about
    2 microseconds per call querying the driver and taking a lock, and the
    small calls of this package ask for the context a dozen times.

    The cache is keyed by the handle of the current CUDA context, which the
    driver reports in a fraction of a microsecond. The handle identifies the
    context whichever way it became current (``numba.cuda.select_device``,
    ``with numba.cuda.gpus[i]``, another library) and on whichever thread, and
    contexts are shared between threads, so neither the device nor the thread
    needs to be part of the key; a thread without a current context finds no
    entry and takes Numba's path, which creates the context. An entry is
    trusted only while its context is still the primary context of its device:
    ``numba.cuda.close()`` and device resets drop that context, and the next
    ``current_context()`` call makes a new one.
    """
    handle = driver.cuCtxGetCurrent()[1]
    context = _contexts.get(handle)
    if context is None or context.device.primary_context is not context:
        context = cuda.current_context()
        _contexts[driver.cuCtxGetCurrent()[1]] = context
    return context


def current_device_id():
    """Return the current CUDA device's ordinal, creating Numba's context if needed."""
    return numba_context().device.id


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
        # Not contextlib.suppress: at interpreter shutdown the module's globals
        # may already be None, and then there is nothing left to free.
        try:  # noqa: SIM105
            self.buffer.close(default_stream())
        except Exception:
            pass


_SUCCESS = driver.CUresult.CUDA_SUCCESS


def _check(result):
    """Raise on a failed CUDA driver call and return its value, if any."""
    status = result[0]
    if status != _SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {status!r}")
    return result[1] if len(result) > 1 else None


def current_device():
    """Return the current ``cuda.core`` device, creating Numba's context if needed."""
    numba_context()
    return core.Device()


def _memory_resource():
    """Return the stream-ordered memory resource of the current device.

    ``cuda.core`` reads the device's resource at every call, so one that the
    application set with ``Device.memory_resource`` is honored. The caller has
    made Numba's context current (:func:`numba_context`), which allocating needs.
    """
    return core.Device().memory_resource


_INTEGERS = (int, np.integer)


def empty(shape, dtype, order="C", *, stream=None):
    """Return an uninitialized pooled device array.

    Parameters
    ----------
    shape : int or tuple of int
    dtype : dtype-like
    order : {"C", "F"}, default="C"
    stream : optional
        The allocation is ordered on this stream (the default stream if None).

    Notes
    -----
    The buffer comes from the memory resource of the current device
    (:func:`_memory_resource`) and is wrapped with the Numba context of that
    device (:func:`numba_context`). Allocating costs a few microseconds, which
    counts on calls of a single query: keep the work in this function to what
    that needs.
    """
    shape = (int(shape),) if isinstance(shape, _INTEGERS) else tuple(map(int, shape))
    dtype = np.dtype(dtype)
    nbytes = math.prod(shape) * dtype.itemsize
    context = numba_context()
    buffer = _memory_resource().allocate(max(nbytes, 8), stream=as_stream(stream))
    pointer = MemoryPointer(
        context, int(buffer.handle), nbytes, owner=_PooledBlock(buffer)
    )
    return DeviceNDArray(shape, _strides(shape, dtype, order), dtype, gpu_data=pointer)


def _strides(shape, dtype, order):
    """Return the byte strides of a contiguous array in ``order``."""
    if len(shape) == 1:
        return (dtype.itemsize,)  # the common case: no loop needed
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


def arange(n, dtype=np.int32, *, stream=None):
    """Return the device array ``[0, 1, ..., n - 1]``."""
    result = empty(n, dtype, stream=stream)
    launch(_arange_kernel, n, as_stream(stream), result)
    return result


def as_device_array(obj):
    """Return a Numba device array that views ``obj`` without copying.

    ``obj`` is any object that implements the CUDA Array Interface (Numba,
    CuPy, PyTorch, ...). Numba device arrays are returned unchanged.
    """
    if isinstance(obj, DeviceNDArray):
        return obj
    return cuda.as_cuda_array(obj, sync=False)


def as_numba(*arrays):
    """Return Numba device views of CUDA arrays without copying."""
    return tuple(as_device_array(array) for array in arrays)


def is_device_array(value):
    """Return True for objects that implement the CUDA Array Interface.

    Numba device arrays, which every internal call passes, and NumPy arrays are
    told apart by their type: asking a Numba array for its interface builds a
    dictionary, half a microsecond that small calls feel.
    """
    if isinstance(value, DeviceNDArray):
        return True
    if type(value) is np.ndarray:
        return False
    return hasattr(value, "__cuda_array_interface__")


def pointer(array):
    """Return the device address of the first element of ``array``."""
    if isinstance(array, DeviceNDArray):
        return int(array.gpu_data.device_pointer)
    return array.__cuda_array_interface__["data"][0]


def to_device(host, stream=None):
    """Copy a host array to a new pooled device array on ``stream``.

    Fortran-ordered arrays stay in Fortran order; others become C-contiguous.
    """
    stream = as_stream(stream)
    host = np.asarray(host)
    flags = host.flags
    order = "F" if flags.f_contiguous and not flags.c_contiguous else "C"
    if order == "C":
        host = np.ascontiguousarray(host)
    result = empty(host.shape, host.dtype, order, stream=stream)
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


# Pinned host memory ------------------------------------------------------------------

PINNED_LIMIT = 1 << 30
"""Most host memory, in bytes, that results keep pinned, lent and cached together."""

PINNED_MINIMUM = 1 << 20
"""Results smaller than this many bytes go to ordinary memory."""


def _size_class(nbytes):
    """Round ``nbytes`` up to one of eight sizes per power of two."""
    step = 1 << max(nbytes.bit_length() - 4, 0)
    return -(-nbytes // step) * step


class _LentBlock:
    """The owner of a pinned block lent to one host array.

    NumPy makes it the base of the array it backs, every view of that array
    refers back to the array, and Numba arrays sliced from it hold the array.
    So the owner, and with it the block, is freed only once nothing can read
    the block any more.
    """

    __slots__ = ("__array_interface__", "__weakref__")

    def __init__(self, address, shape, dtype):
        """Describe ``shape`` items of ``dtype`` at the host ``address``."""
        self.__array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": dtype.str,
            "data": (address, False),
        }


class _Copies(list):
    """Events recorded after the copies into one pinned host array.

    The pool lends the array's block again only once these events completed.
    """

    __slots__ = ()

    def queued(self, stream):
        """Note that a copy into the array was queued on ``stream``."""
        self.append(record(stream))


class _UntrackedCopies(_Copies):
    """The copies into an ordinary NumPy array, which nothing waits for.

    A download into pageable memory returns only when it has completed, so
    there is nothing to track and no event to record (about a microsecond each).
    """

    __slots__ = ()

    def queued(self, stream):
        """Ignore the copy."""


class PinnedPool:
    """Pinned host blocks that are lent to results and reused once freed.

    A block is lent to exactly one host array and comes back when that array
    and every view of it have been garbage-collected, after the copy into it
    has finished; only then can it be lent again. At most ``limit`` bytes are
    pinned at once, counting lent and cached blocks; past that, results get
    ordinary memory.
    """

    def __init__(self, limit=PINNED_LIMIT):
        """Create an empty pool that pins at most ``limit`` bytes."""
        self.limit = limit
        self._free = {}
        self._pinned = 0
        # Blocks come back from garbage collection, which may run inside
        # ``empty`` on the same thread: the lock must be reentrant.
        self._lock = threading.RLock()

    @property
    def pinned_bytes(self):
        """int: bytes pinned now, lent and cached."""
        return self._pinned

    def empty(self, shape, dtype):
        """Return an uninitialized C-ordered host array and the record of its copies.

        After queueing a copy into the array on a stream, call
        ``copies.queued(stream)``: a pinned block is not lent again before
        every such copy has completed. Small or oversized requests get an
        ordinary NumPy array, for which that call does nothing.
        """
        dtype = np.dtype(dtype)
        shape = tuple(map(int, shape))
        nbytes = math.prod(shape) * dtype.itemsize
        block = self._lend(nbytes) if nbytes >= PINNED_MINIMUM else None
        if block is None:
            return np.empty(shape, dtype), _UntrackedCopies()
        copies = _Copies()
        owner = _LentBlock(block.ctypes.data, shape, dtype)
        finalizer = weakref.finalize(owner, self._give_back, block, copies)
        finalizer.atexit = False
        return np.asarray(owner), copies

    def _lend(self, nbytes):
        """Return a cached or new pinned block of at least ``nbytes``, or None."""
        size = _size_class(nbytes)
        with self._lock:
            cached = self._free.get(size)
            if cached:
                return cached.pop()
            while self._pinned + size > self.limit and self._evict():
                pass
            if self._pinned + size > self.limit:
                return None
            self._pinned += size
        try:
            return cuda.pinned_array(size, np.uint8)
        except Exception:
            with self._lock:
                self._pinned -= size
            return None

    def _evict(self):
        """Free one cached block, the largest; return False if none is cached."""
        sizes = [size for size, blocks in self._free.items() if blocks]
        if not sizes:
            return False
        largest = max(sizes)
        self._free[largest].pop()
        self._pinned -= largest
        return True

    def _give_back(self, block, copies):
        """Cache a block whose array was freed, once the copies into it finished."""
        try:
            for event in copies:
                event.sync()
        except Exception:  # noqa: BLE001  (shutdown: the block is simply dropped)
            return
        with self._lock:
            self._free.setdefault(block.size, []).append(block)


_pinned_pool = PinnedPool()


def host_empty(shape, dtype):
    """Return a new host array for downloads, pinned if possible, and its copy record.

    See :meth:`PinnedPool.empty`: call ``copies.queued(stream)`` after every
    copy into the array.
    """
    return _pinned_pool.empty(shape, dtype)


def download(array, stream=None):
    """Copy a C-contiguous device array into a new host array, pinned if possible.

    The result owns its memory for as long as it or any view of it lives;
    the pool reuses a pinned block only after that and after the copy.
    """
    stream = as_stream(stream)
    array = as_device_array(array)
    out, copies = _pinned_pool.empty(array.shape, array.dtype)
    to_host(array, stream, out=out, sync=False)
    copies.queued(stream)
    stream.sync()
    return out


def to_host(array, stream=None, out=None, *, sync=True):
    """Copy a device array to the host.

    Parameters
    ----------
    array : CUDA array
    stream : optional
    out : numpy.ndarray, optional
        Destination of the same shape and dtype; a new array by default.
    sync : bool, default=True
        Wait for the copy. Otherwise the result is valid once ``stream`` is
        synchronized.
    """
    stream = as_stream(stream)
    array = as_device_array(array)
    fortran = array.is_f_contiguous() and not array.is_c_contiguous()
    if out is None:
        out = np.empty(array.shape, array.dtype, order="F" if fortran else "C")
    if array.size:
        same_layout = (array.is_c_contiguous() and out.flags.c_contiguous) or (
            fortran and out.flags.f_contiguous
        )
        if same_layout:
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
    # A compiled kernel is loaded once per device, so its handle belongs to
    # the device that is current: the device is part of the key.
    key = (core.Device().device_id, kernel, tuple(map(_arg_key, args)))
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


def _flat(array):
    """Return the contiguous device ``array`` as a 1-D view (``array`` if it is one)."""
    return array if array.ndim == 1 else array.reshape(-1)


def fill(array, value, stream=None):
    """Set every element of the contiguous device ``array`` to ``value``.

    A value of all-zero bytes (``0``, ``0.0``, but not ``-0.0``) and any value
    of a 32-bit type are written by the driver's memset, which takes a
    microsecond to enqueue; every other value by a kernel, which takes ten.
    """
    stream = as_stream(stream)
    if not array.size:
        return
    word = np.asarray(value, dtype=array.dtype)
    if not any(word.tobytes()):
        nbytes = array.size * array.dtype.itemsize
        _check(driver.cuMemsetD8Async(pointer(array), 0, nbytes, int(stream.handle)))
    elif array.dtype.itemsize == 4:
        bits = int(word.view(np.uint32))
        _check(
            driver.cuMemsetD32Async(
                pointer(array), bits, array.size, int(stream.handle)
            )
        )
    else:
        launch(_fill_kernel, array.size, stream, _flat(array), value)


def gather(source, ids, stream=None):
    """Return ``source[ids]`` for a 1-D or 2-D device array and integer ``ids``."""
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


def ascontiguous(array, stream=None, dtype=None):
    """Return ``array`` itself if C-contiguous, else a contiguous device copy.

    With ``dtype``, an array of another dtype is converted into a new one.
    """
    array = as_device_array(array)
    dtype = array.dtype if dtype is None else np.dtype(dtype)
    if (array.is_c_contiguous() or array.size == 0) and array.dtype == dtype:
        return array
    stream = as_stream(stream)
    out = empty(array.shape, dtype, stream=stream)
    if array.size == 0:
        return out
    if array.is_c_contiguous():
        launch(_copy_1d_kernel, array.size, stream, _flat(array), _flat(out))
    elif array.ndim == 1:
        launch(_copy_1d_kernel, array.size, stream, array, out)
    elif array.ndim == 2:
        launch(_copy_2d_kernel, array.size, stream, array, out)
    else:
        raise ValueError("non-contiguous device arrays must have at most 2 dimensions")
    return out


# Prefix sum ------------------------------------------------------------------------


@cuda.jit(device=True)
def _scan_tile(values, out, totals, store_total, shift, limit):
    """Inclusive-scan one tile of ``SCAN_TILE`` items of the calling block.

    Sums stored in ``out`` saturate at ``limit``; tile totals do not.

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
            out[first + item + shift] = min(local[item] + before, limit)
    if thread == 0 and store_total:
        totals[cuda.blockIdx.x] = shared[SCAN_THREADS - 1]


@cuda.jit(cache=True)
def _scan_tiles(values, out, totals, shift, limit):
    """Inclusive-scan one tile per block into ``out``, storing tile totals.

    With ``shift`` of one, ``out`` also gets a leading zero (CSR offsets).
    """
    if shift and cuda.blockIdx.x == 0 and cuda.threadIdx.x == 0:
        out[0] = 0
    _scan_tile(values, out, totals, True, shift, limit)


@cuda.jit(cache=True)
def _scan_single_tile(values, out, limit):
    """Inclusive-scan ``values`` of at most one tile into ``out``."""
    _scan_tile(values, out, out, False, 0, limit)


@cuda.jit(cache=True)
def _scan_offsets_single_tile(values, offsets, limit):
    """Write ``offsets[0] = 0`` and the inclusive scan of ``values`` after it."""
    if cuda.threadIdx.x == 0:
        offsets[0] = 0
    _scan_tile(values, offsets[1:], offsets, False, 0, limit)


@cuda.jit(cache=True)
def _add_tile_offsets(out, scanned_totals, shift, limit):
    """Add the scanned total of all previous tiles to every tile after the first."""
    tile = cuda.blockIdx.x + 1
    base = scanned_totals[cuda.blockIdx.x]
    for item in range(cuda.threadIdx.x, SCAN_TILE, cuda.blockDim.x):
        position = tile * SCAN_TILE + item
        if position + shift < out.size:
            out[position + shift] = min(out[position + shift] + base, limit)


@cache
def _largest(dtype):
    """Return the largest value of the integer ``dtype``, where scans saturate.

    Cached: ``np.iinfo`` takes about two microseconds per call.
    """
    return int(np.iinfo(dtype).max)


def inclusive_scan(values, out, stream=None, *, shift=0, limit=None):
    """Write the inclusive prefix sum of integer ``values`` into ``out``.

    Sums are accumulated in int64. ``out`` may alias ``values`` and may be a
    slice, for example ``offsets[1:]`` to build CSR offsets. The scan runs as
    a block scan of tiles, a recursive scan of the tile totals and a
    correction pass. With ``shift=1``, ``out`` must have one more item than
    ``values``: its first item is set to zero and the sums follow it. Sums
    written to ``out`` saturate at ``limit``, the largest value of its dtype
    by default, so an overflow shows as that value.
    """
    if limit is None:
        limit = _largest(out.dtype)
    stream = as_stream(stream)
    n = values.size
    if not n:
        return
    if n <= SCAN_TILE and not shift:
        launch_kernel(_scan_single_tile, 1, SCAN_THREADS, stream, values, out, limit)
        return
    tiles = (n + SCAN_TILE - 1) // SCAN_TILE
    totals = empty(tiles, np.int64, stream=stream)
    launch_kernel(
        _scan_tiles, tiles, SCAN_THREADS, stream, values, out, totals, shift, limit
    )
    if tiles > 1:
        inclusive_scan(totals, totals, stream)
        launch_kernel(
            _add_tile_offsets,
            tiles - 1,
            SCAN_THREADS,
            stream,
            out,
            totals,
            shift,
            limit,
        )
    release_after(stream, totals)


def exclusive_offsets(counts, offsets, stream=None):
    """Write CSR ``offsets`` (length ``len(counts) + 1``) from integer ``counts``.

    ``offsets[0]`` is zero and ``offsets[i + 1]`` the sum of ``counts[:i + 1]``.
    Up to one tile of counts takes a single kernel launch. Offsets saturate
    at the largest value of their dtype, which marks an overflow.
    """
    stream = as_stream(stream)
    if not counts.size:
        fill(offsets, 0, stream)
        return
    if counts.size <= SCAN_TILE:
        launch_kernel(
            _scan_offsets_single_tile,
            1,
            SCAN_THREADS,
            stream,
            counts,
            offsets,
            _largest(offsets.dtype),
        )
        return
    inclusive_scan(counts, offsets, stream, shift=1)
