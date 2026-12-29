"""CUDA contexts, streams, stream-ordered device allocations and transfers.

* Device arrays are Numba ``DeviceNDArray`` views of buffers allocated from
  the CUDA stream-ordered memory pool through ``cuda.core``. Allocation takes
  under a microsecond; the buffer returns to the pool when the array is
  garbage-collected.
* Streams are ``cuda.core.Stream`` objects internally. :func:`as_stream`
  accepts ``None``, Numba, CuPy, PyTorch or ``cuda.core`` streams, objects
  with ``__cuda_stream__`` and raw handles. ``None`` selects the legacy
  default stream (handle 0), which synchronizes with every blocking stream.
* The current device's Numba context is cached by CUDA context handle
  (:func:`numba_context`, :func:`context_key`) to keep small-call dispatch
  overhead low while staying safe across threads, devices and ``cuda.close()``.
"""

import math
import threading
from collections import deque

import cuda.core as core
import numpy as np
from cuda.bindings import driver
from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import DeviceNDArray
from numba_cuda_mlir.numba_cuda.cudadrv.driver import MemoryPointer

from . import _validation

_validation._DEVICE_ARRAY_TYPE = DeviceNDArray

LEGACY_HANDLES = (0, 1)
"""Handles that both denote the legacy default stream."""

PER_THREAD_HANDLE = 2
"""Handle of CUDA's per-thread default stream."""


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


def numba_stream(stream):
    """Return the Numba stream that launches kernels on ``stream``."""
    handle = int(stream.handle)
    if handle in LEGACY_HANDLES:
        return cuda.default_stream()
    return cuda.external_stream(handle)


def record(stream):
    """Record and return an event on ``stream``."""
    return stream.record()


_in_flight = {}
_in_flight_lock = threading.Lock()


def release_after(stream, *buffers):
    """Keep ``buffers`` alive until the work queued on ``stream`` so far completes.

    For temporaries that a function drops while its kernels may still use
    them: freed buffers return to the pool ordered on the legacy default
    stream, which does not wait for non-blocking streams. Completed entries
    are popped from the front of each stream's FIFO queue in amortized O(1).
    Owned pooled buffers are closed directly on ``stream`` via stream-ordered
    ``cuMemFreeAsync`` without retaining Python references.
    """
    stream = as_stream(stream)
    remaining = []
    for buf in buffers:
        if buf is None:
            continue
        if _try_close_pooled(buf, stream):
            continue
        remaining.append(buf)
    if not remaining:
        return
    handle = int(stream.handle)
    event = record(stream)
    with _in_flight_lock:
        for stream_handle in list(_in_flight):
            queue = _in_flight[stream_handle]
            while queue and queue[0][0].is_done:
                queue.popleft()
            if not queue and stream_handle != handle:
                del _in_flight[stream_handle]
        queue = _in_flight.get(handle)
        if queue is None:
            queue = _in_flight[handle] = deque()
        queue.append((event, tuple(remaining)))


def _try_close_pooled(array, stream):
    """Close an owned pooled ``DeviceNDArray`` on ``stream``; return True if closed."""
    if not isinstance(array, DeviceNDArray):
        return False
    gpu_data = getattr(array, "gpu_data", None)
    owner = getattr(gpu_data, "owner", None)
    if isinstance(owner, _PooledBlock):
        owner.close(stream)
        return True
    return False


def close_on_stream(stream, *arrays):
    """Release owned pooled device arrays asynchronously on ``stream``."""
    stream = as_stream(stream)
    for array in arrays:
        if array is not None:
            _try_close_pooled(array, stream)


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
            f"numba_cuda_mlir.cuda.select_device({device_id}) or "
            f"numba_cuda_mlir.cuda.gpus[{device_id}]"
        )


# The current device -------------------------------------------------------------------

_contexts = {}
"""Numba's context of every CUDA context that was current on some thread."""


def numba_context():
    """Return Numba's context for the CUDA context that is current on this thread.

    This is ``numba_cuda_mlir.cuda.current_context()``, which also makes Numba's context
    of the device current on a thread that has none (a new thread, or one whose
    context stack was emptied), but answered from a cache: Numba spends about
    2 microseconds per call querying the driver and taking a lock, and the
    small calls of this package ask for the context a dozen times.

    The cache is keyed by the handle of the current CUDA context, which the
    driver reports in a fraction of a microsecond. An entry is trusted only
    while its context is still the primary context of its device:
    ``numba_cuda_mlir.cuda.close()`` and device resets drop that context, and the next
    ``current_context()`` call makes a new one.
    """
    handle = driver.cuCtxGetCurrent()[1]
    context = _contexts.get(handle)
    if context is None or context.device.primary_context is not context:
        context = cuda.current_context()
        _contexts[driver.cuCtxGetCurrent()[1]] = context
        _configure_default_pool(context.device.id)
    return context


def context_key():
    """Return a hashable handle for the active CUDA context, creating it if needed."""
    handle = driver.cuCtxGetCurrent()[1]
    context = _contexts.get(handle)
    if context is None or context.device.primary_context is not context:
        context = cuda.current_context()
        handle = driver.cuCtxGetCurrent()[1]
        _contexts[handle] = context
        _configure_default_pool(context.device.id)
    return handle


def current_device_id():
    """Return the current CUDA device's ordinal, creating Numba's context if needed."""
    return numba_context().device.id


def current_device():
    """Return the current ``cuda.core`` device, creating Numba's context if needed."""
    numba_context()
    return core.Device()


# Pooled allocation -----------------------------------------------------------------


class _PooledBlock:
    """Owner of one pooled ``cuda.core`` buffer, returned to the pool on collection."""

    __slots__ = ("buffer",)

    def __init__(self, buffer):
        """Own ``buffer``."""
        self.buffer = buffer

    def close(self, stream=None):
        """Idempotently free the underlying buffer on ``stream``."""
        buf = self.buffer
        if buf is None:
            return
        self.buffer = None
        try:  # noqa: SIM105
            buf.close(default_stream() if stream is None else stream)
        except Exception:
            pass

    def __del__(self):
        """Free the buffer on the default stream if not already closed.

        The allocation stream may be destroyed by now, the default stream never is.
        """
        buf = self.buffer
        if buf is None:
            return
        self.buffer = None
        # Not contextlib.suppress: at interpreter shutdown the module's globals
        # may already be None, and then there is nothing left to free.
        try:  # noqa: SIM105
            buf.close(default_stream())
        except Exception:
            pass


_SUCCESS = driver.CUresult.CUDA_SUCCESS
_UINT64_MAX = (1 << 64) - 1
_MIN_RELEASE_THRESHOLD = 256 << 20
_TRIM_KEEP_BYTES = 64 << 20
_configured_pools = set()


def _check(result):
    """Raise on a failed CUDA driver call and return its value, if any."""
    status = result[0]
    if status != _SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {status!r}")
    return result[1] if len(result) > 1 else None


def _configure_default_pool(dev_id):
    """Bound the CUDA default mempool release threshold when still at ``UINT64_MAX``.

    ``cuda.core`` initializes the default stream-ordered pool with an infinite
    release threshold, which keeps large transient VRAM spikes reserved
    indefinitely. When the active resource is still the unmodified default
    pool, cap its release threshold to ``max(256 MiB, total_vram // 8)`` so
    repeated working sets stay warm while huge spikes return to the OS.
    """
    if dev_id in _configured_pools:
        return
    _configured_pools.add(dev_id)
    try:
        resource = core.Device(dev_id).memory_resource
        status, default_pool = driver.cuDeviceGetDefaultMemPool(dev_id)
        if status != _SUCCESS or int(resource.handle) != int(default_pool):
            return
        if resource.attributes.release_threshold != _UINT64_MAX:
            return
        status, total_vram = driver.cuDeviceTotalMem(dev_id)
        if status != _SUCCESS:
            return
        threshold = max(_MIN_RELEASE_THRESHOLD, int(total_vram) // 8)
        driver.cuMemPoolSetAttribute(
            default_pool,
            driver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            driver.cuuint64_t(threshold),
        )
    except Exception:
        pass


def _check_nonnegative_int(value, name):
    """Return ``value`` as a non-negative int, rejecting booleans and negatives."""
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    try:
        result = int(value.__index__())
    except AttributeError:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}"
        ) from None
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {result}")
    return result


def trim_default_pool(device_id=None, min_bytes_to_keep=0):
    """Release already-retired unused VRAM above ``min_bytes_to_keep``.

    Never synchronizes and never frees live or stream-ordered in-flight
    allocations, and leaves custom application memory resources untouched.
    """
    keep = _check_nonnegative_int(min_bytes_to_keep, "min_bytes_to_keep")
    dev_id = None if device_id is None else _check_nonnegative_int(device_id, "device")
    if core is None or driver is None:
        return
    if dev_id is None:
        numba_context()
        device = core.Device()
    else:
        device = core.Device(dev_id)
    resource = device.memory_resource
    status, default_pool = driver.cuDeviceGetDefaultMemPool(device.device_id)
    if status != _SUCCESS or int(resource.handle) != int(default_pool):
        return
    attrs = resource.attributes
    if attrs.reserved_mem_current - attrs.used_mem_current > keep:
        resource.trim(keep)


def set_default_pool_release_threshold(threshold, device_id=None):
    """Set ``CU_MEMPOOL_ATTR_RELEASE_THRESHOLD`` on the CUDA default mempool.

    Records the device as explicitly configured so :func:`_configure_default_pool`
    will not override the caller's threshold on later context lookups.
    """
    limit = _check_nonnegative_int(threshold, "threshold")
    if limit > _UINT64_MAX:
        raise ValueError(f"threshold must be <= {_UINT64_MAX}, got {limit}")
    if device_id is None:
        dev_id = current_device_id()
    else:
        dev_id = _check_nonnegative_int(device_id, "device")
    default_pool = _check(driver.cuDeviceGetDefaultMemPool(dev_id))
    _check(
        driver.cuMemPoolSetAttribute(
            default_pool,
            driver.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            driver.cuuint64_t(limit),
        )
    )
    _configured_pools.add(dev_id)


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
    if type(dtype) is not np.dtype:
        dtype = np.dtype(dtype)
    itemsize = dtype.itemsize
    t_shape = type(shape)
    if t_shape is int:
        shape = (shape,)
        nbytes = shape[0] * itemsize
        strides = (itemsize,)
    elif t_shape is tuple and len(shape) == 2 and order == "C":
        d0 = int(shape[0])
        d1 = int(shape[1])
        shape = (d0, d1)
        nbytes = d0 * d1 * itemsize
        strides = (max(d1, 1) * itemsize, itemsize)
    else:
        shape = (
            (int(shape),) if isinstance(shape, _INTEGERS) else tuple(map(int, shape))
        )
        nbytes = math.prod(shape) * itemsize
        strides = _strides(shape, dtype, order)
    if stream is None:
        stream = core.LEGACY_DEFAULT_STREAM
    elif type(stream) is not core.Stream:
        stream = as_stream(stream)
    context = numba_context()
    buffer = core.Device().memory_resource.allocate(max(nbytes, 8), stream=stream)
    mem_pointer = MemoryPointer(
        context, int(buffer.handle), nbytes, owner=_PooledBlock(buffer)
    )
    return DeviceNDArray(shape, strides, dtype, gpu_data=mem_pointer)


def empty_many(specs, *, stream=None):
    """Allocate multiple C-contiguous pooled device arrays with one context lookup."""
    if stream is None:
        stream = core.LEGACY_DEFAULT_STREAM
    elif type(stream) is not core.Stream:
        stream = as_stream(stream)
    context = numba_context()
    alloc = core.Device().memory_resource.allocate
    out = []
    for shape, dtype in specs:
        if type(dtype) is not np.dtype:
            dtype = np.dtype(dtype)
        itemsize = dtype.itemsize
        if len(shape) == 1:
            n0 = int(shape[0])
            shape_t = (n0,)
            nbytes = n0 * itemsize
            strides = (itemsize,)
        elif len(shape) == 2:
            d0, d1 = int(shape[0]), int(shape[1])
            shape_t = (d0, d1)
            nbytes = d0 * d1 * itemsize
            strides = (max(d1, 1) * itemsize, itemsize)
        else:
            shape_t = tuple(map(int, shape))
            nbytes = math.prod(shape_t) * itemsize
            strides = _strides(shape_t, dtype, "C")
        buffer = alloc(max(nbytes, 8), stream=stream)
        mem_pointer = MemoryPointer(
            context, int(buffer.handle), nbytes, owner=_PooledBlock(buffer)
        )
        out.append(DeviceNDArray(shape_t, strides, dtype, gpu_data=mem_pointer))
    return tuple(out)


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


def as_device_array(obj):
    """Return a Numba device array that views ``obj`` without copying.

    ``obj`` is any object that implements the CUDA Array Interface (Numba,
    CuPy, PyTorch, ...). Numba device arrays are returned unchanged.
    """
    if type(obj) is DeviceNDArray or isinstance(obj, DeviceNDArray):
        return obj
    return cuda.as_cuda_array(obj, sync=False)


def as_numba(*arrays):
    """Return Numba device views of CUDA arrays without copying."""
    for array in arrays:
        if type(array) is not DeviceNDArray:
            return tuple(map(as_device_array, arrays))
    return arrays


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


# Transfers -------------------------------------------------------------------------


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
