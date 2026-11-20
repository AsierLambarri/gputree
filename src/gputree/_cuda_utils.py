"""Streams, devices and kernel launches shared by CuPy and Numba code."""

import cupy as cp
from numba import cuda

PER_THREAD_STREAM = 2
"""Handle of CUDA's per-thread default stream, shared by every host thread."""


def as_cupy_stream(stream=None):
    """Return ``stream`` as a CuPy stream.

    Parameters
    ----------
    stream : None, cupy stream, numba stream or int, optional
        ``None`` selects CuPy's current stream. Numba streams and raw handles
        are wrapped without taking ownership.
    """
    if stream is None:
        return cp.cuda.get_current_stream()
    if isinstance(stream, cp.cuda.Stream | cp.cuda.ExternalStream):
        return stream
    handle = getattr(stream, "handle", stream)
    handle = getattr(handle, "value", handle)
    if not handle:
        return cp.cuda.Stream.null
    return cp.cuda.ExternalStream(int(handle))


def numba_stream(stream):
    """Return a Numba stream for the CuPy ``stream``."""
    return cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()


def as_numba(*arrays):
    """Return Numba device views of CuPy arrays without synchronizing."""
    return tuple(cuda.as_cuda_array(array, sync=False) for array in arrays)


def launch(kernel, threads, stream, *args, block=128):
    """Launch ``kernel`` over ``threads`` threads in blocks of ``block``.

    CuPy array arguments are converted to Numba views. Nothing is launched
    when ``threads`` is zero.
    """
    if threads <= 0:
        return
    args = tuple(
        cuda.as_cuda_array(arg, sync=False) if isinstance(arg, cp.ndarray) else arg
        for arg in args
    )
    kernel[(threads + block - 1) // block, block, numba_stream(stream)](*args)


def check_device(device_id):
    """Raise unless CuPy and Numba both target the CUDA device ``device_id``."""
    current = cp.cuda.Device().id
    if current != device_id:
        raise ValueError(
            f"the tree lives on CUDA device {device_id}, "
            f"but CuPy's current device is {current}"
        )
    numba_device = cuda.current_context().device.id
    if numba_device != device_id:
        raise ValueError(
            f"the tree lives on CUDA device {device_id}, "
            f"but Numba's current device is {numba_device}; select it with "
            f"numba.cuda.select_device({device_id}) or numba.cuda.gpus[{device_id}]"
        )


def wait_for(stream, event):
    """Make ``stream`` wait for ``event`` unless the event already completed.

    Returns
    -------
    bool
        True when the event is known to be complete.
    """
    if event.done:
        return True
    stream.wait_event(event)
    return False
