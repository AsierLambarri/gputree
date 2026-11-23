"""Validation and conversion of user input."""

import math
from operator import index

import numpy as np
from numba import cuda

from ._device import (
    as_device_array,
    as_host,
    ascontiguous,
    default_stream,
    empty,
    is_device_array,
    launch,
    pointer,
    to_device,
)


def check_positive_int(value, name):
    """Return ``value`` as an int, raising unless it is a positive integer."""
    try:
        result = index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}"
        ) from None
    if result < 1:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def check_p(p):
    """Return the Minkowski norm ``p``, which must be 2 for now.

    Values outside ``[1, inf]`` are invalid; the other norms are not supported
    yet, because their code would cost every search kernel registers.
    """
    p = float(p)
    if not p >= 1.0:
        raise ValueError(f"p must be in [1, inf], got {p}")
    if p != 2.0:
        raise ValueError(
            f"only the Euclidean norm (p = 2) is supported for now, got p = {p}"
        )
    return p


def check_eps(eps):
    """Validate the approximation tolerance. gputree always searches exactly."""
    eps = float(eps)
    if not eps >= 0.0:
        raise ValueError(f"eps must be nonnegative, got {eps}")
    return eps


def check_upper_bound(distance_upper_bound, p):
    """Return the k-NN distance bound; the magnitude is used for ``p == 2``."""
    bound = float(distance_upper_bound)
    if math.isnan(bound):
        raise ValueError("distance_upper_bound must not be NaN")
    return abs(bound) if p == 2.0 else bound


COORDINATE_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))
"""The coordinate types a tree supports; its dtype is kept everywhere."""


def check_coordinate_dtype(dtype, name):
    """Return ``dtype`` if it is float32 or float64, else raise ``TypeError``."""
    dtype = np.dtype(dtype)
    if dtype not in COORDINATE_DTYPES:
        raise TypeError(f"{name} must be float32 or float64, got {dtype}")
    return dtype


def _as_array(values):
    """Return ``(on_device, array)`` without changing the dtype.

    CUDA input becomes a Numba device array view; anything else a NumPy array.
    """
    if is_device_array(values):
        return True, as_device_array(values)
    return False, np.asarray(values)


def as_points(data):
    """Return source coordinates as a C-contiguous array of their own dtype.

    NumPy input gives a NumPy array and CUDA input a Numba device array. Finiteness
    is checked during construction, together with the bounding box.

    Raises
    ------
    TypeError
        If the coordinates are not float32 or float64.
    ValueError
        If the array is not two-dimensional with at least one column.
    """
    device, array = _as_array(data)
    check_coordinate_dtype(array.dtype, "data")
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"data must have shape (n, m) with m > 0, got {array.shape}")
    return ascontiguous(array) if device else np.ascontiguousarray(array)


def as_queries(X, dimensions, dtype, *, flatten):
    """Return query points as a 2-D array that stays where it was.

    Parameters
    ----------
    X : array_like or CUDA array
        Query coordinates.
    dimensions : int
        Number of coordinates per point.
    dtype : numpy.dtype
        Coordinate type of the tree. The queries must have exactly this
        dtype; they are never converted.
    flatten : bool
        If True, reshape any array whose size is a multiple of
        ``dimensions`` into rows, as numba-kdtree does. Otherwise the last
        axis must have length ``dimensions``.

    Returns
    -------
    queries : numpy.ndarray or numba device array, shape (q, dimensions)
        NumPy for host input, a Numba device array for device input. Host
        coordinates are checked to be finite; device coordinates are not, to avoid a
        synchronization, and must be finite.
    batch_shape : tuple
        Shape of the input without its last axis.
    """
    device, array = _as_array(X)
    if array.dtype != dtype:
        raise TypeError(
            f"queries must have the tree's dtype {dtype}, got {array.dtype}"
        )
    if flatten:
        if array.size % dimensions:
            raise ValueError(
                f"query size {array.size} is not a multiple "
                f"of the dimension {dimensions}"
            )
        batch_shape = (array.size // dimensions,)
    else:
        if array.ndim == 0 or array.shape[-1] != dimensions:
            raise ValueError(
                f"queries must have a last axis of length {dimensions}, "
                f"got shape {array.shape}"
            )
        batch_shape = array.shape[:-1]
    if device:
        queries = ascontiguous(array).reshape(-1, dimensions)
    else:
        queries = np.ascontiguousarray(array).reshape(-1, dimensions)
    if not device and not np.isfinite(queries).all():
        raise ValueError("queries must contain only finite coordinates")
    return queries, batch_shape


@cuda.jit(cache=True)
def _normalize_radii(source, mode, out):
    """Convert radii to float64: absolute values (1), NaN for negatives (2) or as is."""
    for position in range(cuda.grid(1), out.size, cuda.gridsize(1)):
        value = float(source[position])
        if mode == 1:
            value = abs(value)
        elif mode == 2 and value < 0:
            value = np.nan
        out[position] = value


def as_radii(r, batch_shape, p, *, device, keep_sign=False, stream=None):
    """Broadcast radii to the query batch as float64 values on the host or device.

    Radii may be Python numbers or floating arrays of any precision; float32
    values convert to float64 exactly. Integer, boolean and complex arrays
    are rejected. The magnitude is used for the Euclidean norm, like
    numba-kdtree. With ``keep_sign``, negative radii match nothing instead,
    like scikit-learn; they become NaN, which every search treats as empty.
    Device radii of the batch's size stay on the device; anything else is
    prepared on the host and uploaded on ``stream`` when ``device`` is set.
    """
    dtype = getattr(r, "dtype", None)
    if isinstance(r, bool) or (dtype is not None and np.dtype(dtype).kind != "f"):
        raise TypeError(
            f"r must be a float or a floating array, got {dtype or type(r)}"
        )
    mode = 2 if keep_sign else int(p == 2.0)
    if device and is_device_array(r) and r.size == int(np.prod(batch_shape)):
        source = ascontiguous(r, stream).reshape(-1)
        radii = empty(source.size, np.float64, stream=stream)
        launch(
            _normalize_radii,
            source.size,
            stream or default_stream(),
            source,
            mode,
            radii,
        )
        return radii
    if is_device_array(r):
        r = as_host(r)
    radii = np.broadcast_to(np.asarray(r, dtype=np.float64), batch_shape)
    radii = np.ascontiguousarray(radii).reshape(-1)
    if keep_sign:
        radii = np.where(radii < 0, np.nan, radii)
    elif p == 2.0:
        radii = np.abs(radii)
    return to_device(radii, stream) if device else radii


def check_output(buffer, shape, dtype):
    """Return a caller-provided output as a Numba device array after checking it.

    The buffer must implement the CUDA Array Interface, be writable,
    C-contiguous and of the given shape and dtype.
    """
    if not is_device_array(buffer):
        raise TypeError("output buffers must be CUDA arrays")
    if buffer.__cuda_array_interface__["data"][1]:
        raise ValueError("output buffers must be writable")
    result = as_device_array(buffer)
    if (
        result.shape != tuple(shape)
        or result.dtype != dtype
        or not result.is_c_contiguous()
    ):
        raise ValueError(
            f"output must be a C-contiguous {np.dtype(dtype)} device array "
            f"of shape {tuple(shape)}"
        )
    return result


def check_disjoint(*arrays):
    """Raise if any two device arrays share memory."""
    spans = sorted(
        (pointer(array), pointer(array) + array.size * array.dtype.itemsize)
        for array in arrays
        if array.size
    )
    for (_, end), (start, _) in zip(spans[:-1], spans[1:], strict=True):
        if end > start:
            raise ValueError("input and output buffers must not overlap")
