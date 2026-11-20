"""Validation and conversion of user input."""

import math
from operator import index

import cupy as cp
import numpy as np


def is_device_array(value):
    """Return True for objects that implement the CUDA Array Interface."""
    return hasattr(value, "__cuda_array_interface__")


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
    """Return the Minkowski norm ``p`` as a float in ``[1, inf]``."""
    p = float(p)
    if not p >= 1.0:
        raise ValueError(f"p must be in [1, inf], got {p}")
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


def floating_dtype(values):
    """Return float32 for float32 input and float64 for anything else."""
    dtype = getattr(values, "dtype", None)
    if dtype is None:
        dtype = np.asarray(values).dtype
    return np.dtype(np.float32) if dtype == np.float32 else np.dtype(np.float64)


def _check_real(array):
    """Raise unless the array holds real numbers."""
    if array.dtype.kind not in "biuf":
        raise TypeError(f"coordinates must be real numbers, got dtype {array.dtype}")


def as_points(data, dtype):
    """Return source coordinates as a C-contiguous array of ``dtype``.

    NumPy input gives a NumPy array and CUDA input a CuPy array. Finiteness
    is checked during construction, together with the bounding box.

    Raises
    ------
    ValueError
        If the array is not two-dimensional with at least one column.
    """
    xp = cp if is_device_array(data) else np
    array = xp.asarray(data)
    _check_real(array)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"data must have shape (n, m) with m > 0, got {array.shape}")
    return xp.ascontiguousarray(array, dtype=dtype)


def as_queries(X, dimensions, dtype, *, flatten):
    """Return query points as a 2-D array that stays where it was.

    Parameters
    ----------
    X : array_like or CUDA array
        Query coordinates.
    dimensions : int
        Number of coordinates per point.
    dtype : numpy.dtype
        Coordinate type of the tree.
    flatten : bool
        If True, reshape any array whose size is a multiple of
        ``dimensions`` into rows, as numba-kdtree does. Otherwise the last
        axis must have length ``dimensions``.

    Returns
    -------
    queries : numpy.ndarray or cupy.ndarray, shape (q, dimensions)
        NumPy for host input, CuPy for device input. Host coordinates are
        checked to be finite; device coordinates are not, to avoid a
        synchronization, and must be finite.
    batch_shape : tuple
        Shape of the input without its last axis.
    """
    device = is_device_array(X)
    xp = cp if device else np
    array = cp.asarray(X) if device else np.asarray(X)
    _check_real(array)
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
    queries = xp.ascontiguousarray(array, dtype=dtype).reshape(-1, dimensions)
    if not device and not np.isfinite(queries).all():
        raise ValueError("queries must contain only finite coordinates")
    return queries, batch_shape


def as_radii(r, batch_shape, p, *, device, keep_sign=False):
    """Broadcast radii to the query batch as float64 values on the host or device.

    The magnitude is used for the Euclidean norm, like numba-kdtree. With
    ``keep_sign``, negative radii match nothing instead, like scikit-learn;
    they become NaN, which every search route treats as empty.
    """
    xp = cp if device else np
    if is_device_array(r) and not device:
        r = cp.asnumpy(r)
    radii = xp.broadcast_to(xp.asarray(r, dtype=xp.float64), batch_shape)
    radii = xp.ascontiguousarray(radii).reshape(-1)
    if keep_sign:
        return xp.where(radii < 0, xp.nan, radii)
    return xp.abs(radii) if p == 2.0 else radii


def check_output(buffer, shape, dtype):
    """Return a caller-provided output as a CuPy array after checking it.

    The buffer must implement the CUDA Array Interface, be writable,
    C-contiguous, of the given shape and dtype, and live on the current device.
    """
    if not is_device_array(buffer):
        raise TypeError("output buffers must be CUDA arrays")
    if buffer.__cuda_array_interface__["data"][1]:
        raise ValueError("output buffers must be writable")
    result = cp.asarray(buffer)
    if (
        result.shape != tuple(shape)
        or result.dtype != dtype
        or not result.flags.c_contiguous
        or result.device.id != cp.cuda.Device().id
    ):
        raise ValueError(
            f"output must be a C-contiguous {np.dtype(dtype)} device array "
            f"of shape {tuple(shape)}"
        )
    return result


def check_disjoint(*arrays):
    """Raise if any two CuPy arrays share memory."""
    spans = sorted(
        (array.data.ptr, array.data.ptr + array.nbytes)
        for array in arrays
        if array.size
    )
    for (_, end), (start, _) in zip(spans[:-1], spans[1:], strict=True):
        if end > start:
            raise ValueError("input and output buffers must not overlap")
