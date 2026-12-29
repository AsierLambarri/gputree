"""Validation and conversion of user input."""

import math
import struct
from operator import index

import numpy as np

_FLOAT32_MAX = float(np.finfo(np.float32).max)
_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack

PUBLIC_WALKS = ("auto", "stack", "warp")


_DEVICE_ARRAY_TYPE = ()


def is_device_array(obj):
    """Return True if ``obj`` exposes the CUDA Array Interface (zero CUDA import)."""
    obj_type = type(obj)
    if obj_type is _DEVICE_ARRAY_TYPE:
        return True
    if obj_type is np.ndarray:
        return False
    return hasattr(obj, "__cuda_array_interface__")


def check_walk(walk):
    """Validate ``walk`` is one of ``("auto", "stack", "warp")``."""
    if walk not in PUBLIC_WALKS:
        raise ValueError(f"walk must be one of {PUBLIC_WALKS}, got {walk!r}")
    return walk


def check_positive_int(value, name):
    """Return ``value`` as an int, raising unless it is a positive integer."""
    if isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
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


def check_radius_order(return_sorted):
    """Return the row order that ``return_sorted`` asks of a radius search.

    Parameters
    ----------
    return_sorted : {False, True, "index", "distance"}
        ``False`` leaves rows unsorted, ``True`` and ``"index"`` sort them by
        original index, ``"distance"`` by squared distance, then index.

    Returns
    -------
    {None, "index", "distance"}
        None for unsorted rows, otherwise the name of the order.

    Raises
    ------
    ValueError
        For any other value.
    """
    if isinstance(return_sorted, bool | np.bool_):
        return "index" if return_sorted else None
    if isinstance(return_sorted, str) and return_sorted in ("index", "distance"):
        return return_sorted
    raise ValueError(
        "return_sorted must be False, True, 'index' or 'distance', "
        f"got {return_sorted!r}"
    )


FLOAT = np.dtype(np.float32)
"""The type of every coordinate, radius and distance gputree stores or returns."""

INDEX = np.dtype(np.int32)
"""The type of every point index and per-query count gputree stores or returns."""

INDEX_MAX = int(np.iinfo(INDEX).max)
"""Largest point index or per-query count: trees are limited to it."""

OFFSET = np.dtype(np.int64)
"""The type of every CSR row offset gputree stores or returns."""

OFFSET_MAX = int(np.iinfo(OFFSET).max)
"""Largest CSR offset."""


def check_coordinate_dtype(dtype, name):
    """Raise ``TypeError`` unless ``dtype`` is a real (float or integer) type.

    Such coordinates are converted to float32.
    """
    dtype = np.dtype(dtype)
    if dtype.kind not in "fiu":
        raise TypeError(f"{name} must hold real numbers, got {dtype}")
    return dtype


def _as_array(values):
    """Return ``(on_device, array)`` without changing the dtype.

    CUDA input becomes a Numba device array view; anything else a NumPy array.
    """
    if is_device_array(values):
        from ._device import as_device_array

        return True, as_device_array(values)
    return False, np.asarray(values)


def as_points(data):
    """Return source coordinates as a C-contiguous float32 array.

    NumPy input gives a NumPy array and CUDA input a Numba device array. Finiteness
    is checked during construction, together with the bounding box; values too
    large for float32 become infinite and fail that check.

    Raises
    ------
    TypeError
        If the coordinates are not real numbers.
    ValueError
        If the array is not two-dimensional with at least one column.
    """
    device, array = _as_array(data)
    check_coordinate_dtype(array.dtype, "data")
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"data must have shape (n, m) with m > 0, got {array.shape}")
    if array.shape[0] > INDEX_MAX:
        raise OverflowError(f"trees hold at most {INDEX_MAX} points")
    if device:
        from ._primitives import ascontiguous

        return ascontiguous(array, dtype=FLOAT)
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(array, dtype=FLOAT)


def as_host_points(data):
    """Return source coordinates as a C-contiguous float32 NumPy array on the host.

    CUDA array inputs are downloaded to the host before conversion.
    """
    if is_device_array(data):
        from ._device import as_device_array, to_host

        data = to_host(as_device_array(data))
    array = np.asarray(data)
    check_coordinate_dtype(array.dtype, "data")
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"data must have shape (n, m) with m > 0, got {array.shape}")
    if array.shape[0] > INDEX_MAX:
        raise OverflowError(f"trees hold at most {INDEX_MAX} points")
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(array, dtype=FLOAT)


def as_queries(X, dimensions, dtype=FLOAT, *, flatten, stream=None):
    """Return query points as a 2-D float32 array that stays where it was.

    Parameters
    ----------
    X : array_like or CUDA array
        Query coordinates.
    dimensions : int
        Number of coordinates per point.
    dtype : numpy.dtype, default=float32
        Coordinate type of the tree. Real queries of any other type are
        converted to it.
    flatten : bool
        If True, reshape any array whose size is a multiple of
        ``dimensions`` into rows, as numba-kdtree does. Otherwise the last
        axis must have length ``dimensions``.
    stream : optional
        Stream used if a device input needs a contiguous or dtype-converted
        copy.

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
    check_coordinate_dtype(array.dtype, "queries")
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
        from ._primitives import ascontiguous

        return (
            _as_rows(ascontiguous(array, stream, dtype=dtype), dimensions),
            batch_shape,
        )
    if array.dtype == dtype:
        queries = np.ascontiguousarray(array)
    else:
        # Values too large for float32 become infinite and are rejected below.
        with np.errstate(over="ignore"):
            queries = np.ascontiguousarray(array, dtype=dtype)
    queries = _as_rows(queries, dimensions)
    _check_finite_host(queries)
    return queries, batch_shape


_FINITE_CHUNK = 65536


def _check_finite_host(queries):
    """Raise ValueError unless every element of host array ``queries`` is finite.

    Uses a bounded 64 KiB L1-resident boolean scratch on large inputs to avoid
    multi-megabyte temporary allocations while staying SIMD-vectorized.
    """
    n = queries.size
    if n <= _FINITE_CHUNK:
        if np.count_nonzero(np.isfinite(queries)) != n:
            raise ValueError("queries must contain only finite coordinates")
        return
    flat = queries.ravel()
    buf = np.empty(_FINITE_CHUNK, dtype=np.bool_)
    for start in range(0, n, _FINITE_CHUNK):
        chunk = flat[start : start + _FINITE_CHUNK]
        view = buf[: chunk.size]
        np.isfinite(chunk, out=view)
        if not view.all():
            raise ValueError("queries must contain only finite coordinates")


def as_host_queries(X, dimensions, dtype=FLOAT, *, flatten):
    """Return validated finite query points as a 2-D float32 NumPy array on the host.

    CUDA array inputs are downloaded to the host before validation.
    """
    if is_device_array(X):
        from ._device import as_device_array, to_host

        return as_queries(
            to_host(as_device_array(X)), dimensions, dtype=dtype, flatten=flatten
        )
    return as_queries(X, dimensions, dtype=dtype, flatten=flatten)


def _as_rows(array, dimensions):
    """Return the contiguous ``array`` as rows of ``dimensions`` coordinates.

    Reshaping a Numba device array takes microseconds, so an array that
    already has that shape is returned as it is.
    """
    if array.ndim == 2 and array.shape[1] == dimensions:
        return array
    return array.reshape(-1, dimensions)


def as_radii(r, batch_shape, p, *, device, keep_sign=False, stream=None):
    """Broadcast radii to the query batch as float32 values on the host or device.

    Radii may be Python numbers or floating arrays of any precision. Integer,
    boolean and complex arrays are rejected. The magnitude is used for the
    Euclidean norm, like numba-kdtree. With ``keep_sign``, negative radii match
    nothing instead, like scikit-learn; they become NaN, which every search
    treats as empty.
    Device radii of the batch's size stay on the device; anything else is
    prepared on the host and uploaded on ``stream`` when ``device`` is set.
    """
    r_type = type(r)
    if r_type is float or r_type is int:
        val = float(r)
        if math.isnan(val):
            return math.nan
        if abs(val) > _FLOAT32_MAX:
            val = math.copysign(math.inf, val)
        else:
            val = _UNPACK_F32(_PACK_F32(val))[0]
        if keep_sign:
            return math.nan if val < 0.0 else val
        return abs(val) if p == 2.0 else val
    if isinstance(r, bool | complex | np.bool_ | np.complexfloating):
        raise TypeError(f"r must be a float or a floating array, got {type(r)}")
    dtype = getattr(r, "dtype", None)
    if dtype is not None and np.dtype(dtype).kind != "f":
        raise TypeError(f"r must be a float or a floating array, got {dtype}")
    mode = 2 if keep_sign else int(p == 2.0)
    size = math.prod(batch_shape)
    if is_device_array(r):
        from ._device import (
            as_device_array,
            as_stream,
            empty,
            release_after,
            to_host,
        )
        from ._launch import launch
        from ._primitives import (
            ascontiguous,
            broadcast_normalize_radii,
            normalize_radii,
        )

        device_r = as_device_array(r)
        try:
            broadcast = np.broadcast_shapes(device_r.shape, batch_shape)
        except ValueError:
            raise ValueError(
                f"radii of shape {device_r.shape} cannot be broadcast to {batch_shape}"
            ) from None
        if broadcast != batch_shape:
            raise ValueError(
                f"radii of shape {device_r.shape} cannot be broadcast to {batch_shape}"
            )
        if device:
            stream = as_stream(stream)
            if device_r.size == size:
                if (
                    p == 2.0
                    and not keep_sign
                    and device_r.dtype == FLOAT
                    and device_r.is_c_contiguous()
                ):
                    return device_r if device_r.ndim == 1 else device_r.reshape(-1)
                source = ascontiguous(device_r, stream).reshape(-1)
                radii = empty(source.size, FLOAT, stream=stream)
                launch(normalize_radii, source.size, stream, source, mode, radii)
                if source is not device_r:
                    release_after(stream, source)
                return radii
            if device_r.size == 1:
                source = ascontiguous(device_r, stream).reshape(-1)
                radii = empty(size, FLOAT, stream=stream)
                launch(broadcast_normalize_radii, size, stream, source, mode, radii)
                if source is not device_r:
                    release_after(stream, source)
                return radii
        r = to_host(device_r, stream)
    else:
        raw = np.asarray(r)
        if raw.ndim == 0:
            if raw.dtype.kind not in "fi":
                raise TypeError(
                    f"r must be a float or a floating array, got {raw.dtype}"
                )
        elif raw.dtype.kind != "f":
            raise TypeError(f"r must be a float or a floating array, got {raw.dtype}")
        r = raw
    with np.errstate(over="ignore"):
        radii = np.asarray(r, dtype=FLOAT)
    if radii.ndim == 0:
        # One radius for every query: pass it straight as a kernel scalar so
        # no broadcast copy, PCIe upload or device fill is needed.
        value = float(radii)
        if keep_sign:
            return math.nan if value < 0 else value
        return abs(value) if p == 2.0 else value
    radii = np.ascontiguousarray(np.broadcast_to(radii, batch_shape)).reshape(-1)
    if keep_sign:
        radii = np.where(radii < 0, np.nan, radii)
    elif p == 2.0:
        radii = np.abs(radii)
    if device:
        from ._device import to_device

        return to_device(radii, stream)
    return radii


def check_output(buffer, shape, dtype):
    """Return a caller-provided output as a Numba device array after checking it.

    The buffer must implement the CUDA Array Interface, be writable,
    C-contiguous and of the given shape and dtype.
    """
    if not is_device_array(buffer):
        raise TypeError("output buffers must be CUDA arrays")
    if buffer.__cuda_array_interface__["data"][1]:
        raise ValueError("output buffers must be writable")
    from ._device import as_device_array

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
    from ._device import pointer

    spans = sorted(
        (pointer(array), pointer(array) + array.size * array.dtype.itemsize)
        for array in arrays
        if array.size
    )
    for (_, end), (start, _) in zip(spans[:-1], spans[1:], strict=True):
        if end > start:
            raise ValueError("input and output buffers must not overlap")
