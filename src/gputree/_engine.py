"""Shared GPU storage and numba-kdtree compatibility methods."""

from dataclasses import dataclass
from math import inf, isnan
from operator import index
from threading import Lock

import cupy as cp
import numpy as np
from numba import cuda, njit, types
from numba.typed import List

from . import _kernels
from .device import DeviceView
from .block import _build_small_tree


@njit
def _host_rows(indices, offsets, sort):
    rows = List.empty_list(types.int64[::1])
    for i in range(len(offsets) - 1):
        row = indices[offsets[i]:offsets[i + 1]].copy()
        if sort:
            row.sort()
        rows.append(row)
    return rows

_pack_float32_keys = cp.ElementwiseKernel(
    "raw float32 points, int64 ids, int64 tags, raw int64 axes, int64 level, int64 dimensions",
    "uint64 keys",
    """
    const unsigned bits = __float_as_uint(points[ids * dimensions + axes[level]]);
    const unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    keys = (static_cast<unsigned long long>(tags + 1) << 32) | ordered;
    """,
    "gputree_pack_float32_keys",
)


def _positive_int(value, name):
    result = index(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _metric(p, eps):
    p, eps = float(p), float(eps)
    if not p >= 1:
        raise ValueError("p must be in [1, inf]")
    if not eps >= 0:
        raise ValueError("eps must be nonnegative")
    return p


def _stream(stream):
    if stream is None:
        return cp.cuda.get_current_stream()
    if isinstance(stream, (cp.cuda.Stream, cp.cuda.ExternalStream)):
        return stream
    pointer = getattr(stream, "handle", stream)
    pointer = getattr(pointer, "value", pointer)
    if not pointer:
        return cp.cuda.Stream.null
    return cp.cuda.ExternalStream(int(pointer))


def _device_input(values):
    return hasattr(values, "__cuda_array_interface__")


def _array(values, dtype=None, *, validate=False):
    if _device_input(values):
        result = cp.asarray(values, order="C")
        if result.dtype.kind not in "biuf":
            raise TypeError("coordinates must be real numbers")
        result = cp.ascontiguousarray(result, dtype=dtype)
        if validate and not cp.isfinite(result).all().item():
            raise ValueError("coordinates must be finite")
        return result
    result = np.asarray(values)
    if result.dtype.kind not in "biuf":
        raise TypeError("coordinates must be real numbers")
    result = np.asarray(result, dtype=dtype, order="C")
    if not np.isfinite(result).all():
        raise ValueError("coordinates must be finite")
    return cp.asarray(result)


def _output(buffer, shape, dtype):
    if buffer is None:
        return cp.empty(shape, dtype=dtype)
    if not _device_input(buffer):
        raise TypeError("output buffers must be CUDA arrays")
    if buffer.__cuda_array_interface__["data"][1]:
        raise ValueError("output buffers must be writable")
    result = cp.asarray(buffer)
    if (result.shape != shape or result.dtype != dtype or not result.flags.c_contiguous
            or result.device.id != cp.cuda.Device().id):
        raise ValueError(f"output must be a contiguous {np.dtype(dtype)} device array of shape {shape}")
    return result


def _disjoint(buffers):
    spans = sorted((a.data.ptr, a.data.ptr + a.nbytes) for a in buffers if a.size)
    if any(end > start for (_, end), (start, _) in zip(spans[:-1], spans[1:])):
        raise ValueError("input and output buffers must not overlap")


@dataclass(frozen=True)
class RadiusCSR:
    """Device arrays for a batch of radius queries.

    When the required size exceeds capacity, offsets and status are valid and
    the indices buffer is untouched. Consume only indices[:required] on success.
    The one-element required and overflow arrays are on the device.
    """

    offsets: cp.ndarray
    indices: cp.ndarray
    required: cp.ndarray
    overflow: cp.ndarray


class KDTree:
    """A left-balanced GPU tree with numba-kdtree's point-query API."""

    def __init__(self, data, leafsize=10, compact=False, balanced=False, root_bbox=None):
        dtype = data.dtype if hasattr(data, "dtype") else np.asarray(data).dtype
        dtype = np.float32 if dtype == np.float32 else np.float64
        self._build(data, dtype, leafsize, compact, balanced, root_bbox)

    def _build(self, data, dtype, leafsize, compact, balanced, root_bbox, *, validate=False):
        self.leafsize = _positive_int(leafsize, "leafsize")
        self._compact = bool(compact)
        self._balanced = bool(balanced)
        self._device = cp.cuda.Device().id
        stream = cp.cuda.get_current_stream()
        source = _array(data, dtype, validate=validate)
        if source.ndim != 2 or source.shape[1] == 0:
            raise ValueError("data must have shape (n, m) with m > 0")
        self.n, self.m = source.shape

        if self.n:
            tight_bbox = cp.stack((source.min(axis=0), source.max(axis=0)))
        else:
            tight_bbox = cp.zeros((2, self.m), dtype=dtype)
        if root_bbox is None:
            self._bbox = tight_bbox
        else:
            bbox = cp.asarray(root_bbox, dtype=dtype)
            if bbox.shape != (2, self.m):
                raise ValueError("root_bbox must have shape (2, m)")
            valid = (bbox[0] <= bbox[1]).all()
            if self.n:
                valid &= (bbox[0] <= tight_bbox[0]).all() & (tight_bbox[1] <= bbox[1]).all()
            if not valid.item():
                raise ValueError("root_bbox must enclose the data")
            self._bbox = bbox.copy()

        height = self.n.bit_length()
        axes = cp.arange(height, dtype=cp.int64) % self.m
        if compact and self.n:
            # A global spread ordering adds one small sort without per-node bounds.
            spread = tight_bbox[1].astype(cp.float64) - tight_bbox[0]
            axes = cp.argsort(-spread)[axes]
        permutation = cp.empty(self.n, dtype=cp.int64)
        if 0 < self.n <= 512:
            heap = cp.empty_like(source)
            threads = max(32, 1 << (self.n - 1).bit_length())
            nb_stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
            buffers = (cuda.as_cuda_array(a, sync=False) for a in (source, heap, permutation, axes))
            _build_small_tree[1, threads, nb_stream](*buffers)
            self._install(heap, permutation, axes, stream, (source,))
            return
        ids = cp.arange(self.n, dtype=cp.int64)
        tags = cp.zeros(self.n, dtype=cp.int64)
        last = self.n - ((1 << (height - 1)) - 1) if height else 0
        radix = source.dtype == np.float32 and not balanced and self.n < 2**32
        packed = cp.empty(self.n, dtype=cp.uint64) if radix and height > 1 else None
        for level in range(height):
            span = 1 << (height - level - 1)
            if span > 1:
                if packed is not None:
                    _pack_float32_keys(source, ids, tags, axes, level, self.m, packed)
                    order = cp.argsort(packed)
                else:
                    coordinates = source[ids, axes[level]]
                    keys = (ids, coordinates, tags) if balanced else (coordinates, tags)
                    # CUDA-resident arrays cannot approach the 2**53 exact integer
                    # limit of the common float64 dtype required by CuPy lexsort.
                    order = cp.lexsort(cp.stack(keys))
                tags, ids = tags[order], ids[order]
            self._launch(_kernels.retag, self.n, stream, ids, tags, permutation,
                         (1 << level) - 1, span, last)
        self._install(source[permutation], permutation, axes, stream, (source,))

    def _install(self, points, ids, axes, stream, owners=()):
        self._points, self._ids, self._axes = points, ids, axes
        self._data = None
        self._ready = stream.record()
        self._build_stream = stream
        self._view = DeviceView(*(cuda.as_cuda_array(a, sync=False) for a in (points, ids, axes)))
        self._lock = Lock()
        self._pending = [(self._ready, owners)]

    @property
    def size(self):
        return self.n

    @property
    def data(self):
        if self._data is None:
            stream = self._use_stream(None)
            with stream:
                original = cp.empty_like(self._points)
                original[self._ids] = self._points
                self._data = original.get()
        return self._data

    @property
    def idx(self):
        self._use_stream(None)
        return self._ids.get()

    @property
    def root_bbox(self):
        self._use_stream(None)
        return self._bbox.get()

    def _use_stream(self, stream):
        if cp.cuda.Device().id != self._device:
            raise ValueError("the tree belongs to a different CUDA device")
        stream = _stream(stream)
        # CUDA's per-thread default stream has the same handle in every thread.
        if stream.ptr == 2 or stream.ptr != self._build_stream.ptr:
            stream.wait_event(self._ready)
        with self._lock:
            self._pending = [(event, owners) for event, owners in self._pending if not event.done]
        return stream

    def _retain(self, stream, *owners):
        event = stream.record()
        with self._lock:
            self._pending.append((event, owners))

    def _launch(self, kernel, size, stream, *args):
        if not size:
            return
        threads = 64 if self.leafsize <= 8 else 128 if self.leafsize <= 32 else 256
        views = (
            cuda.as_cuda_array(arg, sync=False) if isinstance(arg, cp.ndarray) else arg
            for arg in args
        )
        numba_stream = cuda.external_stream(stream.ptr) if stream.ptr else cuda.default_stream()
        kernel[(size + threads - 1) // threads, threads, numba_stream](*views)

    def device_view(self, stream=None):
        """Return Numba arrays for use as one CUDA kernel argument."""
        self._use_stream(stream)
        return self._view

    def _queries(self, X):
        return _array(X, self._points.dtype).reshape(-1, self.m)

    def _radii(self, r, shape, p):
        radii = cp.asarray(r, dtype=cp.float64)
        radii = cp.broadcast_to(radii, shape).reshape(-1)
        # Both upstream implementations square Euclidean radii.
        return cp.abs(radii) if p == 2.0 else radii

    def query_device(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, *,
                     stream=None, out=None):
        """Return (distances, indices, counts) as CuPy arrays, optionally using out."""
        stream = self._use_stream(stream)
        with stream:
            points = self._queries(X)
            result = self._query_arrays(points, k, p, eps, distance_upper_bound, stream, out)
            self._retain(stream, X, points, result)
            return result

    def _query_arrays(self, points, k, p, eps, bound, stream, out):
        k = _positive_int(k, "k")
        p = _metric(p, eps)
        bound = float(bound)
        if isnan(bound):
            raise ValueError("distance_upper_bound must be a number")
        if p == 2.0:
            bound = abs(bound)
        n = points.shape[0]
        buffers = (None, None, None) if out is None else out
        dist, ids, counts = (
            _output(buffer, shape, dtype)
            for buffer, shape, dtype in zip(
                buffers, ((n, k), (n, k), (n,)),
                (self._points.dtype, np.int64, np.int64), strict=True,
            )
        )
        if out is not None:
            _disjoint((points, dist, ids, counts))
        # Keep the k-NN heap in double precision even for float32 result buffers.
        work = dist if dist.dtype == np.float64 or k == 1 else cp.empty(dist.shape, cp.float64)
        self._launch(_kernels.query_batch, n, stream, *self._view, points, p, bound,
                     bound == inf, work, ids, counts)
        if work is not dist:
            dist[...] = work
        return dist, ids, counts

    def query(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf):
        return tuple(a.get() for a in self.query_device(X, k, p, eps, distance_upper_bound))

    query_parallel = query

    def _cooperative(self, points, p):
        return p == 2.0 and 128 <= self.n <= 1024 and points.shape[0] >= 128

    def _counts(self, points, radii, p, stream, *, cooperative=None):
        counts = cp.empty(points.shape[0], dtype=cp.int64)
        if cooperative is None:
            cooperative = self._cooperative(points, p)
        if cooperative:
            self._launch(_kernels.count_warps, 32 * len(counts), stream, self._points, points, radii, counts)
        else:
            self._launch(_kernels.count_batch, len(counts), stream, *self._view, points, radii, p, counts)
        return counts

    def _csr(self, points, radii, p, stream, offsets, indices, *, cooperative=None):
        n = points.shape[0]
        if self.n * n > np.iinfo(np.int64).max:
            raise OverflowError("maximum CSR size exceeds int64 offsets")
        caller_offsets = offsets is not None
        offsets = _output(offsets, (n + 1,), np.int64)
        if indices is not None:
            if not _device_input(indices) or len(indices.shape) != 1:
                raise ValueError("indices must be a one-dimensional CUDA buffer")
            indices = _output(indices, indices.shape, np.int64)
            _disjoint((points, offsets, indices))
        elif caller_offsets:
            _disjoint((points, offsets))
        if cooperative is None:
            cooperative = self._cooperative(points, p)
        offsets[0] = 0
        cp.cumsum(self._counts(points, radii, p, stream, cooperative=cooperative), out=offsets[1:])
        required = offsets[-1:]
        if indices is None:
            indices = cp.empty(int(required.item()), dtype=cp.int64)
        if cooperative:
            self._launch(_kernels.fill_warps, 32 * n, stream, self._points, self._ids,
                         points, radii, offsets, indices)
        else:
            self._launch(_kernels.fill_batch, n, stream, *self._view, points, radii, p, offsets, indices)
        return RadiusCSR(offsets, indices, required, required > indices.size)

    def query_radius_csr(self, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None):
        """Return GPU CSR arrays, with asynchronous capacity reporting when indices is supplied."""
        stream = self._use_stream(stream)
        with stream:
            p = _metric(p, eps)
            points = self._queries(X)
            radii = self._radii(r, (points.shape[0],), p)
            result = self._csr(points, radii, p, stream, offsets, indices)
            self._retain(stream, X, r, points, radii, result)
            return result

    def query_radius(self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
        stream = self._use_stream(None)
        p = _metric(p, eps)
        points = self._queries(X)
        radii = self._radii(r, (points.shape[0],), p)
        if return_length:
            counts = self._counts(points, radii, p, stream).get()
            return _host_rows(counts, np.arange(len(counts) + 1, dtype=np.int64), False)
        result = self._csr(points, radii, p, stream, None, None)
        return _host_rows(result.indices.get(), result.offsets.get(), return_sorted)

    query_radius_parallel = query_radius

    def __getstate__(self):
        self._use_stream(None)
        options = self.leafsize, self._compact, self._balanced
        arrays = tuple(a.get() for a in (self._points, self._ids, self._axes, self._bbox))
        return 1, options, arrays

    def __setstate__(self, state):
        version, options, arrays = state
        if version != 1:
            raise ValueError(f"unsupported gputree pickle version {version}")
        self.leafsize, self._compact, self._balanced = options
        self._device = cp.cuda.Device().id
        points, ids, axes, self._bbox = map(cp.asarray, arrays)
        self.n, self.m = points.shape
        self._install(points, ids, axes, cp.cuda.get_current_stream())
