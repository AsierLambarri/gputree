"""Shared GPU storage and numba-kdtree compatibility methods."""

from dataclasses import dataclass
from math import inf, isnan
from operator import index
from threading import Lock

import cupy as cp
import numpy as np
from numba import cuda

from . import _build, _query, _query_ball, _query_filtered, _query_packed, _radius_tiles, _tiled
from . import _wide_radius, _wide_tree
from .device import DeviceView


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

    _bounded = False
    _subtree_capacity = None
    _widest_levels = None
    _radius_bounds_levels = None
    _radius_tile_height = None
    _tiled_1nn = None
    _optimized_nearest = True
    _wide_search = True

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

        widest_levels = self._widest_levels
        if widest_levels is None:
            measured_size = self.n == 65_536 or (self._wide_search and self.n == 1_048_576 and not self._balanced)
            widest_levels = 4.0 if measured_size and not self._compact and self.m == 6 and dtype == np.float32 else False
        heap, permutation, axes = _build.build_heap(
            source, tight_bbox, self._compact, self._balanced,
            self._subtree_capacity, stream, self._launch, widest_levels=widest_levels,
        )
        self._install(heap, permutation, axes, stream, (source,))

    def _install(self, points, ids, axes, stream, owners=()):
        self._points, self._ids, self._axes = points, ids, axes
        self._data = None
        self._lower, self._upper = _build.build_bounds(points, self._bounded, stream, self._launch)
        self._search_arrays = tuple(cuda.as_cuda_array(a, sync=False) for a in
                                    (points, ids, axes, self._lower, self._upper))
        if self._lower.shape[0]:
            self._query_kernel = _query.bounded_query_batch
            self._count_kernel = _query_ball.bounded_count_batch
            self._fill_kernel = _query_ball.bounded_fill_batch
        else:
            self._query_kernel = _query.query_batch
            self._count_kernel = _query_ball.count_batch
            self._fill_kernel = _query_ball.fill_batch
        self._ready = stream.record()
        self._build_stream = stream
        self._view = DeviceView(*self._search_arrays[:3])
        self._lock = Lock()
        self._radius_bounds = None
        self._tile_geometry = None
        self._packed_geometry = None
        self._wide_geometry = None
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
        if (self._wide_eligible(p) and self._optimized_nearest and self._query_kernel is _query.query_batch
                and self.n in (65_536, 1_048_576) and bound == inf
                and ((n == 2048 and k in (1, 16, 64)) or (n == 32 and k in (16, 64)))):
            geometry = self._wide_layout(stream)
            _wide_tree.query_into(geometry, points, k, dist, ids, counts, stream)
            return dist, ids, counts
        tiled = self._tiled_1nn
        if tiled is None:
            tiled = self.m == 6 and (8 <= n <= 32 or (n == 1 and self.n == 65_536))
        if tiled and k == 1 and p == 2.0 and self.m in (3, 6) and 4096 <= self.n <= 65_536 and 1 <= n <= 32:
            scratch = _tiled.query(*self._search_arrays[:2], points, bound, dist, ids, counts, stream)
            self._retain(stream, scratch)
            return dist, ids, counts
        optimized = (self._optimized_nearest and self._query_kernel is _query.query_batch and
                     self._points.dtype == np.float32 and p == 2.0 and bound == inf and self.m in (3, 6) and
                     self.n == 65_536 and n == 2048)
        if optimized and (k == 64 or (self.m == 6 and k in (1, 16))):
            layout = self._derived("_packed_geometry", stream, _query_packed.build_layout,
                                   self._points, self._ids, self._axes, 7)
            _query_packed.query(layout, points, k, dist, ids, counts, stream)
            return dist, ids, counts
        # Keep the k-NN heap in double precision even for float32 result buffers.
        work = dist if dist.dtype == np.float64 or k == 1 else cp.empty(dist.shape, cp.float64)
        kernel = self._query_kernel
        if optimized and k in (1, 16):
            kernel = _query_filtered.query_kernel(self.m, True, False)
        self._launch(kernel, n, stream, *self._search_arrays, points, p, bound,
                     bound == inf, work, ids, counts)
        if work is not dist:
            dist[...] = work
        return dist, ids, counts

    def query(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf):
        return tuple(a.get() for a in self.query_device(X, k, p, eps, distance_upper_bound))

    query_parallel = query

    def _cooperative(self, points, p):
        return p == 2.0 and 128 <= self.n <= 1024 and points.shape[0] >= 128

    def _derived(self, name, stream, build, *args):
        producer = self._build_stream
        with self._lock:
            derived = getattr(self, name)
            if derived is None:
                with producer:
                    if producer.ptr == 2:
                        producer.wait_event(self._ready)
                    derived = build(*args, producer), producer.record()
                setattr(self, name, derived)
            arrays, ready = derived
        if stream.ptr == 2 or stream.ptr != producer.ptr:
            stream.wait_event(ready)
        return arrays

    def _wide_eligible(self, p):
        return (self._wide_search and not self._compact and not self._balanced
                and self.m == 6 and self._points.dtype == np.float32 and p == 2.0)

    def _wide_layout(self, stream):
        return self._derived("_wide_geometry", stream, _wide_tree.prepare, self._points, self._ids, self._axes)

    def _create_radius_bounds(self, levels, stream):
        if levels > 0:
            bounds = _build.build_top_bounds(self._points, levels, stream, self._launch)
        else:
            bounds = _build.build_bounds(self._points, True, stream, self._launch)
        return self._search_arrays[:3] + tuple(cuda.as_cuda_array(a, sync=False) for a in bounds)

    def _radius_route(self, p, batch, stream):
        levels = self._radius_bounds_levels
        if levels is None:
            measured_batch = 32 <= batch <= 2048 if self._points.dtype == np.float32 else batch == 128
            levels = 4 if measured_batch and 4096 <= self.n <= 65_536 else 0
        if not levels or not batch or p != 2.0 or self.m not in _query_ball.selective_kernels:
            return self._count_kernel, self._fill_kernel, self._search_arrays
        arrays = self._derived("_radius_bounds", stream, self._create_radius_bounds, levels)
        count, fill = _query_ball.selective_kernels[self.m]
        return count, fill, arrays

    def _radius_tile_work(self, points, radii, p, stream, lists):
        height = self._radius_tile_height
        if height is None:
            if self.n == 65_536 and len(points) == 2048 and self._points.dtype == np.float32:
                height = {3: 9, 6: 8}.get(self.m, 0)
        if not height or not self.n or not len(points) or p != 2.0:
            return None
        arrays = self._derived("_tile_geometry", stream, _radius_tiles.build, self._points, self._ids, height)
        dimensions = self.m if self.m in (3, 6) and self._points.dtype == np.float32 else 0
        return _radius_tiles.prepare(arrays, points, radii, lists, stream, dimensions, screen=bool(dimensions)), dimensions

    def _counts(self, points, radii, p, stream, *, cooperative=None):
        if cooperative is None:
            if (self._wide_eligible(p) and self.n == 65_536 and len(points) == 2048
                    and self._radius_tile_height is None and self._radius_bounds_levels is None):
                counts = cp.empty(len(points), cp.int64)
                _wide_radius.count_into(self._wide_layout(stream), points, radii, counts, stream)
                return counts
            tiled = self._radius_tile_work(points, radii, p, stream, False)
            if tiled is not None:
                work, _ = tiled
                counts = cp.sum(work[0], axis=1, dtype=cp.int64)
                self._retain(stream, work)
                return counts
            cooperative = self._cooperative(points, p)
        route = None if cooperative else self._radius_route(p, len(points), stream)
        return self._radius_counts(points, radii, p, stream, route)

    def _radius_counts(self, points, radii, p, stream, route):
        counts = cp.empty(points.shape[0], dtype=cp.int64)
        if route is None:
            self._launch(_query_ball.count_warps, 32 * len(counts), stream, self._points, points, radii, counts)
        else:
            count, _, arrays = route
            self._launch(count, len(counts), stream, *arrays, points, radii, p, counts)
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
        tiled = self._radius_tile_work(points, radii, p, stream, True) if cooperative is None else None
        offsets[0] = 0
        if tiled is not None:
            work, dimensions = tiled
            groups = work[0]
            cp.cumsum(groups, axis=1, dtype=cp.int32, out=groups)
            cp.cumsum(groups[:, -1], dtype=cp.int64, out=offsets[1:])
        else:
            if cooperative is None:
                cooperative = self._cooperative(points, p)
            route = None if cooperative else self._radius_route(p, n, stream)
            cp.cumsum(self._radius_counts(points, radii, p, stream, route), out=offsets[1:])
        required = offsets[-1:]
        if indices is None:
            indices = cp.empty(int(required.item()), dtype=cp.int64)
        if tiled is not None:
            _radius_tiles.fill(work, offsets, indices, stream, dimensions, screen=bool(dimensions))
            self._retain(stream, work)
        elif cooperative:
            self._launch(_query_ball.fill_warps, 32 * n, stream, self._points, self._ids,
                         points, radii, offsets, indices)
        else:
            _, fill, arrays = route
            self._launch(fill, n, stream, *arrays, points, radii, p, offsets, indices)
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
            return _query_ball.host_rows(counts, None, False)
        result = self._csr(points, radii, p, stream, None, None)
        return _query_ball.host_rows(result.indices.get(), result.offsets.get(), return_sorted)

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
