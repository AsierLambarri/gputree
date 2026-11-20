"""Device storage, construction and query dispatch shared by the public trees.

The public classes in :mod:`gputree.kd_tree`, :mod:`gputree.scipy` and
:mod:`gputree.sklearn` validate arguments and format results. They delegate
everything else to one :class:`Engine`, which owns

* the canonical heap (``points``, ``ids``, ``axes``), built on the GPU, or on
  the CPU for small host inputs and uploaded on first GPU use,
* stream ordering and the lifetime of buffers used by queued work,
* lazily derived data: the leaf index, host copies and the original order,
* the choice of search route for every call (:mod:`gputree._routing`).
"""

import threading
from dataclasses import dataclass

import cupy as cp
import numpy as np

from . import _heap_search, _leaf_search
from ._build import bounding_box, build_heap, build_heap_host, split_axes
from ._config import get_config
from ._cuda_utils import as_cupy_stream, as_numba, check_device, wait_for
from ._leaf_index import build_leaf_index
from ._routing import nearest_route, radius_route
from ._traversal import DeviceView
from ._validation import as_points, check_disjoint, check_output, check_positive_int, floating_dtype

PICKLE_VERSION = 1

HOST_BUILD_LIMIT = 2**13
"""Largest tree built on the CPU from host data while the host fallback is on."""


@dataclass(frozen=True)
class RadiusCSR:
    """Radius matches of a batch of queries in compressed sparse row form.

    Attributes
    ----------
    offsets : cupy.ndarray of int64, shape (queries + 1,)
        Matches of query ``i`` are ``indices[offsets[i]:offsets[i + 1]]``.
    indices : cupy.ndarray of int64
        Original indices of the matches. When the buffer is too small, it is
        left untouched and ``overflow`` is set.
    required : cupy.ndarray of int64, shape (1,)
        Total number of matches.
    overflow : cupy.ndarray of bool, shape (1,)
        Whether ``required`` exceeds the size of ``indices``.
    """

    offsets: cp.ndarray
    indices: cp.ndarray
    required: cp.ndarray
    overflow: cp.ndarray


class Engine:
    """A left-balanced k-d tree on the GPU and the searches that use it.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index. Coordinates must be finite.
    dtype : {numpy.float32, numpy.float64}, optional
        Coordinate type. By default float32 input stays float32 and anything
        else becomes float64.
    leafsize : int, optional
        Accepted for compatibility. The GPU layout does not depend on it.
    compact : bool, optional
        Cycle split axes in order of decreasing extent.
    balanced : bool, optional
        Break equal coordinates by original index during construction.
    root_bbox : array_like, shape (2, m), optional
        A box that must enclose the data. Kept for compatibility.
    """

    def __init__(self, data, *, dtype=None, leafsize=10, compact=False, balanced=False, root_bbox=None):
        self.leafsize = check_positive_int(leafsize, "leafsize")
        self.compact = bool(compact)
        self.balanced = bool(balanced)
        dtype = floating_dtype(data) if dtype is None else np.dtype(dtype)
        source = as_points(data, dtype)
        if isinstance(source, np.ndarray) and builds_on_host(len(source)):
            self._build_on_host(source, root_bbox)
        else:
            self._build_on_device(cp.asarray(source), root_bbox)

    def _build_on_host(self, source, root_bbox):
        """Build small trees from host data on the CPU; the GPU copy is made on first use."""
        if not np.isfinite(source).all():
            raise ValueError("data must contain only finite coordinates")
        n, m = source.shape
        lower = source.min(axis=0) if n else np.zeros(m, source.dtype)
        upper = source.max(axis=0) if n else np.zeros(m, source.dtype)
        axes = split_axes(lower, upper, n.bit_length(), self.compact)
        ids = build_heap_host(source, axes)
        self._install(_bounding_box(root_bbox, lower, upper), host=(source[ids], ids, axes))

    def _build_on_device(self, source, root_bbox):
        check_device(cp.cuda.Device().id)
        stream = cp.cuda.get_current_stream()
        lower, upper, finite = bounding_box(source, stream)
        if not finite:
            raise ValueError("data must contain only finite coordinates")
        arrays = build_heap(source, lower, upper, compact=self.compact, balanced=self.balanced, stream=stream)
        self._install(_bounding_box(root_bbox, lower, upper), device=arrays, stream=stream, owners=(source,))

    def _install(self, bbox, *, host=None, device=None, stream=None, owners=()):
        """Adopt heap arrays held on the host, on the device, or both."""
        reference = host[0] if host is not None else device[0]
        self.n, self.m = reference.shape
        self.dtype = np.dtype(reference.dtype)
        self.bbox = bbox
        self._lock = threading.Lock()
        self._pending = []
        self._derived_cache = {}
        self._host_arrays = host
        self._device_arrays = None
        self._data = None
        if device is not None:
            self._adopt_device(device, stream, owners)

    def _adopt_device(self, arrays, stream, owners=()):
        self.device_id = cp.cuda.Device().id
        self._view = DeviceView(*as_numba(*arrays))
        self._ready = stream.record()
        self._pending.append((self._ready, owners))
        self._device_arrays = arrays

    def _device(self):
        """Return the device heap arrays, uploading host-built ones on first use."""
        if self._device_arrays is None:
            with self._lock:
                if self._device_arrays is None:
                    check_device(cp.cuda.Device().id)
                    stream = cp.cuda.get_current_stream()
                    with stream:
                        arrays = tuple(cp.asarray(array) for array in self._host_arrays)
                    self._adopt_device(arrays, stream)
        return self._device_arrays

    @property
    def points(self):
        """cupy.ndarray, shape (n, m): coordinates in heap order."""
        return self._device()[0]

    @property
    def ids(self):
        """cupy.ndarray of int64: the original index of every heap node."""
        return self._device()[1]

    @property
    def axes(self):
        """cupy.ndarray of int64: the split axis of every heap level."""
        return self._device()[2]

    @property
    def view(self):
        """DeviceView of the heap for CUDA kernels."""
        self._device()
        return self._view

    # Streams and buffer lifetimes -------------------------------------------------

    def use_stream(self, stream=None):
        """Return ``stream`` as a CuPy stream ordered after construction.

        Also checks that CuPy and Numba target the tree's device and forgets
        buffers whose work has completed.
        """
        self._device()
        check_device(self.device_id)
        stream = as_cupy_stream(stream)
        wait_for(stream, self._ready)
        with self._lock:
            self._pending = [(event, owners) for event, owners in self._pending if not event.done]
        return stream

    def retain(self, stream, *owners):
        """Keep ``owners`` alive until the work queued on ``stream`` completes."""
        event = stream.record()
        with self._lock:
            self._pending.append((event, owners))

    def _derived(self, name, stream, build):
        """Return data built once by ``build(stream)``, ordered on ``stream``.

        The first caller builds on its own stream. Later callers on other
        streams wait for an event instead of the producing stream.
        """
        with self._lock:
            cached = self._derived_cache.get(name)
            if cached is None:
                with stream:
                    result = build(stream)
                self._derived_cache[name] = (result, stream.record())
                return result
        result, ready = cached
        wait_for(stream, ready)
        return result

    def leaf_index(self, stream):
        """Return the :class:`~gputree._leaf_index.LeafIndex`, building it on first use."""
        return self._derived("leaf_index", stream,
                             lambda stream: build_leaf_index(self.points, self.ids, self.axes, stream))

    def original_points(self, stream):
        """Return the coordinates in their original order on the device."""
        def build(stream):
            original = cp.empty_like(self.points)
            original[self.ids] = self.points
            return original
        return self._derived("original_points", stream, build)

    def host_arrays(self):
        """Return host copies of ``(points, ids, axes)`` for the CPU route."""
        with self._lock:
            arrays = self._host_arrays
        if arrays is None:
            stream = self.use_stream()
            with stream:
                arrays = tuple(cp.asnumpy(array, stream=stream) for array in (self.points, self.ids, self.axes))
            stream.synchronize()
            with self._lock:
                self._host_arrays = arrays
        return arrays

    @property
    def data(self):
        """Host coordinates in their original order."""
        if self._data is None:
            if self._host_arrays is not None:
                points, ids, _ = self._host_arrays
                data = np.empty_like(points)
                data[ids] = points
            else:
                stream = self.use_stream()
                data = cp.asnumpy(self.original_points(stream), stream=stream)
                stream.synchronize()
            self._data = data
        return self._data

    # Nearest neighbors --------------------------------------------------------------

    def nearest(self, queries, k, p, bound, *, stream=None, out=None):
        """Find the ``k`` nearest neighbors of every query.

        Parameters
        ----------
        queries : numpy.ndarray or cupy.ndarray, shape (q, m)
            Validated queries in the tree's dtype. NumPy input returns NumPy
            output; CuPy input returns CuPy output.
        k : int
            Number of neighbors.
        p : float
            Minkowski norm.
        bound : float
            Strict upper bound on distances, or ``inf``.
        stream : optional
            Stream for device work; CuPy's current stream by default.
        out : tuple of three CUDA arrays, optional
            Caller-owned ``(distances, indices, counts)`` for device queries.

        Returns
        -------
        distances : array of the tree dtype, shape (q, k)
        indices : array of int64, shape (q, k)
            Missing neighbors have distance ``inf`` and index ``-1``.
        counts : array of int64, shape (q,)
        """
        on_host = isinstance(queries, np.ndarray)
        route = nearest_route(self.n, len(queries), self.m, k, p, on_host=on_host)
        if route == "host":
            distances, indices, counts = _heap_search.nearest_host(*self.host_arrays(), queries, k, bound, p)
            return distances.astype(self.dtype, copy=False), indices, counts

        stream = self.use_stream(stream)
        with stream:
            device_queries = cp.asarray(queries)
            distances, indices, counts = self._nearest_outputs(len(queries), k, out, device_queries)
            if route == "leaf":
                _leaf_search.nearest(self.leaf_index(stream), device_queries, k, bound,
                                     distances, indices, counts, stream)
            else:
                # Rank in float64 even when the caller wants float32 distances.
                work = distances if distances.dtype == np.float64 else cp.empty(distances.shape, np.float64)
                _heap_search.nearest_device(self.view, device_queries, k, bound, p, work, indices, counts, stream)
                if work is not distances:
                    distances[...] = work
            self.retain(stream, queries, device_queries, distances, indices, counts)
            if on_host:
                return tuple(cp.asnumpy(array, stream=stream, blocking=True) for array in (distances, indices, counts))
        return distances, indices, counts

    def _nearest_outputs(self, n_queries, k, out, queries):
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (self.dtype, np.int64, np.int64)
        if out is None:
            return tuple(cp.empty(shape, dtype) for shape, dtype in zip(shapes, dtypes, strict=True))
        if len(out) != 3:
            raise ValueError("out must be a tuple (distances, indices, counts)")
        outputs = tuple(
            check_output(buffer, shape, dtype)
            for buffer, shape, dtype in zip(out, shapes, dtypes, strict=True)
        )
        check_disjoint(queries, *outputs)
        return outputs

    # Radius searches -------------------------------------------------------------

    def radius_counts(self, queries, radii, p, *, stream=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, CuPy ones a CuPy result.
        """
        route = radius_route(self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray))
        if route == "host":
            return _heap_search.count_host(*self.host_arrays(), queries, radii, p)
        stream = self.use_stream(stream)
        with stream:
            device_queries, device_radii = cp.asarray(queries), cp.asarray(radii)
            counts = self._count_device(route, device_queries, device_radii, p, stream)
            self.retain(stream, queries, radii, device_queries, device_radii, counts)
            if isinstance(queries, np.ndarray):
                return cp.asnumpy(counts, stream=stream, blocking=True)
        return counts

    def _count_device(self, route, queries, radii, p, stream):
        counts = cp.empty(len(queries), dtype=cp.int64)
        if route == "leaf":
            _leaf_search.count(self.leaf_index(stream), queries, radii, counts, stream)
        else:
            _heap_search.count_device(self.view, queries, radii, p, counts, stream)
        return counts

    def radius_lists(self, queries, radii, p, *, sort=False):
        """List radius matches as host ``(offsets, indices)`` arrays.

        Queries and radii may live on the host or the device.
        """
        route = radius_route(self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray))
        if route == "host":
            points, ids, axes = self.host_arrays()
            counts = _heap_search.count_host(points, ids, axes, queries, radii, p)
            offsets = np.zeros(len(queries) + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            indices = _heap_search.fill_host(points, ids, axes, queries, radii, p, offsets)
            if sort:
                _heap_search.sort_rows_host(offsets, indices)
            return offsets, indices
        result = self.radius_csr(queries, radii, p, sort=sort, route=route)
        stream = cp.cuda.get_current_stream()
        offsets = cp.asnumpy(result.offsets, stream=stream)
        indices = cp.asnumpy(result.indices, stream=stream, blocking=True)
        return offsets, indices

    def radius_rows(self, queries, radii, p, *, sort=False):
        """List radius matches as a Numba typed list of int64 arrays on the host."""
        route = radius_route(self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray))
        if route == "host":
            return _heap_search.radius_rows_host(*self.host_arrays(), queries, radii, p, sort)
        result = self.radius_csr(queries, radii, p, sort=sort, route=route)
        stream = cp.cuda.get_current_stream()
        offsets = cp.asnumpy(result.offsets, stream=stream)
        # Rows are copied out below, so a pooled pinned buffer can be reused at once.
        staging = cp.cuda.alloc_pinned_memory(result.indices.nbytes)
        indices = np.frombuffer(staging, dtype=np.int64, count=result.indices.size)
        result.indices.get(stream=stream, out=indices)
        stream.synchronize()
        return _heap_search.rows_to_list(indices, offsets, False)

    def radius_csr(self, queries, radii, p, *, sort=False, stream=None, offsets=None, indices=None, route=None):
        """List radius matches on the device as a :class:`RadiusCSR`.

        With a caller-provided ``indices`` buffer, counting, scanning and
        filling run without a host synchronization unless ``sort`` is set.
        """
        n_queries = len(queries)
        if n_queries and self.n > np.iinfo(np.int64).max // n_queries:
            raise OverflowError("the largest possible result exceeds int64 offsets")
        if route is None:
            route = radius_route(self.n, n_queries, self.m, p, on_host=False)
        stream = self.use_stream(stream)
        with stream:
            device_queries, device_radii = cp.asarray(queries), cp.asarray(radii)
            caller_offsets = offsets is not None
            if caller_offsets:
                offsets = check_output(offsets, (n_queries + 1,), np.int64)
            else:
                offsets = cp.empty(n_queries + 1, dtype=np.int64)
            if indices is not None:
                if not hasattr(indices, "__cuda_array_interface__") or len(indices.shape) != 1:
                    raise ValueError("indices must be a one-dimensional CUDA buffer")
                indices = check_output(indices, indices.shape, np.int64)
                check_disjoint(device_queries, offsets, indices)
            elif caller_offsets:
                check_disjoint(device_queries, offsets)

            offsets[0] = 0
            counts = self._count_device(route, device_queries, device_radii, p, stream)
            cp.cumsum(counts, out=offsets[1:])
            required = offsets[-1:].copy()
            if indices is None:
                indices = cp.empty(int(required.item()), dtype=np.int64)
            if route == "leaf":
                _leaf_search.fill(self.leaf_index(stream), device_queries, device_radii, offsets, indices, stream)
            else:
                _heap_search.fill_device(self.view, device_queries, device_radii, p, offsets, indices, stream)
            overflow = required > indices.size
            if sort and not bool(overflow.item()):
                sort_rows(offsets, indices[:int(required.item())], self.n)
            self.retain(stream, queries, radii, device_queries, device_radii, counts, offsets, indices)
        return RadiusCSR(offsets, indices, required, overflow)

    def radius_distances(self, queries, offsets, indices, p):
        """Return the exact distance of every CSR match to its query, on the host."""
        if isinstance(queries, np.ndarray) and radius_route(self.n, len(queries), self.m, p, on_host=True) == "host":
            return _heap_search.distances_host(self.data, queries, offsets, indices, p)
        stream = self.use_stream()
        with stream:
            device_offsets, device_indices = cp.asarray(offsets), cp.asarray(indices)
            distances = cp.empty(len(device_indices), dtype=np.float64)
            _heap_search.distances_device(self.original_points(stream), cp.asarray(queries), device_offsets,
                                          device_indices, p, distances, stream)
            return cp.asnumpy(distances, stream=stream, blocking=True)

    # Pickling ----------------------------------------------------------------------

    def __getstate__(self):
        options = (self.leafsize, self.compact, self.balanced)
        return PICKLE_VERSION, options, (*self.host_arrays(), self.bbox)

    def __setstate__(self, state):
        version, options, arrays = state
        if version != PICKLE_VERSION:
            raise ValueError(f"unsupported gputree pickle version {version}")
        self.leafsize, self.compact, self.balanced = options
        points, ids, axes, bbox = (cp.asnumpy(array) for array in arrays)
        self._install(bbox, host=(points, ids, axes))


def builds_on_host(n_points):
    """Whether a tree of ``n_points`` from host data is built on the CPU."""
    config = get_config()
    return n_points <= HOST_BUILD_LIMIT and config["host_fallback"] and config["route"] in ("auto", "host")


def _bounding_box(root_bbox, lower, upper):
    """Return the tree's reported box: ``root_bbox`` if given, else the data's."""
    if root_bbox is None:
        return np.stack((lower, upper))
    return _check_root_bbox(root_bbox, lower, upper, lower.dtype)


def _check_root_bbox(root_bbox, lower, upper, dtype):
    bbox = np.asarray(cp.asnumpy(root_bbox) if hasattr(root_bbox, "__cuda_array_interface__") else root_bbox,
                      dtype=dtype)
    if bbox.shape != (2, len(lower)):
        raise ValueError(f"root_bbox must have shape (2, {len(lower)}), got {bbox.shape}")
    if not (bbox[0] <= bbox[1]).all() or not ((bbox[0] <= lower).all() and (upper <= bbox[1]).all()):
        raise ValueError("root_bbox must enclose the data")
    return bbox


def sort_rows(offsets, indices, n_points):
    """Sort every CSR row of original indices in place, on the host or device.

    Rows are sorted together with one integer key ``row * n_points + index``,
    which one radix sort orders on the GPU.
    """
    xp = cp.get_array_module(indices)
    if not len(indices):
        return
    rows = xp.searchsorted(offsets[1:], xp.arange(len(indices)), side="right")
    keys = rows * n_points + indices
    keys.sort()
    indices[...] = keys - rows * n_points
