"""Radius searches of the engine: counts, lists and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``m``, ``use_stream``, ``retain``, ``leaf_index``,
``view``, ``host_arrays`` and ``original_points`` members.
"""

import cupy as cp
import numpy as np

from . import _heap_search, _leaf_search
from ._results import RadiusCSR, sort_rows
from ._routing import radius_route
from ._validation import check_disjoint, check_output


class RadiusSearchMixin:
    """Radius counts, lists and CSR results for a tree engine."""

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
        """Count radius matches on the device with the given route."""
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
