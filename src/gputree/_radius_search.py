"""Radius searches of the engine: counts, lists and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``m``, ``use_stream``, ``retain``, ``box_tree``,
``view``, ``host_arrays`` and ``original_points`` members.
"""

import numpy as np

from . import _leaf_search, _stack_search, _thread_search
from ._device import (
    as_stream,
    empty,
    ensure_device,
    exclusive_offsets,
    last_item,
    pinned_staging,
    to_host,
)
from ._results import sort_rows
from ._routing import radius_route
from ._validation import check_disjoint, check_output


class RadiusSearchMixin:
    """Radius counts, lists and CSR results for a tree engine."""

    def radius_counts(self, queries, radii, p, *, stream=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, device ones a Numba
        device array.
        """
        route = radius_route(
            self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray)
        )
        if route == "host":
            return _thread_search.count_host(*self.host_arrays(), queries, radii, p)
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        counts = self._count_device(route, device_queries, device_radii, p, stream)
        self.retain(stream, queries, radii, device_queries, device_radii, counts)
        if isinstance(queries, np.ndarray):
            return to_host(counts, stream)
        return counts

    def _count_device(self, route, queries, radii, p, stream, schedule=None):
        """Count radius matches on the device with the given route."""
        counts = empty(len(queries), np.int64, stream=stream)
        if route == "warp":
            _leaf_search.count(
                self.box_tree(), queries, radii, counts, stream, schedule
            )
        else:
            _stack_search.count(
                self.box_tree(), queries, radii, p, counts, stream, schedule
            )
        return counts

    def radius_lists(self, queries, radii, p, *, sort=False):
        """List radius matches as host ``(offsets, indices)`` arrays.

        Queries and radii may live on the host or the device.
        """
        route = radius_route(
            self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray)
        )
        if route == "host":
            arrays = self.host_arrays()
            counts = _thread_search.count_host(*arrays, queries, radii, p)
            offsets = np.zeros(len(queries) + 1, dtype=np.int64)
            np.cumsum(counts, out=offsets[1:])
            indices = _thread_search.fill_host(*arrays, queries, radii, p, offsets)
            if sort:
                _thread_search.sort_rows_host(offsets, indices)
            return offsets, indices
        offsets, indices = self.radius_csr(queries, radii, p, sort=sort, route=route)
        stream = as_stream()
        return to_host(offsets, stream, sync=False), to_host(indices, stream)

    def radius_rows(self, queries, radii, p, *, sort=False):
        """List radius matches as a Numba typed list of int64 arrays on the host."""
        route = radius_route(
            self.n, len(queries), self.m, p, on_host=isinstance(queries, np.ndarray)
        )
        if route == "host":
            return _thread_search.radius_rows_host(
                *self.host_arrays(), queries, radii, p, sort
            )
        device_offsets, device_indices = self.radius_csr(
            queries, radii, p, sort=sort, route=route
        )
        stream = as_stream()
        offsets = to_host(device_offsets, stream, sync=False)
        # Rows are copied out below, so one pinned buffer is reused by every call.
        indices = pinned_staging(np.int64, device_indices.size)
        to_host(device_indices, stream, out=indices)
        return _thread_search.rows_to_list(indices, offsets, False)

    def radius_csr(
        self,
        queries,
        radii,
        p,
        *,
        sort=False,
        stream=None,
        offsets=None,
        indices=None,
        route=None,
    ):
        """List radius matches on the device as CSR ``(offsets, indices)`` arrays.

        With a caller-provided ``indices`` buffer, counting, scanning and
        filling run without a host synchronization unless ``sort`` is set.
        """
        n_queries = len(queries)
        if n_queries and self.n > np.iinfo(np.int64).max // n_queries:
            raise OverflowError("the largest possible result exceeds int64 offsets")
        if route is None:
            route = radius_route(self.n, n_queries, self.m, p, on_host=False)
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        offsets, indices = _csr_outputs(
            n_queries, device_queries, offsets, indices, stream
        )
        schedule = None
        if n_queries:
            planner = _leaf_search if route == "warp" else _stack_search
            schedule = planner.plan(self.box_tree(), device_queries, stream)
        counts = self._count_device(
            route, device_queries, device_radii, p, stream, schedule
        )
        exclusive_offsets(counts, offsets, stream)
        if indices is None:
            indices = empty(_total(offsets, stream), np.int64, stream=stream)
        self._fill_device(
            route, device_queries, device_radii, p, offsets, indices, stream, schedule
        )
        if sort:
            required = _total(offsets, stream)
            if required <= indices.size:
                sort_rows(offsets, indices[:required], stream)
        self.retain(
            stream,
            queries,
            radii,
            device_queries,
            device_radii,
            counts,
            schedule,
            offsets,
            indices,
        )
        return offsets, indices

    def _fill_device(
        self, route, queries, radii, p, offsets, indices, stream, schedule=None
    ):
        """Write radius matches into CSR slots on the device with the given route."""
        if route == "warp":
            _leaf_search.fill(
                self.box_tree(),
                queries,
                radii,
                offsets,
                indices,
                stream,
                schedule,
            )
        else:
            _stack_search.fill(
                self.box_tree(), queries, radii, p, offsets, indices, stream, schedule
            )

    def radius_distances(self, queries, offsets, indices, p):
        """Return the distance of every CSR match to its query, on the host.

        Distances are computed exactly in float64 and returned in the tree's
        dtype.
        """
        if (
            isinstance(queries, np.ndarray)
            and radius_route(self.n, len(queries), self.m, p, on_host=True) == "host"
        ):
            distances = _thread_search.distances_host(
                self.data, queries, offsets, indices, p
            )
            return distances.astype(self.dtype, copy=False)
        stream = self.use_stream()
        device_offsets = ensure_device(offsets, stream)
        device_indices = ensure_device(indices, stream)
        device_queries = ensure_device(queries, stream)
        distances = empty(len(device_indices), np.float64, stream=stream)
        _thread_search.distances_device(
            self.original_points(stream),
            device_queries,
            device_offsets,
            device_indices,
            p,
            distances,
            stream,
        )
        distances = to_host(distances, stream)
        self.retain(stream, device_offsets, device_indices, device_queries)
        return distances.astype(self.dtype, copy=False)


def _total(offsets, stream):
    """Return the last CSR offset, the number of matches, read on the host."""
    return int(last_item(offsets, stream))


def _csr_outputs(n_queries, queries, offsets, indices, stream):
    """Allocate or validate the CSR ``offsets`` and ``indices`` buffers.

    A missing ``indices`` buffer stays None; it is allocated once the total
    is known.
    """
    caller_offsets = offsets is not None
    if caller_offsets:
        offsets = check_output(offsets, (n_queries + 1,), np.int64)
    else:
        offsets = empty(n_queries + 1, np.int64, stream=stream)
    if indices is not None:
        if not hasattr(indices, "__cuda_array_interface__") or len(indices.shape) != 1:
            raise ValueError("indices must be a one-dimensional CUDA buffer")
        indices = check_output(indices, indices.shape, np.int64)
        check_disjoint(queries, offsets, indices)
    elif caller_offsets:
        check_disjoint(queries, offsets)
    return offsets, indices
