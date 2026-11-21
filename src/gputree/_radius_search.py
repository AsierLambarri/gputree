"""Radius searches of the engine: counts, lists and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``dtype``, ``use_stream``, ``retain``, ``box_tree`` and
``original_points`` members. Every result is counted, then listed, on the GPU.
"""

import numpy as np

from . import _stack_search
from ._device import (
    as_stream,
    empty,
    ensure_device,
    exclusive_offsets,
    last_item,
    pinned_staging,
    to_host,
)
from ._results import match_distances, rows_to_list, sort_rows
from ._validation import check_disjoint, check_output


class RadiusSearchMixin:
    """Radius counts, lists and CSR results for a tree engine."""

    def radius_counts(self, queries, radii, p, *, stream=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, device ones a Numba
        device array.
        """
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        counts = self._count_device(device_queries, device_radii, p, stream)
        self.retain(stream, queries, radii, device_queries, device_radii, counts)
        if isinstance(queries, np.ndarray):
            return to_host(counts, stream)
        return counts

    def _count_device(self, queries, radii, p, stream):
        """Count radius matches of device queries into a new device array."""
        counts = empty(len(queries), np.int64, stream=stream)
        _stack_search.count(self.box_tree(), queries, radii, p, counts, stream)
        return counts

    def radius_lists(self, queries, radii, p, *, sort=False):
        """List radius matches as host ``(offsets, indices)`` arrays.

        Queries and radii may live on the host or the device.
        """
        offsets, indices = self.radius_csr(queries, radii, p, sort=sort)
        stream = as_stream()
        return to_host(offsets, stream, sync=False), to_host(indices, stream)

    def radius_rows(self, queries, radii, p, *, sort=False):
        """List radius matches as a Numba typed list of int64 arrays on the host."""
        device_offsets, device_indices = self.radius_csr(queries, radii, p, sort=sort)
        stream = as_stream()
        offsets = to_host(device_offsets, stream, sync=False)
        # Rows are copied out below, so one pinned buffer is reused by every call.
        indices = pinned_staging(np.int64, device_indices.size)
        to_host(device_indices, stream, out=indices)
        return rows_to_list(indices, offsets)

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
    ):
        """List radius matches on the device as CSR ``(offsets, indices)`` arrays.

        With a caller-provided ``indices`` buffer, counting, scanning and
        filling run without a host synchronization unless ``sort`` is set.
        """
        n_queries = len(queries)
        if n_queries and self.n > np.iinfo(np.int64).max // n_queries:
            raise OverflowError("the largest possible result exceeds int64 offsets")
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        offsets, indices = _csr_outputs(
            n_queries, device_queries, offsets, indices, stream
        )
        counts = self._count_device(device_queries, device_radii, p, stream)
        exclusive_offsets(counts, offsets, stream)
        if indices is None:
            indices = empty(_total(offsets, stream), np.int64, stream=stream)
        _stack_search.fill(
            self.box_tree(), device_queries, device_radii, p, offsets, indices, stream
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
            offsets,
            indices,
        )
        return offsets, indices

    def radius_distances(self, queries, offsets, indices, p):
        """Return the distance of every CSR match to its query, on the host.

        Distances are computed exactly in float64 and returned in the tree's
        dtype.
        """
        stream = self.use_stream()
        device_offsets = ensure_device(offsets, stream)
        device_indices = ensure_device(indices, stream)
        device_queries = ensure_device(queries, stream)
        distances = empty(len(device_indices), np.float64, stream=stream)
        match_distances(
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
