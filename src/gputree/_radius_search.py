"""Radius searches of the engine: counts, lists and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``m``, ``dtype``, ``use_stream``, ``retain``, ``box_tree``
and ``original_points`` members. Every result is counted, then listed, on the
GPU, with the walk that ``walk`` selects
(:func:`gputree._stack_search.select_walk`).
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
from ._validation import INDEX, INDEX_MAX, check_disjoint, check_output


class RadiusSearchMixin:
    """Radius counts, lists and CSR results for a tree engine."""

    def radius_counts(self, queries, radii, *, walk="auto", stream=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, device ones a Numba
        device array.
        """
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        counts = self._count_device(device_queries, device_radii, stream, walk)
        self.retain(stream, queries, radii, device_queries, device_radii, counts)
        if isinstance(queries, np.ndarray):
            return to_host(counts, stream)
        return counts

    def _count_device(self, queries, radii, stream, walk):
        """Count radius matches of device queries into a new device array."""
        counts = empty(len(queries), INDEX, stream=stream)
        _stack_search.count(
            self.box_tree(), queries, radii, counts, stream, walk=self._walk(walk)
        )
        return counts

    def _walk(self, walk):
        """Return the walk of a radius search on this tree."""
        return _stack_search.select_walk(walk, self.n, self.m)

    def radius_lists(self, queries, radii, *, sort=False, walk="auto"):
        """List radius matches as host ``(offsets, indices)`` arrays.

        Queries and radii may live on the host or the device.
        """
        offsets, indices = self.radius_csr(queries, radii, sort=sort, walk=walk)
        stream = as_stream()
        return to_host(offsets, stream, sync=False), to_host(indices, stream)

    def radius_rows(self, queries, radii, *, sort=False, walk="auto"):
        """List radius matches as a Numba typed list of int32 arrays on the host."""
        device_offsets, device_indices = self.radius_csr(
            queries, radii, sort=sort, walk=walk
        )
        stream = as_stream()
        offsets = to_host(device_offsets, stream, sync=False)
        # Rows are copied out below, so one pinned buffer is reused by every call.
        indices = pinned_staging(INDEX, device_indices.size)
        to_host(device_indices, stream, out=indices)
        return rows_to_list(indices, offsets)

    def radius_csr(
        self,
        queries,
        radii,
        *,
        sort=False,
        walk="auto",
        stream=None,
        offsets=None,
        indices=None,
    ):
        """List radius matches on the device as CSR ``(offsets, indices)`` arrays.

        With a caller-provided ``indices`` buffer, counting, scanning and
        filling run without a host synchronization unless ``sort`` is set.
        Offsets are int32: more than ``INDEX_MAX - 1`` matches saturate
        ``offsets[-1]`` at ``INDEX_MAX``, which raises ``OverflowError`` when
        the total is read and otherwise leaves ``indices`` untouched.
        """
        n_queries = len(queries)
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        offsets, indices = _csr_outputs(
            n_queries, device_queries, offsets, indices, stream
        )
        counts = self._count_device(device_queries, device_radii, stream, walk)
        exclusive_offsets(counts, offsets, stream)
        if indices is None:
            indices = empty(_total(offsets, stream), INDEX, stream=stream)
        _stack_search.fill(
            self.box_tree(),
            device_queries,
            device_radii,
            offsets,
            indices,
            stream,
            walk=self._walk(walk),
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

    def radius_distances(self, queries, offsets, indices):
        """Return the Euclidean distance of every CSR match to its query, on the host.

        Distances have the tree's dtype and the arithmetic of the searches.
        """
        stream = self.use_stream()
        device_offsets = ensure_device(offsets, stream)
        device_indices = ensure_device(indices, stream)
        device_queries = ensure_device(queries, stream)
        distances = empty(len(device_indices), self.dtype, stream=stream)
        match_distances(
            self.original_points(stream),
            device_queries,
            device_offsets,
            device_indices,
            distances,
            stream,
        )
        distances = to_host(distances, stream)
        self.retain(stream, device_offsets, device_indices, device_queries)
        return distances


def _total(offsets, stream):
    """Return the last CSR offset, the number of matches, read on the host.

    Raises ``OverflowError`` when the offsets saturated.
    """
    total = int(last_item(offsets, stream))
    if total >= INDEX_MAX:
        raise OverflowError(f"radius searches return at most {INDEX_MAX - 1} matches")
    return total


def _csr_outputs(n_queries, queries, offsets, indices, stream):
    """Allocate or validate the CSR ``offsets`` and ``indices`` buffers.

    A missing ``indices`` buffer stays None; it is allocated once the total
    is known.
    """
    caller_offsets = offsets is not None
    if caller_offsets:
        offsets = check_output(offsets, (n_queries + 1,), INDEX)
    else:
        offsets = empty(n_queries + 1, INDEX, stream=stream)
    if indices is not None:
        if not hasattr(indices, "__cuda_array_interface__") or len(indices.shape) != 1:
            raise ValueError("indices must be a one-dimensional CUDA buffer")
        indices = check_output(indices, indices.shape, INDEX)
        check_disjoint(queries, offsets, indices)
    elif caller_offsets:
        check_disjoint(queries, offsets)
    return offsets, indices
