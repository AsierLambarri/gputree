"""Radius searches of the engine: counts, rows and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``m``, ``dtype``, ``use_stream``, ``retain``, ``box_tree``
and ``original_points`` members. Every result is counted, then listed, on the
GPU, with the walk that ``walk`` selects
(:func:`gputree._stack_search.select_walk`). Host queries run as a pipeline
(:mod:`gputree._pipeline`); host results are :class:`~gputree._rows.Rows`,
flat arrays with row offsets, so no per-query object is built.
"""

import numpy as np

from . import _stack_search
from ._device import (
    as_stream,
    download,
    empty,
    ensure_device,
    exclusive_offsets,
    host_empty,
    last_item,
    record,
    to_device,
    to_host,
)
from ._pipeline import Pipeline
from ._results import match_distances, sort_rows
from ._rows import Rows
from ._validation import FLOAT, INDEX, INDEX_MAX, check_disjoint, check_output


class RadiusSearchMixin:
    """Radius counts, rows and CSR results for a tree engine."""

    def radius_counts(self, queries, radii, *, walk="auto", stream=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, device ones a Numba
        device array.
        """
        if isinstance(queries, np.ndarray) and stream is None:
            return self._counts_host(queries, radii, walk)
        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        device_radii = ensure_device(radii, stream)
        counts = self._count_device(device_queries, device_radii, stream, walk)
        self.retain(stream, queries, radii, device_queries, device_radii, counts)
        if isinstance(queries, np.ndarray):
            return to_host(counts, stream)
        return counts

    def _counts_host(self, queries, radii, walk):
        """Count the radius matches of host queries as a pipeline."""
        counts, copies = host_empty((len(queries),), INDEX)
        with Pipeline(self, len(queries)) as pipeline:
            staged = []
            for chunk in pipeline.chunks:
                device_queries = to_device(chunk.rows(queries), chunk.stream)
                device_radii = to_device(chunk.rows(radii), chunk.stream)
                device_counts = self._count_device(
                    device_queries, device_radii, chunk.stream, walk
                )
                chunk.hold(device_queries, device_radii, device_counts)
                staged.append((chunk, device_counts))
            for chunk, device_counts in staged:
                to_host(device_counts, chunk.stream, out=chunk.rows(counts), sync=False)
                copies.append(record(chunk.stream))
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
        offsets, indices, _, _ = self.radius_csr(queries, radii, sort=sort, walk=walk)
        stream = as_stream()
        return to_host(offsets, stream, sync=False), to_host(indices, stream)

    def radius_rows(self, queries, radii, *, sort=False, walk="auto", distances=False):
        """List radius matches on the host as :class:`~gputree._rows.Rows`.

        Returns ``(indices, counts)``: the rows of original indices (int32)
        and the number of matches of every query (int32). With ``distances``,
        returns ``(distances, indices, counts)``, the squared distance rows
        (float32) following the index rows entry by entry. Rows are sorted by
        index when ``sort``; both share one offsets array.
        """
        if isinstance(queries, np.ndarray):
            return self._rows_host(queries, radii, sort, walk, distances)
        device_offsets, *found = self.radius_csr(
            queries, radii, sort=sort, walk=walk, with_distances=distances
        )
        stream = as_stream()
        offsets = to_host(device_offsets, stream)
        indices, counts, found_distances = (
            None if array is None else download(array, stream) for array in found
        )
        rows = Rows(indices, offsets)
        if distances:
            return Rows(found_distances, offsets), rows, counts
        return rows, counts

    def _rows_host(self, queries, radii, sort, walk, distances):
        """List the radius matches of host queries as a pipeline of chunks.

        Every chunk is uploaded, counted and scanned first. Then each chunk's
        offsets are read, which waits for that chunk only, and its fill is
        queued at once. Once the grand total is known, every chunk downloads
        into its slice of one host array, overlapping later fills.
        """
        n_queries = len(queries)
        walk = self._walk(walk)
        offsets = np.empty(n_queries + 1, INDEX)
        counts = np.empty(n_queries, INDEX)
        with Pipeline(self, n_queries) as pipeline:
            counted = [
                self._count_chunk(chunk, queries, radii, walk)
                for chunk in pipeline.chunks
            ]
            filled, total = [], 0
            for chunk, arrays in zip(pipeline.chunks, counted, strict=True):
                local = to_host(arrays[2], chunk.stream)
                matches = _checked_total(local[-1])
                if total + matches >= INDEX_MAX:
                    raise OverflowError(
                        f"radius searches return at most {INDEX_MAX - 1} matches"
                    )
                offsets[chunk.start : chunk.stop] = local[:-1] + total
                np.subtract(local[1:], local[:-1], out=chunk.rows(counts))
                found = self._fill_chunk(chunk, *arrays, matches, sort, walk, distances)
                filled.append((total, chunk, found))
                total += matches
            offsets[n_queries] = total
            outputs = [host_empty((total,), INDEX)]
            if distances:
                outputs.append(host_empty((total,), FLOAT))
            for start, chunk, found in filled:
                for (host, copies), device in zip(outputs, found, strict=False):
                    rows = host[start : start + len(device)]
                    to_host(device, chunk.stream, out=rows, sync=False)
                    copies.append(record(chunk.stream))
        rows = [Rows(host, offsets) for host, _ in outputs]
        if distances:
            return rows[1], rows[0], counts
        return rows[0], counts

    def _fill_chunk(
        self, chunk, queries, radii, offsets, matches, sort, walk, distances
    ):
        """Fill a counted chunk on the device: its indices, and distances if asked.

        Unsorted fills write the distances themselves. Sorting reorders the
        indices only, so sorted rows get their distances afterwards, from
        the same arithmetic.
        """
        stream = chunk.stream
        indices = empty(matches, INDEX, stream=stream)
        found = empty(matches, FLOAT, stream=stream) if distances else None
        _stack_search.fill(
            self.box_tree(),
            queries,
            radii,
            offsets,
            indices,
            stream,
            walk=walk,
            distances=None if sort else found,
        )
        if sort:
            sort_rows(offsets, indices, stream)
            if distances:
                points = self.original_points(stream)
                match_distances(points, queries, offsets, indices, found, stream)
        chunk.hold(indices, found)
        return (indices,) if found is None else (indices, found)

    def _count_chunk(self, chunk, queries, radii, walk):
        """Upload a chunk's queries and radii, count its matches and scan them.

        Returns the device queries, radii and CSR offsets of the chunk.
        """
        stream = chunk.stream
        device_queries = to_device(chunk.rows(queries), stream)
        device_radii = to_device(chunk.rows(radii), stream)
        counts = self._count_device(device_queries, device_radii, stream, walk)
        offsets = empty(len(chunk) + 1, INDEX, stream=stream)
        exclusive_offsets(counts, offsets, stream)
        chunk.hold(device_queries, device_radii, counts, offsets)
        return device_queries, device_radii, offsets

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
        distances=None,
        with_distances=False,
    ):
        """List radius matches on the device as CSR arrays.

        Returns ``(offsets, indices, counts, distances)``: the CSR offsets and
        indices, the number of matches of every query (the count pass's own
        array), and, with ``with_distances``, the float32 squared distance of
        every match in the order of ``indices`` (otherwise None). Unsorted
        fills write the distances next to the indices; sorted rows get them
        after the sort, which moves indices only.

        With a caller-provided ``indices`` buffer (and ``distances`` buffer of
        the same shape), counting, scanning and filling run without a host
        synchronization unless ``sort`` is set. Offsets are int32: more than
        ``INDEX_MAX - 1`` matches saturate ``offsets[-1]`` at ``INDEX_MAX``,
        which raises ``OverflowError`` when the total is read and otherwise
        leaves ``indices`` and ``distances`` untouched.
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
        if with_distances:
            distances = _distance_output(
                distances, indices, device_queries, offsets, stream
            )
        _stack_search.fill(
            self.box_tree(),
            device_queries,
            device_radii,
            offsets,
            indices,
            stream,
            walk=self._walk(walk),
            distances=distances if with_distances and not sort else None,
        )
        if sort:
            required = _total(offsets, stream)
            if required <= indices.size:
                sort_rows(offsets, indices[:required], stream)
                if with_distances:
                    match_distances(
                        self.original_points(stream),
                        device_queries,
                        offsets,
                        indices,
                        distances,
                        stream,
                    )
        self.retain(
            stream,
            queries,
            radii,
            device_queries,
            device_radii,
            counts,
            offsets,
            indices,
            distances,
        )
        return offsets, indices, counts, distances if with_distances else None

    def radius_distances(self, queries, offsets, indices):
        """Return the squared distance of every CSR match to its query, on the host.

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
    return _checked_total(last_item(offsets, stream))


def _checked_total(total):
    """Return the CSR total ``total`` as an int, raising if the offsets saturated."""
    total = int(total)
    if total >= INDEX_MAX:
        raise OverflowError(f"radius searches return at most {INDEX_MAX - 1} matches")
    return total


def _distance_output(distances, indices, queries, offsets, stream):
    """Allocate or validate the float32 distances buffer, shaped like ``indices``."""
    if distances is None:
        return empty(indices.shape, FLOAT, stream=stream)
    if not hasattr(distances, "__cuda_array_interface__"):
        raise ValueError("distances must be a one-dimensional CUDA buffer")
    distances = check_output(distances, indices.shape, FLOAT)
    check_disjoint(queries, offsets, indices, distances)
    return distances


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
