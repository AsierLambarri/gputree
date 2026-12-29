"""Radius searches of the engine: counts, rows and CSR results.

:class:`RadiusSearchMixin` is mixed into :class:`gputree._engine.Engine` and
relies on its ``n``, ``m``, ``dtype``, ``use_stream``, ``retain`` and
``box_tree`` members. Every result is counted, then listed, on the
GPU, with the walk that ``walk`` selects
(:func:`gputree._search.select_walk`). Host queries run as a pipeline
(:mod:`gputree._pipeline`); host results are :class:`~gputree._rows.Rows`,
flat arrays with row offsets, so no per-query object is built.
"""

import numpy as np

from . import _search
from ._device import (
    close_on_stream,
    empty,
    ensure_device,
    last_item,
    record,
    to_device,
    to_host,
)
from ._pinned import (
    StagingRing,
    download,
    download_many,
    host_empty,
    host_empty_batch,
    is_pageable_output,
)
from ._pipeline import Pipeline, chunk_count
from ._primitives import exclusive_offsets
from ._results import sort_indices, sort_pairs
from ._rows import Rows
from ._validation import (
    FLOAT,
    INDEX,
    OFFSET,
    OFFSET_MAX,
    check_disjoint,
    check_output,
)


class RadiusSearchMixin:
    """Radius counts, rows and CSR results for a tree engine."""

    def radius_counts(self, queries, radii, *, walk="auto", stream=None, out=None):
        """Count the points within ``radii[i]`` of every query ``i``.

        NumPy queries and radii give a NumPy result, device ones a Numba
        device array. A ``stream`` is the one :meth:`use_stream` returned for
        this call, which is not prepared again; by default it is the legacy
        default stream. With a caller-owned CUDA ``out`` buffer of shape
        ``(q,)`` and dtype ``int32``, writes counts in place without allocating.
        """
        if isinstance(queries, np.ndarray) and stream is None and out is None:
            return self._counts_host(queries, radii, walk)
        if stream is None:
            stream = self.use_stream()
        device_queries = ensure_device(queries, stream)
        device_radii = (
            radii if isinstance(radii, float) else ensure_device(radii, stream)
        )
        if out is not None:
            out = check_output(out, (len(device_queries),), INDEX)
            if isinstance(device_radii, float):
                check_disjoint(device_queries, out)
            else:
                check_disjoint(device_queries, device_radii, out)
        counts = self._count_device(
            device_queries,
            device_radii,
            stream,
            walk,
            out=out,
        )
        if device_queries is not queries:
            close_on_stream(stream, device_queries)
        if not isinstance(radii, float) and device_radii is not radii:
            close_on_stream(stream, device_radii)
        self.retain(stream, queries, radii, counts)
        if isinstance(queries, np.ndarray):
            host_counts = download(counts, stream)
            close_on_stream(stream, counts)
            return host_counts
        return counts

    def _counts_host(self, queries, radii, walk):
        """Count the radius matches of host queries, pipelined when large."""
        n_queries = len(queries)
        if chunk_count(n_queries) == 1:
            stream = self.use_stream()
            device_queries = to_device(queries, stream)
            device_radii = (
                radii if isinstance(radii, float) else to_device(radii, stream)
            )
            device_counts = self._count_device(
                device_queries, device_radii, stream, walk
            )
            host_counts = download(device_counts, stream)
            close_on_stream(
                stream,
                device_queries,
                None if isinstance(radii, float) else device_radii,
                device_counts,
            )
            return host_counts
        counts, copies = host_empty((n_queries,), INDEX)
        is_scalar = isinstance(radii, float)
        resolved = self._walk(walk)
        with Pipeline(self, n_queries) as pipeline:
            for chunk in pipeline.chunks:
                device_queries = to_device(chunk.rows(queries), chunk.stream)
                device_radii = (
                    radii if is_scalar else to_device(chunk.rows(radii), chunk.stream)
                )
                device_counts = self._count_device(
                    device_queries, device_radii, chunk.stream, resolved
                )
                close_on_stream(
                    chunk.stream,
                    device_queries,
                    None if is_scalar else device_radii,
                )
                to_host(device_counts, chunk.stream, out=chunk.rows(counts), sync=False)
                copies.queued(chunk.stream)
                close_on_stream(chunk.stream, device_counts)
        return counts

    def _count_device(self, queries, radii, stream, walk, *, out=None):
        """Count radius matches of device queries into ``out`` or a new array."""
        counts = empty(len(queries), INDEX, stream=stream) if out is None else out
        resolved = self._walk(walk)
        _search.count(self.box_tree(), queries, radii, counts, stream, walk=resolved)
        return counts

    def _walk(self, walk):
        """Return the walk of a radius search on this tree."""
        return _search.select_walk(walk, self.n, self.m)

    def radius_rows(self, queries, radii, *, order=None, walk="auto", distances=False):
        """List radius matches on the host as :class:`~gputree._rows.Rows`.

        Returns ``(indices, counts)``: the rows of original indices (int32)
        and the number of matches of every query (int32). With ``distances``,
        returns ``(distances, indices, counts)``, the squared distance rows
        (float32) following the index rows entry by entry; both share one
        offsets array. Rows are sorted as :meth:`radius_csr` says.
        """
        if isinstance(queries, np.ndarray) and chunk_count(len(queries)) > 1:
            return self._rows_host(queries, radii, order, walk, distances)
        stream = self.use_stream()
        device_offsets, device_indices, device_counts, device_distances = (
            self.radius_csr(
                queries,
                radii,
                order=order,
                walk=walk,
                stream=stream,
                with_distances=distances,
            )
        )
        offsets, indices, counts, found_distances = download_many(
            (device_offsets, device_indices, device_counts, device_distances), stream
        )
        close_on_stream(
            stream, device_offsets, device_indices, device_counts, device_distances
        )
        rows = Rows(indices, offsets)
        if distances:
            return Rows(found_distances, offsets), rows, counts
        return rows, counts

    def _rows_host(self, queries, radii, order, walk, distances):
        """List the radius matches of host queries as a streamed ring pipeline.

        Stage 1 counts every chunk (holding only small query/offset buffers) and
        reads chunk totals to allocate the exact host output once. Stage 2
        streams fill, optional sort, async D2H download and stream-ordered VRAM
        release over the 3-stream ring so at most 3 chunks of output VRAM are
        ever live concurrently while compute and D2H overlap fully.
        """
        n_queries = len(queries)
        resolved_walk = self._walk(walk)
        is_scalar = isinstance(radii, float)
        offsets = np.empty(n_queries + 1, OFFSET)
        counts = np.empty(n_queries, INDEX)
        with Pipeline(self, n_queries) as pipeline:
            counted = [
                self._count_chunk(chunk, queries, radii, resolved_walk)
                for chunk in pipeline.chunks
            ]
            plan, total = [], 0
            for chunk, arrays in zip(pipeline.chunks, counted, strict=True):
                local = to_host(arrays[2], chunk.stream)
                matches = _checked_total(local[-1])
                if total + matches >= OFFSET_MAX:
                    raise OverflowError(
                        f"radius searches return at most {OFFSET_MAX - 1} matches"
                    )
                offsets[chunk.start : chunk.stop] = local[:-1] + total
                np.subtract(
                    local[1:], local[:-1], out=chunk.rows(counts), casting="unsafe"
                )
                plan.append((chunk, arrays, total, matches))
                total += matches
            offsets[n_queries] = total
            specs = [((total,), INDEX)]
            if distances:
                specs.append(((total,), FLOAT))
            outputs = host_empty_batch(specs)
            staged = [is_pageable_output(host, copies) for host, copies in outputs]
            if any(staged):
                self._download_rows_staged(
                    plan, outputs, staged, order, resolved_walk, is_scalar, distances
                )
            else:
                self._download_rows_pinned(
                    plan, outputs, order, resolved_walk, is_scalar, distances
                )
        rows = [Rows(host, offsets) for host, _ in outputs]
        if distances:
            return rows[1], rows[0], counts
        return rows[0], counts

    def _launch_row_chunk(self, entry, fill_done, order, walk, is_scalar, distances):
        """Launch Stage 2 fill+sort for one chunk and return its outputs and event."""
        chunk, (d_queries, d_radii, d_offsets), start, matches = entry
        stream = chunk.stream
        if matches == 0:
            close_on_stream(
                stream, d_queries, None if is_scalar else d_radii, d_offsets
            )
            return None, fill_done
        if fill_done is not None:
            # Serialize GPU fills across the ring so each chunk's fill finishes
            # at full SM throughput and begins its D2H copy immediately while
            # the next chunk fills.
            stream.wait(fill_done)
        indices = empty(matches, INDEX, stream=stream)
        found = empty(matches, FLOAT, stream=stream) if distances else None
        self._fill_sorted(
            d_queries,
            d_radii,
            d_offsets,
            indices,
            found,
            order,
            walk,
            stream,
        )
        new_done = record(stream)
        close_on_stream(stream, d_queries, None if is_scalar else d_radii, d_offsets)
        device_outs = (indices,) if found is None else (indices, found)
        return (stream, device_outs, start, matches), new_done

    def _download_rows_pinned(self, plan, outputs, order, walk, is_scalar, distances):
        """Stream all-pinned chunk outputs directly over the 3-stream ring."""
        fill_done = None
        for entry in plan:
            launched, fill_done = self._launch_row_chunk(
                entry, fill_done, order, walk, is_scalar, distances
            )
            if launched is None:
                continue
            stream, device_outs, start, matches = launched
            for (host, copies), device in zip(outputs, device_outs, strict=True):
                to_host(
                    device,
                    stream,
                    out=host[start : start + matches],
                    sync=False,
                )
                copies.queued(stream)
            close_on_stream(stream, *device_outs)

    def _download_rows_staged(
        self, plan, outputs, staged, order, walk, is_scalar, distances
    ):
        """Overlap GPU fill+sort with async pinned staging for pageable outputs."""
        fill_done = None
        active = None

        def queue_pinned(launched):
            stream, device_outs, start, matches = launched
            for (host, copies), use_stage, device in zip(
                outputs, staged, device_outs, strict=True
            ):
                if not use_stage:
                    to_host(
                        device,
                        stream,
                        out=host[start : start + matches],
                        sync=False,
                    )
                    copies.queued(stream)

        def finish_staged(launched, staging):
            stream, device_outs, start, matches = launched
            for (host, _), use_stage, device in zip(
                outputs, staged, device_outs, strict=True
            ):
                if use_stage:
                    staging.download(device, stream, host[start : start + matches])
            close_on_stream(stream, *device_outs)

        with StagingRing() as staging:
            for entry in plan:
                next_launched, fill_done = self._launch_row_chunk(
                    entry, fill_done, order, walk, is_scalar, distances
                )
                if next_launched is not None:
                    queue_pinned(next_launched)
                if active is not None:
                    finish_staged(active, staging)
                active = next_launched
            if active is not None:
                finish_staged(active, staging)

    def _fill_sorted(
        self,
        queries,
        radii,
        offsets,
        indices,
        distances,
        order,
        walk,
        stream,
    ):
        """Fill the CSR rows ``offsets`` into ``indices`` (and ``distances``).

        Unsorted fills write indices (and distances) directly. Index-sorted
        fills without distances fill ``indices`` directly and sort in place via
        :func:`sort_indices`. Distance-sorted fills and index-sorted fills with
        distances fill ``(indices, distances)`` directly and sort in place via
        :func:`sort_pairs`, avoiding a separate ``int64`` key buffer (using a
        temporary ``float32`` distance buffer only when sorting by distance
        without returning distances).
        """
        if order is None:
            _search.fill(
                self.box_tree(),
                queries,
                radii,
                offsets,
                indices,
                stream,
                walk=walk,
                distances=distances,
            )
            return
        if order == "index" and distances is None:
            _search.fill(
                self.box_tree(),
                queries,
                radii,
                offsets,
                indices,
                stream,
                walk=walk,
            )
            sort_indices(offsets, indices, stream)
            return
        temp_distances = None
        pair_distances = distances
        if pair_distances is None:
            temp_distances = empty(indices.shape, FLOAT, stream=stream)
            pair_distances = temp_distances
        _search.fill(
            self.box_tree(),
            queries,
            radii,
            offsets,
            indices,
            stream,
            walk=walk,
            distances=pair_distances,
        )
        sort_pairs(
            offsets,
            indices,
            pair_distances,
            order,
            stream,
            write_distances=temp_distances is None,
        )
        if temp_distances is not None:
            close_on_stream(stream, temp_distances)

    def _count_chunk(self, chunk, queries, radii, walk):
        """Upload a chunk's queries and radii, count its matches and scan them.

        Returns the device queries, radii and CSR offsets of the chunk.
        """
        stream = chunk.stream
        device_queries = to_device(chunk.rows(queries), stream)
        device_radii = (
            radii if isinstance(radii, float) else to_device(chunk.rows(radii), stream)
        )
        counts = self._count_device(device_queries, device_radii, stream, walk)
        offsets = empty(len(chunk) + 1, OFFSET, stream=stream)
        exclusive_offsets(counts, offsets, stream)
        close_on_stream(stream, counts)
        return device_queries, device_radii, offsets

    def radius_csr(
        self,
        queries,
        radii,
        *,
        order=None,
        walk="auto",
        stream=None,
        offsets=None,
        indices=None,
        distances=None,
        counts=None,
        with_distances=False,
    ):
        """List radius matches on the device as CSR arrays.

        Returns ``(offsets, indices, counts, distances)``: the CSR offsets and
        indices, the number of matches of every query (the count pass's own
        array), and, with ``with_distances``, the float32 squared distance of
        every match in the order of ``indices`` (otherwise None).

        Rows are unsorted, or sorted with ``order`` ``"index"`` (by original
        index) or ``"distance"`` (by squared distance, then index). Sorted fills
        sort ``indices`` or ``(indices, distances)`` in place on the device
        (:func:`gputree._results.sort_indices`, :func:`gputree._results.sort_pairs`).

        A ``stream`` is the one :meth:`use_stream` returned for this call, which
        is not prepared again; by default it is the legacy default stream.

        With a caller-provided ``indices`` buffer (and ``distances`` buffer of
        the same shape), counting, scanning, filling and sorting run without a
        host synchronization. Offsets are int64: more than ``OFFSET_MAX - 1``
        matches saturate ``offsets[-1]`` at ``OFFSET_MAX``, which raises
        ``OverflowError`` when the total is read and otherwise leaves
        ``indices`` and ``distances`` untouched.
        """
        n_queries = len(queries)
        if stream is None:
            stream = self.use_stream()
        resolved_walk = self._walk(walk)
        device_queries = ensure_device(queries, stream)
        device_radii = (
            radii if isinstance(radii, float) else ensure_device(radii, stream)
        )
        offsets, indices, counts_out = _csr_outputs(
            n_queries, device_queries, device_radii, offsets, indices, counts, stream
        )
        counts = self._count_device(
            device_queries,
            device_radii,
            stream,
            resolved_walk,
            out=counts_out,
        )
        exclusive_offsets(counts, offsets, stream)
        if indices is None:
            total_matches = _total(offsets, stream)
            indices = empty(total_matches, INDEX, stream=stream)
        if with_distances:
            distances = _distance_output(
                distances, indices, device_queries, offsets, counts, stream
            )
        else:
            distances = None
        self._fill_sorted(
            device_queries,
            device_radii,
            offsets,
            indices,
            distances,
            order,
            resolved_walk,
            stream,
        )
        if device_queries is not queries:
            close_on_stream(stream, device_queries)
        if not isinstance(radii, float) and device_radii is not radii:
            close_on_stream(stream, device_radii)
        self.retain(
            stream,
            queries,
            radii,
            counts,
            offsets,
            indices,
            distances,
        )
        return offsets, indices, counts, distances


def _total(offsets, stream):
    """Return the last CSR offset, the number of matches, read on the host.

    Raises ``OverflowError`` when the offsets saturated.
    """
    return _checked_total(last_item(offsets, stream))


def _checked_total(total):
    """Return the CSR total ``total`` as an int, raising if the offsets saturated."""
    total = int(total)
    if total >= OFFSET_MAX:
        raise OverflowError(f"radius searches return at most {OFFSET_MAX - 1} matches")
    return total


def _distance_output(distances, indices, queries, offsets, counts, stream):
    """Allocate or validate the float32 distances buffer, shaped like ``indices``."""
    if distances is None:
        return empty(indices.shape, FLOAT, stream=stream)
    distances = check_output(distances, indices.shape, FLOAT)
    check_disjoint(queries, offsets, counts, indices, distances)
    return distances


def _csr_outputs(n_queries, queries, radii, offsets, indices, counts, stream):
    """Allocate or validate the CSR ``offsets``, ``indices`` and ``counts`` buffers.

    A missing ``indices`` buffer stays None; it is allocated once the total
    is known. A missing ``counts`` buffer stays None and is allocated inside
    :meth:`RadiusSearchMixin._count_device`.
    """
    caller_offsets = offsets is not None
    caller_counts = counts is not None
    if caller_offsets:
        offsets = check_output(offsets, (n_queries + 1,), OFFSET)
    else:
        offsets = empty(n_queries + 1, OFFSET, stream=stream)
    if caller_counts:
        counts = check_output(counts, (n_queries,), INDEX)
    if indices is not None:
        if not hasattr(indices, "__cuda_array_interface__"):
            raise TypeError("output buffers must be CUDA arrays")
        if len(indices.shape) != 1:
            raise ValueError("indices must be a one-dimensional CUDA buffer")
        indices = check_output(indices, indices.shape, INDEX)
    if caller_offsets or caller_counts or indices is not None:
        arrays = [queries]
        if not isinstance(radii, float):
            arrays.append(radii)
        if caller_offsets:
            arrays.append(offsets)
        if caller_counts:
            arrays.append(counts)
        if indices is not None:
            arrays.append(indices)
        check_disjoint(*arrays)
    return offsets, indices, counts
