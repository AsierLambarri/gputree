"""Device storage, construction and query dispatch shared by the public trees.

The public classes in :mod:`gputree.kd_tree` and :mod:`gputree.sklearn`
validate arguments and format results. They delegate everything else to one
:class:`Engine`, which owns

* the box tree (:mod:`gputree._box_tree`), built on the GPU, or restored
  from a pickle on the host and uploaded on first use,
* stream ordering and the lifetime of buffers used by queued work,
* lazily derived data: host copies and the original order,
* the searches (:mod:`gputree._search`), which all run on the GPU.
"""

import threading
from collections import deque

import cuda.core as core
import numpy as np
from numba_cuda_mlir.cuda import DeviceNDArray

from . import _search
from ._box_tree import build_tree_host
from ._build import bounding_box, build_tree, device_view, make_box_tree
from ._device import (
    _PooledBlock,
    as_host,
    as_stream,
    check_device,
    close_on_stream,
    current_device,
    default_stream,
    empty,
    empty_like,
    empty_many,
    ensure_device,
    record,
    to_device,
    to_host,
    wait_for,
)
from ._pinned import (
    StagingRing,
    download_many,
    host_empty_batch,
    is_pageable_output,
    trim_pinned_pools,
)
from ._pipeline import Pipeline, chunk_count
from ._primitives import scatter_rows
from ._radius_search import RadiusSearchMixin
from ._validation import FLOAT, INDEX, as_points, check_disjoint, check_output

PICKLE_VERSION = 2

_live_engines_lock = threading.Lock()
_live_engines = 0


class Engine(RadiusSearchMixin):
    """A box tree on the GPU and the searches that use it.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite real coordinates, stored as float32.
    """

    def __init__(self, data):
        """Validate the input and build the tree on the GPU."""
        check_device(current_device().device_id)
        points = as_points(data)
        source = ensure_device(points)
        owned_source = source is not data
        stream = default_stream()
        lower, upper, finite, root_bounds = bounding_box(source, stream)
        if not finite:
            if owned_source:
                close_on_stream(stream, source)
            raise ValueError("data must contain only finite coordinates")
        tree = build_tree(source, lower, upper, stream, consume_source=owned_source)
        if owned_source:
            self._install(device=tree, stream=stream, root_bounds=root_bounds)
        else:
            self._install(
                device=tree,
                stream=stream,
                owners=(source,),
                root_bounds=root_bounds,
            )

    def _install(
        self, *, host=None, device=None, stream=None, owners=(), root_bounds=None
    ):
        """Adopt tree arrays held on the host or the device.

        ``host`` holds the six :class:`~gputree._box_tree.DeviceView` arrays,
        ``device`` a :class:`~gputree._box_tree.BoxTree`.
        """
        reference = host[0] if host is not None else device.points
        self.n, self.m = reference.shape
        self.dtype = np.dtype(reference.dtype)
        self._density_summary = None
        self._root_bounds = root_bounds
        self._hit_est_cache = {}
        self._lock = threading.Lock()
        self._pending = {}
        self._derived_cache = {}
        self._host_arrays = host
        self._tree = None
        self._data = None
        self._counted_live = False
        if device is not None:
            self._adopt_device(device, stream, owners)

    def __del__(self):
        """Trim idle pinned host caches when the last device engine is freed.

        The CUDA default memory pool is not trimmed synchronously here: its
        release threshold (``CU_MEMPOOL_ATTR_RELEASE_THRESHOLD``) bounds idle
        VRAM spikes automatically on stream sync without unmapping slabs mid-
        loop during iterative tree rebuilds.
        """
        if getattr(self, "_counted_live", False):
            self._counted_live = False
            global _live_engines
            trim_host = False
            if _live_engines_lock is not None:
                with _live_engines_lock:
                    _live_engines = max(0, _live_engines - 1)
                    trim_host = _live_engines == 0
            if trim_host and trim_pinned_pools is not None:
                trim_pinned_pools()

    def _adopt_device(self, tree, stream, owners=()):
        """Record the device tree, its readiness event and a kernel view."""
        self.device_id = current_device().device_id
        self._view = device_view(tree)
        self._ready = record(stream)
        self._ready_done = False
        if owners:
            self._pending[int(stream.handle)] = deque([(self._ready, owners)])
        self._tree = tree
        if not self._counted_live:
            global _live_engines
            with _live_engines_lock:
                _live_engines += 1
            self._counted_live = True

    def box_tree(self):
        """Return the device :class:`~gputree._box_tree.BoxTree`.

        A tree built on the host is uploaded on first use.
        """
        if self._tree is None:
            with self._lock:
                if self._tree is None:
                    check_device(current_device().device_id)
                    stream = default_stream()
                    arrays = [to_device(array, stream) for array in self._host_arrays]
                    self._adopt_device(make_box_tree(*arrays), stream)
        return self._tree

    @property
    def points(self):
        """Numba device array, shape (n, m): coordinates in leaf order."""
        return self.box_tree().points

    @property
    def ids(self):
        """Numba device array of int32: the original index of every stored point."""
        return self.box_tree().ids

    @property
    def view(self):
        """:class:`~gputree._box_tree.DeviceView` of the tree for CUDA kernels."""
        self.box_tree()
        return self._view

    def original_points(self, stream):
        """Return the coordinates in their original order on the device."""

        def build(stream):
            """Copy the stored points into original order on the device."""
            original = empty_like(self.points, stream=stream)
            scatter_rows(self.points, self.ids, original, stream)
            return original

        return self._derived("original_points", stream, build)

    # Stream ordering and buffer lifetimes -------------------------------------------

    def use_stream(self, stream=None):
        """Return ``stream`` as a ``cuda.core`` stream ordered after construction.

        ``None`` selects the legacy default stream. Also checks that the
        current CUDA device is the tree's and forgets buffers whose work has
        completed in amortized O(1) per stream. Call it once per public call:
        the engine's searches take the stream it returns and do not prepare it
        again.
        """
        if self._tree is None:
            self.box_tree()
        check_device(self.device_id)
        if stream is None:
            stream = default_stream()
        elif type(stream) is not core.Stream:
            stream = as_stream(stream)
        if not self._ready_done:
            # Once the readiness event has completed it stays so: no stream
            # needs to wait for it, nor does anyone need to ask the driver again.
            self._ready_done = wait_for(stream, self._ready)
        if self._pending:
            with self._lock:
                for handle in list(self._pending):
                    queue = self._pending[handle]
                    while queue and queue[0][0].is_done:
                        queue.popleft()
                    if not queue:
                        del self._pending[handle]
        return stream

    def retain(self, stream, *owners):
        """Keep ``owners`` alive until the work queued on ``stream`` completes."""
        handle = int(stream.handle)
        if handle == 0 or handle == 1:
            kept = []
            for o in owners:
                if o is None:
                    continue
                if type(o) is DeviceNDArray:
                    gd = o.gpu_data
                    if gd is not None and type(gd.owner) is _PooledBlock:
                        continue
                elif isinstance(
                    getattr(getattr(o, "gpu_data", None), "owner", None), _PooledBlock
                ):
                    continue
                kept.append(o)
            if not kept:
                return
            owners = tuple(kept)
        event = record(stream)
        with self._lock:
            queue = self._pending.get(handle)
            if queue is None:
                queue = self._pending[handle] = deque()
            queue.append((event, owners))

    def _derived(self, name, stream, build):
        """Return data built once by ``build(stream)``, ordered on ``stream``.

        The first caller builds on its own stream. Later callers on other
        streams wait for an event instead of the producing stream.
        """
        with self._lock:
            cached = self._derived_cache.get(name)
            if cached is None:
                result = build(stream)
                self._derived_cache[name] = (result, record(stream))
                return result
        result, ready = cached
        wait_for(stream, ready)
        return result

    def host_arrays(self):
        """Return host copies of the six view arrays, as pickled."""
        with self._lock:
            arrays = self._host_arrays
        if arrays is None:
            stream = self.use_stream()
            arrays = tuple(to_host(array, stream, sync=False) for array in self.view)
            stream.sync()
            with self._lock:
                self._host_arrays = arrays
        return arrays

    @property
    def data(self):
        """Host coordinates in their original order (cached; do not mutate)."""
        with self._lock:
            data = self._data
            host_arrays = self._host_arrays
        if data is None:
            if host_arrays is not None:
                points, ids = host_arrays[:2]
                data = np.empty(points.shape, points.dtype)
                data[ids] = points
            else:
                stream = self.use_stream()
                data = to_host(self.original_points(stream), stream)
            with self._lock:
                if self._data is None:
                    self._data = data
                else:
                    data = self._data
        return data

    # Nearest neighbors --------------------------------------------------------------

    def nearest(
        self, queries, k, bound, *, sort=True, walk="auto", stream=None, out=None
    ):
        """Find the ``k`` nearest neighbors of every query in the Euclidean norm.

        Parameters
        ----------
        queries : numpy.ndarray or numba device array, shape (q, m)
            Validated float32 queries. NumPy input returns NumPy output and
            runs as a pipeline (:mod:`gputree._pipeline`); device input
            returns Numba device arrays.
        k : int
            Number of neighbors.
        bound : float
            Strict upper bound on distances, or ``inf``.
        sort : bool, default=True
            Sort every row by squared distance (equal distances stay in tree
            order).
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree
            (:func:`gputree._search.select_walk`).
        stream : cuda.core.Stream, optional
            Stream for device queries, as returned by :meth:`use_stream`
            (which the caller has called once for this search); by default
            the legacy default stream, prepared here.
        out : tuple of three CUDA arrays, optional
            Caller-owned ``(distances, indices, counts)`` for device queries.

        Returns
        -------
        distances : array of float32, shape (q, k)
            Squared distances.
        indices : array of int32, shape (q, k)
            Missing neighbors have distance ``inf`` and index ``-1``.
        counts : array of int32, shape (q,)
        """
        walk = _search.select_walk(walk, self.n, self.m, k, len(queries))
        if isinstance(queries, np.ndarray) and stream is None and out is None:
            return self._nearest_host(queries, k, bound, sort, walk)
        if stream is None:
            stream = self.use_stream()
        device_queries = ensure_device(queries, stream)
        distances, indices, counts = self._nearest_outputs(
            len(queries), k, out, device_queries, stream
        )
        scratch = _search.nearest(
            self.box_tree(),
            device_queries,
            k,
            bound,
            distances,
            indices,
            counts,
            stream,
            sort=sort,
            walk=walk,
        )
        if scratch is not None:
            close_on_stream(stream, scratch)
        if device_queries is not queries:
            close_on_stream(stream, device_queries)
            self.retain(stream, queries, distances, indices, counts)
        else:
            self.retain(stream, queries, distances, indices, counts)
        if isinstance(queries, np.ndarray):
            host_res = download_many((distances, indices, counts), stream)
            close_on_stream(stream, distances, indices, counts)
            return host_res
        return distances, indices, counts

    def _nearest_host(self, queries, k, bound, sort, walk):
        """Find the ``k`` nearest neighbors of host queries, pipelined when large.

        Single-chunk batches bypass :class:`Pipeline` on the default stream to
        minimize small-call latency; multi-chunk batches upload and search
        every chunk before downloading so transfers overlap computation.
        """
        n_queries = len(queries)
        if chunk_count(n_queries) == 1:
            stream = self.use_stream()
            device_queries = to_device(queries, stream)
            results = (
                empty((n_queries, k), FLOAT, stream=stream),
                empty((n_queries, k), INDEX, stream=stream),
                empty((n_queries,), INDEX, stream=stream),
            )
            scratch = _search.nearest(
                self.box_tree(),
                device_queries,
                k,
                bound,
                *results,
                stream,
                sort=sort,
                walk=walk,
            )
            host_results = download_many(results, stream)
            close_on_stream(stream, device_queries, *results, scratch)
            return host_results
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (FLOAT, INDEX, INDEX)
        outputs = host_empty_batch(tuple(zip(shapes, dtypes, strict=True)))
        staged = [is_pageable_output(host, copies) for host, copies in outputs]
        with Pipeline(self, n_queries) as pipeline:
            if not any(staged):
                for chunk in pipeline.chunks:
                    device_queries = to_device(chunk.rows(queries), chunk.stream)
                    results = tuple(
                        empty((len(chunk), *shape[1:]), dtype, stream=chunk.stream)
                        for shape, dtype in zip(shapes, dtypes, strict=True)
                    )
                    scratch = _search.nearest(
                        self.box_tree(),
                        device_queries,
                        k,
                        bound,
                        *results,
                        chunk.stream,
                        sort=sort,
                        walk=walk,
                    )
                    close_on_stream(chunk.stream, device_queries, scratch)
                    for (host, copies), device in zip(outputs, results, strict=True):
                        to_host(device, chunk.stream, out=chunk.rows(host), sync=False)
                        copies.queued(chunk.stream)
                    close_on_stream(chunk.stream, *results)
            else:
                active = None
                with StagingRing() as staging:
                    for chunk in pipeline.chunks:
                        device_queries = to_device(chunk.rows(queries), chunk.stream)
                        results = tuple(
                            empty((len(chunk), *shape[1:]), dtype, stream=chunk.stream)
                            for shape, dtype in zip(shapes, dtypes, strict=True)
                        )
                        scratch = _search.nearest(
                            self.box_tree(),
                            device_queries,
                            k,
                            bound,
                            *results,
                            chunk.stream,
                            sort=sort,
                            walk=walk,
                        )
                        close_on_stream(chunk.stream, device_queries, scratch)
                        for (host, copies), use_stage, device in zip(
                            outputs, staged, results, strict=True
                        ):
                            if not use_stage:
                                to_host(
                                    device,
                                    chunk.stream,
                                    out=chunk.rows(host),
                                    sync=False,
                                )
                                copies.queued(chunk.stream)
                        if active is not None:
                            prev_chunk, prev_results = active
                            for (host, _), use_stage, device in zip(
                                outputs, staged, prev_results, strict=True
                            ):
                                if use_stage:
                                    staging.download(
                                        device,
                                        prev_chunk.stream,
                                        prev_chunk.rows(host),
                                    )
                            close_on_stream(prev_chunk.stream, *prev_results)
                        active = (chunk, results)
                    if active is not None:
                        prev_chunk, prev_results = active
                        for (host, _), use_stage, device in zip(
                            outputs, staged, prev_results, strict=True
                        ):
                            if use_stage:
                                staging.download(
                                    device, prev_chunk.stream, prev_chunk.rows(host)
                                )
                        close_on_stream(prev_chunk.stream, *prev_results)
        return tuple(host for host, _ in outputs)

    def _nearest_outputs(self, n_queries, k, out, queries, stream):
        """Allocate or validate the ``(distances, indices, counts)`` k-NN outputs."""
        if out is None:
            return empty_many(
                (
                    ((n_queries, k), FLOAT),
                    ((n_queries, k), INDEX),
                    ((n_queries,), INDEX),
                ),
                stream=stream,
            )
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (FLOAT, INDEX, INDEX)
        if not isinstance(out, tuple | list) or len(out) != 3:
            raise ValueError("out must be a tuple (distances, indices, counts)")
        outputs = tuple(
            check_output(buffer, shape, dtype)
            for buffer, shape, dtype in zip(out, shapes, dtypes, strict=True)
        )
        check_disjoint(queries, *outputs)
        return outputs

    # Pickling ----------------------------------------------------------------------

    def __getstate__(self):
        """Return the version 2 pickle state: the six host tree arrays."""
        return PICKLE_VERSION, self.host_arrays()

    def __setstate__(self, state):
        """Restore a pickled tree.

        The arrays stay on the host until a search needs them. Version 1
        states also hold the construction options and a bounding box, which
        are ignored. Trees pickled with float64 coordinates or int64 indices
        are converted to float32 and int32.
        """
        version, arrays = state[0], state[-1]
        if version not in (1, PICKLE_VERSION):
            raise ValueError(f"unsupported gputree pickle version {version}")
        arrays = [as_host(array) for array in arrays]
        points, ids = arrays[:2]
        if version == 1 or points.dtype != FLOAT:
            # gputree 0.2 stored a heap, and float64 trees split on float64
            # values: rebuild the box tree from the float32 points.
            data = np.empty(points.shape, FLOAT)
            data[ids] = points
            arrays = build_tree_host(data)
        arrays = [arrays[0], arrays[1].astype(INDEX, copy=False), *arrays[2:]]
        self._install(host=tuple(arrays))


__all__ = ["Engine"]
