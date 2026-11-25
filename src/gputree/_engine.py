"""Device storage, construction and query dispatch shared by the public trees.

The public classes in :mod:`gputree.kd_tree` and :mod:`gputree.sklearn`
validate arguments and format results. They delegate everything else to one
:class:`Engine`, which owns

* the box tree (:mod:`gputree._box_tree`), built on the GPU, or restored
  from a pickle on the host and uploaded on first use,
* stream ordering and the lifetime of buffers used by queued work,
* lazily derived data: host copies and the original order,
* the searches (:mod:`gputree._stack_search`), which all run on the GPU.
"""

import threading

import numpy as np

from . import _stack_search
from ._box_tree import build_tree_host, leaf_depth, leaf_ranges
from ._build import bounding_box, build_tree, device_view, make_box_tree
from ._device import (
    as_host,
    check_device,
    current_device,
    default_stream,
    empty,
    empty_like,
    ensure_device,
    host_empty,
    record,
    scatter_rows,
    to_device,
    to_host,
)
from ._pipeline import Pipeline
from ._radius_search import RadiusSearchMixin
from ._streams import StreamOrderingMixin
from ._validation import FLOAT, INDEX, as_points, check_disjoint, check_output

PICKLE_VERSION = 2


class Engine(StreamOrderingMixin, RadiusSearchMixin):
    """A box tree on the GPU and the searches that use it.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite real coordinates, stored as float32.
    """

    def __init__(self, data):
        """Validate the input and build the tree on the GPU."""
        source = ensure_device(as_points(data))
        check_device(current_device().device_id)
        stream = default_stream()
        lower, upper, finite = bounding_box(source, stream)
        if not finite:
            raise ValueError("data must contain only finite coordinates")
        tree = build_tree(source, lower, upper, stream)
        self._install(device=tree, stream=stream, owners=(source,))

    def _install(self, *, host=None, device=None, stream=None, owners=()):
        """Adopt tree arrays held on the host or the device.

        ``host`` holds the six :class:`~gputree._box_tree.DeviceView` arrays,
        ``device`` a :class:`~gputree._box_tree.BoxTree`.
        """
        reference = host[0] if host is not None else device.points
        self.n, self.m = reference.shape
        self.dtype = np.dtype(reference.dtype)
        self._lock = threading.Lock()
        self._pending = []
        self._derived_cache = {}
        self._host_arrays = host
        self._tree = None
        self._data = None
        if device is not None:
            self._adopt_device(device, stream, owners)

    def _adopt_device(self, tree, stream, owners=()):
        """Record the device tree, its readiness event and a kernel view."""
        self.device_id = current_device().device_id
        self._view = device_view(tree)
        self._ready = record(stream)
        self._ready_done = False
        self._pending.append((self._ready, owners))
        self._tree = tree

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
                    ranges = to_device(leaf_ranges(self.n, leaf_depth(self.n)), stream)
                    self._adopt_device(make_box_tree(*arrays, ranges), stream)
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
        """Host coordinates in their original order."""
        if self._data is None:
            if self._host_arrays is not None:
                points, ids = self._host_arrays[:2]
                data = np.empty(points.shape, points.dtype)
                data[ids] = points
            else:
                stream = self.use_stream()
                data = to_host(self.original_points(stream), stream)
            self._data = data
        return self._data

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
            Sort every row by distance, then original index.
        walk : {"auto", "stack", "warp"}, default="auto"
            How the search walks the tree
            (:func:`gputree._stack_search.select_walk`).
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
        walk = _stack_search.select_walk(walk, self.n, self.m, k)
        if isinstance(queries, np.ndarray) and stream is None and out is None:
            return self._nearest_host(queries, k, bound, sort, walk)
        if stream is None:
            stream = self.use_stream()
        device_queries = ensure_device(queries, stream)
        distances, indices, counts = self._nearest_outputs(
            len(queries), k, out, device_queries, stream
        )
        scratch = _stack_search.nearest(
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
        self.retain(
            stream, queries, device_queries, distances, indices, counts, scratch
        )
        if isinstance(queries, np.ndarray):
            return tuple(
                to_host(array, stream) for array in (distances, indices, counts)
            )
        return distances, indices, counts

    def _nearest_host(self, queries, k, bound, sort, walk):
        """Find the ``k`` nearest neighbors of host queries as a pipeline.

        Every chunk uploads its queries and runs its search before any chunk
        downloads, so downloads overlap the searches of later chunks. The
        results land in host arrays from the pinned pool.
        """
        n_queries = len(queries)
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (FLOAT, INDEX, INDEX)
        outputs = [
            host_empty(shape, dtype)
            for shape, dtype in zip(shapes, dtypes, strict=True)
        ]
        staged = []
        with Pipeline(self, n_queries) as pipeline:
            for chunk in pipeline.chunks:
                device_queries = to_device(chunk.rows(queries), chunk.stream)
                results = tuple(
                    empty((len(chunk), *shape[1:]), dtype, stream=chunk.stream)
                    for shape, dtype in zip(shapes, dtypes, strict=True)
                )
                scratch = _stack_search.nearest(
                    self.box_tree(),
                    device_queries,
                    k,
                    bound,
                    *results,
                    chunk.stream,
                    sort=sort,
                    walk=walk,
                )
                chunk.hold(device_queries, *results, scratch)
                staged.append((chunk, results))
            for chunk, results in staged:
                for (host, copies), device in zip(outputs, results, strict=True):
                    to_host(device, chunk.stream, out=chunk.rows(host), sync=False)
                    copies.queued(chunk.stream)
        return tuple(host for host, _ in outputs)

    def _nearest_outputs(self, n_queries, k, out, queries, stream):
        """Allocate or validate the ``(distances, indices, counts)`` k-NN outputs."""
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (FLOAT, INDEX, INDEX)
        if out is None:
            return tuple(
                empty(shape, dtype, stream=stream)
                for shape, dtype in zip(shapes, dtypes, strict=True)
            )
        if len(out) != 3:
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
