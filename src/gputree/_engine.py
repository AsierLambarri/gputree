"""Device storage, construction and query dispatch shared by the public trees.

The public classes in :mod:`gputree.kd_tree` and :mod:`gputree.sklearn`
validate arguments and format results. They delegate everything else to one
:class:`Engine`, which owns

* the box tree (:mod:`gputree._box_tree`), built on the GPU, or on the CPU
  for small host inputs and uploaded on first GPU use,
* stream ordering and the lifetime of buffers used by queued work,
* lazily derived data: host copies and the original order,
* the choice of search route for every call (:mod:`gputree._routing`).
"""

import threading

import numpy as np

from . import _leaf_search, _stack_search, _thread_search
from ._box_tree import build_tree_host, leaf_depth, leaf_ranges
from ._build import bounding_box, build_tree, device_view, make_box_tree
from ._config import get_config
from ._device import (
    as_host,
    check_device,
    copy,
    current_device,
    default_stream,
    empty,
    empty_like,
    ensure_device,
    record,
    scatter_rows,
    to_device,
    to_host,
)
from ._radius_search import RadiusSearchMixin
from ._results import reported_bounding_box
from ._routing import nearest_route
from ._streams import StreamOrderingMixin
from ._validation import (
    as_points,
    check_disjoint,
    check_output,
    check_positive_int,
)

PICKLE_VERSION = 2

HOST_BUILD_LIMIT = 2**13
"""Largest tree built on the CPU from host data while the host fallback is on."""


class Engine(StreamOrderingMixin, RadiusSearchMixin):
    """A box tree on the GPU and the searches that use it.

    Parameters
    ----------
    data : array_like or CUDA array, shape (n, m)
        Points to index: finite float32 or float64 coordinates. The tree keeps
        this dtype; queries and ``root_bbox`` must have the same one.
    leafsize, compact, balanced : optional
        Accepted for compatibility with numba-kdtree; the tree does not
        depend on them. Every node splits its widest axis and equal
        coordinates are always broken by original index.
    root_bbox : array_like, shape (2, m), optional
        A box with the data's dtype that must enclose the data. Kept for
        compatibility.
    """

    def __init__(
        self,
        data,
        *,
        leafsize=10,
        compact=False,
        balanced=False,
        root_bbox=None,
    ):
        """Validate the input and build the tree on the CPU or the GPU."""
        self.leafsize = check_positive_int(leafsize, "leafsize")
        self.compact = bool(compact)
        self.balanced = bool(balanced)
        source = as_points(data)
        if isinstance(source, np.ndarray) and builds_on_host(len(source)):
            self._build_on_host(source, root_bbox)
        else:
            self._build_on_device(ensure_device(source), root_bbox)

    def _build_on_host(self, source, root_bbox):
        """Build a small tree from host data on the CPU.

        The GPU copy is made the first time a GPU route needs it.
        """
        if not np.isfinite(source).all():
            raise ValueError("data must contain only finite coordinates")
        n, m = source.shape
        lower = source.min(axis=0) if n else np.zeros(m, source.dtype)
        upper = source.max(axis=0) if n else np.zeros(m, source.dtype)
        arrays = build_tree_host(np.ascontiguousarray(source))
        self._install(reported_bounding_box(root_bbox, lower, upper), host=arrays)

    def _build_on_device(self, source, root_bbox):
        """Build the tree on the GPU and keep it there."""
        check_device(current_device().device_id)
        stream = default_stream()
        lower, upper, finite = bounding_box(source, stream)
        if not finite:
            raise ValueError("data must contain only finite coordinates")
        tree = build_tree(source, lower, upper, stream)
        self._install(
            reported_bounding_box(root_bbox, lower, upper),
            device=tree,
            stream=stream,
            owners=(source,),
        )

    def _install(self, bbox, *, host=None, device=None, stream=None, owners=()):
        """Adopt tree arrays held on the host or the device.

        ``host`` holds the six :class:`~gputree._box_tree.DeviceView` arrays,
        ``device`` a :class:`~gputree._box_tree.BoxTree`.
        """
        reference = host[0] if host is not None else device.points
        self.n, self.m = reference.shape
        self.dtype = np.dtype(reference.dtype)
        self.bbox = bbox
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
        """Numba device array of int64: the original index of every stored point."""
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
        """Return host copies of the six view arrays for the CPU route."""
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

    def nearest(self, queries, k, p, bound, *, stream=None, out=None):
        """Find the ``k`` nearest neighbors of every query.

        Parameters
        ----------
        queries : numpy.ndarray or numba device array, shape (q, m)
            Validated queries in the tree's dtype. NumPy input returns NumPy
            output; device input returns Numba device arrays.
        k : int
            Number of neighbors.
        p : float
            Minkowski norm.
        bound : float
            Strict upper bound on distances, or ``inf``.
        stream : optional
            Stream for device work; the legacy default stream by default.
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
            distances, indices, counts = _thread_search.nearest_host(
                *self.host_arrays(), queries, k, bound, p
            )
            return distances.astype(self.dtype, copy=False), indices, counts

        stream = self.use_stream(stream)
        device_queries = ensure_device(queries, stream)
        distances, indices, counts = self._nearest_outputs(
            len(queries), k, out, device_queries, stream
        )
        self._nearest_device(
            route, device_queries, k, p, bound, distances, indices, counts, stream
        )
        self.retain(stream, queries, device_queries, distances, indices, counts)
        if on_host:
            return tuple(
                to_host(array, stream) for array in (distances, indices, counts)
            )
        return distances, indices, counts

    def _nearest_device(
        self, route, queries, k, p, bound, distances, indices, counts, stream
    ):
        """Run a k-NN batch on the device with the given route."""
        if route == "warp":
            _leaf_search.nearest(
                self.box_tree(),
                queries,
                k,
                bound,
                distances,
                indices,
                counts,
                stream,
            )
            return
        # Rank in float64 when the heap lives in the output row (k > 64).
        work = distances
        if _stack_search.ranks_in_output(k) and distances.dtype != np.float64:
            work = empty(distances.shape, np.float64, stream=stream)
        _stack_search.nearest(
            self.box_tree(), queries, k, bound, p, work, indices, counts, stream
        )
        if work is not distances:
            copy(work.reshape(-1), distances.reshape(-1), stream)

    def _nearest_outputs(self, n_queries, k, out, queries, stream):
        """Allocate or validate the ``(distances, indices, counts)`` k-NN outputs."""
        shapes = ((n_queries, k), (n_queries, k), (n_queries,))
        dtypes = (self.dtype, np.int64, np.int64)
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
        """Return the version 2 pickle state: options and the host tree arrays."""
        options = (self.leafsize, self.compact, self.balanced)
        return PICKLE_VERSION, options, (*self.host_arrays(), self.bbox)

    def __setstate__(self, state):
        """Restore a pickled tree.

        The arrays stay on the host until a GPU route needs them.
        """
        version, options, arrays = state
        if version not in (1, PICKLE_VERSION):
            raise ValueError(f"unsupported gputree pickle version {version}")
        self.leafsize, self.compact, self.balanced = options
        arrays = [as_host(array) for array in arrays]
        bbox = arrays.pop()
        if version == 1:
            # gputree 0.2 stored a heap: rebuild the box tree from its points.
            points, ids = arrays[:2]
            data = np.empty(points.shape, points.dtype)
            data[ids] = points
            arrays = build_tree_host(data)
        self._install(bbox, host=tuple(arrays))


def builds_on_host(n_points):
    """Whether a tree of ``n_points`` from host data is built on the CPU."""
    config = get_config()
    return (
        n_points <= HOST_BUILD_LIMIT
        and config["host_fallback"]
        and config["route"] in ("auto", "host")
    )


__all__ = ["Engine"]
