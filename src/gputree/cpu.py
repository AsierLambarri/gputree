"""Zero-allocation CPU primitives and read-only tree views for ``@numba.njit``.

Mirrors the device views, layout helpers, and per-query device functions in
:mod:`gputree.cuda` for :class:`gputree.cpuKDTree` inside ``@numba.njit``,
``@numba.njit(nogil=True)``, and ``@numba.njit(parallel=True)`` ``prange``
loops, with zero NRT heap allocations per query and zero CUDA dependencies:

* :class:`HostView`, :func:`host_view`: zero-copy read-only views of the tree's
  packed points, original indices, per-node bounding boxes, and split planes,
* :func:`leaf_count`, :func:`bucket_count`, :func:`leaf_depth`,
  :func:`bucket_depth`, :func:`leaf_start`, :func:`node_rows`: ``@jitable``
  box-tree layout helpers mapping nodes and leaves to packed row slices,
* :func:`nearest`: exact 1-NN ``(squared_distance, index)``,
* :func:`nearest_k`: exact k-NN into caller-owned ``(distances, indices)``
  arrays used directly as the candidate heap,
* :func:`radius_count`: exact radius match count,
* :func:`radius_fill`: single-pass radius fill into caller-owned buffers
  (reporting exact count on overflow),
* :func:`radius_next`: stack-free 3-int-state streaming radius iterator
  (``O(1)`` scratch, zero CSR memory).
"""

from ._cpu_functions import (
    HostView,
    bucket_count,
    bucket_depth,
    host_view,
    leaf_count,
    leaf_depth,
    leaf_start,
    nearest,
    nearest_k,
    node_rows,
    radius_count,
    radius_fill,
    radius_next,
)
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

__all__ = [
    "HostView",
    "bucket_count",
    "bucket_depth",
    "host_view",
    "leaf_count",
    "leaf_depth",
    "leaf_start",
    "nearest",
    "nearest_k",
    "node_rows",
    "radius_count",
    "radius_fill",
    "radius_next",
]
