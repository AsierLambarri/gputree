"""Zero-allocation CPU primitives for ``@numba.njit`` functions.

Mirrors the per-query device functions in :mod:`gputree.cuda` for
:class:`gputree.cpuKDTree` inside ``@numba.njit`` and
``@numba.njit(parallel=True)`` ``prange`` loops, with zero NRT heap
allocations per query and zero CUDA dependencies:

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
    nearest,
    nearest_k,
    radius_count,
    radius_fill,
    radius_next,
)
from ._jit import ensure_cpu_registered

ensure_cpu_registered()

__all__ = ["nearest", "nearest_k", "radius_count", "radius_fill", "radius_next"]
