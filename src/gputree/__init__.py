"""Exact k-d trees on NVIDIA GPUs for Python, Numba and CUDA kernels.

Two interfaces share one GPU implementation:

- :class:`gputree.KDTree` follows ``numba_kdtree.KDTree`` and can be passed
  to, built in and returned from ``@numba.njit`` functions;
- :class:`gputree.sklearn.KDTree` follows :class:`sklearn.neighbors.KDTree`.

:mod:`gputree.cuda` keeps batches on the device and provides device
functions for ``@numba_cuda_mlir.cuda.jit`` kernels.
"""

from . import _numba_support  # noqa: F401  (registers Numba support)
from ._rows import Rows
from .kd_tree import KDTree, KDTreeType

__version__ = "0.9.0"

__all__ = ["KDTree", "KDTreeType", "Rows"]
