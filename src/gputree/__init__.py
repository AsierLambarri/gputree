"""Exact k-d trees on NVIDIA GPUs and CPUs for Python, Numba and CUDA kernels.

Both backends share one balanced box-tree layout and identical APIs:

- :class:`gputree.gpuKDTree` (aliased as :class:`gputree.KDTree`) builds and
  searches on an NVIDIA GPU, and supports ``@numba.njit`` and
  ``@numba_cuda_mlir.cuda.jit`` kernels (:mod:`gputree.cuda`);
- :class:`gputree.cpuKDTree` builds and searches in parallel on the CPU with
  ``@numba.njit(parallel=True)`` (zero CUDA required, native nopython
  ``@njit`` support);
- :class:`gputree.sklearn.gpuKDTree` (aliased as :class:`gputree.sklearn.KDTree`)
  and :class:`gputree.sklearn.cpuKDTree` follow :class:`sklearn.neighbors.KDTree`.
"""

from . import _numba_support  # noqa: F401  (registers Numba support)
from ._rows import Rows
from .kd_tree import KDTree, KDTreeType, cpuKDTree, gpuKDTree

__version__ = "0.10.0"

__all__ = ["KDTree", "KDTreeType", "Rows", "cpuKDTree", "gpuKDTree"]
