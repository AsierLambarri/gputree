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

import importlib.util
import sys
import threading

from ._rows import Rows
from .kd_tree import KDTree, KDTreeType, cpuKDTree, gpuKDTree


class _PostImportNumbaLoader:
    """Loader wrapper registering gputree's Numba extensions after ``numba`` loads."""

    def __init__(self, loader):
        """Wrap ``loader`` while delegating all loader attributes transparently."""
        self._loader = loader

    def create_module(self, spec):
        """Delegate module creation to the wrapped loader."""
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module):
        """Execute ``numba`` and immediately register gputree's Numba extensions."""
        self._loader.exec_module(module)
        from . import _numba_support  # noqa: F401

    def __getattr__(self, name):
        """Forward any additional loader protocol attributes to the wrapped loader."""
        return getattr(self._loader, name)


class _NumbaImportHook:
    """One-shot ``sys.meta_path`` hook lazily loading :mod:`gputree._numba_support`.

    Plain-Python GPU callers never import ``numba`` or ``llvmlite``; the moment
    ``numba`` is imported in any order, this hook removes itself and registers
    gputree's ``@njit`` support for ``gpuKDTree``, ``cpuKDTree`` and ``Rows``.
    """

    def __init__(self):
        """Initialize reentrancy guard."""
        self._lock = threading.Lock()
        self._active = False

    def find_spec(self, fullname, path, target=None):
        """Intercept the top-level ``numba`` import once and wrap its loader."""
        if fullname != "numba":
            return None
        with self._lock:
            if self._active:
                return None
            self._active = True
            if self in sys.meta_path:
                sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec("numba")
            if spec is None or spec.loader is None:
                return None
            spec.loader = _PostImportNumbaLoader(spec.loader)
            return spec
        finally:
            with self._lock:
                self._active = False


if "numba" in sys.modules:
    from . import _numba_support  # noqa: F401
else:
    sys.meta_path.insert(0, _NumbaImportHook())

__version__ = "0.20.0"

__all__ = ["KDTree", "KDTreeType", "Rows", "cpuKDTree", "gpuKDTree"]
