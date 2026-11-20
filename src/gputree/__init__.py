"""Exact k-d trees on NVIDIA GPUs for Python, Numba and CUDA kernels.

Three interfaces share one GPU implementation:

- :class:`gputree.KDTree` follows ``numba_kdtree.KDTree`` and can be passed
  to, built in and returned from ``@numba.njit`` functions;
- :class:`gputree.scipy.KDTree` follows :class:`scipy.spatial.KDTree`;
- :class:`gputree.sklearn.KDTree` follows :class:`sklearn.neighbors.KDTree`.

:mod:`gputree.cuda` keeps batches on the device and provides device
functions for ``@numba.cuda.jit`` kernels. :func:`set_config` controls the
CPU fallback for small queries and can force a search route.
"""

from . import _numba_support  # noqa: F401  (registers Numba support)
from ._config import config_context, get_config, set_config
from .kd_tree import KDTree, KDTreeType

__version__ = "0.2.0"

__all__ = ["KDTree", "KDTreeType", "config_context", "get_config", "set_config"]
