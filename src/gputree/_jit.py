"""Compile one Python function for both the CPU and the GPU.

The layout helpers of the box tree run in kernels (:mod:`gputree._stack_search`,
:mod:`gputree._build`, :mod:`gputree._device_functions`) and in the CPU builder
compiled with :func:`numba.njit`. :func:`jitable` registers an ordinary Python
function as a Numba overload for the ``generic`` target, so it can be called
from all of them while staying importable and testable from plain Python.
"""

from numba.core.extending import overload


def jitable(function):
    """Make ``function`` callable from ``numba.njit`` and ``numba.cuda.jit`` code.

    Parameters
    ----------
    function : callable
        A function that only uses Numba-supported Python.

    Returns
    -------
    callable
        ``function`` itself, unchanged for Python callers.
    """

    @overload(function, target="generic", strict=False)
    def _implementation(*args):
        """Return ``function`` itself as its own overload."""
        return function

    return function
