"""Compile one Python function for both the CPU and the GPU.

The layout helpers of the box tree run in kernels (:mod:`gputree._stack_search`,
:mod:`gputree._build`, :mod:`gputree._device_functions`) and in the CPU builder
compiled with :func:`numba.njit`. :func:`jitable` registers an ordinary Python
function for both CPU Numba and ``numba-cuda-mlir``, so it can be called from
all of them while staying importable and testable from plain Python.
"""

from numba.core.extending import overload as cpu_overload

try:
    from numba_cuda_mlir import extending as mlir_extending
    from numba_cuda_mlir import types as mlir_types
except ImportError:
    mlir_extending = None
    mlir_types = None


def jitable(function):
    """Make ``function`` callable from ``numba.njit`` and ``numba_cuda_mlir.cuda.jit``.

    Parameters
    ----------
    function : callable
        A function that only uses Numba-supported Python.

    Returns
    -------
    callable
        ``function`` itself, unchanged for Python callers.
    """

    @cpu_overload(function, target="cpu", strict=False)
    def _cpu_implementation(*args):
        """Return ``function`` itself as its own CPU overload."""
        return function

    if mlir_extending is not None:

        @mlir_extending.overload(
            function,
            strict=False,
            typing_registry=mlir_extending.typing_registry,
        )
        def _gpu_implementation(*args):
            """Return ``function`` itself as its own GPU overload."""
            return function

    return function


def register_namedtuple(cls):
    """Register MLIR lowering for constructing ``namedtuple`` subclass ``cls``."""
    if mlir_extending is None or mlir_types is None:
        return
    fields = cls._fields

    @mlir_extending.lower_builtin(cls, *(mlir_types.Any,) * len(fields))
    def _lower(lowerer, target, args, kws):
        """Lower ``cls(...)`` to the tuple of its lowered field values."""
        if kws:
            by_name = dict(zip(fields, args, strict=False))
            for name, var in kws:
                by_name[name] = var
            ordered = [by_name[name] for name in fields]
        else:
            ordered = args
        lowerer.store_var(target, tuple(lowerer.load_var(arg) for arg in ordered))

    mlir_extending.refresh_registries(
        typing=False, target=True, include_uninitialized_cuda=False
    )
