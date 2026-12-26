"""Compile one Python function for both the CPU and the GPU.

The layout helpers of the box tree run in kernels (:mod:`gputree._stack_search`,
:mod:`gputree._build`, :mod:`gputree._device_functions`) and in the CPU builder
compiled with :func:`numba.njit`. :func:`jitable` records ordinary Python
functions and defers both CPU ``numba`` registration (:func:`ensure_cpu_registered`)
and GPU ``numba_cuda_mlir`` registration (:func:`ensure_cuda_registered`) until
each backend is actually used, so plain-Python GPU users never load ``numba`` /
``llvmlite`` and CPU-only users never load CUDA libraries.
"""

from __future__ import annotations

import threading
from typing import Any

_LOCK = threading.Lock()
_JITABLE_FUNCTIONS: list[Any] = []
_NAMEDTUPLES: list[type[Any]] = []
_CPU_HOOKS: list[Any] = []
_CUDA_HOOKS: list[Any] = []
_CPU_REGISTERED = False
_CUDA_REGISTERED = False
_CPU_OVERLOAD: Any = None
_MLIR_EXTENDING: Any = None
_MLIR_TYPES: Any = None


def register_cpu_hook(hook: Any) -> None:
    """Register a ``hook()`` callback to run when CPU Numba support initializes."""
    with _LOCK:
        _CPU_HOOKS.append(hook)
        if _CPU_REGISTERED:
            hook()


def register_cuda_hook(hook: Any) -> None:
    """Register a ``hook(extending, types)`` callback to run on CUDA compilation."""
    with _LOCK:
        _CUDA_HOOKS.append(hook)
        if _CUDA_REGISTERED:
            hook(_MLIR_EXTENDING, _MLIR_TYPES)


def _register_jitable_cpu(function: Any) -> None:
    """Register one jitable function with CPU Numba."""

    @_CPU_OVERLOAD(function, target="cpu", strict=False)
    def _cpu_implementation(*args):
        """Return ``function`` itself as its own CPU overload."""
        return function


def _register_jitable_cuda(function: Any) -> None:
    """Register one jitable function with ``numba_cuda_mlir``."""

    @_MLIR_EXTENDING.overload(
        function,
        strict=False,
        typing_registry=_MLIR_EXTENDING.typing_registry,
    )
    def _gpu_implementation(*args):
        """Return ``function`` itself as its own GPU overload."""
        return function


def _register_namedtuple_cuda(cls: type[Any]) -> None:
    """Register MLIR lowering for constructing ``namedtuple`` subclass ``cls``."""
    fields = cls._fields

    @_MLIR_EXTENDING.lower_builtin(cls, *(_MLIR_TYPES.Any,) * len(fields))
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


def ensure_cpu_registered() -> None:
    """Lazily register all deferred ``jitable`` functions and CPU Numba hooks."""
    global _CPU_REGISTERED, _CPU_OVERLOAD
    if _CPU_REGISTERED:
        return
    with _LOCK:
        if _CPU_REGISTERED:
            return
        from numba.core.extending import overload as cpu_overload

        _CPU_OVERLOAD = cpu_overload
        for fn in _JITABLE_FUNCTIONS:
            _register_jitable_cpu(fn)
        for hook in _CPU_HOOKS:
            hook()
        _CPU_REGISTERED = True


def ensure_cuda_registered() -> None:
    """Lazily register all deferred ``jitable`` and ``namedtuple`` CUDA hooks."""
    global _CUDA_REGISTERED, _MLIR_EXTENDING, _MLIR_TYPES
    if _CUDA_REGISTERED:
        return
    with _LOCK:
        if _CUDA_REGISTERED:
            return
        from numba_cuda_mlir import extending as mlir_extending
        from numba_cuda_mlir import types as mlir_types

        _MLIR_EXTENDING = mlir_extending
        _MLIR_TYPES = mlir_types
        for fn in _JITABLE_FUNCTIONS:
            _register_jitable_cuda(fn)
        for cls in _NAMEDTUPLES:
            _register_namedtuple_cuda(cls)
        for hook in _CUDA_HOOKS:
            hook(_MLIR_EXTENDING, _MLIR_TYPES)
        if _NAMEDTUPLES:
            _MLIR_EXTENDING.refresh_registries(
                typing=False, target=True, include_uninitialized_cuda=False
            )
        _CUDA_REGISTERED = True


def jitable(function: Any) -> Any:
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
    with _LOCK:
        _JITABLE_FUNCTIONS.append(function)
        if _CPU_REGISTERED:
            _register_jitable_cpu(function)
        if _CUDA_REGISTERED:
            _register_jitable_cuda(function)

    return function


def register_namedtuple(cls: type[Any]) -> None:
    """Register MLIR lowering for constructing ``namedtuple`` subclass ``cls``."""
    with _LOCK:
        _NAMEDTUPLES.append(cls)
        if _CUDA_REGISTERED:
            _register_namedtuple_cuda(cls)
            _MLIR_EXTENDING.refresh_registries(
                typing=False, target=True, include_uninitialized_cuda=False
            )
