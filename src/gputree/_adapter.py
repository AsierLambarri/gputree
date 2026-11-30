"""Behavior shared by the public tree classes."""

from typing import Any

from ._device import is_device_array
from ._engine import Engine
from ._pinned import download_many


class TreeAdapter:
    """Base class of the public trees.

    Subclasses translate one library's interface into :class:`Engine` calls.
    This class provides pickling and the CUDA kernel argument support in
    :mod:`gputree.cuda`.
    """

    _engine: Engine

    def __getstate__(self) -> Any:
        """Return the engine's pickle state."""
        return self._engine.__getstate__()

    def __setstate__(self, state: Any) -> None:
        """Restore the engine from pickle state."""
        engine = Engine.__new__(Engine)
        engine.__setstate__(state)
        self._engine = engine

    def __repr__(self) -> str:
        """Return the class, size, dimension and dtype."""
        engine = self._engine
        name = f"{type(self).__module__}.{type(self).__name__}"
        return f"{name}(n={engine.n}, m={engine.m}, dtype={engine.dtype})"

    def _host_result(self, *arrays: Any) -> tuple[Any, ...]:
        """Copy device results to the host in one stream sync; NumPy passes through.

        Device results are downloaded into pinned memory when the pool allows.
        """
        device_indices = [i for i, array in enumerate(arrays) if is_device_array(array)]
        if not device_indices:
            return arrays
        downloaded = download_many(tuple(arrays[i] for i in device_indices))
        result = list(arrays)
        for index, host in zip(device_indices, downloaded, strict=True):
            result[index] = host
        return tuple(result)
