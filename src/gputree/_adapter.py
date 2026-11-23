"""Behavior shared by the public tree classes."""

from ._device import download, is_device_array
from ._engine import Engine


class TreeAdapter:
    """Base class of the public trees.

    Subclasses translate one library's interface into :class:`Engine` calls.
    This class provides pickling and the CUDA kernel argument support in
    :mod:`gputree.cuda`.
    """

    _engine: Engine

    def __getstate__(self):
        """Return the engine's pickle state."""
        return self._engine.__getstate__()

    def __setstate__(self, state):
        """Restore the engine from pickle state."""
        engine = Engine.__new__(Engine)
        engine.__setstate__(state)
        self._engine = engine

    def __repr__(self):
        """Return the class, size, dimension and dtype."""
        engine = self._engine
        name = f"{type(self).__module__}.{type(self).__name__}"
        return f"{name}(n={engine.n}, m={engine.m}, dtype={engine.dtype})"

    def _host_result(self, *arrays):
        """Copy device results to the host; NumPy results pass through.

        Device results are downloaded into pinned memory when the pool allows.
        """
        return tuple(
            download(array) if is_device_array(array) else array for array in arrays
        )
