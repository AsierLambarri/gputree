from ._engine import KDTree as Engine


class Adapter:
    _engine_type = Engine

    def __getstate__(self):
        return self._engine.__getstate__()

    def __setstate__(self, state):
        self._engine = self._engine_type.__new__(self._engine_type)
        self._engine.__setstate__(state)

    @property
    def data(self):
        return self._engine.data

    @property
    def leafsize(self):
        return self._engine.leafsize
