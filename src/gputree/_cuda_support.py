"""CUDA argument marshalling for the same tree class used by CPU Numba."""

from numba.cuda.typing.typeof import typeof_impl

from ._adapter import Adapter


@typeof_impl.register(Adapter)
def _tree_typeof(tree, context):
    return typeof_impl(tree._engine._view, context)


class _TreeArgument:
    def prepare_args(self, ty, val, stream, retr):
        if isinstance(val, Adapter):
            val = val._engine.device_view(stream)
        return ty, val


tree_argument = _TreeArgument()
