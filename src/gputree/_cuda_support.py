"""Pass trees directly as ``@numba.cuda.jit`` kernel arguments."""

from numba.cuda.typing.typeof import typeof_impl

from ._adapter import TreeAdapter


@typeof_impl.register(TreeAdapter)
def _typeof_tree(tree, context):
    """Type a tree argument as its :class:`DeviceView`."""
    return typeof_impl(tree._engine.view, context)


class _TreeArgument:
    """Launch extension that replaces trees with their :class:`DeviceView`.

    The view is ordered after the tree's construction on the launch stream.
    """

    def prepare_args(self, ty, val, stream, retr):
        """Swap a tree argument for its device view, ordered on ``stream``."""
        if isinstance(val, TreeAdapter):
            engine = val._engine
            engine.use_stream(stream)
            val = engine.view
        return ty, val


tree_argument = _TreeArgument()
"""Pass as ``@cuda.jit(extensions=[tree_argument])`` to accept trees as arguments."""
