"""Pass trees directly as ``@numba_cuda_mlir.cuda.jit`` kernel arguments."""

from numba_cuda_mlir.extending import typeof_impl

from ._adapter import TreeAdapter
from ._jit import ensure_cuda_registered

ensure_cuda_registered()


@typeof_impl.register(TreeAdapter)
def _typeof_tree(tree, context):
    """Type a tree argument as its :class:`DeviceView`."""
    return typeof_impl(tree._engine.view, context)


class _TreeArgument:
    """Launch extension that replaces trees with their :class:`gputree.cuda.DeviceView`.

    Pass :data:`tree_argument` in
    ``@numba_cuda_mlir.cuda.jit(extensions=[tree_argument])`` to pass a
    :class:`gputree.KDTree` or :class:`gputree.sklearn.KDTree` directly to a
    CUDA kernel. The launch stream is automatically ordered after the tree's
    construction.

    Examples
    --------
    >>> from numba_cuda_mlir import cuda
    >>> from gputree import cuda as gpu
    >>> @cuda.jit(extensions=[gpu.tree_argument])
    ... def kernel(tree, queries, out):
    ...     i = cuda.grid(1)
    ...     if i < queries.shape[0]:
    ...         _, out[i] = gpu.nearest(tree, queries[i])
    """

    def prepare_args(self, ty, val, stream, retr):
        """Swap a tree argument for its device view, ordered on ``stream``."""
        if isinstance(val, TreeAdapter):
            engine = val._engine
            engine.use_stream(stream)
            if stream is None and not engine._ready_done:
                # numba-cuda-mlir 0.6.1 passes stream=None to prepare_args even
                # when a non-blocking launch stream is configured; wait for
                # construction once so the kernel sees finished tree arrays.
                engine._ready.sync()
                engine._ready_done = True
            val = engine.view
        return ty, val


tree_argument = _TreeArgument()
"""Pass as ``@cuda.jit(extensions=[tree_argument])`` to accept trees as arguments."""
