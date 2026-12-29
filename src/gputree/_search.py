"""Walk selection and host launch dispatch for GPU box-tree searches.

Dispatches :func:`nearest`, :func:`count` and :func:`fill` to either the
one-thread-per-query kernels in :mod:`gputree._stack_search` or the
one-warp-per-query kernels in :mod:`gputree._warp_search`, according to
:func:`select_walk`.
"""

from functools import cache

import numpy as np
from numba_cuda_mlir import cuda

from ._box_tree import bucket_depth, leaf_count, leaf_depth
from ._device import as_device_array, context_key, empty
from ._launch import launch_kernel
from ._stack_search import (
    MAX_POINTS,
    THREADS,
    _capacity,
    _closest_kernel,
    _count_kernel,
    _fill_kernel,
    _k_nearest_kernel,
)
from ._warp_search import (
    WARP,
    WARP_MAX_K,
    _warp_closest_kernel,
    _warp_count_kernel,
    _warp_fill_kernel,
    _warp_nearest_64_kernel,
    _warp_nearest_kernel,
)

PUBLIC_WALKS = ("auto", "stack", "warp")
"""The walks the public calls accept; ``"auto"`` applies :func:`select_walk`."""

WARP_KNN_THRESHOLD = 17
"""Linear hyperplane ``3 * dimensions + k >= 17`` separating warp from stack k-NN."""

COARSE_LEAF_MAX_DIM = 5
"""Maximum dimension where warp radius walks stop one level shallower (~2x leaf)."""


def use_coarse_leaf(walk, dimensions):
    """Return True when a radius search should use ~2x coarser warp leaves."""
    return walk == "warp" and dimensions <= COARSE_LEAF_MAX_DIM


def select_walk(walk, n_points, dimensions, k=None):
    """Return the walk of one call: ``k`` nearest neighbors, or radius when None.

    ``walk`` must be one of :data:`PUBLIC_WALKS`. A named walk is used as is,
    except that the warp walk refuses ``k > 64``. ``"auto"`` applies a single
    zero-sync boundary between the stack and warp walks:

    * radius searches (``k is None``) always take ``"warp"`` for coalesced
      ballot scans and writes across all densities and geometries;
    * ``k > 64`` always takes ``"stack"`` (exceeds warp register heap);
    * ``1 <= k <= 64`` takes ``"warp"`` when ``3 * dimensions + k >= 17``
      and ``"stack"`` otherwise.
    """
    if walk not in PUBLIC_WALKS:
        raise ValueError(f"walk must be one of {PUBLIC_WALKS}, got {walk!r}")
    if walk == "warp" and k is not None and k > WARP_MAX_K:
        raise ValueError(f"the warp walk supports k <= {WARP_MAX_K}, got {k}")
    if walk != "auto":
        return walk
    if k is None:
        return "warp"
    if k > WARP_MAX_K:
        return "stack"
    return "warp" if 3 * dimensions + k >= WARP_KNN_THRESHOLD else "stack"


_unused_scratch = {}
_unused_distances = {}


def no_distances():
    """Return the distances argument of kernels that write none (never used)."""
    key = context_key()
    unused = _unused_distances.get(key)
    if unused is None:
        unused = _unused_distances[key] = cuda.device_array(1, np.float32)
    return unused


def _no_scratch():
    """Return the scratch argument of k-NN kernels whose heaps fit in registers.

    Those kernels never touch it (the heap size is a compile-time constant),
    so one small array per context serves every call and stream; allocating
    one per call would cost more than a small search.
    """
    key = context_key()
    scratch = _unused_scratch.get(key)
    if scratch is None:
        scratch = _unused_scratch[key] = cuda.device_array((1, 1), np.int64)
    return scratch


@cache
def _warp_sizes(n):
    """Return the leaf count and depth of an ``n``-point tree, for the warp kernels."""
    if n > MAX_POINTS:
        raise OverflowError(f"searches support trees of up to {MAX_POINTS} points")
    return leaf_count(n), leaf_depth(n)


def _warp_tree_arguments(index, *, coarse_leaf=False):
    """Return the warp kernels' arguments of a :class:`~gputree._box_tree.BoxTree`.

    The six arrays come as one :class:`~gputree._launch.LaunchArrays`, prepared
    when the tree was made. With ``coarse_leaf=True`` (high-density low-D radius
    walks), traversal stops one level shallower (~2x points per leaf) to trade
    an inner tree level of stack/shuffle overhead for longer contiguous leaf
    scans.
    """
    leaves, depth = _warp_sizes(index.ids.shape[0])
    if coarse_leaf and depth >= 1:
        leaves >>= 1
        depth -= 1
    return (index.arrays, leaves, depth)


def _warp_blocks(n_queries):
    """Return the blocks covering ``n_queries`` queries, one warp each."""
    return (n_queries * WARP + THREADS - 1) // THREADS


@cache
def _stack_sizes(n):
    """Return the node count, bucket count and depth of an ``n``-point tree."""
    if n > MAX_POINTS:
        raise OverflowError(f"searches support trees of up to {MAX_POINTS} points")
    depth = bucket_depth(n)
    return 2 * leaf_count(n), 1 << depth, depth


def _tree_arguments(index):
    """Return the kernel arguments of a :class:`~gputree._box_tree.BoxTree`.

    The six arrays come as one :class:`~gputree._launch.LaunchArrays`, prepared
    when the tree was made.
    """
    return (index.arrays, *_stack_sizes(index.ids.shape[0]))


def _blocks(n_queries):
    """Return the blocks covering ``n_queries`` queries."""
    return (n_queries + THREADS - 1) // THREADS


def nearest(
    index,
    queries,
    k,
    bound,
    distances,
    indices,
    counts,
    stream,
    sort=True,
    walk="stack",
):
    """Find the ``k`` nearest neighbors of every query.

    ``distances`` are float32 and ``indices`` and ``counts`` int32. Rows are
    sorted by distance when ``sort``; otherwise their order is unspecified.
    ``walk`` names one of :data:`gputree._stack_search.WALKS`, or is
    ``"warp"`` for the warp walk, which supports ``k <= 64`` and always sorts.

    Returns the temporary device buffer of the launch, or None; keep it alive
    until the search finishes.
    """
    if not len(queries):
        return None
    dimensions, dtype = queries.shape[1], queries.dtype
    q_arr = as_device_array(queries)
    d_arr = as_device_array(distances)
    i_arr = as_device_array(indices)
    c_arr = as_device_array(counts)
    if walk == "warp":
        if k > WARP_MAX_K:
            raise ValueError(f"the warp walk supports k <= {WARP_MAX_K}, got {k}")
        if k == 1:
            launch_kernel(
                _warp_closest_kernel(dimensions, dtype),
                _warp_blocks(len(queries)),
                THREADS,
                stream,
                q_arr,
                *_warp_tree_arguments(index),
                float(bound),
                d_arr,
                i_arr,
                c_arr,
            )
            return None
        kernel = (
            _warp_nearest_kernel(dimensions, dtype)
            if k <= WARP
            else _warp_nearest_64_kernel(dimensions, dtype)
        )
        launch_kernel(
            kernel,
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            q_arr,
            *_warp_tree_arguments(index),
            int(k),
            float(bound),
            d_arr,
            i_arr,
            c_arr,
        )
        return None
    scratch = None
    if k == 1:
        kernel = _closest_kernel(dimensions, dtype)
        options = (float(bound),)
    else:
        slots = _capacity(k)
        kernel = _k_nearest_kernel(dimensions, dtype, slots, sort)
        # Heaps of more than 64 keys do not fit in registers: they get int64
        # rows in global memory, which the int32 indices cannot hold.
        if slots == 0:
            scratch = empty((len(queries), k), np.int64, stream=stream)
        options = (int(k), float(bound), _no_scratch() if scratch is None else scratch)
    launch_kernel(
        kernel,
        _blocks(len(queries)),
        THREADS,
        stream,
        q_arr,
        *_tree_arguments(index),
        *options,
        d_arr,
        i_arr,
        c_arr,
    )
    return scratch


def count(index, queries, radii, counts, stream, walk="stack", *, coarse_leaf=None):
    """Count the points within ``radii`` (scalar or per-query) of every query."""
    if not len(queries):
        return
    dimensions = queries.shape[1]
    if coarse_leaf is None:
        coarse_leaf = use_coarse_leaf(walk, dimensions)
    scalar = isinstance(radii, float)
    radii_arg = radii if scalar else as_device_array(radii)
    q_arr = as_device_array(queries)
    c_arr = as_device_array(counts)
    if walk == "warp":
        launch_kernel(
            _warp_count_kernel(dimensions, queries.dtype, scalar),
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            q_arr,
            *_warp_tree_arguments(index, coarse_leaf=coarse_leaf),
            radii_arg,
            c_arr,
        )
        return
    launch_kernel(
        _count_kernel(dimensions, queries.dtype, scalar),
        _blocks(len(queries)),
        THREADS,
        stream,
        q_arr,
        *_tree_arguments(index),
        radii_arg,
        c_arr,
    )


def fill(
    index,
    queries,
    radii,
    offsets,
    output,
    stream,
    walk="stack",
    distances=None,
    *,
    coarse_leaf=None,
):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    By default ``output`` holds the original indices. With ``distances``, a
    float32 array like ``output``, the fill also writes the distance of every
    match there. Nothing is written when ``offsets[-1]`` exceeds the size of
    ``output``. ``walk`` is ``"stack"`` or ``"warp"``.
    """
    if not len(queries):
        return
    dimensions = queries.shape[1]
    if coarse_leaf is None:
        coarse_leaf = use_coarse_leaf(walk, dimensions)
    layout = "indices" if distances is None else "distances"
    if distances is None:
        distances = no_distances()
    scalar = isinstance(radii, float)
    radii_arg = radii if scalar else as_device_array(radii)
    q_arr = as_device_array(queries)
    off_arr = as_device_array(offsets)
    out_arr = as_device_array(output)
    dst_arr = as_device_array(distances)
    if walk == "warp":
        launch_kernel(
            _warp_fill_kernel(dimensions, queries.dtype, layout, scalar),
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            q_arr,
            *_warp_tree_arguments(index, coarse_leaf=coarse_leaf),
            radii_arg,
            off_arr,
            out_arr,
            dst_arr,
        )
        return
    launch_kernel(
        _fill_kernel(dimensions, queries.dtype, layout, scalar),
        _blocks(len(queries)),
        THREADS,
        stream,
        q_arr,
        *_tree_arguments(index),
        radii_arg,
        off_arr,
        out_arr,
        dst_arr,
    )
