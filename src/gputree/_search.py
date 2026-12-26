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
"""The walks the public calls accept; ``"auto"`` applies :func:`select_walk`.

The CCT and stack-free walks stay in :data:`gputree._stack_search.WALKS` for
experiments only.
"""

HEAVY_POINTS = 2**21
"""Trees of this many points are heavy: in 3D their points outgrow a 24 MB L2."""

HEAVY_DIMENSIONS = 5
"""Trees in this many dimensions or more are heavy."""

LIGHT_WARP_K = 8
"""Smallest ``k`` that the warp walk answers on a light 3D/4D tree (16 in 1D/2D)."""

SMALL_BATCH = 4096
"""Small batches leave SMs idle at one thread per query; warps fill them."""

COUNT_WARP_HITS = 32.0
"""Expected matches/query above which the warp walk beats stack on 3D radius count."""

COUNT_WARP_HITS_2D = 128.0
"""Expected matches/query above which the warp walk beats stack on 1D/2D count."""

COUNT_WARP_HITS_4D = 16.0
"""Expected matches/query above which the warp walk beats stack on 4D radius count."""

FILL_WARP_HITS = 20.0
"""Mean matches/query above which coalesced warp writes beat stack on 3D fill."""

FILL_WARP_HITS_2D = 40.0
"""Mean matches/query above which coalesced warp writes beat stack on 1D/2D fill."""

FILL_WARP_HITS_4D = 12.0
"""Mean matches/query above which coalesced warp writes beat stack on 4D fill."""

COARSE_LEAF_HITS = 64.0
"""Matches/query above which coarse (~2x) warp leaves speed up low-D radius walks."""


def _count_warp_hits(dimensions):
    """Return the expected-hits threshold for warp radius count in ``dimensions``."""
    if dimensions <= 2:
        return COUNT_WARP_HITS_2D
    if dimensions >= 4:
        return COUNT_WARP_HITS_4D
    return COUNT_WARP_HITS


def _fill_warp_hits(dimensions):
    """Return the mean-hits threshold for warp radius fill in ``dimensions``."""
    if dimensions <= 2:
        return FILL_WARP_HITS_2D
    if dimensions >= 4:
        return FILL_WARP_HITS_4D
    return FILL_WARP_HITS


def select_walk(
    walk,
    n_points,
    dimensions,
    k=None,
    n_queries=None,
    *,
    expected_hits=None,
    mean_hits=None,
):
    """Return the walk of one call: ``k`` nearest neighbors, or radius when None.

    ``walk`` must be one of :data:`PUBLIC_WALKS`. A named walk is used as is,
    except that the warp walk refuses ``k > 64``. ``"auto"`` chooses between
    the stack and warp walks:

    * ``k > 64`` always takes the stack walk;
    * small batches (``<= 4,096`` queries) take the warp walk for both k-NN
      (``k <= 64``) and radius searches so all SMs stay busy;
    * heavy trees (``dimensions >= 5`` or ``n_points >= 2**21``) take the warp
      walk for ``k > 1`` and radius searches, for all ``k == 1`` in 6D+, and
      for ``k == 1`` in 5D with ``n_points >= 2**21`` or ``<= 16,384`` queries;
    * light trees take the warp walk for ``8 <= k <= 64`` in 3D/4D and
      ``16 <= k <= 64`` in 1D/2D, for radius count and fill above
      dimension-scaled hit thresholds (:func:`_count_warp_hits`,
      :func:`_fill_warp_hits`), and the stack walk otherwise.
    """
    if walk not in PUBLIC_WALKS:
        raise ValueError(f"walk must be one of {PUBLIC_WALKS}, got {walk!r}")
    if walk == "warp" and k is not None and k > WARP_MAX_K:
        raise ValueError(f"the warp walk supports k <= {WARP_MAX_K}, got {k}")
    if walk != "auto":
        return walk
    if k is not None and k > WARP_MAX_K:
        return "stack"
    if n_queries is not None and n_queries <= SMALL_BATCH:
        return "warp"
    if k == 1:
        if dimensions >= 6:
            return "warp"
        if dimensions >= HEAVY_DIMENSIONS and (
            n_points >= HEAVY_POINTS or (n_queries is not None and n_queries <= 16384)
        ):
            return "warp"
        return "stack"
    if dimensions >= HEAVY_DIMENSIONS or n_points >= HEAVY_POINTS:
        return "warp"
    if k is not None:
        cutoff = LIGHT_WARP_K if dimensions >= 3 else 16
        return "warp" if k >= cutoff else "stack"
    if mean_hits is not None:
        return "warp" if mean_hits >= _fill_warp_hits(dimensions) else "stack"
    if expected_hits is not None:
        return "warp" if expected_hits >= _count_warp_hits(dimensions) else "stack"
    return "stack"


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
        kernel = _closest_kernel(dimensions, dtype, walk)
        options = (float(bound),)
    else:
        slots = _capacity(k)
        kernel = _k_nearest_kernel(dimensions, dtype, slots, sort, walk)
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


def count(index, queries, radii, counts, stream, walk="stack", *, coarse_leaf=False):
    """Count the points within ``radii`` (scalar or per-query) of every query."""
    if not len(queries):
        return
    scalar = isinstance(radii, float)
    radii_arg = radii if scalar else as_device_array(radii)
    q_arr = as_device_array(queries)
    c_arr = as_device_array(counts)
    if walk == "warp":
        launch_kernel(
            _warp_count_kernel(queries.shape[1], queries.dtype, scalar),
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
        _count_kernel(queries.shape[1], queries.dtype, walk, scalar),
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
    key_order=None,
    *,
    coarse_leaf=False,
):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    By default ``output`` holds the original indices. With ``distances``, a
    float32 array like ``output``, the fill also writes the distance of every
    match there. With ``key_order`` (``"index"`` or ``"distance"``), ``output``
    is an int64 array that receives one key per match instead, which sorts by
    that order (:func:`~gputree._stack_search._encode_by_index`,
    :func:`~gputree._stack_search._encode`); keys carry the distances, so
    ``distances`` must be None. Nothing is written when ``offsets[-1]`` exceeds
    the size of ``output``. ``walk`` names one of
    :data:`gputree._stack_search.WALKS`, or is ``"warp"``.
    """
    if not len(queries):
        return
    if key_order is not None:
        if distances is not None:
            raise ValueError("keys carry the distances: pass no distances buffer")
        layout = f"{key_order}_keys"
    else:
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
            _warp_fill_kernel(queries.shape[1], queries.dtype, layout, scalar),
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
        _fill_kernel(queries.shape[1], queries.dtype, walk, layout, scalar),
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
