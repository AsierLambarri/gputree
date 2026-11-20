"""Construct the left-balanced heap on the GPU.

The heap is built level by level. Every unplaced point carries the heap node
of the subtree it belongs to (its *tag*). One sort by ``(tag, coordinate on
the level's axis)`` groups each subtree and orders it along the split axis.
The point at each subtree's pivot position becomes that node, and the others
are retagged with the left or right child. Pivots account for a partially
filled last level, so the heap occupies one contiguous array.

Large trees start with device-wide sorts. Once every remaining subtree fits
in one block, a single launch finishes all of them in shared memory. Trees of
up to :data:`SMALL_TREE` points are built by one block from the start.
:func:`build_block` exposes the same block routine to user kernels, and
:func:`build_heap_host` builds the same layout on the CPU for small host
inputs, where a GPU round trip would cost more than the whole build.
"""

from math import inf

import numpy as np
from numba import cuda, float32, int32, int64, njit, uint32, uint64
from numba.cuda.libdevice import double_as_longlong, float_as_int

from ._device import (
    RadixSorter,
    arange,
    empty,
    empty_like,
    full,
    gather,
    launch,
    numba_stream,
    to_device,
    to_host,
    zeros,
)
from ._jit import jitable
from ._traversal import DeviceView

SMALL_TREE = 1024
SUBTREE_CAPACITY = 512
BLOCK_CAPACITY = 1024
ANISOTROPY = 4.0


@cuda.jit(device=True, inline=True)
def _ordered_float32(value):
    """Return the float32 ``value`` as a uint32 that sorts like the number."""
    value = float32(0.0) if value == 0 else value
    bits = uint32(float_as_int(value))
    return bits ^ (uint32(0xFFFFFFFF) if bits >> 31 else uint32(0x80000000))


@cuda.jit(device=True, inline=True)
def _ordered_float64(value):
    """Return the float64 ``value`` as a uint64 that sorts like the number."""
    value = 0.0 if value == 0 else value
    bits = uint64(double_as_longlong(value))
    sign = uint64(0x8000000000000000)
    return bits ^ (uint64(0xFFFFFFFFFFFFFFFF) if bits >> uint64(63) else sign)


@cuda.jit(cache=True)
def _pack_float32_keys(points, ids, tags, axis, keys):
    """Pack each subtree tag and float32 coordinate into one sort key."""
    for slot in range(cuda.grid(1), ids.size, cuda.gridsize(1)):
        ordered = _ordered_float32(points[ids[slot], axis])
        keys[slot] = (uint64(tags[slot] + 1) << uint64(32)) | uint64(ordered)


@cuda.jit(cache=True)
def _unpack_tags(keys, tags):
    """Recover the subtree tags from keys made by :func:`_pack_float32_keys`."""
    for slot in range(cuda.grid(1), keys.size, cuda.gridsize(1)):
        tags[slot] = int64(keys[slot] >> uint64(32)) - 1


@cuda.jit(cache=True)
def _start_passes(ids, tags, keys, values, by_id):
    """Pack ``(tag + 1, id)`` into ``values``; with ``by_id`` also key by id."""
    for slot in range(cuda.grid(1), ids.size, cuda.gridsize(1)):
        values[slot] = ((tags[slot] + 1) << 32) | ids[slot]
        if by_id:
            keys[slot] = uint64(ids[slot])


@cuda.jit(cache=True)
def _coordinate_keys_float32(points, values, axis, keys):
    """Key packed ``values`` by ``(tag, float32 coordinate)`` in one uint64."""
    for slot in range(cuda.grid(1), values.size, cuda.gridsize(1)):
        ordered = _ordered_float32(points[values[slot] & 0xFFFFFFFF, axis])
        keys[slot] = (uint64(values[slot] >> 32) << uint64(32)) | uint64(ordered)


@cuda.jit(cache=True)
def _coordinate_keys_float64(points, values, axis, keys):
    """Key packed ``values`` by their float64 coordinate on ``axis``."""
    for slot in range(cuda.grid(1), values.size, cuda.gridsize(1)):
        keys[slot] = _ordered_float64(points[values[slot] & 0xFFFFFFFF, axis])


@cuda.jit(cache=True)
def _tag_keys(values, keys):
    """Key packed ``values`` by their shifted tag."""
    for slot in range(cuda.grid(1), values.size, cuda.gridsize(1)):
        keys[slot] = uint64(values[slot] >> 32)


@cuda.jit(cache=True)
def _unpack_values(values, ids, tags):
    """Split packed ``(tag + 1, id)`` values into ``ids`` and ``tags``."""
    for slot in range(cuda.grid(1), values.size, cuda.gridsize(1)):
        ids[slot] = values[slot] & 0xFFFFFFFF
        tags[slot] = (values[slot] >> 32) - 1


@cuda.jit(device=True, inline=True)
def pivot_index(node, base, span, last):
    """Return the sorted position of the pivot of ``node``.

    ``base`` is the first node of the current level, ``span`` the number of
    last-level slots under one node of this level, and ``last`` the number of
    occupied slots on the tree's last level.
    """
    ordinal = node - base
    leftmost = ordinal * span
    start = base + ordinal * (span - 1) + min(last, leftmost)
    half = span // 2
    left_size = half - 1 + min(half, max(0, last - leftmost))
    return start + left_size


@cuda.jit(device=True, inline=True)
def _compare_exchange(
    points, tags, ids, size, axis, first, second, ascending, tie_break
):
    """Order two sort slots by ``(tag, coordinate[, index])``."""
    tag_first, tag_second = tags[first], tags[second]
    id_first, id_second = ids[first], ids[second]
    greater = tag_first > tag_second
    if tag_first == tag_second and 0 <= tag_first < size:
        x, y = points[id_first, axis], points[id_second, axis]
        greater = x > y or (tie_break and x == y and id_first > id_second)
    if greater == ascending:
        tags[first], tags[second] = tag_second, tag_first
        ids[first], ids[second] = id_second, id_first


@cuda.jit(device=True)
def sort_and_place(
    points,
    heap,
    heap_ids,
    axes,
    tags,
    ids,
    size,
    span,
    root,
    level,
    write_points,
    tie_break,
):
    """Build one subtree with all threads of a block.

    ``ids[:size]`` must hold the point ids of the subtree. ``tags`` and ``ids``
    are scratch arrays with room for the next power of two above ``size``.
    The subtree root is heap node ``root`` at tree level ``level``; ``span``
    is the number of last-level slots below it.
    """
    thread = cuda.threadIdx.x
    threads = cuda.blockDim.x
    padded = span if size <= span else 2 * span
    for slot in range(thread, padded, threads):
        tags[slot] = 0 if slot < size else size
    cuda.syncthreads()

    last = size - (span - 1)
    base = 0
    global_base = root
    while span > 0 and size:
        axis = axes[level]
        if span > 1:
            # Bitonic sort of (tag, coordinate); placed points have tag -1.
            width = 2
            while width <= padded:
                stride = width // 2
                while stride:
                    first = thread
                    while first < padded:
                        second = first ^ stride
                        if second > first:
                            ascending = (first & width) == 0
                            _compare_exchange(
                                points,
                                tags,
                                ids,
                                size,
                                axis,
                                first,
                                second,
                                ascending,
                                tie_break,
                            )
                        first += threads
                    cuda.syncthreads()
                    stride //= 2
                width *= 2

        for slot in range(thread, size, threads):
            node = tags[slot]
            if node >= 0:
                pivot = pivot_index(node, base, span, last)
                if slot == pivot or span == 1:
                    destination = global_base + node - base
                    heap_ids[destination] = ids[slot]
                    if write_points:
                        for dimension in range(points.shape[1]):
                            heap[destination, dimension] = points[ids[slot], dimension]
                    tags[slot] = -1
                else:
                    tags[slot] = 2 * node + 1 + int(slot > pivot)
        cuda.syncthreads()
        base = 2 * base + 1
        global_base = 2 * global_base + 1
        level += 1
        span //= 2


@cuda.jit(device=True)
def build_block(points, heap, indices, axes):
    """Build a tree from ``points`` with all threads of the calling block.

    Every thread of the block must call this function with the same arrays.
    The block may have any number of threads.

    Parameters
    ----------
    points : array, shape (n, m)
        Input coordinates, with ``n <= 1024``. Not modified.
    heap : array, shape (n, m)
        Output coordinates in heap order. Must not overlap ``points``.
    indices : int64 array, shape (n,)
        Output original row of each heap node.
    axes : int64 array, shape (>= n.bit_length(),)
        Output split axis of each level.

    Returns
    -------
    DeviceView
        A view of ``heap``, ``indices`` and ``axes``. To query the tree in a
        later launch, rebuild the view from the same arrays.
    """
    tags = cuda.shared.array(BLOCK_CAPACITY, int32)
    ids = cuda.shared.array(BLOCK_CAPACITY, int32)
    thread = cuda.threadIdx.x
    size = points.shape[0]
    height = 0
    while (1 << height) <= size:
        height += 1
    for level in range(thread, height, cuda.blockDim.x):
        axes[level] = level % points.shape[1]
    for slot in range(thread, size, cuda.blockDim.x):
        ids[slot] = slot
    span = 1 << (height - 1) if height else 0
    sort_and_place(points, heap, indices, axes, tags, ids, size, span, 0, 0, True, True)
    return DeviceView(heap, indices, axes)


@cuda.jit(device=True)
def build_block_into(points, heap, indices, axes, scratch_tags, scratch_ids):
    """Build a tree of any size with all threads of the calling block.

    Same as :func:`build_block`, but the sort scratch lives in caller-owned
    global memory, so ``n`` is limited only by the arrays.

    Parameters
    ----------
    points, heap, indices, axes
        As in :func:`build_block`.
    scratch_tags, scratch_ids : integer arrays
        Scratch space with at least ``2 ** n.bit_length()`` entries each,
        private to the block. ``scratch_ids`` must hold values up to ``n``.

    Returns
    -------
    DeviceView
    """
    thread = cuda.threadIdx.x
    size = points.shape[0]
    height = 0
    while (1 << height) <= size:
        height += 1
    for level in range(thread, height, cuda.blockDim.x):
        axes[level] = level % points.shape[1]
    for slot in range(thread, size, cuda.blockDim.x):
        scratch_ids[slot] = slot
    span = 1 << (height - 1) if height else 0
    sort_and_place(
        points,
        heap,
        indices,
        axes,
        scratch_tags,
        scratch_ids,
        size,
        span,
        0,
        0,
        True,
        True,
    )
    return DeviceView(heap, indices, axes)


@cuda.jit
def _build_small_tree(points, heap, heap_ids, axes):
    """Build a tree of up to ``SMALL_TREE`` points in one block."""
    tags = cuda.shared.array(SMALL_TREE, int32)
    ids = cuda.shared.array(SMALL_TREE, int32)
    size = points.shape[0]
    for slot in range(cuda.threadIdx.x, size, cuda.blockDim.x):
        ids[slot] = slot
    span = 1
    while 2 * span <= size:
        span *= 2
    sort_and_place(
        points, heap, heap_ids, axes, tags, ids, size, span, 0, 0, True, True
    )


@cuda.jit
def _finish_subtrees(
    points, sorted_ids, heap_ids, axes, base, span, last, level, tie_break
):
    """Finish every subtree of ``level`` in its own block.

    The previous global sort grouped the ids by parent, with the parent's
    pivot between its left and right child ranges.
    """
    tags = cuda.shared.array(SUBTREE_CAPACITY, int32)
    ids = cuda.shared.array(SUBTREE_CAPACITY, int64)
    subtree = cuda.blockIdx.x
    parent_base = (base - 1) // 2
    ordinal = subtree // 2
    parent_span = 2 * span
    if subtree % 2:
        start = pivot_index(parent_base + ordinal, parent_base, parent_span, last) + 1
    else:
        start = (
            parent_base + ordinal * (parent_span - 1) + min(last, ordinal * parent_span)
        )
    size = span - 1 + min(span, max(0, last - subtree * span))
    for slot in range(cuda.threadIdx.x, size, cuda.blockDim.x):
        ids[slot] = sorted_ids[start + slot]
    sort_and_place(
        points,
        points,
        heap_ids,
        axes,
        tags,
        ids,
        size,
        span,
        base + subtree,
        level,
        False,
        tie_break,
    )


@cuda.jit
def _retag(ids, tags, heap_ids, base, span, last):
    """Place each subtree's pivot and tag the other ids with a child."""
    slot = cuda.grid(1)
    if slot >= ids.size:
        return
    node = tags[slot]
    if node < 0:
        return
    pivot = pivot_index(node, base, span, last)
    if slot == pivot or span == 1:
        heap_ids[node] = ids[slot]
        tags[slot] = -1
    else:
        tags[slot] = 2 * node + 1 + int(slot > pivot)


@cuda.jit
def _bounding_box_kernel(flat, dimensions, lower, upper, nonfinite):
    """Reduce a C-ordered ``(n, dimensions)`` array read as flat memory.

    The grid stride is a multiple of ``dimensions``, so every thread always
    reads the same column and memory accesses stay coalesced.
    """
    thread = cuda.grid(1)
    stride = (cuda.gridsize(1) // dimensions) * dimensions
    if thread >= stride:
        return
    low, high = inf, -inf
    finite = True
    for position in range(thread, flat.shape[0], stride):
        value = flat[position]
        finite = finite and abs(value) < inf
        low = min(low, value)
        high = max(high, value)
    column = thread % dimensions
    cuda.atomic.min(lower, column, low)
    cuda.atomic.max(upper, column, high)
    if not finite:
        nonfinite[0] = 1


def bounding_box(points, stream):
    """Return the host bounding box of device points and whether all are finite.

    Returns
    -------
    lower, upper : ndarray, shape (m,)
    finite : bool
    """
    n, dimensions = points.shape
    if not n:
        origin = np.zeros(dimensions, dtype=points.dtype)
        return origin, origin, True
    lower = full(dimensions, np.inf, points.dtype, stream=stream)
    upper = full(dimensions, -np.inf, points.dtype, stream=stream)
    nonfinite = zeros(1, np.int32, stream=stream)
    threads = min(points.size, 2**16)
    blocks = (threads + 255) // 256
    _bounding_box_kernel[blocks, 256, numba_stream(stream)](
        points.reshape(-1), dimensions, lower, upper, nonfinite
    )
    lower, upper, nonfinite = (
        to_host(array, stream, sync=False) for array in (lower, upper, nonfinite)
    )
    stream.sync()
    return lower, upper, not nonfinite[0]


def split_axes(lower, upper, height, compact):
    """Choose the split axis of every heap level.

    Parameters
    ----------
    lower, upper : ndarray, shape (m,)
        Bounding box of the points.
    height : int
        Number of heap levels.
    compact : bool
        Cycle through the axes in order of decreasing extent.

    Returns
    -------
    ndarray of int64, shape (height,)
        By default the axes cycle in order. When the widest extent exceeds
        :data:`ANISOTROPY` times the narrowest, each level instead splits the
        axis whose predicted extent is largest and then halves that estimate,
        which keeps cells of strongly anisotropic data close to cubes.
    """
    extent = np.asarray(upper, dtype=np.float64) - np.asarray(lower, dtype=np.float64)
    dimensions = len(extent)
    levels = np.arange(height)
    if compact:
        order = np.argsort(-extent, kind="stable")
        return order[levels % dimensions].astype(np.int64)
    if dimensions == 1 or not extent.max() > ANISOTROPY * extent.min():
        return (levels % dimensions).astype(np.int64)
    predicted = extent.copy()
    axes = np.empty(height, dtype=np.int64)
    for level in levels:
        axes[level] = np.argmax(predicted)
        predicted[axes[level]] /= 2
    return axes


class _Sorter:
    """Per-build scratch buffers and radix sorter reused by every level.

    ``ids`` and ``tags`` hold the current order; the key and value buffers
    ping-pong through the radix passes of :meth:`sort_level`.
    """

    def __init__(self, source, balanced, stream):
        """Allocate the scratch buffers once for ``len(source)`` points."""
        n = source.shape[0]
        self.source = source
        self.balanced = balanced
        self.stream = stream
        self.n = n
        self.ids = arange(n, stream=stream)
        self.tags = zeros(n, np.int64, stream=stream)
        self.keys = [empty(n, np.uint64, stream=stream) for _ in range(2)]
        self.values = [empty(n, np.int64, stream=stream) for _ in range(2)]
        self.sorter = RadixSorter(self.keys[0], self.values[0], stream)
        self.single = source.dtype == np.float32 and not balanced

    def _sort(self, end_bit):
        """Sort ``keys[0]``/``values[0]`` by ``end_bit`` bits, then swap the slots."""
        self.sorter.sort(
            self.keys[0],
            self.values[0],
            self.keys[1],
            self.values[1],
            self.stream,
            end_bit=end_bit,
        )
        self.keys.reverse()
        self.values.reverse()

    def sort_level(self, axis, level):
        """Sort ``ids`` and ``tags`` by ``(tag, coordinate on axis[, id])``.

        Tags are shifted by one so that placed points (tag -1) come first.
        At heap ``level`` the shifted tags are below ``2 ** (level + 1)``,
        so tag passes compare only ``level + 1`` bits. float32 trees without
        index tie breaks sort one packed 64-bit key; the others run stable
        passes by id (when ``balanced``), coordinate and tag over packed
        ``(tag, id)`` values.
        """
        n, stream, source = self.n, self.stream, self.source
        tag_bits = level + 1
        if self.single:
            # keys[0] = packed keys, values[0] = ids (copied through values).
            launch(
                _pack_float32_keys,
                n,
                stream,
                source,
                self.ids,
                self.tags,
                axis,
                self.keys[0],
            )
            self.sorter.sort(
                self.keys[0],
                self.ids,
                self.keys[1],
                self.values[0],
                stream,
                end_bit=32 + tag_bits,
            )
            launch(_unpack_tags, n, stream, self.keys[1], self.tags)
            self.ids, self.values[0] = self.values[0], self.ids
            return
        launch(
            _start_passes,
            n,
            stream,
            self.ids,
            self.tags,
            self.keys[0],
            self.values[0],
            self.balanced,
        )
        if self.balanced:
            self._sort(n.bit_length())
        if source.dtype == np.float32:
            launch(
                _coordinate_keys_float32,
                n,
                stream,
                source,
                self.values[0],
                axis,
                self.keys[0],
            )
            self._sort(32 + tag_bits)
        else:
            launch(
                _coordinate_keys_float64,
                n,
                stream,
                source,
                self.values[0],
                axis,
                self.keys[0],
            )
            self._sort(64)
            launch(_tag_keys, n, stream, self.values[0], self.keys[0])
            self._sort(tag_bits)
        launch(_unpack_values, n, stream, self.values[0], self.ids, self.tags)


def _place_levels(source, host_axes, axes, heap_ids, balanced, stream):
    """Place the heap level by level with device-wide sorts.

    Once every remaining subtree fits in one block, a single launch of
    :func:`_finish_subtrees` places all of them.
    """
    n = source.shape[0]
    height = n.bit_length()
    launch_stream = numba_stream(stream)
    state = _Sorter(source, balanced, stream)
    last = n - ((1 << (height - 1)) - 1)
    for level in range(height):
        span = 1 << (height - level - 1)
        base = (1 << level) - 1
        if 2 * span <= SUBTREE_CAPACITY:
            blocks = min(1 << level, n - base)
            _finish_subtrees[blocks, SUBTREE_CAPACITY, launch_stream](
                source, state.ids, heap_ids, axes, base, span, last, level, balanced
            )
            return
        state.sort_level(int(host_axes[level]), level)
        blocks = (n + 127) // 128
        _retag[blocks, 128, launch_stream](
            state.ids, state.tags, heap_ids, base, span, last
        )


def build_heap(source, lower, upper, *, compact, balanced, stream):
    """Build the heap from device coordinates.

    Parameters
    ----------
    source : numba device array, shape (n, m)
        Coordinates, float32 or float64.
    lower, upper : ndarray, shape (m,)
        Host bounding box of ``source``.
    compact, balanced : bool
        Axis order and explicit index tie breaks, see :class:`gputree.KDTree`.
    stream : cuda.core.Stream
        Stream for all work.

    Returns
    -------
    heap : numba device array, shape (n, m)
        Coordinates in heap order.
    heap_ids : numba device array of int64, shape (n,)
        Original row of every heap node.
    axes : numba device array of int64, shape (n.bit_length(),)
        Split axis of every level.
    """
    n = source.shape[0]
    height = n.bit_length()
    host_axes = split_axes(lower, upper, height, compact)
    axes = to_device(host_axes, stream)
    heap_ids = empty(n, np.int64, stream=stream)
    if n <= SMALL_TREE:
        heap = empty_like(source, stream=stream)
        if n:
            threads = max(32, 1 << (n - 1).bit_length())
            _build_small_tree[1, threads, numba_stream(stream)](
                source, heap, heap_ids, axes
            )
        return heap, heap_ids, axes

    _place_levels(source, host_axes, axes, heap_ids, balanced, stream)
    return gather(source, heap_ids, stream), heap_ids, axes


@jitable
def left_subtree_size(size):
    """Return the number of points in the left subtree of a left-balanced tree."""
    if size <= 1:
        return 0
    height = 0
    while (2 << height) <= size:
        height += 1
    half = 1 << (height - 1)
    last = size - ((1 << height) - 1)
    return half - 1 + min(last, half)


@njit(inline="always")
def _precedes(points, axis, first, second):
    """Order points by coordinate, then by original index."""
    a, b = points[first, axis], points[second, axis]
    return a < b or (a == b and first < second)


@njit(cache=True)
def _select(order, start, stop, rank, points, axis):
    """Partially sort ``order[start:stop]`` so that position ``rank`` holds its
    final element, with smaller elements before it and larger ones after.

    Ties are broken by original index, so all keys are distinct.
    """
    left, right = start, stop - 1
    while left < right:
        pivot = order[(left + right) // 2]
        i, j = left, right
        while i <= j:
            while _precedes(points, axis, order[i], pivot):
                i += 1
            while _precedes(points, axis, pivot, order[j]):
                j -= 1
            if i <= j:
                order[i], order[j] = order[j], order[i]
                i += 1
                j -= 1
        if rank <= j:
            right = j
        elif rank >= i:
            left = i
        else:
            return


@njit(cache=True)
def build_heap_host(points, axes):
    """Build the heap permutation on the CPU.

    Every subtree is partitioned along its level's axis, with equal
    coordinates ordered by original index, and its pivot becomes the subtree
    root. This yields the same heap as :func:`build_heap` with
    ``balanced=True``.

    Parameters
    ----------
    points : ndarray, shape (n, m)
        Coordinates.
    axes : ndarray of int64
        Split axis of every level.

    Returns
    -------
    ndarray of int64, shape (n,)
        The original index of every heap node.
    """
    n = points.shape[0]
    order = np.arange(n)
    heap_ids = np.empty(n, dtype=np.int64)
    # Pending subtrees as (node, start, stop, level); at most two per level.
    pending = np.empty((130, 4), dtype=np.int64)
    count = 0
    if n:
        pending[0] = (0, 0, n, 0)
        count = 1
    while count:
        count -= 1
        node, start, stop, level = pending[count]
        pivot = start + left_subtree_size(stop - start)
        _select(order, start, stop, pivot, points, axes[level])
        heap_ids[node] = order[pivot]
        if pivot > start:
            pending[count] = (2 * node + 1, start, pivot, level + 1)
            count += 1
        if stop > pivot + 1:
            pending[count] = (2 * node + 2, pivot + 1, stop, level + 1)
            count += 1
    return heap_ids
