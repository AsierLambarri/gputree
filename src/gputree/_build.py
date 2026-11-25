"""Build the box tree on the GPU without a global or per-level sort.

The tree is built top-down, one level at a time (see :mod:`gputree._box_tree`
for the layout). Splitting a node needs the point of a given rank along the
node's widest axis, and a stable partition around it:

1. *Selection.* Every coordinate maps to an unsigned key that orders like the
   number. Rounds of :data:`DIGIT_BITS`-bit histograms narrow down, for every
   node of the level at once, the key prefix that holds the wanted rank. The
   bits that all keys of a node share (known from its box) are skipped, and a
   node is finished as soon as its prefix holds a single point.
2. *Partition.* One scan of ``(less, equal)`` flags gives every point its
   place in the left or right child, keeping the original index order inside
   each child, so ties fall to the left in index order. The points and their
   ids move to the other buffer and the children's boxes are reduced from it.

Once a node holds at most :data:`BLOCK_LIMIT` points, one thread block
builds its whole subtree in shared memory with the same selection
(:data:`SUB_BITS`-bit digits) and stable partitions from warp ballots, so the
leaves come out in index order. Small trees take that path from the root,
and :func:`build_block` exposes it to user kernels. Finally one warp splits
each leaf (at most 63 points) into its buckets in registers; at that size a
bitonic sort of the slots is the cheapest selection.
"""

from math import inf

import numpy as np
from numba import cuda, float32, float64, int16, int32, int64, types, uint32, uint64
from numba.core.extending import overload
from numba.cuda.libdevice import (
    double_as_longlong,
    float_as_int,
    int_as_float,
    longlong_as_double,
)

from ._box_tree import (
    BoxTree,
    DeviceView,
    bucket_count,
    bucket_depth,
    leaf_depth,
    leaf_start,
    node_rows,
    widest_axis,
)
from ._device import (
    LaunchArrays,
    arange,
    as_numba,
    empty,
    full,
    inclusive_scan,
    launch_kernel,
    numba_stream,
    to_device,
    to_host,
    zeros,
)

POINT_ORDER = "C"
"""Memory order of the stored points: one row per point."""

BLOCK_LIMIT = 4096
"""Largest subtree that one thread block builds in shared memory."""

BLOCK_THREADS = 512
"""Threads per block for subtree builds."""

SMALL_LIMIT = 1024
"""Largest tree :func:`build_block` builds in shared memory."""

CHUNK = 1024
"""Points per block in the level kernels; at most two nodes overlap a chunk."""

CHUNK_THREADS = 256
CHUNK_WARPS = CHUNK_THREADS // 32
CHUNK_ITEMS = CHUNK // CHUNK_THREADS

DIGIT_BITS = 8
BINS = 1 << DIGIT_BITS

SUB_BITS = 5
"""Digit width of the in-block selection."""
SUB_BINS = 1 << SUB_BITS

# Columns of the per-node in-block state.
B_FIRST, B_LENGTH, B_LEFT, B_RANK, B_TIES, B_PREFIX, B_LOW, B_DONE, B_AXIS = range(9)
BLOCK_COLUMNS = 9
BLOCK_STATE = (BLOCK_LIMIT // 32) * BLOCK_COLUMNS
SMALL_STATE = (SMALL_LIMIT // 32) * BLOCK_COLUMNS

# Columns of the per-node selection state.
START, LEFT, RANK, TIES, PREFIX, LOW, DONE, AXIS = range(8)
STATE_COLUMNS = 8

ALL_ONES = 0xFFFFFFFFFFFFFFFF
LARGEST_INT32 = 0x7FFFFFFF


def ordered_key(value):
    """Return an unsigned 64-bit key that orders like ``value``; ``-0.0`` is ``0.0``."""
    return value


@overload(ordered_key, target="cuda")
def _ordered_key(value):
    """Pick the float32 or float64 key on the GPU."""
    if value == types.float32:

        def single(value):
            """float32 keys use the low 32 bits."""
            value = float32(0.0) if value == 0 else value
            bits = uint64(uint32(float_as_int(value)))
            flip = uint64(0xFFFFFFFF) if bits >> uint64(31) else uint64(0x80000000)
            return bits ^ flip

        return single

    def double(value):
        """float64 keys use all 64 bits."""
        value = 0.0 if value == 0 else value
        bits = uint64(double_as_longlong(value))
        flip = uint64(ALL_ONES) if bits >> uint64(63) else uint64(1 << 63)
        return bits ^ flip

    return double


def key_value(key, like):
    """Return the number of key ``key``, with the type of ``like``."""
    return key


@overload(key_value, target="cuda")
def _key_value(key, like):
    """Invert :func:`ordered_key` for float32 or float64."""
    if like == types.float32:

        def single(key, like):
            """Undo the float32 key."""
            flip = uint64(0x80000000) if key >> uint64(31) else uint64(0xFFFFFFFF)
            return int_as_float(int32(uint32(key ^ flip)))

        return single

    def double(key, like):
        """Undo the float64 key."""
        flip = uint64(1 << 63) if key >> uint64(63) else uint64(ALL_ONES)
        return longlong_as_double(int64(key ^ flip))

    return double


@cuda.jit(device=True, inline=True)
def _segment_of(position, n, depth, level):
    """Return the index, within its level, of the node holding packed ``position``."""
    leaves = int64(1) << depth
    leaf = ((position + 1) * leaves - 1) // n
    return leaf >> (depth - level)


@cuda.jit(device=True, inline=True)
def _chunk_segments(state, level, depth, n):
    """Return this block's first position, first node and the next node's start."""
    first = int64(cuda.blockIdx.x) * CHUNK
    segment = _segment_of(first, n, depth, level)
    boundary = n
    if segment + 1 < (int64(1) << level):
        boundary = state[segment + 1, START]
    return first, segment, boundary


# Level kernels ---------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _setup_node(lower, upper, split_axes, state, segment, node, level, depth, n):
    """Choose a node's axis and start its selection from its box's common prefix."""
    start = node_rows(node, level, depth, n)[0]
    left = node_rows(2 * node, level + 1, depth, n)[1] - start
    axis = widest_axis(lower, upper, node)
    split_axes[node] = axis
    low_key = ordered_key(lower[axis, node])
    high_key = ordered_key(upper[axis, node])
    state[segment, START] = start
    state[segment, LEFT] = left
    state[segment, RANK] = left
    state[segment, AXIS] = axis
    state[segment, TIES] = 0
    if low_key == high_key:
        # Every key is equal: ties split by index.
        state[segment, DONE] = 1
        state[segment, PREFIX] = int64(low_key)
        state[segment, LOW] = 0
        state[segment, TIES] = left
        return
    low = 64 - cuda.clz(int64(low_key ^ high_key))
    state[segment, DONE] = 0
    state[segment, LOW] = low
    state[segment, PREFIX] = int64(low_key >> uint64(low)) if low < 64 else 0


@cuda.jit(cache=True)
def _setup_root(lower, upper, split_axes, state, depth, n):
    """Start the selection of the root."""
    if cuda.grid(1) == 0:
        _setup_node(lower, upper, split_axes, state, 0, 1, 0, depth, n)


@cuda.jit(device=True, inline=True)
def _pick(state, histogram, segment):
    """Find the digit holding a node's rank and narrow its prefix to it.

    Runs on a whole block of :data:`BINS` threads.
    """
    digit = cuda.threadIdx.x
    scan = cuda.shared.array(BINS, int64)
    count = int64(histogram[segment, digit])
    histogram[segment, digit] = 0
    scan[digit] = count
    cuda.syncthreads()
    stride = 1
    while stride < BINS:
        addend = scan[digit - stride] if digit >= stride else int64(0)
        cuda.syncthreads()
        scan[digit] += addend
        cuda.syncthreads()
        stride *= 2
    inclusive = scan[digit]
    exclusive = inclusive - count
    rank = state[segment, RANK]
    if count > 0 and exclusive <= rank < inclusive:
        low = state[segment, LOW]
        width = min(DIGIT_BITS, low)
        prefix = uint64(state[segment, PREFIX]) if low < 64 else uint64(0)
        prefix = (prefix << uint64(width)) | uint64(digit)
        low -= width
        rank -= exclusive
        state[segment, PREFIX] = int64(prefix)
        state[segment, LOW] = low
        state[segment, RANK] = rank
        if count == 1 or low == 0:
            state[segment, DONE] = 1
            state[segment, TIES] = rank
    cuda.syncthreads()


@cuda.jit(cache=True)
def _histogram(points, state, histogram, arrivals, level, depth, n):
    """Count the next digit of every key that still matches its node's prefix.

    The last block to finish a node picks the node's digit.
    """
    counts = cuda.shared.array((2, BINS), int32)
    last = cuda.shared.array(2, int32)
    thread = cuda.threadIdx.x
    for item in range(thread, 2 * BINS, cuda.blockDim.x):
        counts[item // BINS, item % BINS] = 0
    cuda.syncthreads()
    first, segment, boundary = _chunk_segments(state, level, depth, n)
    stop = min(first + CHUNK, n)
    for position in range(first + thread, stop, cuda.blockDim.x):
        slot = 0 if position < boundary else 1
        node = segment + slot
        if state[node, DONE]:
            continue
        key = ordered_key(points[position, state[node, AXIS]])
        low = uint64(state[node, LOW])
        if low < 64 and (key >> low) != uint64(state[node, PREFIX]):
            continue
        width = min(uint64(DIGIT_BITS), low)
        digit = (key >> (low - width)) & ((uint64(1) << width) - uint64(1))
        cuda.atomic.add(counts, (slot, int64(digit)), 1)
    cuda.syncthreads()
    for item in range(thread, 2 * BINS, cuda.blockDim.x):
        count = counts[item // BINS, item % BINS]
        if count:
            cuda.atomic.add(histogram, (segment + item // BINS, item % BINS), count)
    cuda.threadfence()
    cuda.syncthreads()
    if thread < 2:
        node = segment + thread
        finished = 0
        overlaps = thread == 0 or boundary < stop
        if overlaps and node < (int64(1) << level) and not state[node, DONE]:
            start = state[node, START]
            end = state[node + 1, START] if node + 1 < (int64(1) << level) else n
            chunks = (end - 1) // CHUNK - start // CHUNK + 1
            if cuda.atomic.add(arrivals, node, 1) == chunks - 1:
                arrivals[node] = 0
                finished = 1
        last[thread] = finished
    cuda.syncthreads()
    for slot in range(2):
        if last[slot]:
            cuda.threadfence()
            _pick(state, histogram, segment + slot)


@cuda.jit(cache=True)
def _classify(points, state, scanned, totals, level, depth, n):
    """Flag every key as below (``1 << 32``) or equal to (``1``) its node's prefix.

    Each block stores the inclusive scan of its chunk's flags and the chunk
    total; :func:`_scatter` adds the scanned totals of earlier chunks.
    """
    sums = cuda.shared.array(CHUNK_WARPS, int64)
    first, segment, boundary = _chunk_segments(state, level, depth, n)
    thread = cuda.threadIdx.x
    warp, lane = thread // 32, thread % 32
    running = int64(0)
    base = first + thread * CHUNK_ITEMS
    for item in range(CHUNK_ITEMS):
        position = base + item
        if position < n:
            node = segment + (0 if position < boundary else 1)
            key = ordered_key(points[position, state[node, AXIS]])
            top = key >> uint64(state[node, LOW])
            prefix = uint64(state[node, PREFIX])
            running += (int64(1) << 32) if top < prefix else int64(top == prefix)
            scanned[position] = running
    # Inclusive scan of the thread totals across the warp, then the warps.
    total = running
    offset = 1
    while offset < 32:
        below = cuda.shfl_up_sync(0xFFFFFFFF, total, offset)
        if lane >= offset:
            total += below
        offset *= 2
    if lane == 31:
        sums[warp] = total
    cuda.syncthreads()
    if thread == 0:
        for other in range(1, CHUNK_WARPS):
            sums[other] += sums[other - 1]
        totals[cuda.blockIdx.x] = sums[CHUNK_WARPS - 1]
    cuda.syncthreads()
    before = total - running + (sums[warp - 1] if warp else int64(0))
    for item in range(CHUNK_ITEMS):
        position = base + item
        if position < n:
            scanned[position] += before


@cuda.jit(device=True, inline=True)
def _global_scan(scanned, totals, position):
    """Return the inclusive flag scan at ``position`` (zero before the start)."""
    if position < 0:
        return int64(0)
    chunk = position // CHUNK
    return scanned[position] + (totals[chunk - 1] if chunk else int64(0))


@cuda.jit(cache=True)
def _scatter(
    points,
    ids,
    out_points,
    out_ids,
    scanned,
    totals,
    state,
    split_values,
    level,
    depth,
    n,
):
    """Move every point to its child; each right child's first point is the plane."""
    first, segment, boundary = _chunk_segments(state, level, depth, n)
    for position in range(
        first + cuda.threadIdx.x, min(first + CHUNK, n), cuda.blockDim.x
    ):
        node = segment + (0 if position < boundary else 1)
        start = state[node, START]
        ties = state[node, TIES]
        inclusive = _global_scan(scanned, totals, position)
        own = inclusive - _global_scan(scanned, totals, position - 1)
        before = inclusive - own - _global_scan(scanned, totals, start - 1)
        less_before = before >> 32
        equal_before = before & 0xFFFFFFFF
        placed_left = less_before + min(equal_before, ties)
        own_equal = own & 1
        if (own >> 32) or (own_equal and equal_before < ties):
            destination = start + placed_left
        else:
            destination = start + state[node, LEFT] + (position - start - placed_left)
            if own_equal and equal_before == ties:
                axis = state[node, AXIS]
                split_values[(int64(1) << level) + node] = points[position, axis]
        for axis in range(points.shape[1]):
            out_points[destination, axis] = points[position, axis]
        out_ids[destination] = ids[position]


@cuda.jit(device=True, inline=True)
def _warp_extremes(low, high):
    """Return the warp-wide minimum of ``low`` and maximum of ``high`` (uint64 keys)."""
    offset = 16
    while offset:
        low = min(low, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(low), offset)))
        high = max(high, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(high), offset)))
        offset //= 2
    return low, high


@cuda.jit(cache=True)
def _box_partials(points, partials, level, depth, n):
    """Reduce every chunk into the key boxes of the (at most two) nodes it overlaps.

    Boxes are reduced over ordered keys: integer comparisons run at full rate,
    while float64 ones are slow on most GPUs.
    """
    lows = cuda.shared.array((2, CHUNK_WARPS), uint64)
    highs = cuda.shared.array((2, CHUNK_WARPS), uint64)
    thread = cuda.threadIdx.x
    warp, lane = thread // 32, thread % 32
    chunk = int64(cuda.blockIdx.x)
    first = chunk * CHUNK
    segment = _segment_of(first, n, depth, level)
    boundary = leaf_start((segment + 1) << (depth - level), n, depth)
    stop = min(first + CHUNK, n)
    for axis in range(points.shape[1]):
        low0, high0 = uint64(ALL_ONES), uint64(0)
        low1, high1 = uint64(ALL_ONES), uint64(0)
        for position in range(first + thread, stop, CHUNK_THREADS):
            key = ordered_key(points[position, axis])
            if position < boundary:
                low0, high0 = min(low0, key), max(high0, key)
            else:
                low1, high1 = min(low1, key), max(high1, key)
        low0, high0 = _warp_extremes(low0, high0)
        low1, high1 = _warp_extremes(low1, high1)
        if lane == 0:
            lows[0, warp], highs[0, warp] = low0, high0
            lows[1, warp], highs[1, warp] = low1, high1
        cuda.syncthreads()
        if thread < 2:
            low, high = uint64(ALL_ONES), uint64(0)
            for other in range(CHUNK_WARPS):
                low = min(low, lows[thread, other])
                high = max(high, highs[thread, other])
            partials[chunk, thread, axis, 0] = low
            partials[chunk, thread, axis, 1] = high
        cuda.syncthreads()


@cuda.jit(cache=True)
def _finish_level(partials, lower, upper, split_axes, state, level, depth, n, setup):
    """Store the boxes of the nodes at ``level``, one block each.

    With ``setup`` the nodes' selection also starts. One warp reduces one
    axis over the node's chunks.
    """
    segment = int64(cuda.blockIdx.x)
    node = (int64(1) << level) + segment
    warp = cuda.threadIdx.x // 32
    lane = cuda.threadIdx.x % 32
    start, stop = node_rows(node, level, depth, n)
    first_chunk = start // CHUNK
    for axis in range(warp, lower.shape[0], cuda.blockDim.x // 32):
        low, high = uint64(ALL_ONES), uint64(0)
        for chunk in range(first_chunk + lane, (stop - 1) // CHUNK + 1, 32):
            slot = 0 if chunk * CHUNK >= start else 1
            low = min(low, partials[chunk, slot, axis, 0])
            high = max(high, partials[chunk, slot, axis, 1])
        low, high = _warp_extremes(low, high)
        if lane == 0:
            lower[axis, node] = key_value(low, lower[0, 0])
            upper[axis, node] = key_value(high, upper[0, 0])
    cuda.syncthreads()
    if setup and cuda.threadIdx.x == 0:
        _setup_node(lower, upper, split_axes, state, segment, node, level, depth, n)


@cuda.jit(cache=True)
def _set_root_box(lower, upper, root_lower, root_upper):
    """Store the bounding box of all points as the root's box."""
    axis = cuda.grid(1)
    if axis < lower.shape[0]:
        lower[axis, 1] = root_lower[axis]
        upper[axis, 1] = root_upper[axis]


@cuda.jit(cache=True)
def _fill_ranges(ranges, n):
    """Write the packed rows of every leaf."""
    leaf = cuda.grid(1)
    depth = leaf_depth(n)
    if leaf < ranges.shape[0]:
        ranges[leaf, 0] = leaf_start(int64(leaf), n, depth)
        ranges[leaf, 1] = leaf_start(int64(leaf) + 1, n, depth)


# Subtrees in one block -------------------------------------------------------------


@cuda.jit(device=True)
def _node_boxes(
    points, lower, upper, positions, start, first_node, count, level, depth, n
):
    """Store the boxes of ``count`` nodes from ``first_node``, a warp per node and axis.

    The calling block must have a multiple of 32 threads.
    """
    warp = cuda.threadIdx.x // 32
    lane = cuda.threadIdx.x % 32
    dimensions = points.shape[1]
    for item in range(warp, count * dimensions, cuda.blockDim.x // 32):
        node = first_node + item // dimensions
        axis = item % dimensions
        low_row, high_row = node_rows(node, level, depth, n)
        low, high = uint64(ALL_ONES), uint64(0)
        for row in range(low_row - start + lane, high_row - start, 32):
            key = ordered_key(points[start + positions[row], axis])
            low, high = min(low, key), max(high, key)
        low, high = _warp_extremes(low, high)
        if lane == 0:
            lower[axis, node] = key_value(low, lower[0, 0])
            upper[axis, node] = key_value(high, upper[0, 0])


@cuda.jit(device=True, inline=True)
def _setup_block_node(
    lower, upper, split_axes, state, sub, node, level, depth, n, start
):
    """Choose a node's axis and start its in-block selection, as :func:`_setup_node`."""
    axis = widest_axis(lower, upper, node)
    split_axes[node] = axis
    low_row, high_row = node_rows(node, level, depth, n)
    left = node_rows(2 * node, level + 1, depth, n)[1] - low_row
    low_key = ordered_key(lower[axis, node])
    high_key = ordered_key(upper[axis, node])
    base = sub * BLOCK_COLUMNS
    state[base + B_FIRST] = low_row - start
    state[base + B_LENGTH] = high_row - low_row
    state[base + B_LEFT] = left
    state[base + B_RANK] = left
    state[base + B_AXIS] = axis
    state[base + B_TIES] = 0
    if low_key == high_key:
        state[base + B_DONE] = 1
        state[base + B_PREFIX] = int64(low_key)
        state[base + B_LOW] = 0
        state[base + B_TIES] = left
        return
    low = 64 - cuda.clz(int64(low_key ^ high_key))
    state[base + B_DONE] = 0
    state[base + B_LOW] = low
    state[base + B_PREFIX] = int64(low_key >> uint64(low)) if low < 64 else 0


@cuda.jit(device=True, inline=True)
def _block_pick(work, state, sub):
    """Narrow one node's prefix to the digit holding its rank (one thread)."""
    base = sub * BLOCK_COLUMNS
    low = state[base + B_LOW]
    width = min(SUB_BITS, low)
    rank = state[base + B_RANK]
    below = int64(0)
    for digit in range(1 << width):
        count = int64(work[sub * SUB_BINS + digit])
        if rank < below + count:
            prefix = uint64(state[base + B_PREFIX]) if low < 64 else uint64(0)
            state[base + B_PREFIX] = int64((prefix << uint64(width)) | uint64(digit))
            low -= width
            rank -= below
            state[base + B_LOW] = low
            state[base + B_RANK] = rank
            if count == 1 or low == 0:
                state[base + B_DONE] = 1
                state[base + B_TIES] = rank
            return
        below += count


@cuda.jit(device=True)
def build_subtree(
    points,
    ids,
    out_points,
    out_ids,
    lower,
    upper,
    split_axes,
    split_values,
    node,
    level,
    depth,
    n,
    positions,
    work,
    state,
    top_box,
):
    """Build the subtree of ``node`` with all threads of the calling block.

    Every level runs the same selection as the level kernels, in block
    memory: :data:`SUB_BITS`-bit digit counts narrow each node's median key,
    then warp ballots give a stable partition. Children keep the original
    index order, so the leaves come out sorted by index.

    The node's rows of ``points`` must be in original index order (``ids`` of
    None means the row is the index). Scratch for a node of ``p`` points:
    ``positions`` (int16 or int32, able to hold ``p``) of shape ``(2, >= p)``,
    ``work`` (int32) with at least ``p`` entries and ``state`` (int64) with at
    least ``p // 4 + 16``. With ``top_box`` the node's own
    box is reduced first; otherwise it must already be stored. The block
    must have a multiple of 32 threads.
    """
    thread = cuda.threadIdx.x
    threads = cuda.blockDim.x
    warp, lane = thread // 32, thread % 32
    warps = threads // 32
    below_lane = (uint32(1) << uint32(lane)) - uint32(1)
    start, stop = node_rows(node, level, depth, n)
    size = stop - start
    less_base = work.shape[0] // 2
    equal_base = less_base + work.shape[0] // 4
    for item in range(thread, size, threads):
        positions[0, item] = item
    cuda.syncthreads()
    if top_box:
        _node_boxes(points, lower, upper, positions[0], start, node, 1, level, depth, n)
        cuda.syncthreads()

    source = 0
    for current in range(level, depth):
        first_node = node << (current - level)
        count = int32(1) << int32(current - level)
        rows = positions[source]
        moved = positions[1 - source]
        for sub in range(thread, count, threads):
            _setup_block_node(
                lower,
                upper,
                split_axes,
                state,
                sub,
                first_node + sub,
                current,
                depth,
                n,
                start,
            )
        cuda.syncthreads()
        chunks = int32((size // count + 32) // 32)
        items = count * chunks

        # Select: narrow every node's prefix until each is decided.
        while True:
            for bin_ in range(thread, count * SUB_BINS, threads):
                work[bin_] = 0
            cuda.syncthreads()
            for item in range(warp, items, warps):
                sub = item // chunks
                base = sub * BLOCK_COLUMNS
                if state[base + B_DONE]:
                    continue
                row = state[base + B_FIRST] + (item % chunks) * 32 + lane
                if row < state[base + B_FIRST] + state[base + B_LENGTH]:
                    key = ordered_key(points[start + rows[row], state[base + B_AXIS]])
                    low = uint64(state[base + B_LOW])
                    if low >= 64 or (key >> low) == uint64(state[base + B_PREFIX]):
                        width = min(uint64(SUB_BITS), low)
                        mask = (uint64(1) << width) - uint64(1)
                        digit = int32((key >> (low - width)) & mask)
                        cuda.atomic.add(work, sub * SUB_BINS + digit, 1)
            cuda.syncthreads()
            undecided = int32(0)
            for sub in range(thread, count, threads):
                if not state[sub * BLOCK_COLUMNS + B_DONE]:
                    _block_pick(work, state, sub)
                    if not state[sub * BLOCK_COLUMNS + B_DONE]:
                        undecided = int32(1)
            # One barrier publishes the picks and gives every thread the same
            # answer on whether another round is needed.
            if not cuda.syncthreads_or(undecided):
                break

        # Partition: count the keys below and equal to the prefix per chunk.
        for item in range(warp, items, warps):
            base = (item // chunks) * BLOCK_COLUMNS
            row = state[base + B_FIRST] + (item % chunks) * 32 + lane
            valid = row < state[base + B_FIRST] + state[base + B_LENGTH]
            top = uint64(0)
            if valid:
                key = ordered_key(points[start + rows[row], state[base + B_AXIS]])
                top = key >> uint64(state[base + B_LOW])
            prefix = uint64(state[base + B_PREFIX])
            less_mask = cuda.ballot_sync(0xFFFFFFFF, valid and top < prefix)
            equal_mask = cuda.ballot_sync(0xFFFFFFFF, valid and top == prefix)
            if lane == 0:
                work[less_base + item] = cuda.popc(less_mask)
                work[equal_base + item] = cuda.popc(equal_mask)
        cuda.syncthreads()
        for sub in range(thread, count, threads):
            less_total, equal_total = int32(0), int32(0)
            for item in range(sub * chunks, (sub + 1) * chunks):
                less, equal = work[less_base + item], work[equal_base + item]
                work[less_base + item], work[equal_base + item] = (
                    less_total,
                    equal_total,
                )
                less_total += less
                equal_total += equal
        cuda.syncthreads()
        for item in range(warp, items, warps):
            sub = item // chunks
            base = sub * BLOCK_COLUMNS
            first = state[base + B_FIRST]
            row = first + (item % chunks) * 32 + lane
            valid = row < first + state[base + B_LENGTH]
            top = uint64(0)
            if valid:
                key = ordered_key(points[start + rows[row], state[base + B_AXIS]])
                top = key >> uint64(state[base + B_LOW])
            prefix = uint64(state[base + B_PREFIX])
            is_less = valid and top < prefix
            is_equal = valid and top == prefix
            less_mask = cuda.ballot_sync(0xFFFFFFFF, is_less)
            equal_mask = cuda.ballot_sync(0xFFFFFFFF, is_equal)
            if valid:
                ties = state[base + B_TIES]
                less_before = work[less_base + item] + cuda.popc(less_mask & below_lane)
                equal_before = work[equal_base + item] + cuda.popc(
                    equal_mask & below_lane
                )
                placed_left = less_before + min(equal_before, ties)
                if is_less or (is_equal and equal_before < ties):
                    destination = first + placed_left
                else:
                    destination = (
                        first + state[base + B_LEFT] + (row - first - placed_left)
                    )
                    if is_equal and equal_before == ties:
                        axis = state[base + B_AXIS]
                        split_values[first_node + sub] = points[start + rows[row], axis]
                moved[destination] = rows[row]
        cuda.syncthreads()
        source = 1 - source
        _node_boxes(
            points,
            lower,
            upper,
            positions[source],
            start,
            2 * first_node,
            2 * count,
            current + 1,
            depth,
            n,
        )
        cuda.syncthreads()

    rows = positions[source]
    for item in range(thread, size, threads):
        row = start + rows[item]
        for axis in range(points.shape[1]):
            out_points[start + item, axis] = points[row, axis]
        if ids is None:
            out_ids[start + item] = row
        else:
            out_ids[start + item] = ids[row]


@cuda.jit(cache=True)
def _build_subtrees(
    points,
    ids,
    out_points,
    out_ids,
    lower,
    upper,
    split_axes,
    split_values,
    level,
    depth,
):
    """Build the subtree of every node at ``level``, one block each."""
    positions = cuda.shared.array((2, BLOCK_LIMIT), int16)
    work = cuda.shared.array(BLOCK_LIMIT, int32)
    state = cuda.shared.array(BLOCK_STATE, int64)
    build_subtree(
        points,
        ids,
        out_points,
        out_ids,
        lower,
        upper,
        split_axes,
        split_values,
        (1 << level) + cuda.blockIdx.x,
        level,
        depth,
        points.shape[0],
        positions,
        work,
        state,
        False,
    )


@cuda.jit(cache=True)
def _build_small(points, out_points, out_ids, lower, upper, split_axes, split_values):
    """Build a tree of at most :data:`BLOCK_LIMIT` points in one block."""
    positions = cuda.shared.array((2, BLOCK_LIMIT), int16)
    work = cuda.shared.array(BLOCK_LIMIT, int32)
    state = cuda.shared.array(BLOCK_STATE, int64)
    n = points.shape[0]
    build_subtree(
        points,
        None,
        out_points,
        out_ids,
        lower,
        upper,
        split_axes,
        split_values,
        1,
        0,
        leaf_depth(n),
        n,
        positions,
        work,
        state,
        False,
    )


# Buckets inside a leaf -------------------------------------------------------------

SLOT_SENTINEL = 127
"""Position of an empty slot; it sorts after every real point of a leaf."""


@cuda.jit(device=True, inline=True)
def _exchange_slot(key, position, other_key, other_position, keep_smaller):
    """Return the smaller or larger of two ``(key, position)`` slots."""
    if ((other_key, other_position) < (key, position)) == keep_smaller:
        return other_key, other_position
    return key, position


@cuda.jit(device=True, inline=True)
def _shuffle_slot(key, position, offset):
    """Return the slot ``offset`` lanes away (xor)."""
    other_key = uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(key), offset))
    return other_key, cuda.shfl_xor_sync(0xFFFFFFFF, position, offset)


@cuda.jit(device=True, inline=True)
def _sort_slots(keys0, positions0, keys1, positions1, lane, width):
    """Sort every aligned block of ``width`` (2 to 64) slots by ``(key, position)``.

    Slot ``lane`` lives in the first pair of registers and slot ``32 + lane``
    in the second.
    """
    size = 2
    while size <= width:
        stride = size // 2
        while stride:
            if stride == 32:
                if (keys1, positions1) < (keys0, positions0):
                    keys0, keys1 = keys1, keys0
                    positions0, positions1 = positions1, positions0
            else:
                lower = (lane & stride) == 0
                up0 = size == width or (lane & size) == 0
                up1 = size == width or ((32 + lane) & size) == 0
                other_key, other_position = _shuffle_slot(keys0, positions0, stride)
                keys0, positions0 = _exchange_slot(
                    keys0, positions0, other_key, other_position, lower == up0
                )
                other_key, other_position = _shuffle_slot(keys1, positions1, stride)
                keys1, positions1 = _exchange_slot(
                    keys1, positions1, other_key, other_position, lower == up1
                )
            stride //= 2
        size *= 2
    return keys0, positions0, keys1, positions1


@cuda.jit(device=True, inline=True)
def _block_extremes(low0, high0, low1, high1, width):
    """Reduce slot keys over every aligned block of ``width`` slots."""
    if width == 64:
        low0 = low1 = min(low0, low1)
        high0 = high1 = max(high0, high1)
    offset = min(width, 32) // 2
    while offset:
        low0 = min(low0, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(low0), offset)))
        high0 = max(high0, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(high0), offset)))
        low1 = min(low1, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(low1), offset)))
        high1 = max(high1, uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(high1), offset)))
        offset //= 2
    return low0, high0, low1, high1


@cuda.jit(device=True, inline=True)
def _pull_slot(keys0, positions0, keys1, positions1, source):
    """Return the slot ``source`` (any lane, either register), or an empty slot."""
    lane = source & 31
    key0 = uint64(cuda.shfl_sync(0xFFFFFFFF, int64(keys0), lane))
    position0 = cuda.shfl_sync(0xFFFFFFFF, positions0, lane)
    key1 = uint64(cuda.shfl_sync(0xFFFFFFFF, int64(keys1), lane))
    position1 = cuda.shfl_sync(0xFFFFFFFF, positions1, lane)
    if source < 0:
        return uint64(ALL_ONES), int32(SLOT_SENTINEL)
    if source < 32:
        return key0, position0
    return key1, position1


@cuda.jit(device=True, inline=True)
def _slot_key(points, start, position, axis):
    """Return the key of a slot's point on ``axis`` (the largest for empty slots)."""
    if position == SLOT_SENTINEL:
        return uint64(ALL_ONES)
    return ordered_key(points[start + position, axis])


@cuda.jit(device=True)
def _finish_bucket(points, ids, split_axes, split_values, leaf, depth, fine_depth, n):
    """Split one leaf into its buckets with one warp, in registers.

    The leaf's rows must be in original index order. Each level applies the
    tree's rule (widest extent, ``(coordinate, index)`` order): the warp
    reduces the extents of every node, sorts the slots of every node by the
    chosen axis, records the plane and moves the right child to the upper
    half of the node's slots. The rows are then permuted in place into
    bucket order, by index within each bucket.
    """
    lane = cuda.threadIdx.x % 32
    levels = fine_depth - depth
    if levels <= 0:
        return
    start, stop = node_rows(leaf, depth, fine_depth, n)
    size = stop - start
    positions0 = int32(lane) if lane < size else int32(SLOT_SENTINEL)
    positions1 = int32(32 + lane) if 32 + lane < size else int32(SLOT_SENTINEL)
    keys0, keys1 = uint64(0), uint64(0)
    width = 64
    like = points[start, 0]
    for step in range(levels):
        level = depth + step
        node0 = (leaf << step) + lane // width
        node1 = (leaf << step) + (32 + lane) // width
        axis0, axis1 = 0, 0
        extent0, extent1 = -1.0, -1.0
        for axis in range(points.shape[1]):
            key0 = _slot_key(points, start, positions0, axis)
            key1 = _slot_key(points, start, positions1, axis)
            low0, high0, low1, high1 = _block_extremes(
                key0,
                uint64(0) if positions0 == SLOT_SENTINEL else key0,
                key1,
                uint64(0) if positions1 == SLOT_SENTINEL else key1,
                width,
            )
            spread0 = float64(key_value(high0, like)) - float64(key_value(low0, like))
            spread1 = float64(key_value(high1, like)) - float64(key_value(low1, like))
            if spread0 > extent0:
                axis0, extent0 = axis, spread0
            if spread1 > extent1:
                axis1, extent1 = axis, spread1
        keys0 = _slot_key(points, start, positions0, axis0)
        keys1 = _slot_key(points, start, positions1, axis1)
        keys0, positions0, keys1, positions1 = _sort_slots(
            keys0, positions0, keys1, positions1, lane, width
        )
        # The first slot of each right child gives its node's plane.
        low_row0 = node_rows(node0, level, fine_depth, n)[0]
        low_row1 = node_rows(node1, level, fine_depth, n)[0]
        left0 = node_rows(2 * node0, level + 1, fine_depth, n)[1] - low_row0
        left1 = node_rows(2 * node1, level + 1, fine_depth, n)[1] - low_row1
        size0 = node_rows(node0, level, fine_depth, n)[1] - low_row0
        size1 = node_rows(node1, level, fine_depth, n)[1] - low_row1
        if lane % width == left0:
            split_axes[node0] = axis0
            split_values[node0] = points[start + positions0, axis0]
        if (32 + lane) % width == left1:
            split_axes[node1] = axis1
            split_values[node1] = points[start + positions1, axis1]
        # Move every right child to the upper half of its node's slots.
        half = width // 2
        sources = cuda.local.array(2, int32)
        for register in range(2):
            slot = lane + 32 * register
            local = slot % width
            left = left0 if register == 0 else left1
            total = size0 if register == 0 else size1
            source = -1
            if local < half:
                if local < left:
                    source = slot
            elif local - half < total - left:
                source = slot - local + left + local - half
            sources[register] = source
        new0 = _pull_slot(keys0, positions0, keys1, positions1, sources[0])
        new1 = _pull_slot(keys0, positions0, keys1, positions1, sources[1])
        keys0, positions0 = new0
        keys1, positions1 = new1
        width = half

    # Order every bucket by original index, then permute the rows.
    keys0 = uint64(positions0)
    keys1 = uint64(positions1)
    keys0, positions0, keys1, positions1 = _sort_slots(
        keys0, positions0, keys1, positions1, lane, width
    )
    bucket0 = (leaf << levels) + lane // width
    bucket1 = (leaf << levels) + (32 + lane) // width
    target0 = node_rows(bucket0, fine_depth, fine_depth, n)[0] + lane % width
    target1 = node_rows(bucket1, fine_depth, fine_depth, n)[0] + (32 + lane) % width
    for axis in range(points.shape[1]):
        value0 = points[start + positions0 % SLOT_SENTINEL, axis]
        value1 = points[start + positions1 % SLOT_SENTINEL, axis]
        cuda.syncwarp(0xFFFFFFFF)
        if positions0 != SLOT_SENTINEL:
            points[target0, axis] = value0
        if positions1 != SLOT_SENTINEL:
            points[target1, axis] = value1
        cuda.syncwarp(0xFFFFFFFF)
    index0 = ids[start + positions0 % SLOT_SENTINEL]
    index1 = ids[start + positions1 % SLOT_SENTINEL]
    cuda.syncwarp(0xFFFFFFFF)
    if positions0 != SLOT_SENTINEL:
        ids[target0] = index0
    if positions1 != SLOT_SENTINEL:
        ids[target1] = index1
    cuda.syncwarp(0xFFFFFFFF)


@cuda.jit(cache=True)
def _finish_buckets(points, ids, split_axes, split_values, depth, fine_depth):
    """Split every leaf into buckets, one warp per leaf."""
    leaf = cuda.grid(1) // 32
    if leaf < (1 << depth):
        _finish_bucket(
            points,
            ids,
            split_axes,
            split_values,
            (1 << depth) + leaf,
            depth,
            fine_depth,
            points.shape[0],
        )


# Device API ------------------------------------------------------------------------


@cuda.jit(device=True)
def build_block(points, view):
    """Build a tree of up to 1,024 points with all threads of the calling block.

    Every thread of the block must call this function with the same arrays,
    and the block must have a multiple of 32 threads.

    Parameters
    ----------
    points : array, shape (n, m)
        Input coordinates, with ``n <= 1024``. Not modified.
    view : DeviceView
        Output arrays for ``n`` points, see :class:`gputree.cuda.DeviceView`.
        ``view.points`` must not overlap ``points``. In a kernel, make the view
        with ``DeviceView.for_dimensions(m)``, ``m`` being the number of
        coordinates, so that its type carries the dimension.

    Returns
    -------
    DeviceView
        ``view``, ready for the search functions: ``nearest``, ``nearest_k``,
        ``radius_count`` and ``radius_next`` compile for the dimension of its
        type.
    """
    positions = cuda.shared.array((2, SMALL_LIMIT), int16)
    work = cuda.shared.array(SMALL_LIMIT, int32)
    state = cuda.shared.array(SMALL_STATE, int64)
    return build_block_into(points, view, positions, work, state)


@cuda.jit(device=True)
def build_block_into(points, view, positions, work, state):
    """Build a tree of any size with all threads of the calling block.

    Same as :func:`build_block`, with caller-owned scratch private to the
    block, for ``n`` points: ``positions`` (int32) of shape ``(2, >= n)``,
    ``work`` (int32) with at least ``n`` entries and ``state`` (int64) with at
    least ``n // 4 + 16`` entries.

    Returns
    -------
    DeviceView
    """
    n = points.shape[0]
    build_subtree(
        points,
        None,
        view.points,
        view.indices,
        view.lower,
        view.upper,
        view.split_axes,
        view.split_values,
        1,
        0,
        leaf_depth(n),
        n,
        positions,
        work,
        state,
        n > 0,
    )
    cuda.syncthreads()
    depth = leaf_depth(n)
    for leaf in range(cuda.threadIdx.x // 32, 1 << depth, cuda.blockDim.x // 32):
        _finish_bucket(
            view.points,
            view.indices,
            view.split_axes,
            view.split_values,
            (1 << depth) + leaf,
            depth,
            bucket_depth(n),
            n,
        )
    cuda.syncthreads()
    return view


# Host entry points -----------------------------------------------------------------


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


def _blocks(count, threads):
    """Return the number of blocks of ``threads`` covering ``count`` items."""
    return max(1, (count + threads - 1) // threads)


def _top_levels(n, depth):
    """Return the number of levels split by the level kernels before block builds."""
    top = 0
    while top < depth and -(-n >> top) > BLOCK_LIMIT:
        top += 1
    return top


def _split_levels(source, top, depth, arrays, stream):
    """Split the levels above ``top`` with the level kernels.

    Returns the points and ids of the last level, ordered by node, and the
    free buffers for the block builds.
    """
    n = source.shape[0]
    lower, upper, split_axes, split_values = arrays
    rounds = 64 // DIGIT_BITS if source.dtype == np.float64 else 32 // DIGIT_BITS
    widest = 1 << (top - 1)
    chunks = _blocks(n, CHUNK)
    state = empty((widest, STATE_COLUMNS), np.int64, stream=stream)
    histogram = zeros((widest, BINS), np.int32, stream=stream)
    arrivals = zeros(widest, np.int32, stream=stream)
    scanned = empty(n, np.int64, stream=stream)
    totals = empty(chunks, np.int64, stream=stream)
    partials = empty((chunks, 2, source.shape[1], 2), np.uint64, stream=stream)
    buffers = [empty(source.shape, source.dtype, "F", stream=stream) for _ in range(2)]
    id_buffers = [empty(n, np.int32, stream=stream) for _ in range(2)]
    points, ids = source, arange(n, np.int32, stream=stream)
    launch_kernel(
        _setup_root, 1, 32, stream, *as_numba(lower, upper, split_axes, state), depth, n
    )
    for level in range(top):
        out_points, out_ids = buffers[level % 2], id_buffers[level % 2]
        for _ in range(rounds):
            launch_kernel(
                _histogram,
                chunks,
                CHUNK_THREADS,
                stream,
                *as_numba(points, state, histogram, arrivals),
                level,
                depth,
                n,
            )
        launch_kernel(
            _classify,
            chunks,
            CHUNK_THREADS,
            stream,
            *as_numba(points, state, scanned, totals),
            level,
            depth,
            n,
        )
        inclusive_scan(totals, totals, stream)
        launch_kernel(
            _scatter,
            chunks,
            CHUNK_THREADS,
            stream,
            *as_numba(
                points, ids, out_points, out_ids, scanned, totals, state, split_values
            ),
            level,
            depth,
            n,
        )
        launch_kernel(
            _box_partials,
            chunks,
            CHUNK_THREADS,
            stream,
            *as_numba(out_points, partials),
            level + 1,
            depth,
            n,
        )
        launch_kernel(
            _finish_level,
            2 << level,
            128,
            stream,
            *as_numba(partials, lower, upper, split_axes, state),
            level + 1,
            depth,
            n,
            int(level + 1 < top),
        )
        points, ids = out_points, out_ids
    return points, ids, buffers[top % 2], id_buffers[top % 2]


def build_tree(source, root_lower, root_upper, stream):
    """Build the box tree of device points.

    Parameters
    ----------
    source : numba device array, shape (n, m)
        Finite float32 coordinates. Not modified.
    root_lower, root_upper : ndarray, shape (m,)
        Host bounding box of ``source``.
    stream : cuda.core.Stream
        Stream for all work.

    Returns
    -------
    BoxTree
    """
    n, dimensions = source.shape
    dtype = source.dtype
    depth = leaf_depth(n)
    leaves = 1 << depth
    lower = full((dimensions, 2 * leaves), np.inf, dtype, stream=stream)
    upper = full((dimensions, 2 * leaves), -np.inf, dtype, stream=stream)
    buckets = bucket_count(n)
    split_axes = zeros(buckets, np.int32, stream=stream)
    split_values = zeros(buckets, dtype, stream=stream)
    ranges = empty((leaves, 2), np.int32, stream=stream)
    if n:
        launch_kernel(
            _set_root_box,
            1,
            32,
            stream,
            *as_numba(
                lower,
                upper,
                to_device(np.asarray(root_lower, dtype), stream),
                to_device(np.asarray(root_upper, dtype), stream),
            ),
        )
    arrays = (lower, upper, split_axes, split_values)
    top = _top_levels(n, depth)
    if top:
        points, ids, _, out_ids = _split_levels(source, top, depth, arrays, stream)
        out_points = empty(source.shape, dtype, POINT_ORDER, stream=stream)
        launch_kernel(
            _build_subtrees,
            1 << top,
            BLOCK_THREADS,
            stream,
            *as_numba(points, ids, out_points, out_ids, *arrays),
            top,
            depth,
        )
    else:
        out_points = empty(source.shape, dtype, POINT_ORDER, stream=stream)
        out_ids = empty(n, np.int32, stream=stream)
        if n:
            launch_kernel(
                _build_small,
                1,
                BLOCK_THREADS,
                stream,
                *as_numba(source, out_points, out_ids, *arrays),
            )
    if n and buckets > leaves:
        launch_kernel(
            _finish_buckets,
            _blocks(32 * leaves, 128),
            128,
            stream,
            *as_numba(out_points, out_ids, split_axes, split_values),
            depth,
            bucket_depth(n),
        )
    launch_kernel(_fill_ranges, _blocks(leaves, 128), 128, stream, *as_numba(ranges), n)
    return make_box_tree(
        out_points, out_ids, lower, upper, split_axes, split_values, ranges
    )


def make_box_tree(points, ids, lower, upper, split_axes, split_values, ranges):
    """Return the :class:`BoxTree` of device arrays, with its kernel views."""
    depth = leaf_depth(points.shape[0])
    views = as_numba(points, ids, ranges, lower, upper, split_axes, split_values)
    arrays = LaunchArrays(*views[:2], *views[3:])
    return BoxTree(
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        ranges,
        depth,
        views,
        arrays,
    )


def device_view(tree):
    """Return the :class:`DeviceView` of a :class:`BoxTree`."""
    points, ids, _, lower, upper, split_axes, split_values = tree.views
    return DeviceView(points, ids, lower, upper, split_axes, split_values)


__all__ = ["bounding_box", "build_block", "build_block_into", "build_tree"]
