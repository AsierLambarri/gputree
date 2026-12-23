"""Build the box tree on the GPU without a global or per-level sort.

The tree is built top-down, one level at a time (see :mod:`gputree._box_tree`
for the layout). Splitting a node needs the point of a given rank along the
node's widest axis, and a stable partition around it:

1. *Selection.* Every coordinate maps to an unsigned key that orders like the
   number (32-bit for float32, 64-bit for float64). Rounds of
   :data:`DIGIT_BITS`-bit histograms narrow down, for every node of the level
   at once, the key prefix that holds the wanted rank. The bits that all keys
   of a node share (known from its box) are skipped, and a node is finished as
   soon as its prefix holds a single point.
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

from functools import cache
from math import inf

import numpy as np
from numba_cuda_mlir import cuda, extending, types
from numba_cuda_mlir.cuda.libdevice import (
    double_as_longlong,
    float_as_int,
    int_as_float,
    longlong_as_double,
)
from numba_cuda_mlir.extending import overload
from numba_cuda_mlir.numba_cuda.np.numpy_support import from_dtype
from numba_cuda_mlir.types import (
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    uint32,
    uint64,
)

from ._box_tree import (
    BoxTree,
    DeviceView,
    bucket_count,
    bucket_depth,
    leaf_depth,
    node_rows,
    widest_axis,
)
from ._device import (
    as_numba,
    close_on_stream,
    empty,
    last_item,
    release_after,
    to_host,
)
from ._jit import ensure_cuda_registered
from ._launch import LaunchArrays, launch_kernel
from ._primitives import full, inclusive_scan, zeros

ensure_cuda_registered()

POINT_ORDER = "C"
"""Memory order of the stored points: one row per point."""

BLOCK_LIMIT = 4096
"""Largest subtree that one thread block builds in shared memory."""

BLOCK_THREADS = 512
"""Threads per block for subtree builds."""

SMALL_LIMIT = 1024
"""Largest tree :func:`build_block` builds in shared memory."""

CHUNK_SHIFT = 10
CHUNK = 1 << CHUNK_SHIFT
"""Points per block in the level kernels; at most two nodes overlap a chunk."""

CHUNK_THREADS = 256
CHUNK_WARPS = CHUNK_THREADS // 32
CHUNK_ITEMS = CHUNK // CHUNK_THREADS

DIGIT_BITS = 8
BINS = 1 << DIGIT_BITS
BIN_WARPS = BINS // 32

SUB_BITS = 5
"""Digit width of the in-block selection."""
SUB_BINS = 1 << SUB_BITS

# Columns of the per-node in-block state.
B_FIRST, B_LENGTH, B_LEFT, B_RANK, B_TIES, B_PREFIX, B_LOW, B_DONE, B_AXIS = range(9)
BLOCK_COLUMNS = 9
# A subtree of at most P points (P >= 64) has at most P // 64 inner nodes on
# its widest split level, needing at most (P // 64) * SUB_BINS = P // 2 bins.
BLOCK_WORK = BLOCK_LIMIT // 2
BLOCK_STATE = (BLOCK_LIMIT // 64) * BLOCK_COLUMNS
SMALL_WORK = SMALL_LIMIT // 2
SMALL_STATE = (SMALL_LIMIT // 64) * BLOCK_COLUMNS

# Columns of the per-node selection state.
START, LEFT, RANK, TIES, PREFIX, LOW, DONE, AXIS = range(8)
STATE_COLUMNS = 8

ALL_ONES_32 = 0xFFFFFFFF
ALL_ONES = 0xFFFFFFFFFFFFFFFF


def _coord_dtype(arg):
    """Return the Numba scalar coordinate type of an array or scalar."""
    return arg.dtype if isinstance(arg, types.Array) else arg


def ordered_key(value):
    """Return an unsigned key that orders like ``value``; ``-0.0`` is ``0.0``."""
    return value


@overload(ordered_key, typing_registry=extending.typing_registry)
def _ordered_key(value):
    """Pick a 32-bit key for float32 or a 64-bit key for float64 on the GPU."""
    if value == types.float32:

        def single(value):
            """float32 keys use unsigned 32-bit integers."""
            value = float32(0.0) if value == 0 else value
            bits = uint32(float_as_int(value))
            flip = uint32(ALL_ONES_32) if bits >> uint32(31) else uint32(0x80000000)
            return bits ^ flip

        return single

    def double(value):
        """float64 keys use unsigned 64-bit integers."""
        value = float64(0.0) if value == 0 else value
        bits = uint64(double_as_longlong(value))
        flip = uint64(ALL_ONES) if bits >> uint64(63) else uint64(1 << 63)
        return bits ^ flip

    return double


def key_value(key, like):
    """Return the coordinate of ``key`` with the dtype of array or scalar ``like``."""
    return key


@overload(key_value, typing_registry=extending.typing_registry)
def _key_value(key, like):
    """Invert :func:`ordered_key` for float32 or float64 without reading memory."""
    if _coord_dtype(like) == types.float32:

        def single(key, like):
            """Undo the float32 key."""
            k = uint32(key)
            flip = uint32(0x80000000) if k >> uint32(31) else uint32(ALL_ONES_32)
            return int_as_float(int32(k ^ flip))

        return single

    def double(key, like):
        """Undo the float64 key."""
        k = uint64(key)
        flip = uint64(1 << 63) if k >> uint64(63) else uint64(ALL_ONES)
        return longlong_as_double(int64(k ^ flip))

    return double


def _key_bits(like):
    """Return the key bit width (32 or 64) for coordinate array or scalar ``like``."""
    return 64


@overload(_key_bits, typing_registry=extending.typing_registry)
def _key_bits_overload(like):
    """Compile-time key bit width without reading memory."""
    if _coord_dtype(like) == types.float32:

        def single(like):
            return int32(32)

        return single

    def double(like):
        return int32(64)

    return double


def _key_max(like):
    """Return the maximum unsigned key for coordinate array or scalar ``like``."""
    return ALL_ONES


@overload(_key_max, typing_registry=extending.typing_registry)
def _key_max_overload(like):
    """Compile-time maximum key without reading memory."""
    if _coord_dtype(like) == types.float32:

        def single(like):
            return uint32(ALL_ONES_32)

        return single

    def double(like):
        return uint64(ALL_ONES)

    return double


def _key_zero(like):
    """Return the zero unsigned key for coordinate array or scalar ``like``."""
    return 0


@overload(_key_zero, typing_registry=extending.typing_registry)
def _key_zero_overload(like):
    """Compile-time zero key without reading memory."""
    if _coord_dtype(like) == types.float32:

        def single(like):
            return uint32(0)

        return single

    def double(like):
        return uint64(0)

    return double


def _as_key(value, like):
    """Cast ``value`` to the unsigned key type of ``like``."""
    return value


@overload(_as_key, typing_registry=extending.typing_registry)
def _as_key_overload(value, like):
    """Compile-time cast to uint32 (float32) or uint64 (float64)."""
    if _coord_dtype(like) == types.float32:

        def single(value, like):
            return uint32(value)

        return single

    def double(value, like):
        return uint64(value)

    return double


def _key_diff_bits(xor_keys):
    """Return the bit length of nonzero ``xor_keys`` (1..32 or 1..64)."""
    return 0


@overload(_key_diff_bits, typing_registry=extending.typing_registry)
def _key_diff_bits_overload(xor_keys):
    """Count significant differing bits using 32-bit or 64-bit CLZ."""
    if xor_keys == types.uint32:

        def single(xor_keys):
            return int32(int32(32) - cuda.clz(int32(xor_keys)))

        return single

    def double(xor_keys):
        return int32(int32(64) - cuda.clz(int64(xor_keys)))

    return double


def _shfl_xor_key(value, offset):
    """Warp butterfly shuffle for a uint32 or uint64 key."""
    return value


@overload(_shfl_xor_key, typing_registry=extending.typing_registry)
def _shfl_xor_key_overload(value, offset):
    """Single-instruction shuffle for uint32 keys, two-register shuffle for uint64."""
    if value == types.uint32:

        def single(value, offset):
            return uint32(cuda.shfl_xor_sync(0xFFFFFFFF, int32(value), offset))

        return single

    def double(value, offset):
        return uint64(cuda.shfl_xor_sync(0xFFFFFFFF, int64(value), offset))

    return double


@cuda.jit(device=True, inline=True)
def _segment_of(position, n, depth, level):
    """Return the index, within its level, of the node holding packed ``position``."""
    leaves = uint64(1) << uint64(depth)
    leaf = (uint64(position + 1) * leaves - uint64(1)) // uint64(n)
    return int64(leaf >> uint64(depth - level))


@cuda.jit(device=True, inline=True)
def _chunk_segments(state, level, depth, n):
    """Return this block's first position, first node and the next node's start."""
    first = int64(cuda.blockIdx.x) * CHUNK
    segment = _segment_of(first, n, depth, level)
    boundary = n
    if segment + 1 < (int64(1) << level):
        boundary = state[uint32(segment + 1), uint32(START)]
    return first, segment, boundary


# Level kernels ---------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _setup_node(lower, upper, split_axes, state, segment, node, level, depth, n):
    """Choose a node's axis and start its selection from its box's common prefix."""
    start = node_rows(node, level, depth, n)[0]
    left = node_rows(2 * node, level + 1, depth, n)[1] - start
    axis = widest_axis(lower, upper, node)
    split_axes[uint32(node)] = axis
    low_key = ordered_key(lower[uint32(axis), uint32(node)])
    high_key = ordered_key(upper[uint32(axis), uint32(node)])
    seg = uint32(segment)
    state[seg, uint32(START)] = start
    state[seg, uint32(LEFT)] = left
    state[seg, uint32(RANK)] = left
    state[seg, uint32(AXIS)] = axis
    state[seg, uint32(TIES)] = 0
    if low_key == high_key:
        # Every key is equal: ties split by index.
        state[seg, uint32(DONE)] = 1
        state[seg, uint32(PREFIX)] = int64(low_key)
        state[seg, uint32(LOW)] = 0
        state[seg, uint32(TIES)] = left
        return
    low = _key_diff_bits(low_key ^ high_key)
    kbits = _key_bits(lower)
    state[seg, uint32(DONE)] = 0
    state[seg, uint32(LOW)] = int64(low)
    state[seg, uint32(PREFIX)] = (
        int64(low_key >> _as_key(low, lower)) if low < kbits else int64(0)
    )


@cuda.jit(cache=True, lto=True)
def _setup_root(lower, upper, split_axes, state, depth, n):
    """Start the selection of the root."""
    if cuda.grid(1) == 0:
        _setup_node(lower, upper, split_axes, state, 0, 1, 0, depth, n)


@cuda.jit(device=True, inline=True)
def _pick(state, histogram, segment, kbits):
    """Find the digit holding a node's rank and narrow its prefix to it.

    Runs on a whole block of :data:`BINS` threads using a two-barrier
    warp-shuffle scan.
    """
    digit = uint32(cuda.threadIdx.x)
    warp = digit >> uint32(5)
    lane = cuda.laneid
    warp_sums = cuda.shared.array(BIN_WARPS, int64)
    count = int64(cuda.atomic.exch(histogram, (segment, int32(digit)), 0))
    inclusive = count
    below = cuda.shfl_up_sync(0xFFFFFFFF, inclusive, 1)
    inclusive = cuda.selp(lane >= 1, inclusive + below, inclusive)
    below = cuda.shfl_up_sync(0xFFFFFFFF, inclusive, 2)
    inclusive = cuda.selp(lane >= 2, inclusive + below, inclusive)
    below = cuda.shfl_up_sync(0xFFFFFFFF, inclusive, 4)
    inclusive = cuda.selp(lane >= 4, inclusive + below, inclusive)
    below = cuda.shfl_up_sync(0xFFFFFFFF, inclusive, 8)
    inclusive = cuda.selp(lane >= 8, inclusive + below, inclusive)
    below = cuda.shfl_up_sync(0xFFFFFFFF, inclusive, 16)
    inclusive = cuda.selp(lane >= 16, inclusive + below, inclusive)
    if lane == 31:
        warp_sums[warp] = inclusive
    cuda.syncthreads()
    if digit == uint32(0):
        for other in range(1, BIN_WARPS):
            warp_sums[uint32(other)] += warp_sums[uint32(other - 1)]
    cuda.syncthreads()
    if warp:
        inclusive += warp_sums[warp - uint32(1)]
    exclusive = inclusive - count
    seg = uint32(segment)
    rank = state[seg, uint32(RANK)]
    if count > 0 and exclusive <= rank < inclusive:
        low = state[seg, uint32(LOW)]
        width = min(int64(DIGIT_BITS), low)
        prefix = uint64(state[seg, uint32(PREFIX)]) if low < int64(kbits) else uint64(0)
        prefix = (prefix << uint64(width)) | uint64(digit)
        low -= width
        rank -= exclusive
        state[seg, uint32(PREFIX)] = int64(prefix)
        state[seg, uint32(LOW)] = low
        state[seg, uint32(RANK)] = rank
        if count == 1 or low == 0:
            state[seg, uint32(DONE)] = 1
            state[seg, uint32(TIES)] = rank
    cuda.syncthreads()


@cuda.jit(cache=True, lto=True)
def _histogram(points, state, histogram, arrivals, level, depth, n):
    """Count the next digit of every key that still matches its node's prefix.

    The last block to finish a node picks the node's digit.
    """
    first, segment, boundary = _chunk_segments(state, level, depth, n)
    stop = min(first + CHUNK, n)
    has1 = boundary < stop
    seg0 = uint32(segment)
    seg1 = uint32(segment + 1)
    done0 = state[seg0, uint32(DONE)]
    done1 = state[seg1, uint32(DONE)] if has1 else int64(1)
    if done0 and done1:
        return
    counts = cuda.shared.array((2, BINS), int32)
    last = cuda.shared.array(2, int32)
    thread = uint32(cuda.threadIdx.x)
    if not done0:
        counts[uint32(0), thread] = 0
    if not done1:
        counts[uint32(1), thread] = 0
    cuda.syncthreads()
    kbits = _key_bits(points)
    kone = _as_key(1, points)
    axis0 = uint32(state[seg0, uint32(AXIS)])
    low0 = int32(state[seg0, uint32(LOW)])
    prefix0 = _as_key(state[seg0, uint32(PREFIX)], points)
    width0 = min(int32(DIGIT_BITS), low0)
    mask0 = (kone << _as_key(width0, points)) - kone
    shift0 = _as_key(low0 - width0, points)
    low0_k = _as_key(low0, points)

    axis1 = uint32(state[seg1, uint32(AXIS)]) if not done1 else uint32(0)
    low1 = int32(state[seg1, uint32(LOW)]) if not done1 else int32(0)
    prefix1 = (
        _as_key(state[seg1, uint32(PREFIX)], points) if not done1 else _key_zero(points)
    )
    width1 = min(int32(DIGIT_BITS), low1)
    mask1 = (kone << _as_key(width1, points)) - kone
    shift1 = _as_key(low1 - width1, points)
    low1_k = _as_key(low1, points)

    for item in range(CHUNK_ITEMS):
        position = first + int64(item * CHUNK_THREADS) + int64(thread)
        if position < stop:
            if position < boundary:
                if not done0:
                    key = ordered_key(points[uint32(position), axis0])
                    if low0 >= kbits or (key >> low0_k) == prefix0:
                        digit = int32((key >> shift0) & mask0)
                        cuda.atomic.add(counts, (0, digit), 1)
            else:
                if not done1:
                    key = ordered_key(points[uint32(position), axis1])
                    if low1 >= kbits or (key >> low1_k) == prefix1:
                        digit = int32((key >> shift1) & mask1)
                        cuda.atomic.add(counts, (1, digit), 1)
    cuda.syncthreads()
    if not done0:
        count0 = counts[uint32(0), thread]
        if count0:
            cuda.atomic.add(histogram, (segment, int32(thread)), count0)
    if not done1:
        count1 = counts[uint32(1), thread]
        if count1:
            cuda.atomic.add(histogram, (segment + 1, int32(thread)), count1)
    cuda.experimental.inline_ptx("membar.gl;")  # __threadfence()
    cuda.syncthreads()
    if thread < uint32(2):
        node = segment + int64(thread)
        finished = int32(0)
        active = (not done0) if thread == uint32(0) else (not done1)
        if active and node < (int64(1) << level):
            start = state[uint32(node), uint32(START)]
            end = (
                state[uint32(node + 1), uint32(START)]
                if node + 1 < (int64(1) << level)
                else n
            )
            chunks = ((end - 1) >> CHUNK_SHIFT) - (start >> CHUNK_SHIFT) + 1
            if cuda.atomic.add(arrivals, node, 1) == chunks - 1:
                arrivals[uint32(node)] = 0
                finished = int32(1)
        last[thread] = finished
    cuda.syncthreads()
    for slot in range(2):
        if last[uint32(slot)]:
            cuda.experimental.inline_ptx("membar.gl;")  # __threadfence()
            _pick(state, histogram, segment + slot, kbits)


@cuda.jit(device=True, inline=True)
def _unpack_scan(packed):
    """Unpack chunk-local ``uint32`` ``(less << 16) | equal`` to ``int64``."""
    return (int64(packed >> uint32(16)) << int64(32)) | int64(packed & uint32(0xFFFF))


@cuda.jit(cache=True, lto=True)
def _classify(points, state, scanned, totals, level, depth, n):
    """Flag every key as below (``1 << 16``) or equal to (``1``) its node's prefix.

    Chunk-local prefix sums fit in ``uint32`` (at most :data:`CHUNK` = 1024 per
    16-bit lane), halving ``scanned`` VRAM and memory traffic; block totals are
    unpacked to ``int64`` ``(less << 32) | equal`` for the global scan.
    """
    s_flags = cuda.shared.array(CHUNK, int8)
    s_scan = cuda.shared.array(CHUNK, uint32)
    sums = cuda.shared.array(CHUNK_WARPS, uint32)
    first, segment, boundary = _chunk_segments(state, level, depth, n)
    stop = min(first + CHUNK, n)
    has1 = boundary < stop
    seg0 = uint32(segment)
    seg1 = uint32(segment + 1)
    axis0 = uint32(state[seg0, uint32(AXIS)])
    low0 = _as_key(state[seg0, uint32(LOW)], points)
    prefix0 = _as_key(state[seg0, uint32(PREFIX)], points)
    axis1 = uint32(state[seg1, uint32(AXIS)]) if has1 else axis0
    low1 = _as_key(state[seg1, uint32(LOW)], points) if has1 else low0
    prefix1 = _as_key(state[seg1, uint32(PREFIX)], points) if has1 else prefix0
    thread = uint32(cuda.threadIdx.x)
    warp = thread >> uint32(5)
    lane = cuda.laneid
    for item in range(CHUNK_ITEMS):
        idx = uint32(item * CHUNK_THREADS) + thread
        position = first + int64(idx)
        flag = int8(0)
        if position < stop:
            if position < boundary:
                top = ordered_key(points[uint32(position), axis0]) >> low0
                prefix = prefix0
            else:
                top = ordered_key(points[uint32(position), axis1]) >> low1
                prefix = prefix1
            if top < prefix:
                flag = int8(2)
            elif top == prefix:
                flag = int8(1)
        s_flags[idx] = flag
    cuda.syncthreads()
    local = cuda.local.array(CHUNK_ITEMS, uint32)
    running = uint32(0)
    base = thread * uint32(CHUNK_ITEMS)
    for item in range(CHUNK_ITEMS):
        flag = s_flags[base + uint32(item)]
        if flag == 2:
            running = uint32(running + uint32(1 << 16))
        elif flag == 1:
            running = uint32(running + uint32(1))
        local[uint32(item)] = running
    # Inclusive scan of the thread totals across the warp, then the warps.
    total = running
    below = uint32(cuda.shfl_up_sync(0xFFFFFFFF, total, 1))
    total = uint32(cuda.selp(lane >= 1, uint32(total + below), total))
    below = uint32(cuda.shfl_up_sync(0xFFFFFFFF, total, 2))
    total = uint32(cuda.selp(lane >= 2, uint32(total + below), total))
    below = uint32(cuda.shfl_up_sync(0xFFFFFFFF, total, 4))
    total = uint32(cuda.selp(lane >= 4, uint32(total + below), total))
    below = uint32(cuda.shfl_up_sync(0xFFFFFFFF, total, 8))
    total = uint32(cuda.selp(lane >= 8, uint32(total + below), total))
    below = uint32(cuda.shfl_up_sync(0xFFFFFFFF, total, 16))
    total = uint32(cuda.selp(lane >= 16, uint32(total + below), total))
    if lane == 31:
        sums[warp] = total
    cuda.syncthreads()
    if thread == uint32(0):
        for other in range(1, CHUNK_WARPS):
            sums[uint32(other)] = uint32(sums[uint32(other)] + sums[uint32(other - 1)])
        totals[uint32(cuda.blockIdx.x)] = _unpack_scan(sums[uint32(CHUNK_WARPS - 1)])
    cuda.syncthreads()
    before = uint32(
        uint32(total - running) + (sums[warp - uint32(1)] if warp else uint32(0))
    )
    for item in range(CHUNK_ITEMS):
        s_scan[base + uint32(item)] = uint32(local[uint32(item)] + before)
    cuda.syncthreads()
    for item in range(CHUNK_ITEMS):
        idx = uint32(item * CHUNK_THREADS) + thread
        position = first + int64(idx)
        if position < stop:
            scanned[uint32(position)] = s_scan[idx]


@cuda.jit(device=True, inline=True)
def _global_scan(scanned, totals, position):
    """Return the inclusive flag scan at ``position`` (zero before the start).

    Single-return structure avoids an MLIR return-slot alloca PHI in callers.
    """
    out = int64(0)
    if position >= 0:
        pos = uint32(position)
        chunk = pos >> uint32(CHUNK_SHIFT)
        out = _unpack_scan(scanned[pos])
        if chunk:
            out += totals[chunk - uint32(1)]
    return out


@cuda.jit(device=True, inline=True)
def _warp_extremes(low, high):
    """Return the warp-wide minimum of ``low`` and maximum of ``high``."""
    low = min(low, _shfl_xor_key(low, 16))
    high = max(high, _shfl_xor_key(high, 16))
    low = min(low, _shfl_xor_key(low, 8))
    high = max(high, _shfl_xor_key(high, 8))
    low = min(low, _shfl_xor_key(low, 4))
    high = max(high, _shfl_xor_key(high, 4))
    low = min(low, _shfl_xor_key(low, 2))
    high = max(high, _shfl_xor_key(high, 2))
    low = min(low, _shfl_xor_key(low, 1))
    high = max(high, _shfl_xor_key(high, 1))
    return low, high


@cache
def _scatter_kernel(dtype):
    """Return the level scatter kernel specialized for coordinate ``dtype``."""
    key_type = uint32 if np.dtype(dtype) == np.float32 else uint64

    @cuda.jit(cache=True, lto=True)
    def kernel(
        points,
        ids,
        out_points,
        out_ids,
        scanned,
        totals,
        state,
        split_values,
        partials,
        level,
        depth,
        n,
    ):
        """Move every point to its child and reduce child partial boxes in one pass."""
        lows = cuda.shared.array((4, CHUNK_WARPS), key_type)
        highs = cuda.shared.array((4, CHUNK_WARPS), key_type)
        thread = uint32(cuda.threadIdx.x)
        warp = thread >> uint32(5)
        lane = cuda.laneid
        chunk = uint32(cuda.blockIdx.x)
        first, segment, boundary = _chunk_segments(state, level, depth, n)
        stop = min(first + CHUNK, n)
        has1 = boundary < stop
        chunk_base = totals[chunk - uint32(1)] if chunk else int64(0)

        seg0 = uint32(segment)
        start0 = state[seg0, uint32(START)]
        ties0 = state[seg0, uint32(TIES)]
        left0 = state[seg0, uint32(LEFT)]
        axis0 = state[seg0, uint32(AXIS)]
        before_start0 = _global_scan(scanned, totals, start0 - 1)
        start1 = start0
        ties1 = ties0
        left1 = left0
        axis1 = axis0
        before_start1 = before_start0
        if has1:
            seg1 = uint32(segment + 1)
            start1 = state[seg1, uint32(START)]
            ties1 = state[seg1, uint32(TIES)]
            left1 = state[seg1, uint32(LEFT)]
            axis1 = state[seg1, uint32(AXIS)]
            before_start1 = _global_scan(scanned, totals, start1 - 1)

        dests = cuda.local.array(CHUNK_ITEMS, int32)
        dslots = cuda.local.array(CHUNK_ITEMS, int8)
        for item in range(CHUNK_ITEMS):
            position = first + int64(item * CHUNK_THREADS) + int64(thread)
            if position < stop:
                pos = uint32(position)
                in0 = position < boundary
                slot = cuda.selp(in0, int32(0), int32(1))
                start = cuda.selp(in0, start0, start1)
                ties = cuda.selp(in0, ties0, ties1)
                left = cuda.selp(in0, left0, left1)
                split_axis = cuda.selp(in0, axis0, axis1)
                base_before = cuda.selp(in0, before_start0, before_start1)
                local_inc = _unpack_scan(scanned[pos])
                prev_local = (
                    _unpack_scan(scanned[pos - uint32(1)])
                    if position > first
                    else int64(0)
                )
                own = local_inc - prev_local
                before = local_inc + chunk_base - own - base_before
                less_before = before >> 32
                equal_before = before & 0xFFFFFFFF
                placed_left = less_before + min(equal_before, ties)
                own_equal = own & 1
                go_left = (own >> 32) != 0 or (own_equal != 0 and equal_before < ties)
                left_dest = int32(start + placed_left)
                right_dest = int32(start + left + (position - start - placed_left))
                destination = cuda.selp(go_left, left_dest, right_dest)
                dslots[uint32(item)] = int8(
                    cuda.selp(go_left, int32(slot * 2), int32(slot * 2 + 1))
                )
                if (not go_left) and own_equal != 0 and equal_before == ties:
                    split_values[uint32((int64(1) << level) + segment + slot)] = points[
                        pos, uint32(split_axis)
                    ]
                dests[uint32(item)] = destination
                out_ids[uint32(destination)] = (
                    int32(position) if level == 0 else ids[pos]
                )

        limit_slots = uint32(4) if has1 else uint32(2)
        kmax = _key_max(points)
        kzero = _key_zero(points)
        for axis in range(points.shape[1]):
            ax = uint32(axis)
            low0, high0 = kmax, kzero
            low1, high1 = kmax, kzero
            low2, high2 = kmax, kzero
            low3, high3 = kmax, kzero
            for item in range(CHUNK_ITEMS):
                position = first + int64(item * CHUNK_THREADS) + int64(thread)
                if position < stop:
                    value = points[uint32(position), ax]
                    out_points[uint32(dests[uint32(item)]), ax] = value
                    key = ordered_key(value)
                    dslot = dslots[uint32(item)]
                else:
                    key = kzero
                    dslot = int8(-1)
                m0 = dslot == 0
                m1 = dslot == 1
                m2 = dslot == 2
                m3 = dslot == 3
                low0 = cuda.selp(m0, min(low0, key), low0)
                high0 = cuda.selp(m0, max(high0, key), high0)
                low1 = cuda.selp(m1, min(low1, key), low1)
                high1 = cuda.selp(m1, max(high1, key), high1)
                low2 = cuda.selp(m2, min(low2, key), low2)
                high2 = cuda.selp(m2, max(high2, key), high2)
                low3 = cuda.selp(m3, min(low3, key), low3)
                high3 = cuda.selp(m3, max(high3, key), high3)
            low0, high0 = _warp_extremes(low0, high0)
            low1, high1 = _warp_extremes(low1, high1)
            if lane == 0:
                lows[uint32(0), warp], highs[uint32(0), warp] = low0, high0
                lows[uint32(1), warp], highs[uint32(1), warp] = low1, high1
            if has1:
                low2, high2 = _warp_extremes(low2, high2)
                low3, high3 = _warp_extremes(low3, high3)
                if lane == 0:
                    lows[uint32(2), warp], highs[uint32(2), warp] = low2, high2
                    lows[uint32(3), warp], highs[uint32(3), warp] = low3, high3
            cuda.syncthreads()
            if thread < limit_slots:
                low, high = kmax, kzero
                for other in range(CHUNK_WARPS):
                    low = min(low, lows[thread, uint32(other)])
                    high = max(high, highs[thread, uint32(other)])
                partials[chunk, thread, ax, uint32(0)] = low
                partials[chunk, thread, ax, uint32(1)] = high
            cuda.syncthreads()

    return kernel


@cuda.jit(cache=True, lto=True)
def _finish_level(partials, lower, upper, split_axes, state, level, depth, n, setup):
    """Store the boxes of the nodes at ``level``, one block each.

    With ``setup`` the nodes' selection also starts. One warp reduces one
    axis over the parent node's chunks from the partial boxes written by
    :func:`_scatter_kernel`.
    """
    segment = int64(cuda.blockIdx.x)
    node = (int64(1) << level) + segment
    parent_node = node >> int64(1)
    side = uint32(segment & int64(1))
    warp = uint32(cuda.threadIdx.x) >> uint32(5)
    lane = uint32(cuda.laneid)
    warps = uint32(cuda.blockDim.x) >> uint32(5)
    p_start, p_stop = node_rows(parent_node, level - 1, depth, n)
    first_chunk = uint32(p_start >> CHUNK_SHIFT)
    end_chunk = uint32((p_stop - 1) >> CHUNK_SHIFT) + uint32(1)
    kmax = _key_max(lower)
    kzero = _key_zero(lower)
    dims = uint32(lower.shape[0])
    axis = warp
    while axis < dims:
        low, high = kmax, kzero
        chunk = first_chunk + lane
        while chunk < end_chunk:
            slot = uint32(0) if (int64(chunk) << CHUNK_SHIFT) >= p_start else uint32(1)
            child_slot = (slot << uint32(1)) | side
            low = min(low, partials[chunk, child_slot, axis, uint32(0)])
            high = max(high, partials[chunk, child_slot, axis, uint32(1)])
            chunk += uint32(32)
        low, high = _warp_extremes(low, high)
        if lane == uint32(0):
            lower[axis, uint32(node)] = key_value(low, lower)
            upper[axis, uint32(node)] = key_value(high, upper)
        axis += warps
    cuda.syncthreads()
    if setup and cuda.threadIdx.x == 0:
        _setup_node(lower, upper, split_axes, state, segment, node, level, depth, n)


@cuda.jit(cache=True, lto=True)
def _set_root_box(lower, upper, root_lower, root_upper):
    """Store the bounding box of all points as the root's box."""
    for axis in range(cuda.grid(1), lower.shape[0], cuda.gridsize(1)):
        lower[axis, 1] = root_lower[axis]
        upper[axis, 1] = root_upper[axis]


# Subtrees in one block -------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _node_boxes(
    points, lower, upper, positions, start, first_node, count, level, depth, n
):
    """Store the boxes of ``count`` nodes from ``first_node``, a warp per node and axis.

    The calling block must have a multiple of 32 threads.
    """
    warp = uint32(cuda.threadIdx.x) >> uint32(5)
    lane = uint32(cuda.laneid)
    warps = uint32(cuda.blockDim.x) >> uint32(5)
    dims = uint64(points.shape[1])
    total = uint64(count) * dims
    kmax = _key_max(lower)
    kzero = _key_zero(lower)
    item = uint64(warp)
    while item < total:
        q = item // dims
        axis = uint32(item - q * dims)
        node = first_node + int64(q)
        low_row, high_row = node_rows(node, level, depth, n)
        low, high = kmax, kzero
        row = uint32(low_row - start) + lane
        end_row = uint32(high_row - start)
        while row < end_row:
            key = ordered_key(points[uint32(start + int64(positions[row])), axis])
            low, high = min(low, key), max(high, key)
            row += uint32(32)
        low, high = _warp_extremes(low, high)
        if lane == uint32(0):
            lower[axis, uint32(node)] = key_value(low, lower)
            upper[axis, uint32(node)] = key_value(high, upper)
        item += uint64(warps)


@cuda.jit(device=True, inline=True)
def _setup_block_node(
    lower, upper, split_axes, state, sub, node, level, depth, n, start
):
    """Choose a node's axis and start its in-block selection, as :func:`_setup_node`."""
    axis = widest_axis(lower, upper, node)
    split_axes[uint32(node)] = axis
    low_row, high_row = node_rows(node, level, depth, n)
    left = node_rows(2 * node, level + 1, depth, n)[1] - low_row
    low_key = ordered_key(lower[uint32(axis), uint32(node)])
    high_key = ordered_key(upper[uint32(axis), uint32(node)])
    base = uint32(sub) * uint32(BLOCK_COLUMNS)
    state[base + uint32(B_FIRST)] = low_row - start
    state[base + uint32(B_LENGTH)] = high_row - low_row
    state[base + uint32(B_LEFT)] = left
    state[base + uint32(B_RANK)] = left
    state[base + uint32(B_AXIS)] = axis
    state[base + uint32(B_TIES)] = 0
    if low_key == high_key:
        state[base + uint32(B_DONE)] = 1
        state[base + uint32(B_PREFIX)] = int64(low_key)
        state[base + uint32(B_LOW)] = 0
        state[base + uint32(B_TIES)] = left
        return
    low = _key_diff_bits(low_key ^ high_key)
    kbits = _key_bits(lower)
    state[base + uint32(B_DONE)] = 0
    state[base + uint32(B_LOW)] = int64(low)
    state[base + uint32(B_PREFIX)] = (
        int64(low_key >> _as_key(low, lower)) if low < kbits else int64(0)
    )


@cuda.jit(device=True, inline=True)
def _block_pick(work, state, sub, kbits):
    """Narrow one node's prefix to the digit holding its rank (one thread)."""
    base = uint32(sub) * uint32(BLOCK_COLUMNS)
    low = int32(state[base + uint32(B_LOW)])
    width = min(int32(SUB_BITS), low)
    rank = int32(state[base + uint32(B_RANK)])
    below = int32(0)
    wbase = uint32(sub) * uint32(SUB_BINS)
    for digit in range(1 << width):
        count = work[wbase + uint32(digit)]
        if rank < below + count:
            prefix = (
                uint64(state[base + uint32(B_PREFIX)]) if low < kbits else uint64(0)
            )
            state[base + uint32(B_PREFIX)] = int64(
                (prefix << uint64(width)) | uint64(digit)
            )
            low = int32(low - width)
            rank = int32(rank - below)
            state[base + uint32(B_LOW)] = int64(low)
            state[base + uint32(B_RANK)] = int64(rank)
            if count == 1 or low == 0:
                state[base + uint32(B_DONE)] = 1
                state[base + uint32(B_TIES)] = int64(rank)
            return
        below = int32(below + count)


@cuda.jit(device=True, inline=True)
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
    has_ids,
):
    """Build the subtree of ``node`` with all threads of the calling block.

    Every level runs the same selection as the level kernels, in block
    memory: :data:`SUB_BITS`-bit digit counts narrow each node's median key,
    then warp ballots give a stable partition. Children keep the original
    index order, so the leaves come out sorted by index.

    The node's rows of ``points`` must be in original index order (when
    ``has_ids`` is False, the row is the index and ``ids`` is not read).
    Scratch for a node of ``p`` points:
    ``positions`` (int16 or int32, able to hold ``p``) of shape ``(2, >= p)``,
    ``work`` (int32) with at least ``max(p // 2, 1)`` entries (``>= p``
    remains accepted) and ``state`` (int64) with at least
    ``(p // 64) * BLOCK_COLUMNS`` entries. With ``top_box`` the node's own
    box is reduced first; otherwise it must already be stored. The block
    must have a multiple of 32 threads.
    """
    thread = uint32(cuda.threadIdx.x)
    threads = uint32(cuda.blockDim.x)
    warp = thread >> uint32(5)
    lane = uint32(cuda.laneid)
    warps = threads >> uint32(5)
    below_lane = (uint32(1) << lane) - uint32(1)
    lane_bit = uint32(1) << lane
    start, stop = node_rows(node, level, depth, n)
    size = uint32(stop - start)
    less_base = uint32(work.shape[0]) >> uint32(1)
    equal_base = less_base + (uint32(work.shape[0]) >> uint32(2))
    kbits = _key_bits(points)
    kone = _as_key(1, points)
    kzero = _key_zero(points)
    max_rounds = (kbits + int32(SUB_BITS) - int32(1)) // int32(SUB_BITS)

    item = thread
    while item < size:
        positions[uint32(0), item] = item
        item += threads
    cuda.syncthreads()
    if top_box:
        _node_boxes(
            points, lower, upper, positions[uint32(0)], start, node, 1, level, depth, n
        )
        cuda.syncthreads()

    source = uint32(0)
    for current in range(level, depth):
        shift = current - level
        first_node = node << shift
        count = uint32(1) << uint32(shift)
        rows = positions[source]
        moved = positions[uint32(1) - source]
        sub = thread
        while sub < count:
            _setup_block_node(
                lower,
                upper,
                split_axes,
                state,
                sub,
                first_node + int64(sub),
                current,
                depth,
                n,
                start,
            )
            sub += threads
        cuda.syncthreads()

        # Power-of-two chunks per node turn inner-loop div/rem into shift/mask.
        max_len = (size + count - uint32(1)) >> uint32(shift)
        raw_chunks = (max_len + uint32(31)) >> uint32(5)
        cshift = uint32(0)
        if raw_chunks > uint32(1):
            cshift = uint32(32) - uint32(cuda.clz(int32(raw_chunks - uint32(1))))
        chunks = uint32(1) << cshift
        cmask = chunks - uint32(1)
        items = count << cshift
        total_bins = count << uint32(SUB_BITS)

        # Select: narrow every node's prefix until each is decided.
        for _ in range(max_rounds):
            bin_idx = thread
            while bin_idx < total_bins:
                work[bin_idx] = 0
                bin_idx += threads
            cuda.syncthreads()
            it = warp
            while it < items:
                s = it >> cshift
                base = s * uint32(BLOCK_COLUMNS)
                if not state[base + uint32(B_DONE)]:
                    first_r = uint32(state[base + uint32(B_FIRST)])
                    row = first_r + ((it & cmask) << uint32(5)) + lane
                    if row < first_r + uint32(state[base + uint32(B_LENGTH)]):
                        key = ordered_key(
                            points[
                                uint32(start + int64(rows[row])),
                                uint32(state[base + uint32(B_AXIS)]),
                            ]
                        )
                        low = int32(state[base + uint32(B_LOW)])
                        low_k = _as_key(low, points)
                        if low >= kbits or (key >> low_k) == _as_key(
                            state[base + uint32(B_PREFIX)], points
                        ):
                            width = min(int32(SUB_BITS), low)
                            mask = (kone << _as_key(width, points)) - kone
                            digit = uint32((key >> _as_key(low - width, points)) & mask)
                            cuda.atomic.add(
                                work, int32((s << uint32(SUB_BITS)) | digit), 1
                            )
                it += warps
            cuda.syncthreads()
            undecided = int32(0)
            s = thread
            while s < count:
                base = s * uint32(BLOCK_COLUMNS)
                if not state[base + uint32(B_DONE)]:
                    _block_pick(work, state, s, kbits)
                    if not state[base + uint32(B_DONE)]:
                        undecided = int32(1)
                s += threads
            # One barrier publishes the picks and gives every thread the same
            # answer on whether another round is needed.
            if not cuda.syncthreads_or(undecided):
                break

        # Partition: count the keys below and equal to the prefix per chunk,
        # caching both warp masks in the free front half of ``work`` when it fits.
        cache_masks = (items << uint32(1)) <= less_base
        it = warp
        while it < items:
            s = it >> cshift
            base = s * uint32(BLOCK_COLUMNS)
            first_r = uint32(state[base + uint32(B_FIRST)])
            row = first_r + ((it & cmask) << uint32(5)) + lane
            valid = row < first_r + uint32(state[base + uint32(B_LENGTH)])
            top = kzero
            if valid:
                key = ordered_key(
                    points[
                        uint32(start + int64(rows[row])),
                        uint32(state[base + uint32(B_AXIS)]),
                    ]
                )
                top = key >> _as_key(state[base + uint32(B_LOW)], points)
            prefix = _as_key(state[base + uint32(B_PREFIX)], points)
            less_mask = uint32(cuda.ballot_sync(0xFFFFFFFF, valid and top < prefix))
            equal_mask = uint32(cuda.ballot_sync(0xFFFFFFFF, valid and top == prefix))
            if lane == uint32(0):
                work[less_base + it] = cuda.popc(less_mask)
                work[equal_base + it] = cuda.popc(equal_mask)
                if cache_masks:
                    work[it] = int32(less_mask)
                    work[items + it] = int32(equal_mask)
            it += warps
        cuda.syncthreads()
        s = thread
        while s < count:
            less_total, equal_total = int32(0), int32(0)
            start_it = s << cshift
            for chunk_it in range(start_it, start_it + chunks):
                u_it = uint32(chunk_it)
                less_c, equal_c = work[less_base + u_it], work[equal_base + u_it]
                work[less_base + u_it] = less_total
                work[equal_base + u_it] = equal_total
                less_total = int32(less_total + less_c)
                equal_total = int32(equal_total + equal_c)
            s += threads
        cuda.syncthreads()
        it = warp
        while it < items:
            s = it >> cshift
            base = s * uint32(BLOCK_COLUMNS)
            first_r = uint32(state[base + uint32(B_FIRST)])
            row = first_r + ((it & cmask) << uint32(5)) + lane
            valid = row < first_r + uint32(state[base + uint32(B_LENGTH)])
            if cache_masks:
                less_mask = uint32(work[it])
                equal_mask = uint32(work[items + it])
                is_less = (less_mask & lane_bit) != uint32(0)
                is_equal = (equal_mask & lane_bit) != uint32(0)
            else:
                top = kzero
                if valid:
                    key = ordered_key(
                        points[
                            uint32(start + int64(rows[row])),
                            uint32(state[base + uint32(B_AXIS)]),
                        ]
                    )
                    top = key >> _as_key(state[base + uint32(B_LOW)], points)
                prefix = _as_key(state[base + uint32(B_PREFIX)], points)
                is_less = valid and top < prefix
                is_equal = valid and top == prefix
                less_mask = uint32(cuda.ballot_sync(0xFFFFFFFF, is_less))
                equal_mask = uint32(cuda.ballot_sync(0xFFFFFFFF, is_equal))
            if valid:
                ties = uint32(state[base + uint32(B_TIES)])
                less_before = uint32(work[less_base + it]) + uint32(
                    cuda.popc(less_mask & below_lane)
                )
                equal_before = uint32(work[equal_base + it]) + uint32(
                    cuda.popc(equal_mask & below_lane)
                )
                placed_left = less_before + min(equal_before, ties)
                if is_less or (is_equal and equal_before < ties):
                    destination = first_r + placed_left
                else:
                    destination = (
                        first_r
                        + uint32(state[base + uint32(B_LEFT)])
                        + (row - first_r - placed_left)
                    )
                    if is_equal and equal_before == ties:
                        axis = uint32(state[base + uint32(B_AXIS)])
                        split_values[uint32(first_node + int64(s))] = points[
                            uint32(start + int64(rows[row])), axis
                        ]
                moved[destination] = rows[row]
            it += warps
        cuda.syncthreads()
        source = uint32(1) - source
        _node_boxes(
            points,
            lower,
            upper,
            positions[source],
            start,
            2 * first_node,
            int64(count << uint32(1)),
            current + 1,
            depth,
            n,
        )
        cuda.syncthreads()

    rows = positions[source]
    it = thread
    while it < size:
        src_row = uint32(start + int64(rows[it]))
        dst_row = uint32(start + int64(it))
        for axis in range(points.shape[1]):
            ax = uint32(axis)
            out_points[dst_row, ax] = points[src_row, ax]
        out_ids[dst_row] = ids[src_row] if has_ids else int32(src_row)
        it += threads


@cuda.jit(cache=True, lto=True)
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
    work = cuda.shared.array(BLOCK_WORK, int32)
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
        (int64(1) << level) + int64(cuda.blockIdx.x),
        level,
        depth,
        points.shape[0],
        positions,
        work,
        state,
        False,
        True,
    )


@cuda.jit(cache=True, lto=True)
def _build_small(points, out_points, out_ids, lower, upper, split_axes, split_values):
    """Build a tree of at most :data:`BLOCK_LIMIT` points in one block."""
    positions = cuda.shared.array((2, BLOCK_LIMIT), int16)
    work = cuda.shared.array(BLOCK_WORK, int32)
    state = cuda.shared.array(BLOCK_STATE, int64)
    n = points.shape[0]
    build_subtree(
        points,
        out_ids,
        out_points,
        out_ids,
        lower,
        upper,
        split_axes,
        split_values,
        int64(1),
        0,
        leaf_depth(n),
        n,
        positions,
        work,
        state,
        False,
        False,
    )


# Buckets inside a leaf -------------------------------------------------------------

SLOT_SENTINEL = 127
"""Position of an empty slot; it sorts after every real point of a leaf."""


@cuda.jit(device=True, inline=True)
def _exchange_slot(key, position, other_key, other_position, keep_smaller):
    """Return the smaller or larger of two ``(key, position)`` slots."""
    smaller = other_key < key or (other_key == key and other_position < position)
    take_other = smaller == keep_smaller
    return (
        cuda.selp(take_other, other_key, key),
        cuda.selp(take_other, other_position, position),
    )


@cuda.jit(device=True, inline=True)
def _shuffle_slot(key, position, offset):
    """Return the slot ``offset`` lanes away (xor)."""
    other_key = _shfl_xor_key(key, offset)
    return other_key, cuda.shfl_xor_sync(0xFFFFFFFF, position, offset)


@cuda.jit(device=True, inline=True)
def _slot_stage(keys0, positions0, keys1, positions1, lane, width, size, stride):
    """Run one compare-exchange step of ``_sort_slots`` for active ``size <= width``."""
    lower = (lane & stride) == 0
    up0 = size == width or (lane & size) == 0
    up1 = size == width or ((32 + lane) & size) == 0
    other_key, other_position = _shuffle_slot(keys0, positions0, stride)
    k0, p0 = _exchange_slot(keys0, positions0, other_key, other_position, lower == up0)
    other_key, other_position = _shuffle_slot(keys1, positions1, stride)
    k1, p1 = _exchange_slot(keys1, positions1, other_key, other_position, lower == up1)
    return k0, p0, k1, p1


@cuda.jit(device=True, inline=True)
def _sort_slots(keys0, positions0, keys1, positions1, lane, width):
    """Sort every aligned block of ``width`` (2 to 64) slots by ``(key, position)``.

    Slot ``lane`` lives in the first pair of registers and slot ``32 + lane``
    in the second. ``width`` is warp-uniform, so stages beyond it are skipped.
    """
    if width >= 2:
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 2, 1
        )
    if width >= 4:
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 4, 2
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 4, 1
        )
    if width >= 8:
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 8, 4
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 8, 2
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 8, 1
        )
    if width >= 16:
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 16, 8
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 16, 4
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 16, 2
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 16, 1
        )
    if width >= 32:
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 32, 16
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 32, 8
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 32, 4
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 32, 2
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 32, 1
        )
    if width >= 64:
        swap = keys1 < keys0 or (keys1 == keys0 and positions1 < positions0)
        new_k0 = cuda.selp(swap, keys1, keys0)
        new_k1 = cuda.selp(swap, keys0, keys1)
        new_p0 = cuda.selp(swap, positions1, positions0)
        new_p1 = cuda.selp(swap, positions0, positions1)
        keys0, keys1, positions0, positions1 = new_k0, new_k1, new_p0, new_p1
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 64, 16
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 64, 8
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 64, 4
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 64, 2
        )
        keys0, positions0, keys1, positions1 = _slot_stage(
            keys0, positions0, keys1, positions1, lane, width, 64, 1
        )
    return keys0, positions0, keys1, positions1


@cuda.jit(device=True, inline=True)
def _block_extremes(low0, high0, low1, high1, width):
    """Reduce slot keys over every aligned warp-uniform block of ``width`` slots."""
    if width == 64:
        low0 = min(low0, low1)
        low1 = low0
        high0 = max(high0, high1)
        high1 = high0
    if width >= 32:
        low0 = min(low0, _shfl_xor_key(low0, 16))
        high0 = max(high0, _shfl_xor_key(high0, 16))
        low1 = min(low1, _shfl_xor_key(low1, 16))
        high1 = max(high1, _shfl_xor_key(high1, 16))
    if width >= 16:
        low0 = min(low0, _shfl_xor_key(low0, 8))
        high0 = max(high0, _shfl_xor_key(high0, 8))
        low1 = min(low1, _shfl_xor_key(low1, 8))
        high1 = max(high1, _shfl_xor_key(high1, 8))
    if width >= 8:
        low0 = min(low0, _shfl_xor_key(low0, 4))
        high0 = max(high0, _shfl_xor_key(high0, 4))
        low1 = min(low1, _shfl_xor_key(low1, 4))
        high1 = max(high1, _shfl_xor_key(high1, 4))
    if width >= 4:
        low0 = min(low0, _shfl_xor_key(low0, 2))
        high0 = max(high0, _shfl_xor_key(high0, 2))
        low1 = min(low1, _shfl_xor_key(low1, 2))
        high1 = max(high1, _shfl_xor_key(high1, 2))
    if width >= 2:
        low0 = min(low0, _shfl_xor_key(low0, 1))
        high0 = max(high0, _shfl_xor_key(high0, 1))
        low1 = min(low1, _shfl_xor_key(low1, 1))
        high1 = max(high1, _shfl_xor_key(high1, 1))
    return low0, high0, low1, high1


@cuda.jit(device=True, inline=True)
def _pull_position(positions0, positions1, source):
    """Return the slot position ``source`` (any lane, either register), or sentinel."""
    lane = int32(source & int32(31))
    position0 = cuda.shfl_sync(0xFFFFFFFF, positions0, lane)
    position1 = cuda.shfl_sync(0xFFFFFFFF, positions1, lane)
    picked = cuda.selp(source < int32(32), position0, position1)
    return cuda.selp(source < int32(0), int32(SLOT_SENTINEL), picked)


@cuda.jit(device=True, inline=True)
def _slot_key(points, start, position, axis):
    """Return the key of a slot's point on ``axis`` (the largest for empty slots)."""
    if position == SLOT_SENTINEL:
        return _key_max(points)
    return ordered_key(points[uint32(start + int64(position)), uint32(axis)])


@cuda.jit(device=True, inline=True)
def _finish_bucket(points, ids, split_axes, split_values, leaf, depth, fine_depth, n):
    """Split one leaf into its buckets with one warp, in registers.

    The leaf's rows must be in original index order. Each level applies the
    tree's rule (widest extent, ``(coordinate, index)`` order): the warp
    reduces the extents of every node, sorts the slots of every node by the
    chosen axis, records the plane and moves the right child to the upper
    half of the node's slots. The rows are then permuted in place into
    bucket order, by index within each bucket.
    """
    lane = int32(cuda.laneid)
    levels = fine_depth - depth
    if levels <= 0:
        return
    start, stop = node_rows(leaf, depth, fine_depth, n)
    size = int32(stop - start)
    slot1 = int32(lane + int32(32))
    positions0 = lane if lane < size else int32(SLOT_SENTINEL)
    positions1 = slot1 if slot1 < size else int32(SLOT_SENTINEL)
    kzero = _key_zero(points)
    for step in range(levels):
        wshift = int32(6 - step)
        width = int32(int32(1) << wshift)
        wmask = int32(width - int32(1))
        level = depth + step
        node0 = (leaf << step) + int64(lane >> wshift)
        node1 = (leaf << step) + int64(slot1 >> wshift)
        axis0, axis1 = int32(0), int32(0)
        extent0, extent1 = float64(-1.0), float64(-1.0)
        for axis in range(points.shape[1]):
            ax = int32(axis)
            key0 = _slot_key(points, start, positions0, ax)
            key1 = _slot_key(points, start, positions1, ax)
            low0, high0, low1, high1 = _block_extremes(
                key0,
                kzero if positions0 == SLOT_SENTINEL else key0,
                key1,
                kzero if positions1 == SLOT_SENTINEL else key1,
                width,
            )
            spread0 = float64(key_value(high0, points)) - float64(
                key_value(low0, points)
            )
            spread1 = float64(key_value(high1, points)) - float64(
                key_value(low1, points)
            )
            better0 = spread0 > extent0
            axis0 = cuda.selp(better0, ax, axis0)
            extent0 = cuda.selp(better0, spread0, extent0)
            better1 = spread1 > extent1
            axis1 = cuda.selp(better1, ax, axis1)
            extent1 = cuda.selp(better1, spread1, extent1)
        keys0 = _slot_key(points, start, positions0, axis0)
        keys1 = _slot_key(points, start, positions1, axis1)
        keys0, positions0, keys1, positions1 = _sort_slots(
            keys0, positions0, keys1, positions1, lane, width
        )
        # The first slot of each right child gives its node's plane.
        low_row0, high_row0 = node_rows(node0, level, fine_depth, n)
        low_row1, high_row1 = node_rows(node1, level, fine_depth, n)
        left0 = int32(node_rows(2 * node0, level + 1, fine_depth, n)[1] - low_row0)
        left1 = int32(node_rows(2 * node1, level + 1, fine_depth, n)[1] - low_row1)
        size0 = int32(high_row0 - low_row0)
        size1 = int32(high_row1 - low_row1)
        local0 = int32(lane & wmask)
        local1 = int32(slot1 & wmask)
        if local0 == left0:
            split_axes[uint32(node0)] = axis0
            split_values[uint32(node0)] = points[
                uint32(start + int64(positions0)), uint32(axis0)
            ]
        if local1 == left1:
            split_axes[uint32(node1)] = axis1
            split_values[uint32(node1)] = points[
                uint32(start + int64(positions1)), uint32(axis1)
            ]
        # Move every right child to the upper half of its node's slots.
        half = int32(width >> int32(1))
        right_src0 = int32(lane - local0 + left0 + local0 - half)
        source0 = cuda.selp(
            local0 < half,
            cuda.selp(local0 < left0, lane, int32(-1)),
            cuda.selp(local0 - half < size0 - left0, right_src0, int32(-1)),
        )
        right_src1 = int32(slot1 - local1 + left1 + local1 - half)
        source1 = cuda.selp(
            local1 < half,
            cuda.selp(local1 < left1, slot1, int32(-1)),
            cuda.selp(local1 - half < size1 - left1, right_src1, int32(-1)),
        )
        new_p0 = _pull_position(positions0, positions1, source0)
        new_p1 = _pull_position(positions0, positions1, source1)
        positions0, positions1 = new_p0, new_p1

    # Order every bucket by original index (fits in uint32), then permute the rows.
    wshift = int32(6 - levels)
    width = int32(int32(1) << wshift)
    wmask = int32(width - int32(1))
    _, positions0, _, positions1 = _sort_slots(
        uint32(positions0), positions0, uint32(positions1), positions1, lane, width
    )
    bucket0 = (leaf << levels) + int64(lane >> wshift)
    bucket1 = (leaf << levels) + int64(slot1 >> wshift)
    target0 = uint32(
        node_rows(bucket0, fine_depth, fine_depth, n)[0] + int64(lane & wmask)
    )
    target1 = uint32(
        node_rows(bucket1, fine_depth, fine_depth, n)[0] + int64(slot1 & wmask)
    )
    p0_safe = uint32(
        start
        + int64(cuda.selp(positions0 == int32(SLOT_SENTINEL), int32(0), positions0))
    )
    p1_safe = uint32(
        start
        + int64(cuda.selp(positions1 == int32(SLOT_SENTINEL), int32(0), positions1))
    )
    for axis in range(points.shape[1]):
        ax = uint32(axis)
        value0 = points[p0_safe, ax]
        value1 = points[p1_safe, ax]
        cuda.syncwarp(0xFFFFFFFF)
        if positions0 != SLOT_SENTINEL:
            points[target0, ax] = value0
        if positions1 != SLOT_SENTINEL:
            points[target1, ax] = value1
        cuda.syncwarp(0xFFFFFFFF)
    index0 = ids[p0_safe]
    index1 = ids[p1_safe]
    cuda.syncwarp(0xFFFFFFFF)
    if positions0 != SLOT_SENTINEL:
        ids[target0] = index0
    if positions1 != SLOT_SENTINEL:
        ids[target1] = index1
    cuda.syncwarp(0xFFFFFFFF)


@cuda.jit(cache=True, lto=True)
def _finish_buckets(points, ids, split_axes, split_values, depth, fine_depth):
    """Split every leaf into buckets, one warp per leaf."""
    leaf = (
        int64(cuda.blockIdx.x) * int64(cuda.blockDim.x) + int64(cuda.threadIdx.x)
    ) >> int64(5)
    if leaf < (int64(1) << depth):
        _finish_bucket(
            points,
            ids,
            split_axes,
            split_values,
            (int64(1) << depth) + leaf,
            depth,
            fine_depth,
            points.shape[0],
        )


# Device API ------------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def build_block(points, view):
    """Build a tree of up to 1,024 points with all threads of the calling block.

    Every thread of the block must call this function with the same arrays,
    and the block must have a multiple of 32 threads.

    Parameters
    ----------
    points : array, shape (n, m)
        Input finite coordinates, with ``n <= 1024``. Not modified.
    view : gputree.cuda.DeviceView
        Output arrays for ``n`` points; see :class:`gputree.cuda.DeviceView`.
        ``view.points`` must not overlap ``points``. In a kernel, make the view
        with ``DeviceView.for_dimensions(m)``, ``m`` being the number of
        coordinates, so that its type carries the dimension.

    Returns
    -------
    gputree.cuda.DeviceView
        ``view``, ready for the search functions: ``nearest``, ``nearest_k``,
        ``radius_count`` and ``radius_next`` compile for the dimension of its
        type.

    Notes
    -----
    ``n <= 1024`` and finiteness of ``points`` are not checked at run time on
    the device; pass only finite coordinates and use :func:`build_block_into`
    for larger blocks.
    """
    positions = cuda.shared.array((2, SMALL_LIMIT), int16)
    work = cuda.shared.array(SMALL_WORK, int32)
    state = cuda.shared.array(SMALL_STATE, int64)
    return build_block_into(points, view, positions, work, state)


@cuda.jit(device=True)
def build_block_into(points, view, positions, work, state):
    """Build a tree of any size with all threads of the calling block.

    Same as :func:`build_block`, with caller-owned scratch private to the
    calling block.

    Parameters
    ----------
    points : array, shape (n, m)
        Input finite coordinates. Not modified.
    view : gputree.cuda.DeviceView
        Output arrays for ``n`` points; ``view.points`` must not overlap
        ``points``.
    positions : int32 array, shape (2, >= n)
        Scratch buffer for row ping-pong indices.
    work : int32 array, shape (>= n,)
        Scratch buffer for partition flags and scans.
    state : int64 array, shape (>= n // 4 + 16,)
        Scratch buffer for per-node selection state.

    Returns
    -------
    gputree.cuda.DeviceView
        ``view``, ready for the search functions.
    """
    n = points.shape[0]
    depth = leaf_depth(n)
    build_subtree(
        points,
        view.indices,
        view.points,
        view.indices,
        view.lower,
        view.upper,
        view.split_axes,
        view.split_values,
        int64(1),
        0,
        depth,
        n,
        positions,
        work,
        state,
        n > 0,
        False,
    )
    cuda.syncthreads()
    fine_depth = bucket_depth(n)
    leaves = uint32(1) << uint32(depth)
    warps = uint32(cuda.blockDim.x) >> uint32(5)
    leaf = uint32(cuda.threadIdx.x) >> uint32(5)
    while leaf < leaves:
        _finish_bucket(
            view.points,
            view.indices,
            view.split_axes,
            view.split_values,
            (int64(1) << depth) + int64(leaf),
            depth,
            fine_depth,
            n,
        )
        leaf += warps
    cuda.syncthreads()
    return view


# Host entry points -----------------------------------------------------------------


BBOX_SHARED_AXES = 64
"""Largest dimension that reduces its bounding box in shared memory per block."""


@cache
def _bounding_box_kernel(dtype):
    """Return the bounding-box and finiteness kernel for coordinate ``dtype``."""
    element = from_dtype(dtype)

    @cuda.jit(cache=True, lto=True)
    def kernel(flat, dimensions, lower, upper, nonfinite):
        """Reduce a C-ordered ``(n, dimensions)`` array read as flat memory.

        The grid stride is a multiple of ``dimensions``, so every thread always
        reads the same column and memory accesses stay coalesced. Up to
        :data:`BBOX_SHARED_AXES` dimensions reduce per block in shared memory
        first, cutting global atomic contention by the block size.
        """
        s_low = cuda.shared.array(BBOX_SHARED_AXES, element)
        s_high = cuda.shared.array(BBOX_SHARED_AXES, element)
        pos_inf = element(inf)
        neg_inf = element(-inf)
        tid = cuda.threadIdx.x
        use_shared = dimensions <= BBOX_SHARED_AXES
        if use_shared and tid < dimensions:
            s_low[tid] = pos_inf
            s_high[tid] = neg_inf
        if use_shared:
            cuda.syncthreads()
        thread = int64(cuda.grid(1))
        stride = (int64(cuda.gridsize(1)) // dimensions) * dimensions
        if thread < stride:
            low = pos_inf
            high = neg_inf
            finite = True
            for position in range(thread, flat.shape[0], stride):
                value = flat[position]
                finite = finite and abs(value) < pos_inf
                low = min(low, value)
                high = max(high, value)
            column = thread % dimensions
            if use_shared:
                cuda.atomic.min(s_low, column, low)
                cuda.atomic.max(s_high, column, high)
            else:
                cuda.atomic.min(lower, column, low)
                cuda.atomic.max(upper, column, high)
            if not finite:
                nonfinite[0] = 1
        if use_shared:
            cuda.syncthreads()
            if tid < dimensions:
                cuda.atomic.min(lower, tid, s_low[tid])
                cuda.atomic.max(upper, tid, s_high[tid])

    return kernel


def bounding_box(points, stream, *, return_host_bounds=False):
    """Return the device bounding box of device points and whether all are finite.

    Returns
    -------
    lower, upper : numba device array or None, shape (m,)
        Per-axis bounds on the device, or ``(None, None)`` for empty input.
    finite : bool
    host_bounds : tuple of (ndarray, ndarray) or None
        Only returned when ``return_host_bounds=True``; fetched in the same
        single stream synchronization as ``nonfinite``.
    """
    n, dimensions = points.shape
    if not n:
        if return_host_bounds:
            return None, None, True, None
        return None, None, True
    lower = full(dimensions, np.inf, points.dtype, stream=stream)
    upper = full(dimensions, -np.inf, points.dtype, stream=stream)
    nonfinite = zeros(1, np.int32, stream=stream)
    threads = min(points.size, max(2**16, dimensions))
    blocks = (threads + 255) // 256
    launch_kernel(
        _bounding_box_kernel(points.dtype),
        blocks,
        256,
        stream,
        *as_numba(points.reshape(-1)),
        int(dimensions),
        *as_numba(lower, upper, nonfinite),
    )
    host_bounds = None
    if return_host_bounds:
        host_lo = np.empty(dimensions, dtype=points.dtype)
        host_hi = np.empty(dimensions, dtype=points.dtype)
        to_host(lower, stream, out=host_lo, sync=False)
        to_host(upper, stream, out=host_hi, sync=False)
        host_bounds = (host_lo, host_hi)
    finite = not int(last_item(nonfinite, stream))
    close_on_stream(stream, nonfinite)
    if return_host_bounds:
        return lower, upper, finite, host_bounds
    return lower, upper, finite


def _blocks(count, threads):
    """Return the number of blocks of ``threads`` covering ``count`` items."""
    return max(1, (count + threads - 1) // threads)


def _top_levels(n, depth):
    """Return the number of levels split by the level kernels before block builds."""
    top = 0
    while top < depth and -(-n >> top) > BLOCK_LIMIT:
        top += 1
    return top


def _split_levels(source, top, depth, arrays, stream, *, consume_source=False):
    """Split the levels above ``top`` with the level kernels.

    Returns the points and ids of the last level, ordered by node, and the
    free id buffer for the block builds. When ``consume_source`` is True,
    ``source`` is closed asynchronously right after level 0 before allocating
    the second ping-pong buffer, cutting peak build VRAM by one full dataset.
    """
    n = source.shape[0]
    lower, upper, split_axes, split_values = arrays
    rounds = 64 // DIGIT_BITS if source.dtype == np.float64 else 32 // DIGIT_BITS
    key_dtype = np.uint32 if source.dtype == np.float32 else np.uint64
    scatter = _scatter_kernel(source.dtype)
    widest = 1 << (top - 1)
    chunks = _blocks(n, CHUNK)
    state = empty((widest, STATE_COLUMNS), np.int64, stream=stream)
    histogram = zeros((widest, BINS), np.int32, stream=stream)
    arrivals = zeros(widest, np.int32, stream=stream)
    scanned = empty(n, np.uint32, stream=stream)
    totals = empty(chunks, np.int64, stream=stream)
    partials = empty((chunks, 4, source.shape[1], 2), key_dtype, stream=stream)
    buffers = [empty(source.shape, source.dtype, "F", stream=stream)]
    id_buffers = [empty(n, np.int32, stream=stream)]
    dummy_ids = empty(1, np.int32, stream=stream)
    points, ids = source, dummy_ids
    launch_kernel(
        _setup_root, 1, 32, stream, *as_numba(lower, upper, split_axes, state), depth, n
    )
    for level in range(top):
        if level == 1:
            buffers.append(empty(source.shape, source.dtype, "F", stream=stream))
            id_buffers.append(empty(n, np.int32, stream=stream))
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
            scatter,
            chunks,
            CHUNK_THREADS,
            stream,
            *as_numba(
                points,
                ids,
                out_points,
                out_ids,
                scanned,
                totals,
                state,
                split_values,
                partials,
            ),
            level,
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
        if level == 0:
            close_on_stream(stream, dummy_ids)
            if consume_source:
                close_on_stream(stream, source)
        points, ids = out_points, out_ids
    dead_points = buffers[top % 2] if top >= 2 else None
    close_on_stream(
        stream, state, histogram, arrivals, scanned, totals, partials, dead_points
    )
    free_ids = (
        id_buffers[top % 2]
        if len(id_buffers) >= 2
        else empty(n, np.int32, stream=stream)
    )
    return points, ids, free_ids


def build_tree(source, root_lower, root_upper, stream, *, consume_source=False):
    """Build the box tree of device points.

    Parameters
    ----------
    source : numba device array, shape (n, m)
        Finite float32 coordinates. Not modified.
    root_lower, root_upper : numba device array or None, shape (m,)
        Device bounding box of ``source`` (None when ``n == 0``).
    stream : cuda.core.Stream
        Stream for all work.
    consume_source : bool, default=False
        If True, ``source`` is an internal upload owned by the builder and may
        be asynchronously freed on ``stream`` as soon as level 0 finishes.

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
    if n:
        launch_kernel(
            _set_root_box,
            _blocks(dimensions, 32),
            32,
            stream,
            *as_numba(lower, upper, root_lower, root_upper),
        )
        release_after(stream, root_lower, root_upper)
    arrays = (lower, upper, split_axes, split_values)
    top = _top_levels(n, depth)
    if top:
        points, ids, out_ids = _split_levels(
            source, top, depth, arrays, stream, consume_source=consume_source
        )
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
        close_on_stream(stream, points, ids)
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
        if consume_source:
            close_on_stream(stream, source)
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
    return make_box_tree(out_points, out_ids, lower, upper, split_axes, split_values)


def make_box_tree(points, ids, lower, upper, split_axes, split_values):
    """Return the :class:`BoxTree` of device arrays, with its kernel views."""
    views = as_numba(points, ids, lower, upper, split_axes, split_values)
    arrays = LaunchArrays(*views)
    return BoxTree(
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        views,
        arrays,
    )


def device_view(tree):
    """Return the :class:`DeviceView` of a :class:`BoxTree`."""
    return DeviceView(*tree.views)


__all__ = [
    "bounding_box",
    "build_block",
    "build_block_into",
    "build_tree",
    "device_view",
    "make_box_tree",
]
