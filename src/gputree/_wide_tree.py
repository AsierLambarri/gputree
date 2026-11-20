"""Warp-parallel pruning and exact refinement on a wide source tree."""

from functools import lru_cache
from math import inf

import cupy as cp
from numba import cuda, float32, float64, int32, int64, uint32

from ._radius_tiles import _stream, _views
from ._tiled import _warp_min
from ._warp import MASK, MISSING, _insert_warp, _merge_bitonic, _merge_split, _sort_warp
from ._wide_layout import build as build_layout
from .device import _distance


@lru_cache(maxsize=None)
def _merge_run(k):
    @cuda.jit(device=True, inline=True)
    def merge(first, first_id, second, second_id, distance, original, lane):
        if k == 1:
            best, best_id = _warp_min(distance, -1 if original == MISSING else original)
            best = cuda.shfl_sync(MASK, best, 0)
            best_id = cuda.shfl_sync(MASK, best_id, 0)
            if best_id >= 0 and (best, best_id) < (first, first_id):
                first, first_id = best, best_id
        else:
            if k == 64:
                low, low_id, _, _ = _merge_split(second, second_id, distance, original, lane)
                distance, original = _merge_bitonic(low, low_id, lane)
            low, low_id, high, high_id = _merge_split(first, first_id, distance, original, lane)
            first, first_id = _merge_bitonic(low, low_id, lane)
            if k == 64:
                second, second_id = _merge_bitonic(high, high_id, lane)
        return first, first_id, second, second_id

    return merge


@lru_cache(maxsize=None)
def _select(k, sparse=False):
    merge = _merge_run(k)

    @cuda.jit(device=True, inline=True)
    def select(first, first_id, second, second_id, distance, original, lane):
        if k == 1:
            return merge(first, first_id, second, second_id, distance, original, lane)
        mask = uint32(cuda.ballot_sync(MASK, original != MISSING))
        if sparse and 0 < cuda.popc(mask) <= (2 if k == 64 else 4):
            # Few point lanes reach exact ranking after screening. Inserting
            # those pairs avoids sorting a mostly empty 32-lane run.
            while mask:
                source = cuda.ffs(mask) - 1
                candidate = cuda.shfl_sync(MASK, distance, source)
                candidate_id = cuda.shfl_sync(MASK, original, source)
                previous = cuda.shfl_up_sync(MASK, first, 1)
                previous_id = cuda.shfl_up_sync(MASK, first_id, 1)
                if k == 64:
                    pivot = cuda.shfl_sync(MASK, first, 31)
                    pivot_id = cuda.shfl_sync(MASK, first_id, 31)
                    lower = cuda.shfl_up_sync(MASK, second, 1)
                    lower_id = cuda.shfl_up_sync(MASK, second_id, 1)
                    if lane == 0:
                        lower, lower_id = pivot, pivot_id
                    second, second_id = _insert_warp(second, second_id, lower, lower_id, candidate, candidate_id)
                if lane == 0:
                    previous, previous_id = -inf, int64(-1)
                first, first_id = _insert_warp(first, first_id, previous, previous_id, candidate, candidate_id)
                mask &= mask - uint32(1)
        elif mask:
            distance, original = _sort_warp(distance, original, lane)
            return merge(first, first_id, second, second_id, distance, original, lane)
        return first, first_id, second, second_id

    return select


@lru_cache(maxsize=None)
def _seed_candidates(k):
    merge = _select(k)

    @cuda.jit(device=True, inline=True)
    def select(points, ids, ranges, heap, axes, point, lane):
        leaves = len(ranges)
        node, level = 1, 0
        while node < leaves:
            axis = axes[level]
            node = 2 * node + int(point[axis] > heap[node - 1, axis])
            level += 1
        leaf = node - leaves
        lo, hi = leaf, leaf + 1
        while ranges[hi - 1, 1] - ranges[lo, 0] < 2 * k and node > 1:
            node //= 2
            level -= 1
            width = leaves >> level
            lo, hi = (node - (1 << level)) * width, (node - (1 << level) + 1) * width
        start, stop = ranges[lo, 0], ranges[hi - 1, 1]
        first, first_id = inf, int64(MISSING)
        second, second_id = inf, int64(MISSING)
        for base in range(start, stop, 32):
            j = base + lane
            distance, original = inf, int64(MISSING)
            if j < stop:
                distance, original = _distance(points, j, point, 2.0), ids[j]
            first, first_id, second, second_id = merge(
                first, first_id, second, second_id, distance, original, lane,
            )
        return leaf, lo, hi, first, first_id, second, second_id

    return select


@lru_cache(maxsize=None)
def _make_seed(k):
    select = _seed_candidates(k)

    @cuda.jit
    def seed(points, ids, ranges, heap, axes, queries, keys, cutoffs):
        query, lane = cuda.grid(1) // 32, cuda.threadIdx.x % 32
        if query >= len(queries):
            return
        leaf, _, _, first, _, second, _ = select(points, ids, ranges, heap, axes, queries[query], lane)
        cutoff = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
        if lane == 0:
            keys[query], cutoffs[query] = leaf, cutoff

    return seed


@cuda.jit(device=True, inline=True)
def _first_child(mask, base, shift, near_leaf, width):
    preferred = min(width - 1, max(0, (near_leaf >> shift) - base))
    right = mask & (uint32(0xFFFFFFFF) << uint32(preferred))
    if right:
        chosen = cuda.ffs(right) - 1
        left = mask ^ right
        if left:
            neighbor = 31 - cuda.clz(left)
            if preferred - neighbor < chosen - preferred:
                chosen = neighbor
        return chosen
    return 31 - cuda.clz(mask)


@cuda.jit(device=True, inline=True)
def _screen(limit):
    squared = limit * limit
    # The interval covers six rounded binary32 differences, products and
    # positive additions, plus rounding the threshold and subnormal terms.
    if 1e-20 < squared < 1e20:
        return float32(squared * (1.0 + 2.0**-16))
    return float32(inf)


@cuda.jit(device=True, inline=True)
def _clearly_outside(squared, upper_limit):
    return upper_limit < squared < 1e20


@lru_cache(maxsize=None)
def _merge_partial_rows(k):
    merge = _merge_run(k)

    @cuda.jit(device=True, inline=True)
    def reduce(begin, partitions, partial_dist, partial_ids, lane):
        first, first_id = inf, int64(MISSING)
        second, second_id = inf, int64(MISSING)
        if k == 1:
            distance, original = inf, int64(MISSING)
            if lane < partitions:
                task = begin + lane
                distance, original = partial_dist[task, 0], partial_ids[task, 0]
                if original < 0:
                    original = MISSING
            first, first_id, _, _ = merge(first, first_id, second, second_id, distance, original, lane)
        else:
            for task in range(begin, begin + partitions):
                for offset in range(0, k, 32):
                    slot = offset + lane
                    distance, original = inf, int64(MISSING)
                    if slot < k:
                        candidate = partial_ids[task, slot]
                        if candidate >= 0:
                            distance, original = partial_dist[task, slot], candidate
                    if cuda.ballot_sync(MASK, original != MISSING):
                        first, first_id, second, second_id = merge(
                            first, first_id, second, second_id, distance, original, lane,
                        )
        return first, first_id, second, second_id

    return reduce


@lru_cache(maxsize=None)
def _make_search(k, dimensions, bits, measure, fused, sharded, block_shards, sparse=False):
    merge = _select(k, sparse)
    select = _seed_candidates(k)
    reduce = _merge_partial_rows(k)

    @cuda.jit
    def search(points, ids, ranges, lower, upper, heap, axes, depth, queries, keys, seeds, partitions,
               distances, indices, counts, stats):
        thread = cuda.grid(1)
        task, lane = thread // 32, thread % 32
        query = cuda.blockIdx.x if block_shards else task // partitions if sharded else task
        if query >= len(queries):
            return
        point = queries[query]
        leaves = len(ranges)
        if block_shards:
            warp = cuda.threadIdx.x // 32
            near = cuda.shared.array(1, int32)
            bound = cuda.shared.array(1, float64)
            if warp == 0:
                leaf, _, _, first, _, second, _ = select(points, ids, ranges, heap, axes, point, lane)
                limit = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
                if lane == 0:
                    near[0], bound[0] = leaf, limit
            cuda.syncthreads()
            leaf, cutoff = near[0], bound[0]
            seed_begin = seed_end = 0
            first, first_id = inf, int64(MISSING)
            second, second_id = inf, int64(MISSING)
        elif fused:
            leaf, seed_begin, seed_end, first, first_id, second, second_id = select(
                points, ids, ranges, heap, axes, point, lane,
            )
            cutoff = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
        else:
            leaf, cutoff = keys[query], seeds[query]
            seed_begin = seed_end = 0
            first, first_id = inf, int64(MISSING)
            second, second_id = inf, int64(MISSING)
        near_leaf = leaves + leaf
        upper_limit = _screen(cutoff)
        node = int32(seed_end - seed_begin < leaves)
        if sharded or block_shards:
            node = int32(partitions + task % partitions)
            squared = float32(0.0)
            if lane == 0:
                for axis in range(dimensions):
                    gap = max(float32(0.0), lower[axis, node] - point[axis], point[axis] - upper[axis, node])
                    squared += gap * gap
            squared = cuda.shfl_sync(MASK, squared, 0)
            if _clearly_outside(squared, upper_limit):
                node = int32(0)
        level = 0
        saved_base, saved_mask = int32(0), uint32(0)
        boxes = tiles = tested = refined = 0
        while node:
            # Each lane tests a child box and one ballot builds the mask of
            # surviving children. One lane per traversal level stores its
            # pending children in registers for backtracking.
            if node < leaves:
                remaining = depth - level * bits
                shift = max(0, remaining - bits)
                width = 1 << (remaining - shift)
                base = node * width
                child = base + lane
                matches = False
                if lane < width:
                    squared = float32(0.0)
                    for axis in range(dimensions):
                        gap = max(float32(0.0), lower[axis, child] - point[axis],
                                  point[axis] - upper[axis, child])
                        squared += gap * gap
                    matches = not _clearly_outside(squared, upper_limit)
                    if fused:
                        begin = (child << shift) - leaves
                        end = begin + (1 << shift)
                        matches &= begin < seed_begin or end > seed_end
                mask = uint32(cuda.ballot_sync(MASK, matches))
                if measure:
                    boxes += width
                if mask:
                    chosen = _first_child(mask, base, shift, near_leaf, width)
                    if lane == level:
                        saved_base = int32(base)
                        saved_mask = mask ^ (uint32(1) << uint32(chosen))
                    node = int32(base + chosen)
                    level += 1
                    continue
            else:
                start, stop = ranges[node - leaves, 0], ranges[node - leaves, 1]
                if measure:
                    tiles += 1
                    tested += stop - start
                for base_point in range(start, stop, 32):
                    j = base_point + lane
                    distance, original = inf, int64(MISSING)
                    candidate = False
                    if j < stop:
                        approximate = float32(0.0)
                        for axis in range(dimensions):
                            delta = points[j, axis] - point[axis]
                            approximate += delta * delta
                        candidate = not _clearly_outside(approximate, upper_limit)
                    if measure:
                        refined += cuda.popc(cuda.ballot_sync(MASK, candidate))
                    if candidate:
                        exact = _distance(points, j, point, 2.0)
                        if exact <= cutoff:
                            distance, original = exact, ids[j]
                    first, first_id, second, second_id = merge(
                        first, first_id, second, second_id, distance, original, lane,
                    )
                    limit = cuda.shfl_sync(MASK, second if k == 64 else first, 31 if k == 64 else k - 1)
                    if limit < cutoff:
                        cutoff = limit
                        upper_limit = _screen(cutoff)

            node = int32(0)
            while level:
                level -= 1
                mask = uint32(cuda.shfl_sync(MASK, int32(saved_mask), level))
                if mask:
                    base = cuda.shfl_sync(MASK, saved_base, level)
                    remaining = depth - level * bits
                    shift = max(0, remaining - bits)
                    chosen = _first_child(mask, base, shift, near_leaf, 1 << (remaining - shift))
                    if lane == level:
                        saved_mask = mask ^ (uint32(1) << uint32(chosen))
                    node = int32(base + chosen)
                    level += 1
                    break

        if measure and lane == 0:
            stats[task, 0], stats[task, 1] = boxes + int(sharded or bool(block_shards)), tiles
            stats[task, 2], stats[task, 3] = tested, refined

        if block_shards:
            part_dist = cuda.shared.array((block_shards, k), float64)
            part_ids = cuda.shared.array((block_shards, k), int64)
            if lane < k:
                part_dist[warp, lane] = first
                part_ids[warp, lane] = -1 if first_id == MISSING else first_id
            if k == 64:
                part_dist[warp, lane + 32] = second
                part_ids[warp, lane + 32] = -1 if second_id == MISSING else second_id
            cuda.syncthreads()
            if warp != 0:
                return
            first, first_id, second, second_id = reduce(0, block_shards, part_dist, part_ids, lane)
            task = query

        found = cuda.popc(cuda.ballot_sync(MASK, lane < k and first_id != MISSING))
        if k == 64:
            found += cuda.popc(cuda.ballot_sync(MASK, second_id != MISSING))
        if lane == 0:
            if not sharded:
                counts[query] = found
        if lane < k:
            distances[task, lane], indices[task, lane] = first, -1 if first_id == MISSING else first_id
        if k == 64:
            distances[task, lane + 32], indices[task, lane + 32] = second, -1 if second_id == MISSING else second_id

    return search


@lru_cache(maxsize=None)
def _make_reduce(k):
    merge = _merge_partial_rows(k)

    @cuda.jit
    def reduce(partitions, partial_dist, partial_ids, distances, indices, counts):
        query, lane = cuda.grid(1) // 32, cuda.threadIdx.x % 32
        if query >= len(counts):
            return
        first, first_id, second, second_id = merge(query * partitions, partitions, partial_dist, partial_ids, lane)
        found = cuda.popc(cuda.ballot_sync(MASK, lane < k and first_id != MISSING))
        if k == 64:
            found += cuda.popc(cuda.ballot_sync(MASK, second_id != MISSING))
        if lane == 0:
            counts[query] = found
        if lane < k:
            distances[query, lane], indices[query, lane] = first, -1 if first_id == MISSING else first_id
        if k == 64:
            distances[query, lane + 32], indices[query, lane + 32] = second, -1 if second_id == MISSING else second_id

    return reduce


def build(layout):
    points, ids, ranges, lower, upper, heap, axes = layout
    if points.dtype != cp.float32:
        raise TypeError("the wide tree experiment uses float32 coordinates")
    return points, ids, ranges, cp.ascontiguousarray(lower.T), cp.ascontiguousarray(upper.T), heap, axes


def prepare(points, ids, axes, stream):
    layout = build(build_layout(points, ids, axes, stream, spatial=True, axis_major=True))
    return _views(*layout), len(layout[2]).bit_length() - 1


def query_into(geometry, queries, k, distances, indices, counts, stream):
    arrays, depth = geometry
    sparse = len(queries) == 2048 and k in (16, 64)
    search = _make_search(k, queries.shape[1], 4, False, True, False, 0, sparse)
    query, dist, ids, size = _views(queries, distances, indices, counts)
    # Fused search keeps its seeds in registers and uses no query scratch.
    search[(len(queries) + 3) // 4, 128, _stream(stream)](
        *arrays, depth, query, size, dist, 1, dist, ids, size, size,
    )


def query(layout, queries, k, fanout, stream, *, measure=False, fused=False, shards=1, block_shards=0, sparse=False):
    points, ids, ranges, lower, upper, heap, axes = layout
    n, dimensions = queries.shape
    out = cp.empty((n, k), points.dtype), cp.empty((n, k), cp.int64), cp.empty(n, cp.int64)
    block_shards = min(len(ranges), block_shards)
    partitions = min(len(ranges), block_shards or shards)
    sharded = partitions > 1 and not block_shards
    task_count = n * partitions
    stats = cp.empty((task_count if measure else 0, 4), cp.int64)
    if not n:
        return out, stats
    separate_seed = not fused and not block_shards
    keys = cp.empty(n if separate_seed else 0, cp.int32)
    seeds = cp.empty(n if separate_seed else 0, cp.float64)
    native = _stream(stream)
    blocks = (n + 3) // 4
    if separate_seed:
        _make_seed(k)[blocks, 128, native](*_views(points, ids, ranges, heap, axes, queries, keys, seeds))
    partial = (cp.empty((task_count, k), cp.float64), cp.empty((task_count, k), cp.int64),
               cp.empty(0, cp.int64)) if sharded else out
    search = _make_search(k, dimensions, fanout.bit_length() - 1, measure, fused, sharded, block_shards, sparse)
    grid, threads = (n, block_shards * 32) if block_shards else ((task_count + 3) // 4, 128)
    search[grid, threads, native](
        *_views(points, ids, ranges, lower, upper, heap, axes), (len(ranges) // partitions).bit_length() - 1,
        *_views(queries, keys, seeds), partitions, *_views(*partial, stats),
    )
    if sharded:
        _make_reduce(k)[blocks, 128, native](partitions, *_views(*partial[:2], *out))
    return out, stats
