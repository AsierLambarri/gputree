"""GPU searches over the box tree: cudaKDTree's stack walk, one thread per query.

This is a literal port of cudaKDTree's stack-based traversal
(``traverse_default``) and of its result objects onto the split planes of the
box tree. One CUDA thread answers one query and keeps its coordinates in
registers. It goes to the child on the query's side of every split plane and
pushes the other child, with its squared distance from the plane, on a stack
of 30 entries; a popped child is skipped unless that distance is below the
cull distance. At a bucket the walk hands the squared distance of every point
to a result object, which returns the new cull distance:

* :func:`_closest_process`: the closest point (cudaKDTree's ``FCPResult``);
* :func:`_heap_process`: the ``k`` nearest (``FlexHeapCandidateList``), a
  max-heap of int64 keys that pack the squared distance above the row;
* :func:`_count_process` and :func:`_fill_process`: radius counts and lists;
  sorted radius rows are listed as int64 keys that pack the squared distance
  and the original index (:func:`_encode`, :func:`_encode_by_index`) and are
  sorted afterwards (:mod:`gputree._results`).

As in cudaKDTree, squared distances are computed in the coordinate type and
handed to the result objects as float32, so float64 trees are ranked at
float32 precision, and equal distances are ordered by row. The one addition
is that k-NN rows are sorted by distance when the walk ends, unless the
caller opts out. Searches use the Euclidean norm only.

The batched searches use cudaKDTree's stack walk. :data:`WALKS` also holds
literal ports of its stack-free walk, which also skips a node on entry when
its tight box is out of reach, and of closest-corner tracking (CCT), which
starts from the root's tight box. A fourth walk, ``"warp"``
(:func:`_make_warp_walk`), is gputree's own: one warp per query runs CCT in
step down to the leaves, scans 32 points at a time, keeps the k-NN list
sorted across its lanes (``k <= 32``) and counts and writes radius matches
with warp ballots. The public calls take ``walk="auto"``, ``"stack"`` or
``"warp"`` (:func:`select_walk`); the CCT walk is kept for experiments and
the stack-free walk for them and for ``radius_next``, and both are reached
only through these entry points.

The device functions for user kernels (:mod:`gputree._device_functions`)
build on the pieces of this module: the stack walk and the result objects
(``nearest``, ``nearest_k``, ``radius_count``), and the move of the stack-free
walk (:func:`_make_stack_free_move`), which lets ``radius_next`` stop after
every match and resume. The heap of the ``k`` nearest is built from two
accessors, so that it can live in one int64 array here and in the caller's
distance and index arrays there (:func:`_make_heap_process`).
"""

import math
from functools import cache

import numpy as np

from numba import cuda, float32, from_dtype, int32, int64, uint32
from numba.cuda import libdevice

from ._arithmetic import (
    coordinate_squared_distance,
    fused_multiply_add_in_type,
    narrow,
)
from ._box_tree import bucket_depth, leaf_count, leaf_depth
from ._device import as_numba, current_device_id, empty, launch_kernel

STACK_DEPTH = 30
"""Pending children per thread, as in cudaKDTree: enough for 2**30 buckets."""

THREADS = 128
"""Threads per block."""

MAX_POINTS = 2**31 - 1
"""Largest tree searched: rows are int32."""

LARGEST_KEY = 0x7FFFFFFFFFFFFFFF


def _capacity(k):
    """Return the per-thread heap slots for ``k`` neighbors (0: a scratch row)."""
    if k <= 16:
        return 16
    return 64 if k <= 64 else 0


# Query coordinates -----------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _load_query(queries, query, point, dimensions):
    """Copy the coordinates of ``queries[query]`` into ``point``."""
    for axis in range(dimensions):
        point[axis] = queries[query, axis]


@cache
def _make_get_coord(dimensions):
    """Return ``get_coord(point, axis)`` as cudaKDTree reads a coordinate.

    Up to four dimensions it selects among registers, as for cudaKDTree's
    ``float3`` and ``float4`` points; above, it indexes, as for ``vec_float``.
    """
    if dimensions <= 4:

        @cuda.jit(device=True, inline=True)
        def get_coord(point, axis):
            """Return ``point[axis]`` without indexing at run time."""
            value = point[0]
            for other in range(1, dimensions):
                if axis == other:
                    value = point[other]
            return value

    else:

        @cuda.jit(device=True, inline=True)
        def get_coord(point, axis):
            """Return ``point[axis]``."""
            return point[axis]

    return get_coord


@cache
def _make_set_coord(dimensions):
    """Return ``set_coord(vector, axis, value)``, the counterpart of ``get_coord``."""
    if dimensions <= 4:

        @cuda.jit(device=True, inline=True)
        def set_coord(vector, axis, value):
            """Write ``vector[axis]`` without indexing at run time."""
            for other in range(dimensions):
                if axis == other:
                    vector[other] = value

    else:

        @cuda.jit(device=True, inline=True)
        def set_coord(vector, axis, value):
            """Write ``vector[axis]``."""
            vector[axis] = value

    return set_coord


# Tight boxes -----------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _box_distance(lower, upper, node, point, dimensions):
    """Return the squared distance from ``point`` to the tight box of ``node``."""
    total = narrow(lower, point, 0.0)
    for axis in range(dimensions):
        if point[axis] < lower[axis, node]:
            gap = lower[axis, node] - point[axis]
        elif point[axis] > upper[axis, node]:
            gap = point[axis] - upper[axis, node]
        else:
            gap = narrow(lower, point, 0.0)
        total = fused_multiply_add_in_type(gap, gap, total)
    return total


@cuda.jit(device=True, inline=True)
def _project(lower, upper, node, point, corner, dimensions):
    """Write the point of the tight box of ``node`` closest to ``point``."""
    for axis in range(dimensions):
        corner[axis] = min(max(point[axis], lower[axis, node]), upper[axis, node])


@cuda.jit(device=True, inline=True)
def _corner_distance(corner, point, dimensions):
    """Return the squared distance between ``point`` and ``corner``."""
    total = narrow(corner, point, 0.0)
    for axis in range(dimensions):
        delta = point[axis] - corner[axis]
        total = fused_multiply_add_in_type(delta, delta, total)
    return total


# Walk ------------------------------------------------------------------------------


@cache
def _make_stack_traversal(dimensions, element, process):
    """Return cudaKDTree's ``traverse_default`` around the result object ``process``.

    Every walk factory takes ``(dimensions, element, process)``; this one
    ignores ``element`` and the tight boxes.

    ``process(values, rows, keys, output, ids, row, squared)`` handles one
    point and returns the new cull distance. ``values`` (float32), ``rows``
    (int32) and ``keys`` (int64) are small local arrays that hold the result
    state, and ``output`` is where a fill writes.
    """
    get_coord = _make_get_coord(dimensions)

    @cuda.jit(device=True, inline=True)
    def traverse(
        point,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        cull,
        values,
        rows,
        keys,
        output,
    ):
        """Walk from the root, handing every point of every reached bucket on."""
        n = int64(points.shape[0])
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, float32)
        top = int32(0)
        node = int32(1)
        while True:
            while node < buckets:
                coordinate = get_coord(point, split_axes[node])
                split = split_values[node]
                near = int32(2 * node)
                if not coordinate < split:
                    near += int32(1)
                offset = coordinate - split
                squared_offset = offset * offset
                if squared_offset < cull:
                    nodes[top] = near ^ int32(1)
                    gaps[top] = squared_offset
                    top += int32(1)
                node = near
            bucket = int64(node - buckets)
            start = int32((bucket * n) >> depth)
            stop = int32(((bucket + int64(1)) * n) >> depth)
            for row in range(start, stop):
                squared = coordinate_squared_distance(points, row, point, dimensions)
                cull = process(values, rows, keys, output, ids, row, float32(squared))
            while True:
                if top == 0:
                    return
                top -= int32(1)
                if gaps[top] < cull:
                    node = nodes[top]
                    break

    return traverse


@cache
def _make_stack_free_move(dimensions):
    """Return ``move``, the step of cudaKDTree's stack-free walk at an inner node.

    ``move(point, lower, upper, split_axes, split_values, boxed, node,
    previous, cull)`` returns the node to visit after ``node``, reached from
    ``previous``, which is 0 beyond the root:

    * from the parent (entering): the near child, unless the node's tight box
      is out of reach, which sends the walk back to the parent;
    * from the near child: the far child if its split plane is within reach,
      else the parent;
    * from the far child: the parent.

    Boxes are tested only once ``cull`` is finite: until something is found,
    nothing is out of reach.
    """
    get_coord = _make_get_coord(dimensions)

    @cuda.jit(device=True, inline=True)
    def move(
        point, lower, upper, split_axes, split_values, boxed, node, previous, cull
    ):
        """Return the node that follows ``node``, entered from ``previous``."""
        parent = node >> int32(1)
        coordinate = get_coord(point, split_axes[node])
        split = split_values[node]
        close = int32(2 * node)
        if not coordinate < split:
            close += int32(1)
        far = close ^ int32(1)
        if previous == close:
            offset = coordinate - split
            following = far if offset * offset < cull else parent
        elif previous == far:
            following = parent
        elif (
            node < boxed
            and cull < math.inf
            and _box_distance(lower, upper, node, point, dimensions) >= cull
        ):
            following = parent
        else:
            following = close
        return following

    return move


@cache
def _make_stack_free_traversal(dimensions, element, process):
    """Return cudaKDTree's ``traverse_stack_free`` around ``process``.

    The walk climbs through parents instead of keeping a stack, moving through
    inner nodes with :func:`_make_stack_free_move`.
    """
    move = _make_stack_free_move(dimensions)

    @cuda.jit(device=True, inline=True)
    def traverse(
        point,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        cull,
        values,
        rows,
        keys,
        output,
    ):
        """Walk from the root, handing every point of every reached bucket on."""
        n = int64(points.shape[0])
        if n == 0:
            return
        previous = int32(0)
        node = int32(1)
        while True:
            if node >= buckets:
                bucket = int64(node - buckets)
                start = int32((bucket * n) >> depth)
                stop = int32(((bucket + int64(1)) * n) >> depth)
                for row in range(start, stop):
                    squared = coordinate_squared_distance(
                        points, row, point, dimensions
                    )
                    cull = process(
                        values, rows, keys, output, ids, row, float32(squared)
                    )
                following = node >> int32(1)
            else:
                following = move(
                    point,
                    lower,
                    upper,
                    split_axes,
                    split_values,
                    boxed,
                    node,
                    previous,
                    cull,
                )
            if following == 0:
                return
            previous = node
            node = following

    return traverse


@cache
def _make_cct_traversal(dimensions, element, process):
    """Return cudaKDTree's ``traverse_cct`` around ``process``.

    Every pending child is stacked with the closest point of its region, so a
    popped child is skipped when that corner is out of reach. The root's region
    is its tight box (the data's bounding box, cudaKDTree's world bounds), and
    every split plane cuts a child's region from its parent's; the walk ignores
    the other tight boxes.
    """
    get_coord = _make_get_coord(dimensions)
    set_coord = _make_set_coord(dimensions)

    @cuda.jit(device=True, inline=True)
    def traverse(
        point,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        cull,
        values,
        rows,
        keys,
        output,
    ):
        """Walk from the root, handing every point of every reached bucket on."""
        n = int64(points.shape[0])
        if n == 0:
            return
        corner = cuda.local.array(dimensions, element)
        far_corner = cuda.local.array(dimensions, element)
        corners = cuda.local.array((STACK_DEPTH, dimensions), element)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        _project(lower, upper, 1, point, corner, dimensions)
        if _corner_distance(corner, point, dimensions) > cull:
            return
        top = int32(0)
        node = int32(1)
        while True:
            if node >= buckets:
                bucket = int64(node - buckets)
                start = int32((bucket * n) >> depth)
                stop = int32(((bucket + int64(1)) * n) >> depth)
                for row in range(start, stop):
                    squared = coordinate_squared_distance(
                        points, row, point, dimensions
                    )
                    cull = process(
                        values, rows, keys, output, ids, row, float32(squared)
                    )
                node = int32(0)
            if node == 0:
                while True:
                    if top == 0:
                        return
                    top -= int32(1)
                    for axis in range(dimensions):
                        corner[axis] = corners[top, axis]
                    if _corner_distance(corner, point, dimensions) >= cull:
                        continue
                    node = nodes[top]
                    break
                continue
            axis = split_axes[node]
            coordinate = get_coord(point, axis)
            split = split_values[node]
            close = int32(2 * node)
            if not coordinate < split:
                close += int32(1)
            far = close ^ int32(1)
            # The far child's region is the current one cut at the split
            # plane, so its closest point differs only in the split coordinate.
            for other in range(dimensions):
                far_corner[other] = corner[other]
            set_coord(far_corner, axis, split)
            if _corner_distance(far_corner, point, dimensions) < cull:
                for other in range(dimensions):
                    corners[top, other] = far_corner[other]
                nodes[top] = far
                top += int32(1)
            node = close

    return traverse


WALKS = {
    "stack": _make_stack_traversal,
    "stack_free": _make_stack_free_traversal,
    "cct": _make_cct_traversal,
}
"""The tree walks by name, each a factory of ``(dimensions, element, process)``."""


# Result objects --------------------------------------------------------------------


@cuda.jit(device=True, inline=True)
def _encode(squared, row):
    """Return the int64 key of a float32 squared distance and a row.

    The distance's bits go above the row's, as in cudaKDTree's candidate
    lists, so keys order like ``(squared, row)``; row -1 sorts last. Radius
    fills that sort by distance pass the original index in place of the row.
    """
    return (int64(libdevice.float_as_int(squared)) << 32) | int64(uint32(row))


@cuda.jit(device=True, inline=True)
def _encode_by_index(squared, identifier):
    """Return the int64 key of a radius match that sorts by index, then distance.

    The mirror image of :func:`_encode`: the original index goes above the
    distance's bits. Indices and the bits of non-negative floats are
    non-negative and order like their values, so keys order like
    ``(identifier, squared)``.
    """
    bits = int64(uint32(libdevice.float_as_int(squared)))
    return (int64(identifier) << 32) | bits


@cuda.jit(device=True, inline=True)
def _decode_squared(key):
    """Return the squared distance of a key."""
    return libdevice.int_as_float(int32(key >> 32))


@cuda.jit(device=True, inline=True)
def _decode_row(key):
    """Return the row of a key, -1 for an empty entry."""
    return int32(key & 0xFFFFFFFF)


@cuda.jit(device=True, inline=True)
def _closest_process(values, rows, keys, output, ids, row, squared):
    """Keep the closest point (``FCPResult::processCandidate``)."""
    if squared < values[0]:
        values[0] = squared
        rows[0] = row
    return values[0]


@cuda.jit(device=True, inline=True)
def _load_key(keys, slot):
    """Return ``keys[slot]``, the key accessor of a heap in one int64 array."""
    return keys[slot]


@cuda.jit(device=True, inline=True)
def _store_key(keys, slot, key):
    """Write ``keys[slot] = key``, the counterpart of :func:`_load_key`."""
    keys[slot] = key


@cache
def _make_sift_down(load, store):
    """Return ``sift_down(keys, size, key)`` for a heap read and written by ``load``.

    The heap holds int64 keys that ``load(keys, slot)`` reads and
    ``store(keys, slot, key)`` writes, wherever they live.
    """

    @cuda.jit(device=True, inline=True)
    def sift_down(keys, size, key):
        """Put ``key`` at the root of a max-heap of ``size`` keys and sift it down."""
        slot = 0
        while True:
            child = 2 * slot + 1
            if child >= size:
                break
            if child + 1 < size and load(keys, child + 1) > load(keys, child):
                child += 1
            if load(keys, child) <= key:
                break
            store(keys, slot, load(keys, child))
            slot = child
        store(keys, slot, key)

    return sift_down


@cache
def _make_sort_heap(load, store):
    """Return ``sort_heap(keys, k)`` for the heap of :func:`_make_sift_down`."""
    sift_down = _make_sift_down(load, store)

    @cuda.jit(device=True, inline=True)
    def sort_heap(keys, k):
        """Sort a max-heap of ``k`` keys in ascending order."""
        for end in range(k - 1, 0, -1):
            largest = load(keys, 0)
            sift_down(keys, end, load(keys, end))
            store(keys, end, largest)

    return sort_heap


@cache
def _make_heap_process(load, store):
    """Return the max-heap result object (``FlexHeapCandidateList::push``).

    The heap of ``rows[1]`` keys is read and written by ``load`` and
    ``store`` (see :func:`_make_sift_down`) in the ``keys`` of ``process``.
    """

    @cuda.jit(device=True, inline=True)
    def process(values, rows, keys, output, ids, row, squared):
        """Push the point into the heap and return the new cull distance."""
        k = rows[1]
        key = _encode(squared, row)
        if key < load(keys, 0):
            slot = int32(0)
            while True:
                largest_key = int64(LARGEST_KEY)
                first = int32(2 * slot + 1)
                largest = k
                if first < k:
                    largest = first
                    largest_key = load(keys, first)
                second = first + int32(1)
                if second < k and load(keys, second) > largest_key:
                    largest = second
                    largest_key = load(keys, second)
                if largest == k or largest_key < key:
                    store(keys, slot, key)
                    break
                store(keys, slot, largest_key)
                slot = largest
        return _decode_squared(load(keys, 0))

    return process


_heap_process = _make_heap_process(_load_key, _store_key)
_sort_heap = _make_sort_heap(_load_key, _store_key)


@cuda.jit(device=True, inline=True)
def _count_process(values, rows, keys, output, ids, row, squared):
    """Count the points within the radius (cudaKDTree's ``CountResult``)."""
    if squared <= values[0]:
        rows[0] += int32(1)
    return values[1]


@cuda.jit(device=True, inline=True)
def _fill_process(values, rows, keys, output, ids, row, squared):
    """List the points within the radius (``FillResult`` of cudaKDTree's benchmark).

    The next output slot is ``keys[0]``, an int64 because offsets are.
    """
    if squared <= values[0]:
        output[keys[0]] = ids[row]
        keys[0] += 1
    return values[1]


@cuda.jit(device=True, inline=True)
def _fill_distance_process(values, rows, keys, output, ids, row, squared):
    """List the points within the radius and their distances.

    ``output`` is the pair ``(indices, distances)``.
    """
    if squared <= values[0]:
        indices, distances = output
        indices[keys[0]] = ids[row]
        distances[keys[0]] = squared
        keys[0] += 1
    return values[1]


def _make_fill_key_process(encode):
    """Return a result object that lists matches as the int64 keys of ``encode``.

    ``encode(squared, identifier)`` packs a match with its original index
    (``ids[row]``). ``output`` is the key buffer.
    """

    @cuda.jit(device=True, inline=True)
    def process(values, rows, keys, output, ids, row, squared):
        """List the points within the radius as keys."""
        if squared <= values[0]:
            output[keys[0]] = encode(squared, ids[row])
            keys[0] += 1
        return values[1]

    return process


_fill_index_key_process = _make_fill_key_process(_encode_by_index)
_fill_distance_key_process = _make_fill_key_process(_encode)


@cuda.jit(device=True, inline=True)
def _indices_only(indices, distances):
    """Return the fill output of a search without distances."""
    return indices


@cuda.jit(device=True, inline=True)
def _indices_and_distances(indices, distances):
    """Return the fill output of a search with distances."""
    return indices, distances


# Kernels ---------------------------------------------------------------------------


@cache
def _closest_kernel(dimensions, dtype, walk):
    """Return the nearest-point kernel for one dimension, dtype and walk."""
    element = from_dtype(dtype)
    traverse = WALKS[walk](dimensions, element, _closest_process)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the nearest point of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        values[0] = float32(bound) * float32(bound)
        rows[0] = int32(-1)
        traverse(
            point,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
            values[0],
            values,
            rows,
            keys,
            distances,
        )
        found = rows[0] >= 0
        distances[query, 0] = values[0] if found else math.inf
        indices[query, 0] = ids[rows[0]] if found else -1
        counts[query] = 1 if found else 0

    return search


@cache
def _k_nearest_kernel(dimensions, dtype, slots, sort, walk):
    """Return the k-NN kernel for one dimension, dtype, heap size, order and walk."""
    element = from_dtype(dtype)
    local_slots = max(slots, 1)
    traverse = WALKS[walk](dimensions, element, _heap_process)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        k,
        bound,
        scratch,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        if slots == 0:
            keys = scratch[query]  # large heaps live in global memory
        else:
            keys = cuda.local.array(local_slots, int64)
        cutoff = float32(bound) * float32(bound)
        empty = _encode(cutoff, int32(-1))
        for slot in range(k):
            keys[slot] = empty
        rows[1] = k
        traverse(
            point,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
            _decode_squared(keys[0]),
            values,
            rows,
            keys,
            distances,
        )
        if sort:
            _sort_heap(keys, k)
        # Read the entries out in order; points at a finite bound do not count.
        found = 0
        for slot in range(k):
            key = keys[slot]
            row = _decode_row(key)
            squared = _decode_squared(key)
            if row >= 0 and (squared < cutoff or bound == math.inf):
                distances[query, found] = squared
                indices[query, found] = ids[row]
                found += 1
        for rank in range(found, k):
            distances[query, rank] = math.inf
            indices[query, rank] = -1
        counts[query] = found

    return search


@cache
def _count_kernel(dimensions, dtype, walk):
    """Return the radius-count kernel for one dimension, dtype and walk."""
    element = from_dtype(dtype)
    traverse = WALKS[walk](dimensions, element, _count_process)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        radii,
        counts,
    ):
        """Count the points within the radius of every query, one thread each."""
        query = cuda.grid(1)
        if query >= queries.shape[0]:
            return
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        radius = float32(radii[query])
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        rows[0] = int32(0)
        traverse(
            point,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
            values[1],
            values,
            rows,
            keys,
            counts,
        )
        counts[query] = rows[0]

    return search


_FILL_PROCESSES = {
    "indices": (_fill_process, _indices_only),
    "distances": (_fill_distance_process, _indices_and_distances),
    "index_keys": (_fill_index_key_process, _indices_only),
    "distance_keys": (_fill_distance_key_process, _indices_only),
}
"""The result object and fill output of every fill layout (see :func:`fill`)."""


@cache
def _fill_kernel(dimensions, dtype, walk, layout="indices"):
    """Return the radius-list kernel for one dimension, dtype, walk and layout.

    ``layout`` is one of the keys of :data:`_FILL_PROCESSES`: what the kernel
    writes to ``output`` (and ``distances``); see :func:`fill`.
    """
    element = from_dtype(dtype)
    process, pack = _FILL_PROCESSES[layout]
    traverse = WALKS[walk](dimensions, element, process)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        boxed,
        buckets,
        depth,
        radii,
        offsets,
        output,
        distances,
    ):
        """List the points within the radius of every query; nothing on overflow."""
        query = cuda.grid(1)
        if query >= queries.shape[0] or offsets[queries.shape[0]] > output.shape[0]:
            return
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        radius = float32(radii[query])
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        keys[0] = offsets[query]
        traverse(
            point,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            boxed,
            buckets,
            depth,
            values[1],
            values,
            rows,
            keys,
            pack(output, distances),
        )

    return search


# Warp walk -------------------------------------------------------------------------

WARP = 32
"""Threads per warp; the warp walk answers one query per warp."""

FULL_MASK = 0xFFFFFFFF


@cuda.jit(device=True, inline=True)
def _ballot(predicate):
    """Return the lanes of the warp where ``predicate`` holds, as a uint32 mask.

    ``cuda.ballot_sync`` returns an int32, so a mask with lane 31 would be
    negative and sign-extend in later bit arithmetic.
    """
    return uint32(cuda.ballot_sync(FULL_MASK, predicate))


@cache
def _make_warp_walk(dimensions, element, visit):
    """Return a CCT walk that one warp runs for one query, down to the leaves.

    Every lane walks the same path in step, so each split plane is one
    broadcast read for the warp, and the region of a child is tracked as in
    cudaKDTree's CCT, in registers. Lane ``t`` holds stack entry ``t`` (node
    and corner), which a pop takes with warp shuffles. A leaf's rows are
    handed 32 at a time to ``visit(points, ids, point, dimensions, lane,
    start, stop, state, parameter, cull, output)``, which handles them for
    the whole warp and returns the new ``(state, cull)``, the same in every
    lane.
    """
    get_coord = _make_get_coord(dimensions)
    set_coord = _make_set_coord(dimensions)

    @cuda.jit(device=True, inline=True)
    def walk(
        point,
        lane,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        cull,
        state,
        parameter,
        output,
    ):
        """Walk from the root and return the final state."""
        n = int64(points.shape[0])
        if n == 0:
            return state
        corner = cuda.local.array(dimensions, element)
        far_corner = cuda.local.array(dimensions, element)
        stacked = cuda.local.array(dimensions, element)
        stacked_node = int32(0)
        _project(lower, upper, 1, point, corner, dimensions)
        if _corner_distance(corner, point, dimensions) > cull:
            return state
        top = int32(0)
        node = int32(1)
        while True:
            if node >= leaves:
                leaf = int64(node - leaves)
                start = int32((leaf * n) >> leaf_depth)
                stop = int32(((leaf + int64(1)) * n) >> leaf_depth)
                state, cull = visit(
                    points,
                    ids,
                    point,
                    dimensions,
                    lane,
                    start,
                    stop,
                    state,
                    parameter,
                    cull,
                    output,
                )
                node = int32(0)
            if node == 0:
                while True:
                    if top == 0:
                        return state
                    top -= int32(1)
                    for axis in range(dimensions):
                        corner[axis] = cuda.shfl_sync(
                            FULL_MASK, stacked[axis], int32(top)
                        )
                    popped = cuda.shfl_sync(FULL_MASK, stacked_node, int32(top))
                    if _corner_distance(corner, point, dimensions) >= cull:
                        continue
                    node = int32(popped)
                    break
                continue
            axis = split_axes[node]
            coordinate = get_coord(point, axis)
            split = split_values[node]
            close = int32(2 * node)
            if not coordinate < split:
                close += int32(1)
            for other in range(dimensions):
                far_corner[other] = corner[other]
            set_coord(far_corner, axis, split)
            if _corner_distance(far_corner, point, dimensions) < cull:
                if lane == top:
                    for other in range(dimensions):
                        stacked[other] = far_corner[other]
                    stacked_node = int32(close ^ int32(1))
                top += int32(1)
            node = close

    return walk


@cuda.jit(device=True, inline=True)
def _insert_leaf(
    points, ids, point, dimensions, lane, start, stop, keys, k, cull, output
):
    """Insert a leaf's points into the warp's sorted list of the ``k`` best keys.

    Lane ``j`` holds the ``j``-th smallest key. A point enters when its key
    ranks before the ``k``-th: from its rank on, the lanes shift up by one.
    """
    last = int32(k - 1)
    for base in range(start, stop, WARP):
        row = base + lane
        candidate = int64(LARGEST_KEY)
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            candidate = _encode(float32(squared), row)
        kth = cuda.shfl_sync(FULL_MASK, keys, last)
        pending = _ballot(candidate < kth)
        while pending:
            key = cuda.shfl_sync(FULL_MASK, candidate, int32(cuda.ffs(pending) - 1))
            rank = cuda.popc(_ballot(keys < key))
            shifted = cuda.shfl_up_sync(FULL_MASK, keys, 1)
            if lane > rank:
                keys = shifted
            elif lane == rank:
                keys = key
            kth = cuda.shfl_sync(FULL_MASK, keys, last)
            pending = uint32(pending & (pending - uint32(1)) & _ballot(candidate < kth))
    return keys, _decode_squared(cuda.shfl_sync(FULL_MASK, keys, last))


@cuda.jit(device=True, inline=True)
def _count_leaf(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    total,
    squared_radius,
    cull,
    output,
):
    """Add the leaf's points within the radius to ``total``."""
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        total += cuda.popc(_ballot(hit))
    return total, cull


@cuda.jit(device=True, inline=True)
def _fill_leaf(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    slot,
    squared_radius,
    cull,
    output,
):
    """Write the leaf's points within the radius to ``output[slot:]``, in row order."""
    below = (uint32(1) << uint32(lane)) - uint32(1)
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        if row < stop:
            squared = coordinate_squared_distance(points, row, point, dimensions)
            hit = float32(squared) <= squared_radius
        hits = _ballot(hit)
        if hit:
            output[slot + cuda.popc(hits & below)] = ids[row]
        slot += cuda.popc(hits)
    return slot, cull


@cuda.jit(device=True, inline=True)
def _fill_leaf_distances(
    points,
    ids,
    point,
    dimensions,
    lane,
    start,
    stop,
    slot,
    squared_radius,
    cull,
    output,
):
    """As :func:`_fill_leaf`, also writing distances; ``output`` is the pair
    ``(indices, distances)``."""
    indices, distances = output
    below = (uint32(1) << uint32(lane)) - uint32(1)
    for base in range(start, stop, WARP):
        row = base + lane
        hit = False
        squared = float32(0)
        if row < stop:
            squared = float32(
                coordinate_squared_distance(points, row, point, dimensions)
            )
            hit = squared <= squared_radius
        hits = _ballot(hit)
        if hit:
            target = slot + cuda.popc(hits & below)
            indices[target] = ids[row]
            distances[target] = squared
        slot += cuda.popc(hits)
    return slot, cull


def _make_fill_key_leaf(encode):
    """Return a leaf visitor that writes matches as the int64 keys of ``encode``.

    As :func:`_fill_leaf`; ``output`` is the key buffer, and
    ``encode(squared, identifier)`` packs a match with its original index.
    """

    @cuda.jit(device=True, inline=True)
    def visit(
        points,
        ids,
        point,
        dimensions,
        lane,
        start,
        stop,
        slot,
        squared_radius,
        cull,
        output,
    ):
        """Write the leaf's points within the radius to ``output[slot:]`` as keys."""
        below = (uint32(1) << uint32(lane)) - uint32(1)
        for base in range(start, stop, WARP):
            row = base + lane
            hit = False
            squared = float32(0)
            if row < stop:
                squared = float32(
                    coordinate_squared_distance(points, row, point, dimensions)
                )
                hit = squared <= squared_radius
            hits = _ballot(hit)
            if hit:
                output[slot + cuda.popc(hits & below)] = encode(squared, ids[row])
            slot += cuda.popc(hits)
        return slot, cull

    return visit


_fill_leaf_index_keys = _make_fill_key_leaf(_encode_by_index)
_fill_leaf_distance_keys = _make_fill_key_leaf(_encode)

_FILL_VISITORS = {
    "indices": (_fill_leaf, _indices_only),
    "distances": (_fill_leaf_distances, _indices_and_distances),
    "index_keys": (_fill_leaf_index_keys, _indices_only),
    "distance_keys": (_fill_leaf_distance_keys, _indices_only),
}
"""The leaf visitor and fill output of every fill layout, for the warp walk."""


@cache
def _warp_nearest_kernel(dimensions, dtype):
    """Return the warp k-NN kernel (``k <= 32``) for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _insert_leaf)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        k,
        bound,
        distances,
        indices,
        counts,
    ):
        """Find the ``k`` nearest neighbors of every query, one warp each."""
        thread = cuda.grid(1)
        query = thread // WARP
        if query >= queries.shape[0]:
            return
        lane = int32(thread % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        limit = float32(bound)
        cutoff = limit * limit
        keys = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            cutoff,
            _encode(cutoff, int32(-1)),
            k,
            distances,
        )
        # Read the list out; points at a finite bound do not count.
        row = _decode_row(keys)
        squared = _decode_squared(keys)
        found = lane < k and row >= 0 and (squared < cutoff or bound == math.inf)
        if lane < k:
            distances[query, lane] = squared if found else math.inf
            indices[query, lane] = ids[row] if found else -1
        total = cuda.popc(_ballot(found))
        if lane == 0:
            counts[query] = total

    return search


@cache
def _warp_count_kernel(dimensions, dtype):
    """Return the warp radius-count kernel for one dimension and dtype."""
    element = from_dtype(dtype)
    walk = _make_warp_walk(dimensions, element, _count_leaf)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        radii,
        counts,
    ):
        """Count the points within the radius of every query, one warp each."""
        thread = cuda.grid(1)
        query = thread // WARP
        if query >= queries.shape[0]:
            return
        lane = int32(thread % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii[query])
        squared_radius = radius * radius
        total = walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            libdevice.nextafterf(squared_radius, float32(math.inf)),
            int64(0),
            squared_radius,
            counts,
        )
        if lane == 0:
            counts[query] = total

    return search


@cache
def _warp_fill_kernel(dimensions, dtype, layout="indices"):
    """Return the warp radius-list kernel for one dimension, dtype and layout.

    ``layout`` is one of the keys of :data:`_FILL_VISITORS`, as in
    :func:`_fill_kernel`.
    """
    element = from_dtype(dtype)
    visit, pack = _FILL_VISITORS[layout]
    walk = _make_warp_walk(dimensions, element, visit)

    @cuda.jit(cache=True)
    def search(
        queries,
        points,
        ids,
        lower,
        upper,
        split_axes,
        split_values,
        leaves,
        leaf_depth,
        radii,
        offsets,
        output,
        distances,
    ):
        """List the points within the radius of every query; nothing on overflow."""
        thread = cuda.grid(1)
        query = thread // WARP
        if query >= queries.shape[0] or offsets[queries.shape[0]] > output.shape[0]:
            return
        lane = int32(thread % WARP)
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        radius = float32(radii[query])
        squared_radius = radius * radius
        walk(
            point,
            lane,
            points,
            ids,
            lower,
            upper,
            split_axes,
            split_values,
            leaves,
            leaf_depth,
            libdevice.nextafterf(squared_radius, float32(math.inf)),
            offsets[query],
            squared_radius,
            pack(output, distances),
        )

    return search


# Walk selection --------------------------------------------------------------------

PUBLIC_WALKS = ("auto", "stack", "warp")
"""The walks the public calls accept; ``"auto"`` applies :func:`select_walk`.

The CCT and stack-free walks stay in :data:`WALKS` for experiments only.
"""

HEAVY_POINTS = 2**21
"""Trees of this many points are heavy: in 3D their points outgrow a 24 MB L2."""

HEAVY_DIMENSIONS = 5
"""Trees in this many dimensions or more are heavy."""

LIGHT_WARP_K = 16
"""Smallest ``k`` that the warp walk answers on a light tree."""


def select_walk(walk, n_points, dimensions, k=None):
    """Return the walk of one call: ``k`` nearest neighbors, or radius when None.

    ``walk`` must be one of :data:`PUBLIC_WALKS`. A named walk is used as is, except
    that the warp walk refuses ``k > 32``. ``"auto"`` applies the boundaries measured
    on an RTX 4060 (``docs/dev/TRAVERSAL_PLAN.md``): a single neighbor takes the stack
    walk; heavy trees (``dimensions >= 5`` or ``n_points >= 2**21``) take the warp
    walk; light trees take the warp walk for ``16 <= k <= 32`` and the stack walk
    otherwise, radius searches included. The warp walk never takes ``k > 32``.
    """
    if walk not in PUBLIC_WALKS:
        raise ValueError(f"walk must be one of {PUBLIC_WALKS}, got {walk!r}")
    if walk == "warp" and k is not None and k > WARP:
        raise ValueError(f"the warp walk supports k <= {WARP}, got {k}")
    if walk != "auto":
        return walk
    if k is not None and (k == 1 or k > WARP):
        return "stack"
    if dimensions >= HEAVY_DIMENSIONS or n_points >= HEAVY_POINTS:
        return "warp"
    return "warp" if k is not None and k >= LIGHT_WARP_K else "stack"


# Host entry points -----------------------------------------------------------------


_unused_scratch = {}


def no_distances():
    """Return the distances argument of kernels that write none (never used)."""
    device = current_device_id()
    unused = _unused_distances.get(device)
    if unused is None:
        unused = _unused_distances[device] = cuda.device_array(1, np.float32)
    return unused


_unused_distances = {}


def _no_scratch():
    """Return the scratch argument of k-NN kernels whose heaps fit in registers.

    Those kernels never touch it (the heap size is a compile-time constant),
    so one small array per device serves every call and stream; allocating
    one per call would cost more than a small search.
    """
    device = current_device_id()
    scratch = _unused_scratch.get(device)
    if scratch is None:
        scratch = _unused_scratch[device] = cuda.device_array((1, 1), np.int64)
    return scratch


@cache
def _warp_sizes(n):
    """Return the leaf count and depth of an ``n``-point tree, for the warp kernels."""
    if n > MAX_POINTS:
        raise OverflowError(f"searches support trees of up to {MAX_POINTS} points")
    return leaf_count(n), leaf_depth(n)


def _warp_tree_arguments(index):
    """Return the warp kernels' arguments of a :class:`~gputree._box_tree.BoxTree`.

    The six arrays come as one :class:`~gputree._device.LaunchArrays`, prepared
    when the tree was made.
    """
    return (index.arrays, *_warp_sizes(index.ids.shape[0]))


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

    The six arrays come as one :class:`~gputree._device.LaunchArrays`, prepared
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
    """Find the ``k`` nearest neighbors of every query with one thread each.

    ``distances`` are float32 and ``indices`` and ``counts`` int32. Rows are
    sorted by distance when ``sort``; otherwise their order is unspecified.
    ``walk`` names one of :data:`WALKS`, or is ``"warp"`` for the warp walk,
    which supports ``k <= 32`` and always sorts.

    Returns the temporary device buffer of the launch, or None; keep it alive
    until the search finishes.
    """
    if not len(queries):
        return None
    dimensions, dtype = queries.shape[1], queries.dtype
    if walk == "warp":
        if k > WARP:
            raise ValueError(f"the warp walk supports k <= {WARP}, got {k}")
        launch_kernel(
            _warp_nearest_kernel(dimensions, dtype),
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            *as_numba(queries),
            *_warp_tree_arguments(index),
            int(k),
            float(bound),
            *as_numba(distances, indices, counts),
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
        *as_numba(queries),
        *_tree_arguments(index),
        *options,
        *as_numba(distances, indices, counts),
    )
    return scratch


def count(index, queries, radii, counts, stream, walk="stack"):
    """Count the points within ``radii[i]`` of every query ``i`` with ``walk``."""
    if not len(queries):
        return
    if walk == "warp":
        launch_kernel(
            _warp_count_kernel(queries.shape[1], queries.dtype),
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            *as_numba(queries),
            *_warp_tree_arguments(index),
            *as_numba(radii, counts),
        )
        return
    launch_kernel(
        _count_kernel(queries.shape[1], queries.dtype, walk),
        _blocks(len(queries)),
        THREADS,
        stream,
        *as_numba(queries),
        *_tree_arguments(index),
        *as_numba(radii, counts),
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
):
    """Write the matches of every query ``i`` to ``output[offsets[i]:offsets[i + 1]]``.

    By default ``output`` holds the original indices. With ``distances``, a
    float32 array like ``output``, the fill also writes the distance of every
    match there. With ``key_order`` (``"index"`` or ``"distance"``), ``output``
    is an int64 array that receives one key per match instead, which sorts by
    that order (:func:`_encode_by_index`, :func:`_encode`); keys carry the
    distances, so ``distances`` must be None. Nothing is written when
    ``offsets[-1]`` exceeds the size of ``output``. ``walk`` names one of
    :data:`WALKS`, or is ``"warp"``.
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
    if walk == "warp":
        launch_kernel(
            _warp_fill_kernel(queries.shape[1], queries.dtype, layout),
            _warp_blocks(len(queries)),
            THREADS,
            stream,
            *as_numba(queries),
            *_warp_tree_arguments(index),
            *as_numba(radii, offsets, output, distances),
        )
        return
    launch_kernel(
        _fill_kernel(queries.shape[1], queries.dtype, walk, layout),
        _blocks(len(queries)),
        THREADS,
        stream,
        *as_numba(queries),
        *_tree_arguments(index),
        *as_numba(radii, offsets, output, distances),
    )
