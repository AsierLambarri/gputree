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
starts from the root's tight box. The warp-cooperative walk lives in
:mod:`gputree._warp_search`, and walk selection and host launch dispatch live
in :mod:`gputree._search`.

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

from numba_cuda_mlir import cuda
from numba_cuda_mlir.cuda import libdevice
from numba_cuda_mlir.numba_cuda.np.numpy_support import from_dtype
from numba_cuda_mlir.types import float32, int32, int64, uint32

from ._arithmetic import (
    coordinate_squared_distance,
    fused_multiply_add_in_type,
    narrow,
)
from ._jit import register_cuda_hook

STACK_DEPTH = 30
"""Pending children per thread, as in cudaKDTree: enough for 2**30 buckets."""

THREADS = 128
"""Threads per block."""

MAX_POINTS = 2**31 - 1
"""Largest tree searched: point rows are int32."""

MAX_OFFSETS = 2**63 - 1
"""Largest CSR offset: offsets are int64."""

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

    Up to eight dimensions it selects among registers so ``point`` never spills
    to local memory; above, it indexes.
    """
    if dimensions <= 8:

        @cuda.jit(device=True, inline=True)
        def get_coord(point, axis):
            """Return ``point[axis]`` without indexing at run time."""
            value = point[0]
            for other in range(1, dimensions):
                value = cuda.selp(axis == other, point[other], value)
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
    if dimensions <= 8:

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


@cuda.jit(device=True, inline=True)
def _far_corner_distance(corner, point, split_axis, split, dimensions):
    """Return the squared distance to ``corner`` with ``split_axis`` set to ``split``.

    Evaluates the axes in the same order and with the same fused multiply-adds
    as :func:`_corner_distance`, avoiding a separate ``far_corner`` array.
    """
    total = narrow(corner, point, 0.0)
    for axis in range(dimensions):
        coord = split if axis == split_axis else corner[axis]
        delta = point[axis] - coord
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
        if n <= 0 or buckets <= 0 or buckets > (1 << 30):
            return
        nodes = cuda.local.array(STACK_DEPTH, int32)
        gaps = cuda.local.array(STACK_DEPTH, float32)
        top = int32(0)
        node = int32(1)
        while node != int32(0):
            while node < buckets:
                coordinate = get_coord(point, split_axes[node])
                split = split_values[node]
                near = int32(2 * node)
                if not coordinate < split:
                    near += int32(1)
                offset = coordinate - split
                squared_offset = offset * offset
                if squared_offset < cull and top < int32(STACK_DEPTH):
                    nodes[top] = near ^ int32(1)
                    gaps[top] = squared_offset
                    top += int32(1)
                node = near
            bucket = int64(node - buckets)
            base = bucket * n
            start = int32(base >> depth)
            stop = int32((base + n) >> depth)
            for row in range(start, stop):
                squared = coordinate_squared_distance(points, row, point, dimensions)
                cull = process(values, rows, keys, output, ids, row, float32(squared))
            node = int32(0)
            while top > int32(0):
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
        elif previous == far or (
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
        if n <= 0 or buckets <= 0 or buckets > (1 << 30):
            return
        previous = int32(0)
        node = int32(1)
        remaining = int64(buckets) * 6
        while remaining > 0:
            remaining -= 1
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
        if n <= 0 or buckets <= 0 or buckets > (1 << 30):
            return
        corner = cuda.local.array(dimensions, element)
        far_corner = cuda.local.array(dimensions, element)
        corners = cuda.local.array((STACK_DEPTH, dimensions), element)
        nodes = cuda.local.array(STACK_DEPTH, int32)
        _project(lower, upper, 1, point, corner, dimensions)
        if not (_corner_distance(corner, point, dimensions) <= cull):
            return
        top = int32(0)
        node = int32(1)
        while node != int32(0):
            while node < buckets:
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
                if _corner_distance(
                    far_corner, point, dimensions
                ) < cull and top < int32(STACK_DEPTH):
                    for other in range(dimensions):
                        corners[top, other] = far_corner[other]
                    nodes[top] = far
                    top += int32(1)
                node = close
            bucket = int64(node - buckets)
            start = int32((bucket * n) >> depth)
            stop = int32(((bucket + int64(1)) * n) >> depth)
            for row in range(start, stop):
                squared = coordinate_squared_distance(points, row, point, dimensions)
                cull = process(values, rows, keys, output, ids, row, float32(squared))
            node = int32(0)
            while top > int32(0):
                top -= int32(1)
                for axis in range(dimensions):
                    corner[axis] = corners[top, axis]
                if _corner_distance(corner, point, dimensions) < cull:
                    node = nodes[top]
                    break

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
    """Keep the closest point (``FCPResult::processCandidate``), ties by row."""
    best = values[0]
    if squared < best or (squared == best and (rows[0] < 0 or row < rows[0])):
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
        child = 1
        while child < size:
            child_key = load(keys, child)
            if child + 1 < size:
                right_key = load(keys, child + 1)
                if right_key > child_key:
                    child += 1
                    child_key = right_key
            if child_key <= key:
                break
            store(keys, slot, child_key)
            slot = child
            child = 2 * slot + 1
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
    ``values[0]`` caches the current cull distance so rejected points avoid
    touching the heap.
    """

    @cuda.jit(device=True, inline=True)
    def process(values, rows, keys, output, ids, row, squared):
        """Push the point into the heap and return the new cull distance."""
        cull = values[0]
        if squared > cull:
            return cull
        k = rows[1]
        key = _encode(squared, row)
        if key < load(keys, 0):
            k64 = int64(k)
            slot = int64(0)
            first = int64(1)
            while first < k64:
                largest = first
                largest_key = load(keys, first)
                second = first + 1
                if second < k64:
                    second_key = load(keys, second)
                    if second_key > largest_key:
                        largest = second
                        largest_key = second_key
                if largest_key < key:
                    break
                store(keys, slot, largest_key)
                slot = largest
                first = 2 * slot + 1
            store(keys, slot, key)
            cull = _decode_squared(load(keys, 0))
            values[0] = cull
        return cull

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

_WALK_FACTORIES = (
    _make_stack_traversal,
    _make_stack_free_traversal,
    _make_cct_traversal,
)
_WALK_IDS = {
    "stack": 0,
    "stack_free": 1,
    "cct": 2,
}
_PROCESS_LIST = (
    _closest_process,
    _heap_process,
    _count_process,
    _fill_process,
    _fill_distance_process,
    _fill_index_key_process,
    _fill_distance_key_process,
)
_PROC_CLOSEST = 0
_PROC_HEAP = 1
_PROC_COUNT = 2
_FILL_LAYOUT_IDS = {
    "indices": 3,
    "distances": 4,
    "index_keys": 5,
    "distance_keys": 6,
}
_FILL_PACKS = (
    None,
    None,
    None,
    _indices_only,
    _indices_and_distances,
    _indices_only,
    _indices_only,
)


def _run_traverse(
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
    dimensions,
    walk_id,
    process_id,
):
    """Compile-time dispatch to a tree walk without closure dispatchers."""
    raise NotImplementedError


def _run_fill_traverse(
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
    distances,
    dimensions,
    walk_id,
    layout_id,
):
    """Compile-time dispatch to a fill traversal without closure dispatchers."""
    raise NotImplementedError


def _register_cuda_overloads(extending, _mlir_types):
    """Lazily register stack-walk compile-time overloads on cold compilation."""

    @extending.overload(
        _run_traverse,
        prefer_literal=True,
        typing_registry=extending.typing_registry,
    )
    def _overload_traverse(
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
        dimensions,
        walk_id,
        process_id,
    ):
        traverse = _WALK_FACTORIES[walk_id.literal_value](
            dimensions.literal_value,
            point.dtype,
            _PROCESS_LIST[process_id.literal_value],
        )

        def implementation(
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
            dimensions,
            walk_id,
            process_id,
        ):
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
                cull,
                values,
                rows,
                keys,
                output,
            )

        return implementation

    @extending.overload(
        _run_fill_traverse,
        prefer_literal=True,
        typing_registry=extending.typing_registry,
    )
    def _overload_fill_traverse(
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
        distances,
        dimensions,
        walk_id,
        layout_id,
    ):
        lid = layout_id.literal_value
        traverse = _WALK_FACTORIES[walk_id.literal_value](
            dimensions.literal_value,
            point.dtype,
            _PROCESS_LIST[lid],
        )
        pack = _FILL_PACKS[lid]

        def implementation(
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
            distances,
            dimensions,
            walk_id,
            layout_id,
        ):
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
                cull,
                values,
                rows,
                keys,
                pack(output, distances),
            )

        return implementation


register_cuda_hook(_register_cuda_overloads)


@cache
def _closest_kernel(dimensions, dtype, walk):
    """Return the nearest-point kernel for one dimension, dtype and walk."""
    element = from_dtype(dtype)
    walk_id = _WALK_IDS[walk]

    @cuda.jit(cache=True, lto=True)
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
        cutoff = float32(bound) * float32(bound)
        values[0] = cutoff
        rows[0] = int32(-1)
        _run_traverse(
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
            cutoff,
            values,
            rows,
            keys,
            distances,
            dimensions,
            walk_id,
            _PROC_CLOSEST,
        )
        found = rows[0] >= 0 and (values[0] < cutoff or bound == math.inf)
        distances[query, 0] = values[0] if found else math.inf
        indices[query, 0] = ids[rows[0]] if found else -1
        counts[query] = 1 if found else 0

    return search


@cache
def _k_nearest_kernel(dimensions, dtype, slots, sort, walk):
    """Return the k-NN kernel for one dimension, dtype, heap size, order and walk."""
    element = from_dtype(dtype)
    local_slots = max(slots, 1)
    is_sorted = bool(sort)
    walk_id = _WALK_IDS[walk]

    @cuda.jit(cache=True, lto=True)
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
        if slots == 0:  # noqa: SIM108 - compile-time dead-branch selection
            keys = scratch[query]  # large heaps live in global memory
        else:
            keys = cuda.local.array(local_slots, int64)
        cutoff = float32(bound) * float32(bound)
        empty = _encode(cutoff, int32(-1))
        for slot in range(k):
            keys[slot] = empty
        values[0] = cutoff
        rows[1] = k
        _run_traverse(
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
            cutoff,
            values,
            rows,
            keys,
            distances,
            dimensions,
            walk_id,
            _PROC_HEAP,
        )
        if is_sorted:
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
def _count_kernel(dimensions, dtype, walk, scalar=False):
    """Return the radius-count kernel for one dimension, dtype and walk."""
    element = from_dtype(dtype)
    walk_id = _WALK_IDS[walk]
    is_scalar = bool(scalar)

    @cuda.jit(cache=True, lto=True)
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
        radius = float32(radii) if is_scalar else float32(radii[query])
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        rows[0] = int32(0)
        _run_traverse(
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
            dimensions,
            walk_id,
            _PROC_COUNT,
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
def _fill_kernel(dimensions, dtype, walk, layout="indices", scalar=False):
    """Return the radius-list kernel for one dimension, dtype, walk and layout.

    ``layout`` is one of the keys of :data:`_FILL_PROCESSES`: what the kernel
    writes to ``output`` (and ``distances``); see :func:`fill`.
    """
    element = from_dtype(dtype)
    walk_id = _WALK_IDS[walk]
    layout_id = _FILL_LAYOUT_IDS[layout]
    is_scalar = bool(scalar)

    @cuda.jit(cache=True, lto=True)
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
        n_queries = queries.shape[0]
        if query >= n_queries:
            return
        total = offsets[n_queries]
        if total < 0 or total > output.shape[0] or total >= int64(MAX_OFFSETS):
            return
        point = cuda.local.array(dimensions, element)
        _load_query(queries, query, point, dimensions)
        values = cuda.local.array(2, float32)
        rows = cuda.local.array(2, int32)
        keys = cuda.local.array(1, int64)
        radius = float32(radii) if is_scalar else float32(radii[query])
        values[0] = radius * radius
        values[1] = libdevice.nextafterf(values[0], float32(math.inf))
        keys[0] = offsets[query]
        _run_fill_traverse(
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
            output,
            distances,
            dimensions,
            walk_id,
            layout_id,
        )

    return search
