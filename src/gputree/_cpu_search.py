"""Public CPU search dispatcher over the box tree.

Routes ``k``-NN, radius count, and radius list searches between two clean,
dimension-agnostic CPU engines:

* **2-pass L2-local cell-batched SIMD** (:mod:`gputree._cpu_cell`): handles
  bulk batches (``n_q >= 4096``, ``m <= 128``, ``k <= 32`` for ``k``-NN) with
  exact ``1.0x`` output RSS.
* **Generic branch-and-bound stack walk** (:mod:`gputree._cpu_walks`): handles
  small batches (serial ``nogil`` or parallel), large ``k > 32``, high
  dimensions ``m > 128``, finite ``distance_upper_bound``, and ``@njit`` tree
  calls.
"""

import math

import numpy as np
from numba import get_num_threads

from ._box_tree import leaf_depth
from ._cpu_cell import (
    _CELL_KNN_MAX_K,
    _CELL_MAX_DIM,
    _CELL_MIN_QUERIES,
    _CELL_TILE_COUNT,
    _CELL_TILE_FILL,
    _make_cell_count_runner,
    _make_cell_fill_runner,
    _make_cell_knn_runner,
)
from ._cpu_sort import ORDER_DISTANCE, ORDER_INDEX, ORDER_NONE
from ._cpu_walks import (
    _OFFSET_MAX,
    _make_count_runner,
    _make_fill_runner,
    _make_knn_runner,
    _max_row_len,
    _prefix_sum_offsets,
    njit_knn_kernel,
    njit_radius_counts_kernel,
    njit_radius_fill_kernel,
)

__all__ = [
    "ORDER_DISTANCE",
    "ORDER_INDEX",
    "ORDER_NONE",
    "_make_cell_knn_runner",
    "_prefix_sum_offsets",
    "njit_knn_kernel",
    "njit_radius_counts_kernel",
    "njit_radius_fill_kernel",
    "query_cpu",
    "radius_counts_cpu",
    "radius_rows_cpu",
]

_PARALLEL_MIN_QUERIES = 64
_EMPTY_F32_1D = np.empty(0, dtype=np.float32)


def _parallel_chunks(n_q, n_threads):
    """Return balanced work-stealing chunk count for ``n_q`` queries."""
    return min(n_q, n_threads * 4)


def _order_code(order):
    """Map validated radius order string/None to kernel integer constant."""
    if order is None:
        return ORDER_NONE
    if order == "index":
        return ORDER_INDEX
    return ORDER_DISTANCE


def query_cpu(
    points, ids, boxes, split_axes, split_values, queries, k, bound, sort=True
):
    """Run exact ``k``-NN on CPU and return ``(distances, indices, counts)``."""
    n_q = queries.shape[0]
    k_int = int(k)
    if n_q == 0:
        return (
            np.empty((0, k_int), dtype=np.float32),
            np.empty((0, k_int), dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    n, m = points.shape
    bound_f = float(bound)
    n_threads = max(int(get_num_threads()), 1)

    if (
        m <= _CELL_MAX_DIM
        and n_q >= _CELL_MIN_QUERIES
        and 1 <= k_int <= _CELL_KNN_MAX_K
        and bound_f == math.inf
        and leaf_depth(n) >= 6
    ):
        tile_size = min(n_q, _CELL_TILE_COUNT)
        runner = _make_cell_knn_runner(k_int == 1, bool(sort))
        return runner(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            k_int,
            n_threads,
            tile_size,
        )

    parallel = n_q >= _PARALLEL_MIN_QUERIES and n_threads > 1
    nc = _parallel_chunks(n_q, n_threads) if parallel else 1
    runner = _make_knn_runner(k_int == 1, bool(sort), parallel)
    return runner(
        queries,
        points,
        ids,
        boxes,
        split_axes,
        split_values,
        k_int,
        bound_f,
        nc,
        n_threads,
    )


def radius_counts_cpu(points, boxes, split_axes, split_values, queries, radii):
    """Run radius match counting on CPU and return int32 ``counts``."""
    n_q = queries.shape[0]
    if n_q == 0:
        return np.empty(0, dtype=np.int32)
    n, m = points.shape
    n_threads = max(int(get_num_threads()), 1)
    is_scalar = isinstance(radii, float)

    if m <= _CELL_MAX_DIM and n_q >= _CELL_MIN_QUERIES and leaf_depth(n) >= 6:
        tile_size = min(n_q, _CELL_TILE_COUNT)
        runner = _make_cell_count_runner(is_scalar)
        return runner(
            queries,
            points,
            boxes,
            split_axes,
            split_values,
            radii,
            n_threads,
            tile_size,
        )

    parallel = n_q >= _PARALLEL_MIN_QUERIES and n_threads > 1
    nc = _parallel_chunks(n_q, n_threads) if parallel else 1
    runner = _make_count_runner(is_scalar, parallel)
    return runner(
        queries, points, boxes, split_axes, split_values, radii, nc, n_threads
    )


def radius_rows_cpu(
    points,
    ids,
    boxes,
    split_axes,
    split_values,
    queries,
    radii,
    order=None,
    distances=False,
):
    """Run exact 2-pass radius search on CPU and return CSR buffers.

    Returns ``(offsets, ids, d2, counts)`` with exact ``1.0x`` output RSS.
    """
    n_q = queries.shape[0]
    if n_q == 0:
        return (
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            (np.empty(0, dtype=np.float32) if distances else None),
            np.empty(0, dtype=np.int32),
        )
    n, m = points.shape
    n_threads = max(int(get_num_threads()), 1)
    code = _order_code(order)
    wd2 = bool(distances)
    is_scalar = isinstance(radii, float)
    use_cell = m <= _CELL_MAX_DIM and n_q >= _CELL_MIN_QUERIES and leaf_depth(n) >= 6

    if use_cell:
        tile_cnt = min(n_q, _CELL_TILE_FILL)
        cnt_runner = _make_cell_count_runner(is_scalar)
        counts = cnt_runner(
            queries,
            points,
            boxes,
            split_axes,
            split_values,
            radii,
            n_threads,
            tile_cnt,
        )
    else:
        counts = radius_counts_cpu(
            points, boxes, split_axes, split_values, queries, radii
        )

    offsets, total = _prefix_sum_offsets(counts)
    if total < 0:
        msg = f"radius search returned more than {_OFFSET_MAX - 1} matches"
        raise OverflowError(msg)
    total_int = int(total)
    out_ids = np.empty(total_int, dtype=np.int32)
    out_d2 = np.empty(total_int, dtype=np.float32) if wd2 else _EMPTY_F32_1D
    if total_int == 0:
        return offsets, out_ids, (out_d2 if wd2 else None), counts

    max_row = int(_max_row_len(offsets)) if (not wd2 and code == ORDER_DISTANCE) else 1
    if use_cell:
        tile_fill = min(
            n_q, _CELL_TILE_FILL if total_int >= 4 * n_q else _CELL_TILE_COUNT
        )
        fill_runner = _make_cell_fill_runner(is_scalar, code, wd2)
        fill_runner(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            radii,
            offsets,
            out_ids,
            out_d2,
            n_threads,
            tile_fill,
            max_row,
        )
    else:
        parallel = n_q >= _PARALLEL_MIN_QUERIES and n_threads > 1
        nc = _parallel_chunks(n_q, n_threads) if parallel else 1
        fill_runner = _make_fill_runner(is_scalar, code, wd2, parallel)
        fill_runner(
            queries,
            points,
            ids,
            boxes,
            split_axes,
            split_values,
            radii,
            offsets,
            out_ids,
            out_d2,
            nc,
            n_threads,
            max_row,
        )
    return offsets, out_ids, (out_d2 if wd2 else None), counts
