"""Small helpers for the engine: the reported bounding box and CSR row sorting."""

import numpy as np
from numba import cuda

from ._device import (
    as_host,
    copy,
    empty,
    launch,
    radix_sort_pairs,
)


def reported_bounding_box(root_bbox, lower, upper):
    """Return the tree's reported box: ``root_bbox`` if given, else the data's."""
    if root_bbox is None:
        return np.stack((lower, upper))
    return check_root_bbox(root_bbox, lower, upper, lower.dtype)


def check_root_bbox(root_bbox, lower, upper, dtype):
    """Return ``root_bbox`` as a host array after checking it.

    It must have the tree's ``dtype`` and enclose the data.
    """
    bbox = as_host(root_bbox)
    if bbox.dtype != dtype:
        raise TypeError(
            f"root_bbox must have the tree's dtype {dtype}, got {bbox.dtype}"
        )
    if bbox.shape != (2, len(lower)):
        raise ValueError(
            f"root_bbox must have shape (2, {len(lower)}), got {bbox.shape}"
        )
    if not (bbox[0] <= bbox[1]).all() or not (
        (bbox[0] <= lower).all() and (upper <= bbox[1]).all()
    ):
        raise ValueError("root_bbox must enclose the data")
    return bbox


@cuda.jit(cache=True)
def _row_keys(offsets, indices, n_points, keys):
    """Build the key ``row * n_points + index`` of every CSR slot.

    The row of a slot is found by binary search: the first row whose end
    offset lies beyond the slot.
    """
    rows = offsets.size - 1
    for slot in range(cuda.grid(1), indices.size, cuda.gridsize(1)):
        low, high = 0, rows - 1
        while low < high:
            middle = (low + high) // 2
            if offsets[middle + 1] > slot:
                high = middle
            else:
                low = middle + 1
        keys[slot] = low * n_points + indices[slot]


def sort_rows(offsets, indices, n_points, stream):
    """Sort every CSR row of original indices in place on the device.

    Rows are sorted together with one integer key ``row * n_points + index``,
    which one radix sort orders on the GPU; the sorted indices are carried
    along as the values.
    """
    if not len(indices):
        return
    keys = empty(len(indices), np.uint64, stream=stream)
    launch(_row_keys, len(indices), stream, offsets, indices, n_points, keys)
    bits = (len(offsets) * n_points).bit_length()
    sorted_keys = empty(len(indices), np.uint64, stream=stream)
    sorted_indices = empty(len(indices), np.int64, stream=stream)
    radix_sort_pairs(
        keys, indices, sorted_keys, sorted_indices, stream, end_bit=min(bits, 64)
    )
    copy(sorted_indices, indices, stream)
