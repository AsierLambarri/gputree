"""Small helpers for the engine: the reported bounding box and CSR row sorting."""

import cupy as cp
import numpy as np


def reported_bounding_box(root_bbox, lower, upper):
    """Return the tree's reported box: ``root_bbox`` if given, else the data's."""
    if root_bbox is None:
        return np.stack((lower, upper))
    return check_root_bbox(root_bbox, lower, upper, lower.dtype)


def check_root_bbox(root_bbox, lower, upper, dtype):
    """Return ``root_bbox`` as a host array after checking it.

    It must have the tree's ``dtype`` and enclose the data.
    """
    bbox = (
        cp.asnumpy(root_bbox)
        if hasattr(root_bbox, "__cuda_array_interface__")
        else np.asarray(root_bbox)
    )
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


def sort_rows(offsets, indices, n_points):
    """Sort every CSR row of original indices in place, on the host or device.

    Rows are sorted together with one integer key ``row * n_points + index``,
    which one radix sort orders on the GPU.
    """
    xp = cp.get_array_module(indices)
    if not len(indices):
        return
    rows = xp.searchsorted(offsets[1:], xp.arange(len(indices)), side="right")
    keys = rows * n_points + indices
    keys.sort()
    indices[...] = keys - rows * n_points
