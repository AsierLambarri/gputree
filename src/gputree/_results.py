"""Result containers and small helpers for the engine."""

from dataclasses import dataclass

import cupy as cp
import numpy as np


@dataclass(frozen=True)
class RadiusCSR:
    """Radius matches of a batch of queries in compressed sparse row form.

    Attributes
    ----------
    offsets : cupy.ndarray of int64, shape (queries + 1,)
        Matches of query ``i`` are ``indices[offsets[i]:offsets[i + 1]]``.
    indices : cupy.ndarray of int64
        Original indices of the matches. When the buffer is too small, it is
        left untouched and ``overflow`` is set.
    required : cupy.ndarray of int64, shape (1,)
        Total number of matches.
    overflow : cupy.ndarray of bool, shape (1,)
        Whether ``required`` exceeds the size of ``indices``.
    """

    offsets: cp.ndarray
    indices: cp.ndarray
    required: cp.ndarray
    overflow: cp.ndarray


def reported_bounding_box(root_bbox, lower, upper):
    """Return the tree's reported box: ``root_bbox`` if given, else the data's."""
    if root_bbox is None:
        return np.stack((lower, upper))
    return check_root_bbox(root_bbox, lower, upper, lower.dtype)


def check_root_bbox(root_bbox, lower, upper, dtype):
    """Return ``root_bbox`` as an array after checking that it encloses the data."""
    bbox = np.asarray(cp.asnumpy(root_bbox) if hasattr(root_bbox, "__cuda_array_interface__") else root_bbox,
                      dtype=dtype)
    if bbox.shape != (2, len(lower)):
        raise ValueError(f"root_bbox must have shape (2, {len(lower)}), got {bbox.shape}")
    if not (bbox[0] <= bbox[1]).all() or not ((bbox[0] <= lower).all() and (upper <= bbox[1]).all()):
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
