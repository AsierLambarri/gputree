"""Deprecated alias of the device functions in :mod:`gputree.cuda`."""

from ._traversal import DeviceView, nearest, nearest_k, radius_count, radius_next

__all__ = ["DeviceView", "nearest", "nearest_k", "radius_count", "radius_next"]
