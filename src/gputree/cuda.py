"""Explicit CUDA extensions for either public tree adapter."""
from ._cuda_support import tree_argument
from ._engine import RadiusCSR
from .block import build_block
from .device import DeviceView, nearest, radius_count, radius_next
from .native import compile_queries


def device_view(tree, stream=None):
    return tree._engine.device_view(stream)


def query_device(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=float("inf"), *, stream=None, out=None):
    return tree._engine.query_device(X, k, p, eps, distance_upper_bound, stream=stream, out=out)


def query_radius_csr(tree, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None):
    return tree._engine.query_radius_csr(X, r, p, eps, stream=stream, offsets=offsets, indices=indices)
