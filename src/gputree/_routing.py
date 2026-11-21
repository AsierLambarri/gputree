"""Choose the search strategy for a call.

Every route returns identical results, so the choice only affects speed:

``host``
    One CPU thread per query (:mod:`gputree._thread_search`). Used for small
    problems whose input and output live on the host, where a GPU round trip
    would cost more than the search.
``warp``
    One GPU warp per query (:mod:`gputree._leaf_search`). Used for the
    Euclidean norm with ``k <= 64`` unless one thread per query is faster.
``thread``
    One GPU thread per query with a short stack (:mod:`gputree._stack_search`).
    Used for large k-NN batches in few dimensions (see :func:`_thread_minimum`)
    and for everything the warp route does not serve.

All routes walk the same box tree.
"""

import math

from ._config import get_config
from ._jit import jitable
from ._leaf_search import MAX_K

HOST_WORK_LIMIT = 2**17
"""Largest ``queries * log2(points) * dimensions`` answered on the host."""

HOST_TREE_LIMIT = 2**20
"""Largest tree copied to the host for the CPU route."""


def _thread_minimum(dimensions, k):
    """Return the smallest k-NN batch that one thread per query answers faster.

    Applies to the Euclidean norm with ``k <= 64``; None means one warp per
    query is always faster. One thread per query does less work per query
    but needs enough queries to fill the GPU. Measured on an RTX 4060; see
    ``benchmarks/RESULTS.md``.
    """
    if dimensions > 6 or k > 16:
        return None
    if k == 1 or dimensions <= 2:
        return 2**14
    return 2**17 if dimensions <= 4 else 2**20


@jitable
def prefers_host(n_points, n_queries, dimensions):
    """Return True when the CPU answers a host-to-host query faster than the GPU.

    A query visits about ``log2(n_points)`` nodes at a cost proportional to
    the dimension, while a GPU round trip costs a fixed 0.3 to 0.6 ms. The
    limit was measured on an RTX 4060 with 24 CPU threads; see
    ``benchmarks/RESULTS.md``.
    """
    work = n_queries * math.log2(n_points + 2) * dimensions
    return n_points <= HOST_TREE_LIMIT and work <= HOST_WORK_LIMIT


def _forced(route, supported):
    """Return the forced route, or raise if it cannot serve the call."""
    if route not in supported:
        raise ValueError(
            f"route {route!r} cannot serve this query; it supports {supported}"
        )
    return route


def _host_allowed(p, on_host):
    """Return True when the CPU route supports this norm and residency."""
    return on_host and p in (1.0, 2.0, math.inf)


def nearest_route(n_points, n_queries, dimensions, k, p, *, on_host):
    """Return the route for a k-NN query.

    Parameters
    ----------
    n_points, n_queries, dimensions, k : int
        Tree size, batch size, dimension and number of neighbors.
    p : float
        Minkowski norm.
    on_host : bool
        Whether the queries and results live on the host.
    """
    config = get_config()
    supported = ["thread"]
    if _host_allowed(p, on_host):
        supported.append("host")
    if p == 2.0 and k <= MAX_K and n_points:
        supported.append("warp")
    if config["route"] != "auto":
        return _forced(config["route"], supported)
    if (
        "host" in supported
        and config["host_fallback"]
        and prefers_host(n_points, n_queries, dimensions)
    ):
        return "host"
    if "warp" not in supported:
        return "thread"
    minimum = _thread_minimum(dimensions, k)
    return "thread" if minimum is not None and n_queries >= minimum else "warp"


def radius_route(n_points, n_queries, dimensions, p, *, on_host):
    """Return the route for a radius query, see :func:`nearest_route`."""
    config = get_config()
    supported = ["thread"]
    if _host_allowed(p, on_host):
        supported.append("host")
    if p == 2.0 and n_points:
        supported.append("warp")
    if config["route"] != "auto":
        return _forced(config["route"], supported)
    if (
        "host" in supported
        and config["host_fallback"]
        and prefers_host(n_points, n_queries, dimensions)
    ):
        return "host"
    return "warp" if "warp" in supported else "thread"
