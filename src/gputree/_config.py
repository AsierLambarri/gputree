"""Global configuration, modeled on :func:`sklearn.set_config`."""

from contextlib import contextmanager

ROUTES = ("auto", "host", "leaf", "heap")

_config = {"host_fallback": True, "route": "auto"}


def get_config():
    """Return a copy of the current configuration.

    Returns
    -------
    dict
        ``host_fallback`` and ``route``, see :func:`set_config`.
    """
    return dict(_config)


def set_config(host_fallback=None, route=None):
    """Set global gputree options. ``None`` leaves an option unchanged.

    Parameters
    ----------
    host_fallback : bool, optional
        Answer small queries that start and end on the host with the CPU
        implementation of the same exact search. Enabled by default, because
        a GPU round trip costs more than the whole search on small trees.
    route : {"auto", "host", "leaf", "heap"}, optional
        Search strategy. ``"auto"`` (the default) picks one per call. The
        others force a strategy for testing and benchmarking:

        - ``"host"``: CPU traversal of the heap, for host input and output;
        - ``"leaf"``: warp-per-query search of the GPU leaf index, for the
          Euclidean norm and ``k <= 64``;
        - ``"heap"``: thread-per-query traversal of the GPU heap.

        A forced route that cannot serve a call raises ``ValueError``.
    """
    if host_fallback is not None:
        _config["host_fallback"] = bool(host_fallback)
    if route is not None:
        if route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}, got {route!r}")
        _config["route"] = route


@contextmanager
def config_context(**options):
    """Temporarily change options, as with :func:`set_config`.

    Examples
    --------
    >>> import gputree
    >>> with gputree.config_context(route="heap"):
    ...     pass
    """
    previous = get_config()
    set_config(**options)
    try:
        yield
    finally:
        _config.update(previous)
