"""Stream ordering and buffer lifetimes of a tree engine.

:class:`StreamOrderingMixin` is mixed into :class:`gputree._engine.Engine`.
It relies on the engine's ``box_tree``, ``_lock``, ``_ready``, ``_ready_done``,
``_pending``, ``_derived_cache`` and ``device_id`` members.
"""

from ._device import as_stream, check_device, record, wait_for


class StreamOrderingMixin:
    """Orders consumer streams after construction and keeps queued buffers alive."""

    def use_stream(self, stream=None):
        """Return ``stream`` as a ``cuda.core`` stream ordered after construction.

        ``None`` selects the legacy default stream. Also checks that the
        current CUDA device is the tree's and forgets buffers whose work has
        completed. Call it once per public call: the engine's searches take
        the stream it returns and do not prepare it again.
        """
        self.box_tree()
        check_device(self.device_id)
        stream = as_stream(stream)
        if not self._ready_done:
            # Once the readiness event has completed it stays so: no stream
            # needs to wait for it, nor does anyone need to ask the driver again.
            self._ready_done = wait_for(stream, self._ready)
        if self._pending:
            with self._lock:
                self._pending = [
                    (event, owners)
                    for event, owners in self._pending
                    if not event.is_done
                ]
        return stream

    def retain(self, stream, *owners):
        """Keep ``owners`` alive until the work queued on ``stream`` completes."""
        event = record(stream)
        with self._lock:
            self._pending.append((event, owners))

    def _derived(self, name, stream, build):
        """Return data built once by ``build(stream)``, ordered on ``stream``.

        The first caller builds on its own stream. Later callers on other
        streams wait for an event instead of the producing stream.
        """
        with self._lock:
            cached = self._derived_cache.get(name)
            if cached is None:
                result = build(stream)
                self._derived_cache[name] = (result, record(stream))
                return result
        result, ready = cached
        wait_for(stream, ready)
        return result
