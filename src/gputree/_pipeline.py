"""Pipelined host batches: chunks of queries on concurrent streams.

A search with host input and host output is split into up to
:data:`MAX_CHUNKS` chunks of consecutive queries. Every chunk runs on its own
non-blocking stream, so the upload of one chunk, the kernels of another and
the download of a third overlap on the GPU's copy engines and SMs. The
callers enqueue the work of all chunks stage by stage (all kernels before
any download), so a download that blocks the host, into ordinary memory,
never holds back the kernels of later chunks.

Safety rests on two rules, both enforced by :class:`Pipeline`:

* Every device buffer a chunk uses is held by the pipeline until its stream
  has been synchronized. Freed buffers return to the memory pool ordered on
  the legacy default stream, which does not wait for non-blocking streams,
  so a buffer must not be freed while a chunk may still use it.
* Leaving the pipeline, normally or through an exception, synchronizes
  every stream before the held buffers are released.
"""

import threading

import cuda.core as core

from ._device import current_device

MIN_CHUNK = 1 << 16
"""Fewest queries per chunk: smaller kernels would leave the GPU partly idle."""

MAX_CHUNKS = 8
"""Most chunks per batch; the last chunk's download is the exposed part."""

_local = threading.local()


def _streams(count):
    """Return ``count`` non-blocking streams of the current device, cached per thread.

    Each thread has its own streams, so concurrent batches from different
    threads do not queue behind each other.
    """
    device = current_device()
    cache = getattr(_local, "streams", None)
    if cache is None:
        cache = _local.streams = {}
    streams = cache.setdefault(device.device_id, [])
    if len(streams) < count:
        # cuda.core creates streams only on a device set current in this
        # thread; Numba made its primary context current, which this keeps.
        device.set_current()
    while len(streams) < count:
        streams.append(
            device.create_stream(options=core.StreamOptions(nonblocking=True))
        )
    return streams[:count]


def chunk_count(n_queries):
    """Return the number of chunks of a batch of ``n_queries`` queries."""
    return max(1, min(MAX_CHUNKS, n_queries // MIN_CHUNK))


class Chunk:
    """Consecutive queries ``start:stop`` of a batch and the stream they run on."""

    __slots__ = ("start", "stop", "stream", "_held")

    def __init__(self, start, stop, stream):
        """Describe queries ``start:stop`` on ``stream``."""
        self.start = start
        self.stop = stop
        self.stream = stream
        self._held = []

    def __len__(self):
        """Return the number of queries of the chunk."""
        return self.stop - self.start

    def hold(self, *buffers):
        """Keep ``buffers`` alive until the pipeline has synchronized the stream."""
        self._held.extend(buffers)

    def rows(self, array):
        """Return the rows ``start:stop`` of ``array``."""
        return array[self.start : self.stop]


class Pipeline:
    """A batch of ``n_queries`` host queries split into chunks on their own streams.

    Use as a context manager. On entry every stream is ordered after the
    tree's construction; on exit, also through an exception, every stream is
    synchronized before the buffers the chunks hold are released.
    """

    def __init__(self, engine, n_queries):
        """Split ``n_queries`` queries of ``engine``'s tree into chunks."""
        count = chunk_count(n_queries)
        streams = [engine.use_stream(stream) for stream in _streams(count)]
        bounds = [n_queries * index // count for index in range(count + 1)]
        self.chunks = [
            Chunk(bounds[index], bounds[index + 1], streams[index])
            for index in range(count)
        ]

    def __enter__(self):
        """Return the pipeline."""
        return self

    def __exit__(self, *exc_info):
        """Synchronize every stream, then release the held buffers."""
        error = None
        for chunk in self.chunks:
            try:
                chunk.stream.sync()
            except BaseException as caught:  # noqa: BLE001  (sync the others first)
                error = error or caught
        held = [buffer for chunk in self.chunks for buffer in chunk._held]
        for chunk in self.chunks:
            chunk._held.clear()
        if error is not None:
            # A stream may still be running: never free its buffers under it.
            _unsynchronized.extend(held)
            raise error
        return False


_unsynchronized = []
"""Buffers of pipelines whose streams could not be synchronized; never freed."""
