"""Pinned host memory pool and batched device-to-host downloads.

Large host results are lent page-locked blocks from :class:`PinnedPool` so
asynchronous downloads overlap compute and avoid pageable staging copies. A
lent block returns to the pool only once every NumPy array or Numba slice
viewing it has been collected and every queued copy into it has completed.
"""

import math
import threading
import weakref
from collections import OrderedDict

import numpy as np
from cuda.bindings import driver

from ._device import as_device_array, as_stream, context_key, record, to_host

PINNED_LIMIT = 1 << 30
"""Most host memory, in bytes, that results keep pinned, lent and cached together."""

PINNED_CACHE_LIMIT = 320 << 20
"""Most idle pinned memory, in bytes, kept cached after results are collected."""

PINNED_MINIMUM = 1 << 20
"""Results smaller than this many bytes go to ordinary memory."""

_PORTABLE_FLAG = int(driver.CU_MEMHOSTALLOC_PORTABLE)


def _size_class(nbytes):
    """Round ``nbytes`` up to 1/64th steps per power of two (4 KiB page aligned)."""
    step = 1 << max(nbytes.bit_length() - 6, 12)
    return -(-nbytes // step) * step


class _PinnedBlock:
    """Page-locked host allocation backed directly by ``cuMemHostAlloc``.

    Allocating and freeing via the CUDA driver API returns physical pages to
    the OS immediately on eviction, avoiding deferred-deallocation RSS retention.
    """

    __slots__ = ("_ptr", "address", "size")

    def __init__(self, size):
        """Allocate ``size`` bytes of portable page-locked host memory."""
        status, ptr = driver.cuMemHostAlloc(size, _PORTABLE_FLAG)
        if int(status) != 0:
            msg = f"cuMemHostAlloc({size}) failed with CUDA error {int(status)}"
            raise MemoryError(msg)
        self._ptr = ptr
        self.address = int(ptr)
        self.size = size

    def free(self):
        """Release the page-locked block back to the OS immediately."""
        ptr = self._ptr
        if ptr is not None:
            self._ptr = None
            self.address = 0
            if driver is not None:
                driver.cuMemFreeHost(ptr)

    def __del__(self):
        self.free()


class _LentBlock:
    """The owner of a pinned block lent to one host array.

    NumPy makes it the base of the array it backs, every view of that array
    refers back to the array, and Numba arrays sliced from it hold the array.
    So the owner, and with it the block, is freed only once nothing can read
    the block any more.
    """

    __slots__ = ("__array_interface__", "__weakref__")

    def __init__(self, address, shape, dtype):
        """Describe ``shape`` items of ``dtype`` at the host ``address``."""
        self.__array_interface__ = {
            "version": 3,
            "shape": shape,
            "typestr": dtype.str,
            "data": (address, False),
        }


class _Copies(list):
    """Events recorded after the copies into one pinned host array.

    The pool lends the array's block again only once these events completed.
    """

    __slots__ = ()

    def queued(self, stream):
        """Note that a copy into the array was queued on ``stream``."""
        self.append(record(stream))


class _UntrackedCopies(_Copies):
    """The copies into an ordinary NumPy array, which nothing waits for.

    A download into pageable memory returns only when it has completed, so
    there is nothing to track and no event to record (about a microsecond each).
    """

    __slots__ = ()

    def queued(self, stream):
        """Ignore the copy."""


class PinnedPool:
    """Pinned host blocks that are lent to results and reused once freed.

    A block is lent to exactly one host array and comes back when that array
    and every view of it have been garbage-collected, after the copy into it
    has finished; only then can it be lent again. At most ``limit`` bytes are
    pinned at once, counting lent and cached blocks; past that, results get
    ordinary memory. Stale idle blocks are evicted in LRU order and freed via
    ``cuMemFreeHost`` before allocating a new block whenever keeping them would
    exceed ``cache_limit``.
    """

    def __init__(self, limit=PINNED_LIMIT, cache_limit=PINNED_CACHE_LIMIT):
        """Create an empty pool that pins at most ``limit`` bytes."""
        self.limit = limit
        self.cache_limit = min(cache_limit, limit)
        self._free = {}
        self._lru = OrderedDict()
        self._pinned = 0
        self._cached = 0
        self._context = None
        # Blocks come back from garbage collection, which may run inside
        # ``empty`` on the same thread: the lock must be reentrant.
        self._lock = threading.RLock()

    @property
    def pinned_bytes(self):
        """int: bytes pinned now, lent and cached."""
        return self._pinned

    def empty(self, shape, dtype):
        """Return an uninitialized C-ordered host array and the record of its copies.

        After queueing a copy into the array on a stream, call
        ``copies.queued(stream)``: a pinned block is not lent again before
        every such copy has completed. Small or oversized requests get an
        ordinary NumPy array, for which that call does nothing.
        """
        dtype = np.dtype(dtype)
        shape = tuple(map(int, shape))
        nbytes = math.prod(shape) * dtype.itemsize
        block = self._lend(nbytes) if nbytes >= PINNED_MINIMUM else None
        if block is None:
            return np.empty(shape, dtype), _UntrackedCopies()
        copies = _Copies()
        ctx = self._context
        owner = _LentBlock(block.address, shape, dtype)
        finalizer = weakref.finalize(owner, self._give_back, block, copies, ctx)
        finalizer.atexit = False
        return np.asarray(owner), copies

    def _take_cached(self, size):
        """Pop an exact or within-12.5% larger cached block, or return None."""
        cached = self._free.get(size)
        if cached:
            block = cached.pop()
            if not cached:
                del self._free[size]
            self._lru.pop(id(block), None)
            self._cached -= size
            return block
        max_sz = size + (size >> 3)
        best = 0
        for sz, blocks in self._free.items():
            if blocks and size <= sz <= max_sz and (best == 0 or sz < best):
                best = sz
        if best:
            blocks = self._free[best]
            block = blocks.pop()
            if not blocks:
                del self._free[best]
            self._lru.pop(id(block), None)
            self._cached -= best
            return block
        return None

    def _evict_one(self):
        """Pop the least-recently-returned cached block, or return None."""
        if not self._lru:
            return None
        _, block = self._lru.popitem(last=False)
        sz = block.size
        blocks = self._free.get(sz)
        if blocks:
            for idx, item in enumerate(blocks):
                if item is block:
                    blocks.pop(idx)
                    break
            if not blocks:
                del self._free[sz]
        self._pinned -= sz
        self._cached -= sz
        return block

    def _lend(self, nbytes):
        """Return a cached or new pinned block of at least ``nbytes``, or None."""
        size = _size_class(nbytes)
        ctx = context_key()
        to_free = []
        with self._lock:
            if self._context != ctx:
                # Cached blocks belong to a closed or different CUDA context.
                freed = self._cached
                to_free.extend(self._lru.values())
                self._free.clear()
                self._lru.clear()
                self._cached = 0
                self._pinned = max(0, self._pinned - freed)
                self._context = ctx
            hit = self._take_cached(size)
            if hit is not None:
                return hit
            # Proactively release stale idle blocks before allocating a new
            # block whenever keeping them would exceed cache_limit.
            while self._pinned + size > self.cache_limit:
                evicted = self._evict_one()
                if evicted is None:
                    break
                to_free.append(evicted)
            over_limit = self._pinned + size > self.limit
            if not over_limit:
                self._pinned += size
        # Release evicted blocks via cuMemFreeHost outside the lock BEFORE
        # allocating so OS pages are returned before VmHWM can spike.
        for blk in to_free:
            blk.free()
        to_free.clear()
        if over_limit:
            return None
        try:
            return _PinnedBlock(size)
        except (MemoryError, RuntimeError):
            with self._lock:
                self._pinned -= size
            return None

    def _give_back(self, block, copies, ctx):
        """Cache a block whose array was freed, once the copies into it finished."""
        try:
            for event in copies:
                event.sync()
        except Exception:
            with self._lock:
                self._pinned = max(0, self._pinned - block.size)
            block.free()
            return
        to_free = []
        keep = False
        with self._lock:
            if self._context != ctx or block.size > self.cache_limit:
                self._pinned = max(0, self._pinned - block.size)
            else:
                while self._cached + block.size > self.cache_limit:
                    evicted = self._evict_one()
                    if evicted is None:
                        break
                    to_free.append(evicted)
                if self._cached + block.size <= self.cache_limit:
                    self._free.setdefault(block.size, []).append(block)
                    self._lru[id(block)] = block
                    self._cached += block.size
                    keep = True
                else:
                    self._pinned = max(0, self._pinned - block.size)
        for blk in to_free:
            blk.free()
        if not keep:
            block.free()


_pinned_pool = PinnedPool()


def host_empty(shape, dtype):
    """Return a new host array for downloads, pinned if possible, and its copy record.

    See :meth:`PinnedPool.empty`: call ``copies.queued(stream)`` after every
    copy into the array.
    """
    return _pinned_pool.empty(shape, dtype)


def download(array, stream=None):
    """Copy a C-contiguous device array into a new host array, pinned if possible.

    The result owns its memory for as long as it or any view of it lives;
    the pool reuses a pinned block only after that and after the copy.
    """
    return download_many((array,), stream)[0]


def download_many(arrays, stream=None):
    """Copy one or more device arrays to the host with a single stream sync.

    ``None`` entries pass through unchanged. Large outputs use pooled pinned
    memory; because the stream is synchronized before returning, no copy
    events need to be recorded on the happy path.
    """
    stream = as_stream(stream)
    results = []
    pending = []
    for item in arrays:
        if item is None:
            results.append(None)
            continue
        device = as_device_array(item)
        out, copies = _pinned_pool.empty(device.shape, device.dtype)
        to_host(device, stream, out=out, sync=False)
        pending.append(copies)
        results.append(out)
    if pending:
        try:
            stream.sync()
        except BaseException:
            for copies in pending:
                copies.queued(stream)
            raise
    return tuple(results)
