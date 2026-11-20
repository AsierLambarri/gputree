"""Host Numba callables backed by the CUDA driver and the same query kernels."""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from weakref import finalize

import numpy as np
from numba import cuda, njit, types
from numba.experimental import jitclass

from ._query_ball import host_rows


@dataclass(frozen=True)
class NativeQueries:
    tree: object
    _owners: tuple


@lru_cache(maxsize=None)
def _driver_library(cache_dir):
    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("native Numba queries require 64-bit Linux")
    source = Path(__file__).with_name("_launch.c")
    root = Path(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    output = root / f"launch-{digest}.so"
    if not output.exists():
        includes = (Path(sys.prefix) / "include", Path(sys.prefix) / "targets/x86_64-linux/include",
                    Path(np.__file__).parents[1] / "nvidia/cuda_runtime/include",
                    Path("/usr/local/cuda/include"))
        header = next((path for path in includes if (path / "cuda.h").is_file()), None)
        if header is None:
            raise RuntimeError("native Numba queries require the CUDA driver headers")
        with TemporaryDirectory(dir=root) as directory:
            binary = Path(directory) / "launch.so"
            subprocess.run(
                ["cc", "-O2", "-fPIC", "-shared", "-pthread", "-I", str(header), str(source),
                 "-l:libcuda.so.1", "-o", str(binary)],
                check=True,
            )
            binary.replace(output)
    library = ctypes.CDLL(str(output))
    launch = library.gputree_launch
    pointer = ctypes.c_void_p
    launch.argtypes = [
        pointer, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
        pointer, pointer, ctypes.c_double, ctypes.c_double,
        pointer, pointer, pointer, pointer,
    ]
    launch.restype = ctypes.c_int
    library.gputree_workspace_new.argtypes = [ctypes.c_uint64]
    library.gputree_workspace_new.restype = pointer
    library.gputree_workspace_free.argtypes = [pointer]
    library.gputree_workspace_free.restype = None
    return library


def _function(kernel, signature):
    compiled = kernel.compile(signature)
    return int(compiled._codelibrary.get_cufunc().handle)


@lru_cache(maxsize=None)
def _native_tree(dtype, cache_dir):
    launch = _driver_library(cache_dir).gputree_launch

    @njit
    def query(state, dimensions, X, k, p, eps, distance_upper_bound):
        if k < 1 or not p >= 1 or not eps >= 0 or np.isnan(distance_upper_bound):
            raise ValueError("invalid nearest query options")
        xx = np.ascontiguousarray(np.asarray(X, dtype=dtype)).reshape(-1, dimensions)
        dist = np.empty((len(xx), k), dtype=np.float64)
        indices = np.empty((len(xx), k), dtype=np.int64)
        counts = np.empty(len(xx), dtype=np.int64)
        bound = abs(distance_upper_bound) if p == 2 else distance_upper_bound
        status = launch(state.ctypes, 0, len(xx), k, xx.ctypes, xx.ctypes, p, bound,
                        dist.ctypes, indices.ctypes, counts.ctypes, counts.ctypes)
        if status:
            raise RuntimeError("CUDA driver nearest query failed", status)
        return dist.astype(dtype), indices, counts

    @njit
    def query_radius(state, dimensions, X, r, p, eps, return_sorted, return_length):
        if not p >= 1 or not eps >= 0:
            raise ValueError("invalid radius query options")
        xx = np.ascontiguousarray(np.asarray(X, dtype=dtype)).reshape(-1, dimensions)
        radii = np.broadcast_to(np.asarray(r, dtype=np.float64), (len(xx),)).copy()
        if p == 2:
            radii = np.abs(radii)
        # The launcher uses the first word for the count-to-fill upload token.
        counted = np.empty(len(xx) + 1, dtype=np.int64)
        counts = counted[1:]
        status = launch(state.ctypes, 1, len(xx), 0, xx.ctypes, radii.ctypes, p, 0.0,
                        counts.ctypes, counts.ctypes, counts.ctypes, counted.ctypes)
        if status:
            raise RuntimeError("CUDA driver radius count failed", status)
        if return_length:
            return host_rows(counts, None, False)

        offsets = np.empty(len(xx) + 1, dtype=np.int64)
        offsets[0] = 0
        for i in range(len(xx)):
            if counts[i] > np.iinfo(np.int64).max - offsets[i]:
                raise OverflowError("radius result is too large")
            offsets[i + 1] = offsets[i] + counts[i]
        flat = np.empty(offsets[-1], dtype=np.int64)
        status = launch(state.ctypes, 2, len(xx), len(flat), xx.ctypes, radii.ctypes, p, 0.0,
                        offsets.ctypes, flat.ctypes, counts.ctypes, counted.ctypes)
        if status:
            raise RuntimeError("CUDA driver radius fill failed", status)
        return host_rows(flat, offsets, return_sorted)

    @jitclass([("state", types.uint64[::1]), ("dimensions", types.int64)])
    class QueryTree:
        def __init__(self, state, dimensions):
            self.state = state
            self.dimensions = dimensions

        def query(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
            return query(self.state, self.dimensions, X, k, p, eps, distance_upper_bound)

        def query_parallel(self, X, k=1, p=2.0, eps=0.0, distance_upper_bound=np.inf):
            return self.query(X, k, p, eps, distance_upper_bound)

        def query_radius(self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
            return query_radius(self.state, self.dimensions, X, r, p, eps, return_sorted, return_length)

        def query_radius_parallel(self, X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False):
            return self.query_radius(X, r, p, eps, return_sorted, return_length)

    return QueryTree


def compile_queries(tree, *, stream=None, cache_dir=".cache/native"):
    """Return a native tree handle and its Python-side buffer owners.

    Pass the result's `tree` to a CPU @njit caller and keep the result alive
    until all calls finish. The native tree accepts NumPy input and returns
    host results after synchronizing its stream.
    """
    return _compile_queries(tree, stream=stream, cache_dir=cache_dir, reuse_workspace=False)


def _compile_queries(tree, *, stream=None, cache_dir=".cache/native", reuse_workspace):
    tree = tree._engine
    stream = tree._use_stream(stream)
    dtype = tree._points.dtype.type
    cache_dir = str(Path(cache_dir).resolve())
    native_tree = _native_tree(dtype, cache_dir)
    coordinate = types.float32 if dtype == np.float32 else types.float64
    points = types.Array(coordinate, 2, "C")
    i64 = types.Array(types.int64, 1, "C")
    f64 = types.Array(types.float64, 1, "C")
    common = (points, i64, i64, points, points, points)
    context = int(cuda.current_context().handle)
    state = np.array([
        context, stream.ptr,
        _function(tree._query_kernel, (*common, types.float64, types.float64, types.boolean,
                                        types.Array(types.float64, 2, "C"),
                                        types.Array(types.int64, 2, "C"), i64)),
        _function(tree._count_kernel, (*common, f64, types.float64, i64)),
        _function(tree._fill_kernel, (*common, f64, types.float64, i64, i64)),
        tree._points.data.ptr, tree._ids.data.ptr, tree._axes.data.ptr,
        tree.n, tree.m, tree._axes.size, tree._points.itemsize,
        tree._lower.data.ptr, tree._upper.data.ptr, tree._lower.shape[0], 0, tree._ready.ptr,
    ], dtype=np.uint64)
    owners = (tree, stream)
    if reuse_workspace:
        library = _driver_library(cache_dir)
        workspace = library.gputree_workspace_new(context)
        if not workspace:
            raise MemoryError("could not create CUDA query workspace")
        state[-2] = workspace
        owner = finalize(state, library.gputree_workspace_free, workspace)
        owners += (owner,)
    return NativeQueries(native_tree(state, tree.m), owners)
