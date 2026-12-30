# gputree

**Exact k-d trees on NVIDIA GPUs and multi-core CPUs, for plain Python,
`@numba.njit` functions and `@numba_cuda_mlir.cuda.jit` kernels.**

[![PyPI](https://img.shields.io/pypi/v/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![Python](https://img.shields.io/pypi/pyversions/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/AsierLambarri/gputree/blob/main/LICENSE)

- **One API for GPU and CPU**: [`gpuKDTree`](#numpy-arrays) (aliased as
  `KDTree`) runs on NVIDIA GPUs; [`cpuKDTree`](#cpu-trees-cpukdtree) runs in
  parallel across all CPU cores with `@numba.njit(parallel=True)` and **zero
  CUDA dependencies** (Linux, macOS, Windows). Convert trees between RAM and
  VRAM without rebuilding via `.to_gpu()` / `.to_cpu()`.
- **Drop-in replacement for [numba-kdtree](https://github.com/mortacious/numba-kdtree)**,
  plus a zero-dependency [scikit-learn](https://scikit-learn.org)-compatible
  interface (`gputree.sklearn.gpuKDTree` / `gputree.sklearn.cpuKDTree`).
- **Everywhere you write Python**: NumPy arrays, Numba/CuPy/PyTorch CUDA
  arrays, inside `@njit` functions (**100% native nopython** for `cpuKDTree`),
  and as device functions inside your own `@cuda.jit` kernels.
- **Fast and memory-lean on GPU and CPU**: on an RTX 4060 + 24-thread CPU, with
  a million 3D points and a million queries (NumPy in and out):
  - **`gpuKDTree`**: build **5.3 ms**, 16-NN **17.9 ms**, radius (~32 matches)
    **34.3 ms** — **34× faster than scipy** and **20× faster than
    numba-kdtree** end to end (up to **49× faster than scipy** at 10M points),
    with a **1.8 ms** zero-Numba import, direct `cuLaunchKernel` dispatch,
    3-stream ring + `StagingRing` lookahead D2H pipelining, in-place 32-bit and
    paired GPU sorting (zero `int64` key buffers — **1.97× lower peak VRAM** on
    dense distance-sorted CSR), and bounded CUDA/pinned memory pools keeping
    warm plain-Python GPU RSS down to **295–306 MB** (**-50 to -76 MB** vs
    `0.12.0`).
  - **`cpuKDTree`**: build **17.6 ms** (**7.4× faster than numba-kdtree**,
    **14.0× faster than scipy**), 16-NN **86.3 ms** (**4.2× faster**), radius
    **109 ms** (**6.3× faster**) — **5.5× faster than numba-kdtree** and
    **9.1× faster than scipy** end to end on 3D (and **5.6× / 6.4×** on 6D,
    scaling cleanly across general dimensions up to 20D+ with zero hardcoded
    high-D paths; [details](#performance)).

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Performance](#performance)
- [Usage](#usage): [NumPy arrays](#numpy-arrays) · [`Rows`](#radius-results-rows) ·
  [`@njit` & `gputree.cpu`](#inside-njit-functions) · [scikit-learn](#the-scikit-learn-interface) ·
  [device arrays](#device-arrays) · [CUDA kernels](#inside-cuda-kernels)
- [Conventions](#conventions)
- [Examples](#examples) · [Development](#development) · [License](#license)

## Install

```sh
python -m pip install gpu-kdtree
```

The package is published on PyPI as `gpu-kdtree` (the name `gputree` belongs to
an unrelated project) and imported as `gputree`.

| Requirement | Details |
| --- | --- |
| OS | Linux (CPU + GPU), macOS & Windows (CPU-only via `cpuKDTree`) |
| GPU (optional) | NVIDIA GPU with a CUDA 13 driver (`>= r580`, Linux) for `gpuKDTree` / `gputree.cuda` |
| Python | 3.12–3.15 |
| Dependencies | NumPy (`>=2.0`), Numba (`>=0.68`); on Linux also `numba-cuda-mlir[cu13]` (`>=0.6.1`) and `cuda-core[cu13]` (`>=1.3`) |
| Optional extras | CuPy is **not** required by `gputree`; optional test, benchmark and notebook extras can be installed with `pip install "gpu-kdtree[test]"`, `"[benchmarks]"` or `"[examples]"` |

The first call in a fresh environment compiles Numba CPU or CUDA kernels, which
takes a few seconds. Numba caches every kernel on disk (in `NUMBA_CACHE_DIR` or
alongside the package), so later processes start quickly. CUDA modules are
imported lazily, so `from gputree import cpuKDTree` works cleanly without a GPU
or CUDA driver.

## Quick start

```python
import numpy as np
from gputree import cpuKDTree, gpuKDTree  # KDTree is an alias for gpuKDTree

points = np.random.default_rng(0).random((1_000_000, 3), dtype=np.float32)
queries = np.random.default_rng(1).random((1_000_000, 3), dtype=np.float32)

tree = gpuKDTree(points)                                # or cpuKDTree(points)
distances, indices, counts = tree.query(queries, k=16)  # squared distances
neighbors, counts = tree.query_radius(queries, r=0.02)  # one row per query
neighbors[0]                                            # a NumPy view
counts = tree.query_length(queries, r=0.02)             # counts only

cpu_tree = tree.to_cpu()                                # zero-rebuild RAM <-> VRAM transfer
```

> **Important:** Every distance `gputree` returns is a **squared** Euclidean
> distance, unlike `numba-kdtree`, `scipy` and `scikit-learn` (take `np.sqrt`
> if you need plain distances). The inputs `r` and `distance_upper_bound`
> remain plain distances.

## Performance

![gputree 0.13.1 benchmark comparison on RTX 4060 and 24-thread CPU](https://raw.githubusercontent.com/AsierLambarri/gputree/main/docs/assets/benchmark.png)

Warm medians on an NVIDIA GeForce RTX 4060 with a 24-thread CPU (`0.13.1`,
`numba-cuda-mlir 0.6.1` + CUDA 13); uniform float32 points, 1,048,576 random
queries, `k = 16` and a radius holding about 32 matches per query. Build times
include copying points to the GPU for `gpuKDTree`; query times include copying
queries and results. Every CPU library uses all 24 threads (`cpuKDTree` via
`NUMBA_NUM_THREADS`, `scipy` with `workers=-1`, `numba-kdtree`'s parallel
methods). The ratio after a total is how many times longer it takes than
`gpuKDTree`. Reproduce with
[`benchmarks/compare.py`](https://github.com/AsierLambarri/gputree/blob/main/benchmarks/compare.py).

### Against CPU libraries (NumPy in, NumPy out)

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree** | **0.86 ms** | **16.5 ms** | **30.1 ms** | **47.5 ms** |
|  | **cpuKDTree (24T)** | **3.33 ms** | **88.2 ms** | **85.3 ms** | **177 ms (3.7×)** |
|  | numba-kdtree (24T) | 9.97 ms | 199 ms | 385 ms | 595 ms (13×) |
|  | scipy cKDTree (24T) | 17.0 ms | 156 ms | 1.24 s | 1.42 s (30×) |
| 1,048,576 × 3D | **gpuKDTree** | **5.29 ms** | **17.9 ms** | **34.3 ms** | **57.5 ms** |
|  | **cpuKDTree (24T)** | **17.6 ms** | **86.3 ms** | **109 ms** | **213 ms (3.7×)** |
|  | numba-kdtree (24T) | 131 ms | 362 ms | 684 ms | 1.18 s (20×) |
|  | scipy cKDTree (24T) | 247 ms | 267 ms | 1.42 s | 1.93 s (34×) |
| 10,000,000 × 3D | **gpuKDTree** | **61.0 ms** | **21.4 ms** | **42.3 ms** | **125 ms** |
|  | **cpuKDTree (24T)** | **245 ms** | **157 ms** | **275 ms** | **677 ms (5.4×)** |
|  | numba-kdtree (24T) | 1.62 s | 474 ms | 786 ms | 2.88 s (23×) |
|  | scipy cKDTree (24T) | 3.90 s | 469 ms | 1.72 s | 6.08 s (49×) |
| 1,048,576 × 6D | **gpuKDTree** | **9.03 ms** | **98.7 ms** | **196 ms** | **304 ms** |
|  | **cpuKDTree (24T)** | **23.3 ms** | **553 ms** | **550 ms** | **1.13 s (3.7×)** |
|  | numba-kdtree (24T) | 137 ms | 2.15 s | 4.06 s | 6.35 s (21×) |
|  | scipy cKDTree (24T) | 288 ms | 2.55 s | 4.37 s | 7.21 s (24×) |

### CPU-only comparison (`cpuKDTree` vs `numba-kdtree` and `scipy`)

![gputree 0.13.1 cpuKDTree vs numba-kdtree and scipy cKDTree on 24 threads](https://raw.githubusercontent.com/AsierLambarri/gputree/main/docs/assets/benchmark_cpu.png)

`cpuKDTree` beats both `numba-kdtree` and `scipy cKDTree` on every single
operation across all four workloads (**3.0×–7.4×** faster builds, **2.3×–4.2×**
faster k-NN, and **2.9×–7.4×** faster radius search than `numba-kdtree`;
**6.4×–9.1×** faster end to end than `scipy`). Control parallelism globally
with `numba.set_num_threads(n)` or `NUMBA_NUM_THREADS`.

### Against cudaKDTree (data on the GPU)

[cudaKDTree](https://github.com/ingowald/cudaKDTree) (commit `37ce4c3`) timed
from C++, against `gputree`'s device calls (`gpuKDTree` on a device array,
`gputree.cuda.device_query` and `device_query_radius`), on the same points and
queries. Each cudaKDTree cell is its fastest variant (fixed or heap candidate
list; stack or closest-corner tracking walk); its fastest k-NN variant returns
sorted rows like `gputree`, and its radius search runs the count, scan and fill
that a CSR result needs.

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (device)** | **0.75 ms** | **14.6 ms** | **24.9 ms** | **40.3 ms** |
|  | cudaKDTree | 3.5 ms | 14.6 ms | 29.7 ms | 47.8 ms (1.2×) |
| 1,048,576 × 3D | **gpuKDTree (device)** | **4.20 ms** | **15.9 ms** | **27.9 ms** | **48.0 ms** |
|  | cudaKDTree | 52.9 ms | 15.4 ms | 32.2 ms | 101 ms (2.1×) |
| 10,000,000 × 3D | **gpuKDTree (device)** | **50.0 ms** | **18.5 ms** | **35.0 ms** | **103 ms** |
|  | cudaKDTree | 671 ms | 52.4 ms | 106 ms | 829 ms (8.0×) |
| 1,048,576 × 6D | **gpuKDTree (device)** | **6.54 ms** | **94.6 ms** | **190 ms** | **291 ms** |
|  | cudaKDTree | 225 ms | 371 ms | 665 ms | 1.26 s (4.3×) |

### Memory footprint, compile times & startup

Isolated per-process measurements (`VmHWM` for CPU RSS, `CU_MEMPOOL_ATTR_USED_MEM_HIGH`
for GPU pool peak VRAM, RTX 4060 + 24-thread CPU, `0.10.1 / 0.12.0 → 0.13.0`):

| Workload | Speed | Peak RSS / VRAM |
| --- | --- | --- |
| `import gputree` (warm, plain Python) | `107 → 1.84 ms` (**58×** vs `0.12.0`, **215×** vs `0.10.1`) | RSS `126 → 27.6 MB` (zero `numba`/`llvmlite` on GPU) |
| `cpuKDTree` build (`1M / 5M × 3D`) | `25.4 → 17.8 ms` (**1.43×**) / `146 → 94.3 ms` (**1.55×**) | RSS `376 → 198 MB` (**1.90×**) / `636 → 314 MB` (**2.03×**) |
| `cpuKDTree` dense distance-sorted radius (`500k × 3D`, ~150 hits) | `355 → 192 ms` (**1.85×** vs `0.12.0`; up to **4.56×** diverse) | RSS `471 MB` (block-sliced `d2` + packed bucket sort) |
| `cpuKDTree` single-threaded (`T = 1`, `1M × 3D`) | `length` **2.48×**, `k = 16` **1.56×**, `radius` **1.27×** vs `0.12.0` | L2-local cell-batched traversal enabled on `T = 1` |
| `gputree.sklearn` `query_radius` (`100k × 3D`, sorted + dist) | GPU `34.6 → 17.8 ms` (**1.94×**) / CPU `44.2 → 26.7 ms` (**1.66×**) | Cached NumPy C-API object-view builder |
| `gpuKDTree` dense self-radius (`500k × 3D`, ~150 hits, `dist+d2`, NumPy) | `110.3 → 73.7 ms` (**1.50×** vs `0.12.0`) | Pool reserved `576 → 320 MB` (**1.80×**), RSS `921 → 869 MB` |
| `gpuKDTree` dense self-radius (`500k × 3D`, ~150 hits, `dist+d2`, device) | `29.3 ms` (giant-row OOD `48.6 → 24.5 ms`, **1.98×**) | Peak VRAM `1,115 → 565.5 MB` (**1.97× smaller** via in-place `sort_pairs`) |
| `gpuKDTree` dense self-radius (`500k × 3D`, ~150 hits, index, NumPy) | `54.8 → 35.3 ms` (**1.55×** vs `0.10.1`) | VRAM `846 → 57.6 MB` (**14.7×**), RSS `692 → 588 MB` (**-54 MB** vs `0.12.0`) |
| `gpuKDTree` cold / warm start (`import` + build + k-NN + radius) | `28.6 → 11.1 s` (**2.57×**) / `0.544 → 0.351 s` (**1.55×**) | Compile RSS `1,702 → 582 MB` (**2.92×**); warm RSS `371 → 296 MB` (**-75 MB**) |
| `@njit` end-to-end cold / warm compile | `68.5 → 13.0 s` (**5.27×**) / `12.8 → 0.84 s` (**15.2×**, **3.9×** vs `0.12.0`) | Compile RSS `611 → 364 MB` (**1.68×**); warm RSS `187 MB` |

### Small batches

A call has a small fixed overhead that matters only for tiny batches: a single
k-NN query takes ~0.04 ms on device arrays and ~0.07 ms from NumPy to NumPy
(including host–device copies), and a single radius query ~0.11 ms. Large host
batches are split into up to 8 chunks cycled across a 3-stream non-blocking
ring (with a pinned `StagingRing` for pageable D2H lookahead) so copies and
kernels overlap while bounding live VRAM; small host batches bypass pipelining
to keep latency low.

See [`benchmarks/RESULTS.md`](https://github.com/AsierLambarri/gputree/blob/main/benchmarks/RESULTS.md)
for sizes from 1,000 to 10,000,000 points, both walks, Python vs `@njit` vs
device timings, device functions and release history.

## Usage

### NumPy arrays

`gputree.KDTree` follows `numba_kdtree.KDTree` and supports standard `pickle`
and `copy`:

| Call | Returns |
| --- | --- |
| `KDTree(data)` | A tree of the `(n, m)` points, built on the GPU |
| `query(X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, return_sorted=True, walk="auto")` | `(distances, indices, counts)` of shapes `(q, k)`, `(q, k)`, `(q,)`; missing neighbors are `inf` and `-1` |
| `query_radius(X, r, p=2.0, eps=0.0, return_sorted=False, walk="auto", return_distance=False)` | `(indices, counts)`, or `(distances, indices, counts)` with `return_distance=True`; rows are [`Rows`](#radius-results-rows) |
| `query_length(X, r, p=2.0, eps=0.0, walk="auto")` | `counts` alone, several times faster than listing matches (replaces `return_length=True`) |
| `query_parallel`, `query_radius_parallel` | Aliases: every query already runs in parallel on the GPU |
| `data`, `idx`, `size` | Cached float32 points in original order (do not mutate), original indices in tree order, and point count |

- `X` holds the query points (NumPy or CUDA arrays), read as rows of `m`
  coordinates. `r` is a scalar radius or one per query; its magnitude is used.
- `return_sorted` orders each row. For `query`, rows are sorted by squared
  distance unless `False`. For `query_radius`, `False` (default) leaves order
  unspecified (fastest); `True` or `"index"` sorts by original index, and
  `"distance"` sorts by squared distance, breaking ties by original index.
  Sorting runs on the GPU; any other value raises `ValueError`.
- `walk` chooses how the GPU walks the tree (see [Walks](#walks)).

### CPU trees: `cpuKDTree`

`gputree.cpuKDTree` (and `gputree.sklearn.cpuKDTree`) provides the exact same
interface on multi-core CPUs with **zero CUDA requirement** (Linux, macOS,
Windows):

```python
import numba
from gputree import cpuKDTree, gpuKDTree

numba.set_num_threads(8)                 # global parallelism control (or NUMBA_NUM_THREADS)
cpu_tree = cpuKDTree(points)             # parallel box-tree build on CPU
distances, indices, counts = cpu_tree.query(queries, k=16)
rows, counts = cpu_tree.query_radius(queries, r=0.02)

gpu_tree = cpu_tree.to_gpu()             # zero-rebuild upload to GPU
back_on_cpu = gpu_tree.to_cpu()          # zero-rebuild download to RAM
```

- Inside `@njit` and `@njit(nogil=True)` functions, `cpuKDTree` compiles **100%
  natively in nopython mode** (zero `objmode` transitions), and `gputree.cpu`
  exposes zero-allocation per-query primitives (`nearest`, `nearest_k`,
  `radius_count`, `radius_fill`, `radius_next`), zero-copy read-only tree views
  (`HostView`, `host_view`), and box-tree layout helpers (`leaf_count`,
  `bucket_count`, `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows`) for
  tight `@njit(nogil=True, parallel=True)` loops and custom dual-tree /
  interior-box algorithms.
- Spatially coherent tiles (Morton-ordered tiles, localized ROIs) anchor
  cell-batched traversal at the tile's lowest common ancestor with adaptive
  cell depths and balanced task splitting, while tiny batches (`n_q <= 16`)
  take a fused single-call `nogil=True` serial path.

### Radius results: `Rows`

`query_radius` returns `gputree.Rows`: an `(n,)` sequence of 1-D NumPy views,
matching `numba-kdtree`'s per-query list semantics without allocating one
Python object per query. It stores one flat array (`rows.values`) sliced at
`rows.offsets`: `rows[i]` is a writable NumPy view, `rows[a:b]` returns a
sliced `Rows`, and `rows.counts` returns the row lengths. Rows do not overlap,
so writing to one never affects another; any retained view keeps the backing
buffer alive (call `rows[i].copy()` to keep one row alone).

### Inside `@njit` functions

```python
from numba import njit
from gputree import KDTree

@njit
def neighbors(points, radius):
    tree = KDTree(points)  # construction runs in object mode
    return tree, tree.query_radius_parallel(points, radius, return_sorted=True)

tree, (rows, counts) = neighbors(points, 0.01)
```

Trees can be passed to, constructed in and returned from `@njit` functions;
searches dispatch onto the GPU at full speed. `Rows` unboxes natively in
compiled code, where `rows[i]`, `len(rows)` and `rows.counts` compile to direct
array operations. Inside `@njit`, `return_distance` must be a compile-time
constant.

#### Zero-allocation CPU primitives (`gputree.cpu`)

For tight per-point `@njit` or `@njit(parallel=True)` `prange` loops on
`cpuKDTree` (such as graph crawlers, iterative solvers, or streaming
union-find/force accumulation), `gputree.cpu` mirrors `gputree.cuda`'s
per-query primitives with **zero NRT heap allocations per query**, **zero
in-loop atomic refcount traffic**, exact 0-ULP float32 FMA parity,
cross-process `@njit(cache=True)` reload, and **zero CUDA imports**:

```python
import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange
from gputree import cpu as gcpu, cpuKDTree

@njit(parallel=True)
def stream_neighbor_sums(tree, queries, r):
    out = np.empty(queries.shape[0], dtype=np.int64)
    for i in prange(queries.shape[0]):
        acc = np.int64(0)
        node, prev, row = np.int32(0), np.int32(-1), np.int32(0)
        while node >= 0:
            idx, node, prev, row = gcpu.radius_next(
                tree, queries[i], r, node, prev, row
            )
            if idx >= 0:
                acc += idx
        out[i] = acc
    return out
```

| Function | Behavior |
| --- | --- |
| `nearest(tree, point, distance_upper_bound=inf)` | Returns `(squared_distance, index)` as `(float32, int32)`, or `(inf, -1)` |
| `nearest_k(tree, point, distances, indices, distance_upper_bound=inf)` | Uses caller-owned `(distances, indices)` directly as the max-heap (unbounded `k`, sorted ascending) and returns `found` (`int32`) |
| `radius_count(tree, point, r)` | Returns exact match count (`int32`) with whole-subtree box acceptance |
| `radius_fill(tree, point, r, indices, distances=None)` | Single-pass fill into caller-owned buffer(s); truncates safely on overflow and always returns the exact total match count (`int32`) |
| `radius_next(tree, point, r, node=0, previous=-1, row=0, return_distance=False)` | Stack-free 3-int-state streaming iterator (`O(1)` scratch, zero CSR memory); returns `(index, node, previous, row)` or `(squared_distance, index, node, previous, row)` when `return_distance=True` |

### The scikit-learn interface

```python
from gputree.sklearn import KDTree as SklearnKDTree

tree = SklearnKDTree(points)
distances, indices = tree.query(queries, k=16)
indices, distances = tree.query_radius(
    queries, 0.02, return_distance=True, sort_results=True
)
counts = tree.query_radius(queries, 0.02, count_only=True)
```

`gputree.sklearn.KDTree` follows `sklearn.neighbors.KDTree` for `query`,
`query_radius`, `pickle` and `copy` — **without requiring `scikit-learn` to be
installed** (kernel density and two-point correlation are not included).
Distances are float32 and squared, indices are int32, and negative radii match
no points. `query_radius` returns object arrays of 1-D views ordered by
original index (or by squared distance with `sort_results=True`), sorted on the
GPU. Only the Euclidean metric is supported for now: `"euclidean"`, `"l2"`, or
`"minkowski"` / `"p"` with `p = 2`.

### Device arrays

`gputree.cuda` keeps whole batches resident on the GPU:

```python
from numba_cuda_mlir import cuda
from gputree import cuda as gpu

device_points = cuda.to_device(points)
tree = KDTree(device_points)

distances, indices, counts = gpu.device_query(tree, device_points[:1000], k=4)
matches, counts, offsets = gpu.device_query_radius(
    tree, device_points[:1000], 0.01, return_sorted=True
)
first_row = matches[offsets[0]:offsets[1]]
counts_only = gpu.device_query_length(tree, device_points[:1000], 0.01)
```

| Call | Returns |
| --- | --- |
| `device_query(tree, X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, *, stream=None, out=None, return_sorted=True, walk="auto")` | `(distances, indices, counts)` as Numba device arrays |
| `device_query_radius(tree, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None, counts=None, return_sorted=False, walk="auto", return_distance=False, distances=None)` | `(indices, counts, offsets)`, or `(distances, indices, counts, offsets)` in CSR form (`offsets[-1]` is the total) |
| `device_query_length(tree, X, r, p=2.0, eps=0.0, *, stream=None, out=None, walk="auto")` | `counts` as a Numba device array |
| `trim_pool(min_bytes_to_keep=0, *, device=None)` | Releases already-retired idle slabs from the CUDA default memory pool without synchronizing |
| `set_pool_release_threshold(threshold, *, device=None)` | Sets `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` on the CUDA default pool |

- Inputs accept any object implementing the CUDA Array Interface (Numba, CuPy,
  PyTorch, …). Results are Numba device arrays (view zero-copy via
  `cupy.asarray(result)` or `torch.as_tensor(result)`).
- `stream` accepts Numba, CuPy, PyTorch, `cuda.core` streams, objects with
  `__cuda_stream__`, or raw handles (defaults to the legacy default stream).
- Device coordinates are not checked for NaN to avoid host synchronization.
- Caller buffers: `out=(distances, indices, counts)` for `device_query`,
  `out=counts` for `device_query_length`, and `offsets`, `indices`, `counts`
  and `distances` for `device_query_radius`. Supplying `offsets`, `indices` and
  `counts` (plus `distances` when requested) runs tiled searches with **zero
  device allocations and zero host synchronizations**; on overflow
  (`offsets[-1] > indices.size`), `indices` and `distances` are left untouched
  and `offsets` stays valid.
- Pool management: `Engine.__del__` never calls `cuMemPoolTrimTo` mid-loop,
  keeping iterative GPU rebuilds free of slab-thrashing stalls; call
  `gputree.cuda.trim_pool(0)` after synchronizing streams to reclaim idle VRAM
  explicitly, or tune automatic retention via
  `gputree.cuda.set_pool_release_threshold(...)`.
- Sorting runs in place on the GPU without host synchronization or temporary
  `int64` key buffers: index-sorted searches without distances sort `indices`
  in place in 32 bits (`sort_indices`), and distance-sorted or
  `return_distance=True` sorted searches sort `(distances, indices)` in place
  via paired warp/block bitonic networks (`sort_pairs`, with shared-memory
  tiling for giant CSR rows).

### Inside CUDA kernels

```python
import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.types import float32, int32
from gputree import cuda as gpu

K = 4

@cuda.jit(extensions=[gpu.tree_argument], lto=True)
def search(tree, queries, output):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        distances = cuda.local.array(K, float32)
        indices = cuda.local.array(K, int32)
        gpu.nearest_k(tree, queries[i], distances, indices)
        output[i, 0] = indices[0]
        output[i, 1] = gpu.radius_count(tree, queries[i], 0.01)

output = cuda.device_array((1000, 2), dtype=np.int32)
search[8, 128](tree, device_points[:1000], output)
```

Device functions, called by one thread per query:

| Function | Behavior |
| --- | --- |
| `nearest(view, point, distance_upper_bound=inf)` | Returns `(squared_distance, index)` as `(float32, int32)`, or `(inf, -1)` |
| `nearest_k(view, point, distances, indices, distance_upper_bound=inf)` | Fills float32 `distances` (squared) and int32 `indices` of length `k`, sorted by distance, and returns the count found (`inf` / `-1` in unused slots) |
| `radius_count(view, point, r)` | Returns the number of points within `r` as `int32` |
| `radius_fill(view, point, r, indices, distances=None)` | Single-pass fill into caller-owned buffer(s); truncates safely on overflow and always returns the exact total match count (`int32`) |
| `radius_next(view, point, r, node=0, previous=-1, row=0, return_distance=False)` | Returns `(index, node, previous, row)` (or `(squared_distance, index, node, previous, row)` when `return_distance=True`): the next match and updated walk state |

`radius_next` yields matches one at a time in constant state (start at
`(0, -1, 0)` and stop when `node < 0`, which comes with `index == -1`):

```python
node, previous, row = 0, -1, 0
while node >= 0:
    match, node, previous, row = gpu.radius_next(tree, point, r, node, previous, row)
    if match >= 0:
        ...  # use match
```

- `point` is any 1-D array of at least `m` coordinates of any real dtype
  (global row or local array), converted to float32.
- `k` in `nearest_k` has no upper limit because the candidate heap lives in
  your `(distances, indices)` arrays; `cuda.local.array` is fastest for small
  `k`.
- `nearest`, `nearest_k`, `radius_count` and `radius_fill` share the exact
  stack walk and result objects of `device_query(..., walk="stack")`,
  `device_query_length(..., walk="stack")` and
  `device_query_radius(..., walk="stack", return_sorted=False)`, producing
  bit-identical results at the same speed (`nearest` and `nearest_k(k=1)` also
  agree on ties).
- `radius_next` runs the stack-free walk and visits matches in the order of an
  unsorted `device_query_radius(..., walk="stack")`.
- Box-tree layout helpers (`gpu.leaf_count`, `gpu.bucket_count`,
  `gpu.leaf_depth`, `gpu.bucket_depth`, `gpu.leaf_start`, `gpu.node_rows`) are
  exported for both host code and `@cuda.jit` kernels inspecting `DeviceView`
  boxes and leaves directly.
- Tip: pass `lto=True` to `@cuda.jit(...)` in your own `numba-cuda-mlir`
  kernels for whole-program device LTO (lower register usage and higher SM
  occupancy, especially when calling `build_block` or warp primitives).
- Without `tree_argument`, pass `gpu.device_view(tree, stream)` and keep `tree`
  alive until the kernel completes. Inside kernels that build or slice views
  directly, construct the view with `gpu.DeviceView.for_dimensions(m)` bound to
  a module-level name so Numba compiles for dimension `m`.

<details>
<summary><strong>Advanced: building trees inside a CUDA kernel (<code>build_block</code> / <code>build_block_into</code>)</strong></summary>

`gpu.build_block(points, view)` builds a tree of up to 1,024 finite points
cooperatively across all threads of one block (block size must be a multiple of
32; `view.points` must not overlap `points`), sized with `gpu.leaf_count(n)`
and `gpu.bucket_count(n)`:

```python
import numpy as np
from numba_cuda_mlir import cuda
from numba_cuda_mlir.types import float32, int32
from gputree import cuda as gpu

n, m = 1000, 3
leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
view = gpu.DeviceView(  # host-built: type carries m = 3
    points=cuda.device_array((n, m), np.float32),
    indices=cuda.device_array(n, np.int32),
    lower=cuda.device_array((m, 2 * leaves), np.float32),
    upper=cuda.device_array((m, 2 * leaves), np.float32),
    split_axes=cuda.device_array(buckets, np.int32),
    split_values=cuda.device_array(buckets, np.float32),
)

@cuda.jit
def build_and_search(source, view, nearest_other):
    tree = gpu.build_block(source, view)
    d2 = cuda.local.array(2, float32)
    idx = cuda.local.array(2, int32)
    for row in range(cuda.threadIdx.x, source.shape[0], cuda.blockDim.x):
        gpu.nearest_k(tree, source[row], d2, idx)  # idx[0] is self, idx[1] is nearest neighbor
        nearest_other[row] = idx[1]

source = cuda.to_device(np.random.default_rng(1).random((n, m), dtype=np.float32))
nearest_other = cuda.device_array(n, np.int32)
build_and_search[1, 256](source, view, nearest_other)
```

To build one tree per block from sliced arrays, bind the dimension class at
module scope:

```python
View3 = gpu.DeviceView.for_dimensions(3)

@cuda.jit
def build_per_block(sources, points, indices, lower, upper, axes, values):
    block = cuda.blockIdx.x
    view = View3(
        points[block], indices[block], lower[block], upper[block],
        axes[block], values[block],
    )
    tree = gpu.build_block(sources[block], view)
    ...
```

For trees larger than 1,024 points inside one block, call
`gpu.build_block_into(points, view, positions, work, state)` with per-block
global scratch: `positions` (`int32`, shape `(2, n)`), `work` (`int32`, length
`n`) and `state` (`int64`, length `n // 4 + 16`).

</details>

## Conventions

### Types

`gputree` uses `float32` and `int32` throughout. Points and queries may be any
real (floating or integer) arrays on host or device and are converted to
`float32`; radii may be Python numbers or floating arrays of any precision and
are converted to `float32`. Values overflowing `float32` become infinite and
are rejected as non-finite; booleans and complex numbers raise `TypeError`.

Every output is `float32` (`data`, distances), `int32` (indices, counts, `idx`),
or `int64` (CSR radius `offsets`) across Python, `@njit`, scikit-learn and
`gputree.cuda`. Trees hold at most `2**31 - 1` points, while CSR radius queries
use 64-bit offsets and support graphs exceeding `2**31` total edges. Pickles of
`float64` trees from earlier versions convert automatically on load.

### Distances and ties

- Points are ranked by squared Euclidean distance evaluated in `float32` with
  fused multiply-adds. **Every returned distance is that squared distance**
  across every interface (take `np.sqrt` for plain distances).
- Equal distances are returned in tree order. `distance_upper_bound` is strict
  (`d < bound`); radius `r` is inclusive (`d <= r`).
- Only the Euclidean norm (`p = 2`) is supported for now; other values raise
  `ValueError`.

Results are independent of batch size. Libraries with different rounding (e.g.
float64 `scipy` or `numba-kdtree`) can disagree on points within float32
rounding error of a radius boundary or tie.

### Walks

Every batched search (`query`, `query_radius`, `query_length`, scikit-learn
methods, and `gputree.cuda.device_*`, including in `@njit`) accepts
`walk="auto"`:

| `walk` | How the GPU walks the tree |
| --- | --- |
| `"stack"` | One CUDA thread per query (cudaKDTree's stack walk) |
| `"warp"` | One 32-thread warp per query; serves `k <= 64` (up to 2 sorted keys per lane) and all radius searches; raises `ValueError` for `k > 64` |
| `"auto"` (default) | `"stack"` for `k > 64`; `"warp"` for small batches (`<= 4,096` queries, both k-NN and radius), for heavy trees (`m >= 5` or `n >= 2**21`, except large `k = 1` batches on light-count 5D trees; all 6D+ `k = 1` use `"warp"`), for `8 <= k <= 64` in 3D/4D (`16 <= k <= 64` in 1D/2D) on light trees, and for light-tree radius counts (using local upper-tree box density: `expected_hits >= 32` in 3D, `128` in 1D/2D, `16` in 4D) and fills (`mean_hits >= 20` in 3D, `40` in 1D/2D, `12` in 4D, with coarse ~2× leaves in `<= 4D` above 64 hits); `"stack"` otherwise |

On `cpuKDTree`, `walk` is validated (`"auto"`, `"stack"`, `"warp"`) for full API
parity with `gpuKDTree` and always runs the optimal parallel CPU traversal.

### Differences from numba-kdtree

- The constructor is `KDTree(data)` with a fixed balanced box-tree layout
  (leaves of 32–64 points, buckets of 4–8, widest-axis median splits, ties
  broken by original index); `leafsize`, `compact`, `balanced` and `root_bbox`
  are not used.
- Returned distances are squared `float32`, and indices/counts are `int32`.
- `query_radius` returns `(indices, counts)` (or `(distances, indices, counts)`
  when `return_distance=True`) as [`Rows`](#radius-results-rows);
  `query_length` replaces `return_length=True`.
- `query` and `query_radius` accept `walk`; `query` also accepts
  `return_sorted` (True by default).
- `eps` is validated and ignored; `p` must be `2`.

## Examples

[`examples/gputree_tour.ipynb`](https://github.com/AsierLambarri/gputree/blob/main/examples/gputree_tour.ipynb)
exercises every mode (Python NumPy, `gputree.sklearn`, device arrays, `@njit`
and `@cuda.jit` kernels including `build_block`) on a million points, validates
results against `scipy`, and plots timings and scaling.

## Development

```sh
conda create -n gputree -c conda-forge python=3.15 pip
conda activate gputree
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v                 # requires a CUDA GPU
python -m pip install -e ".[benchmarks]"
NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py
```

- [`CHANGELOG.md`](https://github.com/AsierLambarri/gputree/blob/main/CHANGELOG.md) — version history and migration guides.
- [`DESIGN.md`](https://github.com/AsierLambarri/gputree/blob/main/DESIGN.md) — architecture, tree layout, GPU builder, traversals and stream pipeline.
- [`benchmarks/RESULTS.md`](https://github.com/AsierLambarri/gputree/blob/main/benchmarks/RESULTS.md) — detailed benchmark tables across sizes, walks and versions.

## License

`gputree` is free software under the GNU General Public License, version 3
([`LICENSE`](https://github.com/AsierLambarri/gputree/blob/main/LICENSE)). Its
thread-per-query walks and candidate lists are ported from
[cudaKDTree](https://github.com/ingowald/cudaKDTree) by Ingo Wald under the
Apache License 2.0; [`NOTICE`](https://github.com/AsierLambarri/gputree/blob/main/NOTICE)
lists what was adapted and
[`LICENSES/Apache-2.0.txt`](https://github.com/AsierLambarri/gputree/blob/main/LICENSES/Apache-2.0.txt)
holds that license.
