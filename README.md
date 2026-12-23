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
    **33.9 ms** — **34× faster than scipy** and **17× faster than
    numba-kdtree** end to end (up to **49× faster than scipy** at 10M points),
    with a 3-stream ring pipeline, in-place 32-bit index sorting, direct warm
    CUBIN loading, and `cuMemFreeHost`-backed LRU pinned pooling keeping
    host-query peak VRAM down to **36–58 MB** (up to **14.7× lower VRAM** than
    `0.10.1`) and warm GPU RSS **42–51 MB lower** than `0.11.0`.
  - **`cpuKDTree`**: build **20.1 ms** (**6.5× faster than numba-kdtree**),
    16-NN **94.7 ms** (**2.9× faster**), radius **115 ms** (**5.1× faster**) —
    **4.3× faster than numba-kdtree** and **8.3× faster than scipy** end to end
    on CPU alone, with **1.3×–2.0× lower peak RSS** ([details](#performance)).

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Performance](#performance)
- [Usage](#usage): [NumPy arrays](#numpy-arrays) · [`Rows`](#radius-results-rows) ·
  [`@njit`](#inside-njit-functions) · [scikit-learn](#the-scikit-learn-interface) ·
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

![gputree 0.12.0 benchmark comparison on RTX 4060 and 24-thread CPU](https://raw.githubusercontent.com/AsierLambarri/gputree/main/docs/assets/benchmark.png)

Warm medians on an NVIDIA GeForce RTX 4060 with a 24-thread CPU (`0.12.0`,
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
| 100,000 × 3D | **gpuKDTree** | **0.90 ms** | **16.6 ms** | **28.8 ms** | **46.3 ms** |
|  | **cpuKDTree (24T)** | **3.37 ms** | **93.6 ms** | **86.9 ms** | **184 ms (4.0×)** |
|  | numba-kdtree (24T) | 9.76 ms | 203 ms | 382 ms | 595 ms (13×) |
|  | scipy cKDTree (24T) | 17.0 ms | 155 ms | 1.23 s | 1.40 s (30×) |
| 1,048,576 × 3D | **gpuKDTree** | **5.31 ms** | **17.9 ms** | **33.9 ms** | **57.2 ms** |
|  | **cpuKDTree (24T)** | **20.1 ms** | **94.7 ms** | **115 ms** | **230 ms (4.0×)** |
|  | numba-kdtree (24T) | 130 ms | 278 ms | 583 ms | 991 ms (17×) |
|  | scipy cKDTree (24T) | 239 ms | 273 ms | 1.40 s | 1.92 s (34×) |
| 10,000,000 × 3D | **gpuKDTree** | **61.2 ms** | **21.2 ms** | **41.4 ms** | **124 ms** |
|  | **cpuKDTree (24T)** | **275 ms** | **150 ms** | **278 ms** | **703 ms (5.7×)** |
|  | numba-kdtree (24T) | 1.62 s | 472 ms | 804 ms | 2.90 s (23×) |
|  | scipy cKDTree (24T) | 3.91 s | 471 ms | 1.70 s | 6.07 s (49×) |
| 1,048,576 × 6D | **gpuKDTree** | **9.07 ms** | **99.6 ms** | **196 ms** | **304 ms** |
|  | **cpuKDTree (24T)** | **27.2 ms** | **740 ms** | **997 ms** | **1.76 s (5.8×)** |
|  | numba-kdtree (24T) | 129 ms | 2.16 s | 4.03 s | 6.32 s (21×) |
|  | scipy cKDTree (24T) | 288 ms | 2.58 s | 4.42 s | 7.28 s (24×) |

### CPU-only comparison (`cpuKDTree` vs `numba-kdtree` and `scipy`)

![gputree 0.12.0 cpuKDTree vs numba-kdtree and scipy cKDTree on 24 threads](https://raw.githubusercontent.com/AsierLambarri/gputree/main/docs/assets/benchmark_cpu.png)

`cpuKDTree` beats both `numba-kdtree` and `scipy cKDTree` on every single
operation across all four workloads (**2.9×–6.5×** faster builds, **2.2×–3.2×**
faster k-NN, and **2.9×–5.1×** faster radius search than `numba-kdtree`;
**4.1×–8.6×** faster end to end than `scipy`). Control parallelism globally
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
| 100,000 × 3D | **gpuKDTree (device)** | **0.80 ms** | **14.6 ms** | **22.9 ms** | **38.4 ms** |
|  | cudaKDTree | 3.5 ms | 14.6 ms | 29.7 ms | 47.8 ms (1.2×) |
| 1,048,576 × 3D | **gpuKDTree (device)** | **4.25 ms** | **15.9 ms** | **27.0 ms** | **47.2 ms** |
|  | cudaKDTree | 52.9 ms | 15.4 ms | 32.2 ms | 101 ms (2.1×) |
| 10,000,000 × 3D | **gpuKDTree (device)** | **49.7 ms** | **18.4 ms** | **35.0 ms** | **103 ms** |
|  | cudaKDTree | 671 ms | 52.4 ms | 106 ms | 830 ms (8.0×) |
| 1,048,576 × 6D | **gpuKDTree (device)** | **6.54 ms** | **94.6 ms** | **190 ms** | **291 ms** |
|  | cudaKDTree | 225 ms | 371 ms | 665 ms | 1.26 s (4.3×) |

### Memory footprint, compile times & startup

Isolated per-process measurements (`VmHWM` for CPU RSS, `CU_MEMPOOL_ATTR_USED_MEM_HIGH`
for GPU pool peak VRAM, RTX 4060 + 24-thread CPU, `0.10.1 → 0.12.0`):

| Workload | Speed (`0.10.1 → 0.12.0`) | Peak RSS / VRAM (`0.10.1 → 0.12.0`) |
| --- | --- | --- |
| `cpuKDTree` build (`1M × 3D`) | `25.4 → 18.9 ms` (**1.35×**) | RSS `376 → 207 MB` (**1.81× smaller**) |
| `cpuKDTree` `query_length` (`1M × 3D`, ~32 hits) | `104.5 → 35.5 ms` (**2.94×**) | RSS `367 → 215 MB` (**1.71× smaller**) |
| `cpuKDTree` dense self-radius (`500k × 3D`, ~150 hits) | `305 → 103 ms` (**2.95×**) | RSS `617 → 469 MB` (**1.32× smaller**) |
| `gpuKDTree` k-NN (`1M × 3D`, `k = 16`, NumPy) | `16.9 → 16.7 ms` (**1.01×**) | VRAM `154 → 36.3 MB` (**4.25×**), RSS `545 → 499 MB` |
| `gpuKDTree` dense self-radius (`500k × 3D`, ~150 hits, sorted, NumPy) | `54.8 → 35.2 ms` (**1.56×**) | VRAM `846 → 57.5 MB` (**14.7×**), RSS `692 → 642 MB` |
| `gpuKDTree` dense self-radius (`500k × 3D`, ~150 hits, device CSR) | `52.1 → 25.5 ms` (**2.05×**) | VRAM `840 → 291 MB` (**2.89×**), RSS `397 → 354 MB` |
| `gpuKDTree` cold compile (build / total) | `22.3 → 7.17 s` (**3.12×**) / `28.6 → 12.2 s` (**2.34×**) | Compile RSS `1,702 → 630 MB` (**2.70× smaller**) |
| `gpuKDTree` warm start (load + build + k-NN + radius) | `0.544 → 0.414 s` (**1.31×**) | Warm RSS `-42` to `-51 MB`; multi-call `-249 MB` HWM |
| `cpuKDTree` cold / warm start (`import` + build + search) | `23.8 → 15.5 s` (**1.54×**) / `0.596 → 0.310 s` (**1.92×**) | Compile RSS `379 MB`; base RSS `244 → 102 MB` |
| `@njit` end-to-end cold / warm compile | `68.5 → 15.7 s` (**4.37×**) / `12.8 → 3.30 s` (**3.88×**) | Compile RSS `611 → 379 MB` (**1.61× smaller**) |

### Small batches

A call has a small fixed overhead that matters only for tiny batches: a single
k-NN query takes ~0.06 ms on device arrays and ~0.10 ms from NumPy to NumPy
(including host–device copies), and a single radius query ~0.11 ms. Large host
batches are split into up to 8 chunks cycled across a 3-stream non-blocking
ring so copies and kernels overlap while bounding live VRAM; small host batches
bypass pipelining to keep latency low.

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

- Inside `@njit` functions, `cpuKDTree` compiles **100% natively in nopython
  mode** (zero `objmode` transitions), so per-point queries inside compiled
  loops run at ~0.5 µs per query.
- Tiny batches (`< 64` queries) automatically take a zero-overhead serial fast
  path.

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
| `device_query_radius(tree, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None, return_sorted=False, walk="auto", return_distance=False, distances=None)` | `(indices, counts, offsets)`, or `(distances, indices, counts, offsets)` in CSR form (`offsets[-1]` is the total) |
| `device_query_length(tree, X, r, p=2.0, eps=0.0, *, stream=None, walk="auto")` | `counts` as a Numba device array |

- Inputs accept any object implementing the CUDA Array Interface (Numba, CuPy,
  PyTorch, …). Results are Numba device arrays (view zero-copy via
  `cupy.asarray(result)` or `torch.as_tensor(result)`).
- `stream` accepts Numba, CuPy, PyTorch, `cuda.core` streams, objects with
  `__cuda_stream__`, or raw handles (defaults to the legacy default stream).
- Device coordinates are not checked for NaN to avoid host synchronization.
- Caller buffers: `out=(distances, indices, counts)` for `device_query`, and
  `offsets`, `indices` and `distances` for `device_query_radius`. Supplying
  `indices` keeps the entire call asynchronous; on overflow (`offsets[-1] >
  indices.size`), `indices` and `distances` are left untouched and `offsets`
  stays valid.
- Sorting runs on the GPU without host synchronization: index-sorted searches
  without distances sort `indices` in place in 32 bits (zero temporary key
  buffer), while distance-sorted or `return_distance=True` sorted searches use
  a temporary `int64` key buffer sized to `indices`.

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
| `radius_next(view, point, r, node=0, previous=-1, row=0)` | Returns `(index, node, previous, row)` as `int32`: the next match and updated walk state |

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
- `nearest`, `nearest_k` and `radius_count` share the exact stack walk and
  result objects of `device_query(..., walk="stack")` and
  `device_query_length(..., walk="stack")`, producing bit-identical results at
  the same speed (`nearest` and `nearest_k(k=1)` also agree on ties).
- `radius_next` runs the stack-free walk and visits matches in the order of an
  unsorted `device_query_radius(..., walk="stack")`.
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
| `"auto"` (default) | `"stack"` for `k > 64`; `"warp"` for small batches (`<= 4,096` queries, both k-NN and radius), for heavy trees (`m >= 5` or `n >= 2**21`, except large `k = 1` batches on light-count 5D trees; all 6D+ `k = 1` use `"warp"`), for `8 <= k <= 64` in 3D/4D (`16 <= k <= 64` in 1D/2D) on light trees, and for light-tree radius counts (`expected_hits >= 40`) and fills (`mean_hits >= 16`, with coarse ~2× leaves in `<= 4D` above 64 hits); `"stack"` otherwise |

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
