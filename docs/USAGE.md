# gputree Usage Guide

Detailed usage reference for `gputree`'s Python, CPU, `@njit`, `scikit-learn`,
device-array, and `@cuda.jit` kernel interfaces.

## Contents

- [NumPy arrays (`gpuKDTree` / `KDTree`)](#numpy-arrays)
- [CPU trees (`cpuKDTree`)](#cpu-trees-cpukdtree)
- [Radius results (`Rows`)](#radius-results-rows)
- [Inside `@njit` functions & `gputree.cpu`](#inside-njit-functions)
- [The scikit-learn interface](#the-scikit-learn-interface)
- [Device arrays (`gputree.cuda`)](#device-arrays)
- [Inside CUDA kernels (`gputree.cuda`)](#inside-cuda-kernels)
- [Conventions](#conventions)

## NumPy arrays

`gputree.gpuKDTree` (aliased as `gputree.KDTree`) follows
[`numba-kdtree`](https://github.com/mortacious/numba-kdtree) and supports
standard `pickle` and `copy`:

| Call | Returns |
| --- | --- |
| `KDTree(data)` | A tree of the `(n, m)` points, built on the GPU |
| `query(X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, return_sorted=True, walk="auto")` | `(distances, indices, counts)` of shapes `(q, k)`, `(q, k)`, `(q,)`; missing neighbors are `inf` and `-1` |
| `query_radius(X, r, p=2.0, eps=0.0, return_sorted=False, walk="auto", return_distance=False)` | `(indices, counts)`, or `(distances, indices, counts)` with `return_distance=True`; rows are [`Rows`](#radius-results-rows) |
| `query_length(X, r, p=2.0, eps=0.0, walk="auto")` | `counts` alone, faster than listing matches (replaces `return_length=True`) |
| `query_parallel`, `query_radius_parallel` | Aliases: every query already runs in parallel |
| `data`, `idx`, `size` | Cached float32 points in original order (do not mutate), original indices in tree order, and point count |

- `X` holds query points (NumPy or CUDA arrays), read as rows of `m`
  coordinates. `r` is a scalar radius or one per query; its magnitude is used.
- `return_sorted` orders each row. For `query`, rows are sorted by squared
  distance unless `False`. For `query_radius`, `False` (default) leaves order
  unspecified (fastest); `True` or `"index"` sorts by original index, and
  `"distance"` sorts by squared distance, breaking ties by original index.
- `walk` chooses how the GPU walks the tree (see [Walks](#walks)).

## CPU trees: `cpuKDTree`

`gputree.cpuKDTree` (and `gputree.sklearn.cpuKDTree`) provides the same
interface on multi-core CPUs with **zero CUDA requirement** (Linux, macOS,
Windows):

```python
import numba
from gputree import cpuKDTree

numba.set_num_threads(8)                 # global parallelism control (or NUMBA_NUM_THREADS)
cpu_tree = cpuKDTree(points)             # parallel box-tree build on CPU
distances, indices, counts = cpu_tree.query(queries, k=16)
rows, counts = cpu_tree.query_radius(queries, r=0.02)

gpu_tree = cpu_tree.to_gpu()             # zero-rebuild upload to GPU
back_on_cpu = gpu_tree.to_cpu()          # zero-rebuild download to RAM
```

- Inside `@njit` and `@njit(nogil=True)` functions, `cpuKDTree` compiles
  natively in nopython mode (zero `objmode` transitions).
- Spatially coherent tiles (Morton-ordered tiles, localized ROIs) anchor
  cell-batched traversal at the tile's lowest common ancestor with adaptive
  cell depths and work-stealing task splitting.

## Radius results: `Rows`

`query_radius` returns `gputree.Rows`: an `(n,)` sequence of 1-D NumPy views,
matching `numba-kdtree`'s per-query list semantics without allocating one
Python object per query. It stores one flat array (`rows.values`) sliced at
`rows.offsets`: `rows[i]` is a writable NumPy view, `rows[a:b]` returns a
sliced `Rows`, and `rows.counts` returns the row lengths. Rows do not overlap,
so writing to one never affects another; any retained view keeps the backing
buffer alive (call `rows[i].copy()` to keep one row alone).

## Inside `@njit` functions

```python
from numba import njit
from gputree import KDTree

@njit
def neighbors(points, radius):
    tree = KDTree(points)  # GPU construction runs in object mode
    return tree, tree.query_radius_parallel(points, radius, return_sorted=True)

tree, (rows, counts) = neighbors(points, 0.01)
```

Trees can be passed to, constructed in, and returned from `@njit` functions.
`Rows` unboxes natively in compiled code, where `rows[i]`, `len(rows)` and
`rows.counts` compile to direct array operations. Inside `@njit`,
`return_distance` must be a compile-time constant.

### Zero-allocation CPU primitives & views (`gputree.cpu`)

For tight per-point `@njit(nogil=True)` or `@njit(parallel=True)` `prange`
loops on `cpuKDTree`, `gputree.cpu` mirrors `gputree.cuda`'s per-query
primitives with **zero NRT heap allocations per query**, zero in-loop atomic
refcount traffic, exact float32 FMA parity, `@njit(cache=True)` support, and
zero CUDA imports:

```python
import numpy as np
from numba import njit, prange
from gputree import cpu as gcpu

@njit(nogil=True, parallel=True)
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

| Symbol | Behavior |
| --- | --- |
| `nearest(tree, point, distance_upper_bound=inf)` | Returns `(squared_distance, index)` as `(float32, int32)`, or `(inf, -1)` |
| `nearest_k(tree, point, distances, indices, distance_upper_bound=inf)` | Uses caller-owned `(distances, indices)` directly as the max-heap (unbounded `k`, sorted ascending) and returns `found` (`int32`) |
| `radius_count(tree, point, r)` | Returns exact match count (`int32`) with whole-subtree box acceptance |
| `radius_fill(tree, point, r, indices, distances=None)` | Single-pass fill into caller-owned buffer(s); truncates safely on overflow and always returns the exact total match count (`int32`) |
| `radius_next(tree, point, r, node=0, previous=-1, row=0, return_distance=False)` | Stack-free 3-int-state streaming iterator; returns `(index, node, previous, row)` or `(squared_distance, index, node, previous, row)` when `return_distance=True` |
| `host_view(tree)` / `HostView` | Zero-copy read-only view `(points, indices, boxes, split_axes, split_values)` usable from Python and `@njit(nogil=True)` |
| `leaf_count`, `bucket_count`, `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows` | `@jitable` box-tree layout helpers for custom dual-tree or interior-box algorithms |

## The scikit-learn interface

```python
from gputree.sklearn import KDTree as SklearnKDTree  # or cpuKDTree

tree = SklearnKDTree(points)
distances, indices = tree.query(queries, k=16)
indices, distances = tree.query_radius(
    queries, 0.02, return_distance=True, sort_results=True
)
counts = tree.query_radius(queries, 0.02, count_only=True)
```

`gputree.sklearn.gpuKDTree` (aliased as `KDTree`) and
`gputree.sklearn.cpuKDTree` follow `sklearn.neighbors.KDTree` for `query`,
`query_radius`, `pickle` and `copy` — **without requiring `scikit-learn` to be
installed** (kernel density and two-point correlation are not included).
Distances are float32 and squared, indices are int32, and negative radii match
no points. Only the Euclidean metric is supported (`"euclidean"`, `"l2"`, or
`"minkowski"` / `"p"` with `p = 2`).

## Device arrays

`gputree.cuda` keeps whole batches resident on the GPU:

```python
from numba_cuda_mlir import cuda
from gputree import KDTree, cuda as gpu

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
| `trim_pool(min_bytes_to_keep=0, *, device=None)` | Releases retired idle slabs from the CUDA default memory pool without synchronizing |
| `set_pool_release_threshold(threshold, *, device=None)` | Sets `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` on the CUDA default pool |

- Inputs accept any CUDA Array Interface object (Numba, CuPy, PyTorch, …).
  Results are Numba device arrays (view zero-copy via `cupy.asarray` or
  `torch.as_tensor`).
- `stream` accepts Numba, CuPy, PyTorch, `cuda.core` streams, objects with
  `__cuda_stream__`, or raw handles.
- Device coordinates are not checked for NaN to avoid host synchronization.
- Caller buffers: `out=(distances, indices, counts)` for `device_query`,
  `out=counts` for `device_query_length`, and `offsets`, `indices`, `counts`
  (plus `distances` when requested) for `device_query_radius`. Supplying them
  runs tiled searches with zero device allocations and zero host
  synchronizations; on overflow (`offsets[-1] > indices.size`), `indices` and
  `distances` are left untouched and `offsets` stays valid.

## Inside CUDA kernels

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

- `nearest`, `nearest_k`, `radius_count`, and `radius_fill` share the exact
  stack walk of `device_query(..., walk="stack")`,
  `device_query_length(..., walk="stack")`, and
  `device_query_radius(..., walk="stack", return_sorted=False)`.
- `radius_next` runs the stack-free walk (`(node, previous, row)` starting at
  `(0, -1, 0)` until `node < 0`).
- Without `tree_argument`, pass `gpu.device_view(tree, stream)` and keep `tree`
  alive until the kernel completes. Inside kernels that build or slice views
  directly, construct the view with `gpu.DeviceView.for_dimensions(m)` bound to
  a module-level name so Numba compiles for dimension `m`.
- Box-tree layout helpers (`gpu.leaf_count`, `gpu.bucket_count`,
  `gpu.leaf_depth`, `gpu.bucket_depth`, `gpu.leaf_start`, `gpu.node_rows`) work
  both on the host and inside `@cuda.jit` kernels.
- Tip: pass `lto=True` to `@cuda.jit(...)` in your own `numba-cuda-mlir`
  kernels for whole-program device LTO.

### Building trees inside a CUDA kernel (`build_block` / `build_block_into`)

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
        gpu.nearest_k(tree, source[row], d2, idx)
        nearest_other[row] = idx[1]

source = cuda.to_device(np.random.default_rng(1).random((n, m), dtype=np.float32))
nearest_other = cuda.device_array(n, np.int32)
build_and_search[1, 256](source, view, nearest_other)
```

For one tree per block from sliced arrays, bind `View3 = gpu.DeviceView.for_dimensions(3)`
at module scope. For trees larger than 1,024 points inside one block, call
`gpu.build_block_into(points, view, positions, work, state)` with per-block
global scratch: `positions` (`int32`, shape `(2, n)`), `work` (`int32`, length
`n`), and `state` (`int64`, length `n // 4 + 16`).

## Conventions

### Types

`gputree` uses `float32` and `int32` throughout. Points and queries may be any
real arrays on host or device and are converted to `float32`; radii may be
Python numbers or floating arrays and are converted to `float32`. Values
overflowing `float32` become infinite and are rejected as non-finite; booleans
and complex numbers raise `TypeError`.

Every output is `float32` (`data`, distances), `int32` (indices, counts, `idx`),
or `int64` (CSR radius `offsets`). Trees hold at most `2**31 - 1` points, while
CSR radius queries use 64-bit offsets and support graphs exceeding `2**31` edges.

### Distances and ties

- Points are ranked by squared Euclidean distance evaluated in `float32` with
  fused multiply-adds. **Every returned distance is squared** across every
  interface (take `np.sqrt` for plain distances).
- Equal distances are returned in tree order. `distance_upper_bound` is strict
  (`d < bound`); radius `r` is inclusive (`d <= r`).
- Only the Euclidean norm (`p = 2`) is supported; other values raise
  `ValueError`.

### Walks

Every batched search (`query`, `query_radius`, `query_length`, scikit-learn
methods, and `gputree.cuda.device_*`) accepts `walk="auto"`:

| `walk` | How the GPU walks the tree |
| --- | --- |
| `"stack"` | One CUDA thread per query (cudaKDTree's stack walk) |
| `"warp"` | One 32-thread warp per query; serves `k <= 64` and all radius searches (`ValueError` for `k > 64`) |
| `"auto"` (default) | Zero-sync dispatch: `"warp"` for all radius searches and for `1 <= k <= 64` when `3 * dimensions + k >= 17`; `"stack"` otherwise (`k > 64` or small `3 * dimensions + k`). Warp radius uses coarse leaves for `dimensions <= 5` |

On `cpuKDTree`, `walk` is validated (`"auto"`, `"stack"`, `"warp"`) for API
parity and always runs the parallel CPU traversal.

### Differences from `numba-kdtree`

- `KDTree(data)` uses a fixed balanced box-tree layout (leaves of 32–64 points,
  buckets of 4–8, widest-axis median splits, ties broken by original index);
  `leafsize`, `compact`, `balanced`, and `root_bbox` are not used.
- Returned distances are squared `float32`, and indices/counts are `int32`.
- `query_radius` returns `(indices, counts)` (or `(distances, indices, counts)`
  when `return_distance=True`) as [`Rows`](#radius-results-rows);
  `query_length` replaces `return_length=True`.
- `eps` is validated and ignored; `p` must be `2`.
