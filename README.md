# gputree

**Exact k-d trees on NVIDIA GPUs, for plain Python, `@numba.njit` functions
and `@numba.cuda.jit` kernels.**

[![PyPI](https://img.shields.io/pypi/v/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![Python](https://img.shields.io/pypi/pyversions/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

- **A drop-in replacement for [numba-kdtree](https://github.com/mortacious/numba-kdtree)**,
  with a [scikit-learn](https://scikit-learn.org) interface too: k nearest
  neighbors, radius searches and radius counts, built and searched on the GPU.
- **Everywhere you write Python**: NumPy arrays, CuPy/PyTorch/Numba device
  arrays, inside `@njit` functions, and as device functions in your own CUDA
  kernels.
- **Fast**: on an RTX 4060, with a million points and a million queries
  (NumPy in and out), building takes 10 ms, a 16-nearest-neighbor search
  25 ms and a radius search with about 32 matches per query 32 ms. That is
  31 times faster than scipy and 16 times faster than numba-kdtree for all
  three together, and 10 times faster than pykdtree for building and k-NN
  ([details](#performance)).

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

The package is published as `gpu-kdtree` (the name `gputree` belongs to an
unrelated project on PyPI) and imported as `gputree`.

| Requirement | |
| --- | --- |
| GPU | An NVIDIA GPU with a CUDA 12 driver |
| Python | 3.12 or later |
| Dependencies | NumPy (below 2.5, which `numba-cuda` 0.30 does not support yet), Numba, `numba-cuda`, `cuda-core` |
| Optional | CuPy is not needed; the tests, the benchmarks and the example notebook use it: `pip install "gpu-kdtree[test]"` or `"gpu-kdtree[examples]"` |

The first call in a fresh environment compiles CUDA kernels, which takes a
few seconds. Numba caches every kernel on disk (in `NUMBA_CACHE_DIR` or next
to the package), so later processes start quickly.

## Quick start

```python
import numpy as np
from gputree import KDTree

points = np.random.default_rng(0).random((1_000_000, 3), dtype=np.float32)
queries = np.random.default_rng(1).random((1_000_000, 3), dtype=np.float32)
tree = KDTree(points)                                   # built on the GPU

distances, indices, counts = tree.query(queries, k=16)  # squared distances
neighbors, counts = tree.query_radius(queries, r=0.02)  # one row per query
neighbors[0]                                            # a NumPy view
counts = tree.query_length(queries, r=0.02)             # counts only
```

Every distance gputree returns is a **squared** Euclidean distance, unlike
numba-kdtree, scipy and scikit-learn; the radius `r` and
`distance_upper_bound` you pass stay plain distances.

## Performance

Warm medians on an RTX 4060 with a 24-thread CPU; uniform float32 points,
1,048,576 random queries, k = 16 and a radius that holds about 32 points per
query. Build times include the copy of the points to the GPU; query times
include the copies of the queries and results. Every CPU library uses all 24
threads (scipy `workers=-1`, numba-kdtree's parallel methods,
pykdtree with OpenMP); pykdtree has no radius search. The ratio after a
total is how many times longer it takes than gputree.
`benchmarks/compare.py` reproduces this table.

### Against CPU libraries (NumPy in, NumPy out)

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gputree** | **1.2 ms** | **24.0 ms** | **27.6 ms** | **52.8 ms** |
|  | scipy cKDTree | 17.0 ms | 168 ms | 1.25 s | 1.44 s (27×) |
|  | numba-kdtree | 9.7 ms | 193 ms | 390 ms | 593 ms (11×) |
|  | pykdtree | 7.0 ms | 156 ms | — | — |
| 1,048,576 × 3D | **gputree** | **9.8 ms** | **25.4 ms** | **32.4 ms** | **67.6 ms** |
|  | scipy cKDTree | 267 ms | 330 ms | 1.49 s | 2.08 s (31×) |
|  | numba-kdtree | 142 ms | 328 ms | 594 ms | 1.06 s (16×) |
|  | pykdtree | 99.5 ms | 248 ms | — | — |
| 10,000,000 × 3D | **gputree** | **98.7 ms** | **26.6 ms** | **43.6 ms** | **169 ms** |
|  | scipy cKDTree | 4.18 s | 487 ms | 1.69 s | 6.36 s (38×) |
|  | numba-kdtree | 1.62 s | 473 ms | 837 ms | 2.93 s (17×) |
|  | pykdtree | 1.29 s | 448 ms | — | — |
| 1,048,576 × 6D | **gputree** | **14.0 ms** | **192 ms** | **428 ms** | **634 ms** |
|  | scipy cKDTree | 305 ms | 2.85 s | 4.83 s | 7.98 s (13×) |
|  | numba-kdtree | 133 ms | 2.38 s | 4.10 s | 6.61 s (10×) |
|  | pykdtree | 97.1 ms | 1.62 s | — | — |

### Against cudaKDTree (data on the GPU)

[cudaKDTree](https://github.com/ingowald/cudaKDTree) (commit `37ce4c3`)
timed from C++, against gputree's device calls (`KDTree` on a device array,
`gputree.cuda.device_query` and `device_query_radius`), with the same points
and queries. Each cudaKDTree cell is its fastest variant: candidate list
(fixed or heap) and walk (stack or closest-corner tracking); its fastest
k-NN variant, the fixed list, returns sorted rows like gputree. Its radius
search is the count, scan and fill that a CSR result needs, like gputree's.
The ratio after a total is how many times longer it takes than gputree.

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gputree** | **1.0 ms** | **19.3 ms** | **25.3 ms** | **45.7 ms** |
|  | cudaKDTree | 3.5 ms | 14.6 ms | 29.7 ms | 47.8 ms (1.0×) |
| 1,048,576 × 3D | **gputree** | **7.8 ms** | **20.5 ms** | **30.1 ms** | **58.3 ms** |
|  | cudaKDTree | 52.9 ms | 15.4 ms | 32.2 ms | 101 ms (1.7×) |
| 10,000,000 × 3D | **gputree** | **88.5 ms** | **24.5 ms** | **40.4 ms** | **153 ms** |
|  | cudaKDTree | 671 ms | 52.4 ms | 106 ms | 830 ms (5.4×) |
| 1,048,576 × 6D | **gputree** | **11.3 ms** | **192 ms** | **420 ms** | **623 ms** |
|  | cudaKDTree | 225 ms | 371 ms | 665 ms | 1.26 s (2.0×) |

### Small batches

A call has a fixed cost, which matters only for small batches: a k-NN
search of one query takes about 0.04 ms on device arrays and 0.08 ms from
NumPy to NumPy, which includes the copies, and a radius search 0.11 and
0.15 ms. Large host batches are split into up to 8 chunks on their own
streams, so the copies of one chunk overlap the search of another.

[benchmarks/RESULTS.md](benchmarks/RESULTS.md) has every size from 1,000 to
10,000,000 points, both walks, the cost of Python and `@njit` calls, the
device functions and earlier versions.

## Usage

### NumPy arrays

`gputree.KDTree` follows `numba_kdtree.KDTree`:

| Call | Returns |
| --- | --- |
| `KDTree(data)` | A tree of the `(n, m)` points, built on the GPU |
| `query(X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, return_sorted=True, walk="auto")` | `(distances, indices, counts)` of shapes `(q, k)`, `(q, k)`, `(q,)`; missing neighbors are `inf` and `-1` |
| `query_radius(X, r, p=2.0, eps=0.0, return_sorted=False, walk="auto", return_distance=False)` | `(indices, counts)`, or `(distances, indices, counts)` with `return_distance=True`; the rows are [`Rows`](#radius-results-rows) |
| `query_length(X, r, p=2.0, eps=0.0, walk="auto")` | The `counts` alone, several times faster than listing the matches (numba-kdtree's `return_length=True`) |
| `query_parallel`, `query_radius_parallel` | Aliases: every query already runs in parallel |
| `data`, `idx`, `size` | The points, the original index of every stored point in tree order, and their number |

- `X` holds the query points: NumPy or device arrays, read as rows of `m`
  coordinates. `r` is one radius, or one per query; its magnitude is used.
- `return_sorted` orders each row. For `query`, rows are sorted by distance
  unless it is `False`. For `query_radius`, `False` (the default) leaves the
  order unspecified, which is fastest; `True` and `"index"` sort by original
  index, and `"distance"` by squared distance, equal distances by index.
  Rows are sorted on the GPU; any other value raises `ValueError`.
- `walk` chooses how the GPU walks the tree (see [Conventions](#walks)).

### Radius results: `Rows`

`query_radius` returns `gputree.Rows`: an `(n,)` sequence of 1-D arrays, the
same rows as numba-kdtree's list, without one Python object per query. It
holds one flat array (`rows.values`) cut at `rows.offsets`: `rows[i]` is a
NumPy view, `rows[a:b]` a `Rows`, and `rows.counts` the row lengths. Writing
to a row changes only that row, and any row you keep keeps the whole result
in memory (copy it to keep it alone).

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

Trees can be passed to, built in and returned from `@njit` functions; the
searches call back into Python in object mode and run on the GPU, as fast as
from Python. `Rows` work in compiled code too, where `rows[i]` and
`len(rows)` cost a slice and a subtraction. There, `return_distance` must be
a constant.

### The scikit-learn interface

```python
from gputree.sklearn import KDTree as SklearnKDTree

tree = SklearnKDTree(points)
distances, indices = tree.query(queries, k=16)
indices, distances = tree.query_radius(queries, 0.02, return_distance=True, sort_results=True)
counts = tree.query_radius(queries, 0.02, count_only=True)
```

It follows `sklearn.neighbors.KDTree` for `query` (with `sort_results`) and
`query_radius`, but not kernel density or two-point correlation. Distances
are float32 and squared, indices int32. `query_radius` returns object arrays
with one array per query, ordered by index, or by distance with
`sort_results=True`; the rows are sorted on the GPU, so sorting costs little.
Only the Euclidean metric is supported for now: `"euclidean"`, `"l2"`, or
`"minkowski"` and `"p"` with `p = 2`.

### Device arrays

`gputree.cuda` keeps whole batches on the GPU:

```python
from numba import cuda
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
| `device_query_radius(tree, X, r, p=2.0, eps=0.0, *, stream=None, offsets=None, indices=None, return_sorted=False, walk="auto", return_distance=False, distances=None)` | `(indices, counts, offsets)`, or `(distances, indices, counts, offsets)`: CSR rows, where `offsets` has one entry per query plus the total |
| `device_query_length(tree, X, r, p=2.0, eps=0.0, *, stream=None, walk="auto")` | `counts` |

- Inputs can be any objects that implement the CUDA Array Interface (Numba,
  CuPy, PyTorch, ...). Results are Numba device arrays; `cupy.asarray(result)`
  converts one without copying.
- `stream` accepts any stream object (Numba, CuPy, PyTorch, `cuda.core`, or
  one with `__cuda_stream__`) or a raw handle; without one, work runs on the
  legacy default stream. Make sure your inputs are ready on that stream.
- Device coordinates are not checked for NaN, to avoid a synchronization.
- Caller buffers: `out=(distances, indices, counts)` for `device_query`, and
  `offsets`, `indices` and `distances` for `device_query_radius`. Passing
  `indices` avoids reading the result size on the host. If it is too small,
  it is left untouched; `offsets` stays valid and `offsets[-1] > len(indices)`
  signals the overflow.
- Sorting runs on the GPU, needs a temporary int64 buffer of the size of
  `indices` and does not wait for the results.

### Inside CUDA kernels

```python
import cupy as cp
from numba import cuda, float32, int32
from gputree import cuda as gpu

K = 4

@cuda.jit(extensions=[gpu.tree_argument])
def search(tree, queries, output):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        distances = cuda.local.array(K, float32)
        indices = cuda.local.array(K, int32)
        gpu.nearest_k(tree, queries[i], distances, indices)
        output[i, 0] = indices[0]
        output[i, 1] = gpu.radius_count(tree, queries[i], 0.01)

output = cp.empty((1000, 2), dtype=cp.int32)
search[8, 128](tree, device_points[:1000], output)
```

Device functions, called by one thread per query:

| Function | Returns |
| --- | --- |
| `nearest(view, point, distance_upper_bound=inf)` | `(squared distance, index)` as `(float32, int32)`, or `(inf, -1)` if no point is strictly closer than the bound |
| `nearest_k(view, point, distances, indices, distance_upper_bound=inf)` | Fills float32 `distances` (squared) and int32 `indices` of the same length `k`, sorted by distance, and returns the number found; unused slots hold `inf` and `-1` |
| `radius_count(view, point, r)` | The number of points within `r`, as an int32 |
| `radius_next(view, point, r, node=0, previous=-1, row=0)` | `(index, node, previous, row)`, all int32: the next match and the state to pass back |

`radius_next` visits the matches one at a time. Start with the state
`(0, -1, 0)`, pass the returned state back and stop when `node` is negative,
which comes with index `-1`:

```python
node, previous, row = 0, -1, 0
while node >= 0:
    match, node, previous, row = gpu.radius_next(tree, point, r, node, previous, row)
    if match >= 0:
        ...  # use match
```

- `point` is any 1-D array of at least `m` coordinates of any real dtype: a
  row of a global array or a local array. Coordinates are converted to the
  tree's dtype, and the bound and the radius to float32; their magnitude is
  used.
- `k` is not limited: the heap of candidates lives in your two arrays, so
  local arrays (`cuda.local.array`) are the faster choice for a small `k`.
- `nearest`, `nearest_k` and `radius_count` run the stack walk of the batched
  searches with the same result objects, so they return exactly what
  `device_query(..., walk="stack")` and `device_query_length(...,
  walk="stack")` return, and are as fast. (`device_query` answers `k = 1`
  with a closest-point search, so `nearest_k` with `k = 1` can pick another
  of several tied points; `nearest` matches it.)
- `radius_next` cannot keep a stack between calls: it runs the stack-free
  walk, which remembers only a node, the node it came from and the row it
  stopped at inside a bucket. Its matches come in the order of an unsorted
  `device_query_radius(..., walk="stack")`.
- The functions exist only for CUDA kernels; in `@njit` code use
  `gputree.KDTree`.

**Views.** Without the launch extension, pass `gpu.device_view(tree, stream)`,
and keep the tree alive until kernels that use it finish. A `DeviceView` is
a named tuple of the tree's arrays: `points, indices, lower, upper,
split_axes, split_values`. Its *type* also carries the tree's dimension `m`,
which the device functions are compiled for. Views from `device_view`, from
the `tree_argument` extension and built on the host with `gpu.DeviceView(...)`
take it from `points.shape[1]`. Inside a kernel, construct views with
`gpu.DeviceView.for_dimensions(m)`, bound to a module-level name; a plain
`gpu.DeviceView(...)` there has no dimension, and calling a device function
with it raises a `TypingError` that says so.

**Trees built inside a kernel.** `gpu.build_block(points, view)` builds a
tree of up to 1,024 points with all threads of one block, using shared
memory. It fills a `DeviceView` of arrays you allocate, sized with
`gpu.leaf_count(n)` and `gpu.bucket_count(n)` (indices are int32), and
returns it, ready for the device functions. The block needs a multiple of 32
threads, and `view.points` must not overlap `points`.

```python
import numpy as np
from numba import cuda
from gputree import cuda as gpu

n, m = 1000, 3
leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
view = gpu.DeviceView(  # made on the host: the type carries m = 3
    points=cuda.device_array((n, m), np.float32),
    indices=cuda.device_array(n, np.int32),
    lower=cuda.device_array((m, 2 * leaves), np.float32),
    upper=cuda.device_array((m, 2 * leaves), np.float32),
    split_axes=cuda.device_array(buckets, np.int32),
    split_values=cuda.device_array(buckets, np.float32),
)

@cuda.jit
def build_and_search(source, view, found):
    tree = gpu.build_block(source, view)
    for row in range(cuda.threadIdx.x, source.shape[0], cuda.blockDim.x):
        _, found[row] = gpu.nearest(tree, source[row])

source = cuda.to_device(np.random.default_rng(1).random((n, m), dtype=np.float32))
found = cuda.device_array(n, np.int32)
build_and_search[1, 256](source, view, found)
```

A kernel that slices the arrays of the view itself, for example one tree per
block, makes the view with the class of its dimension:

```python
View3 = gpu.DeviceView.for_dimensions(3)

@cuda.jit
def build_per_block(sources, points, indices, lower, upper, axes, values):
    block = cuda.blockIdx.x
    view = View3(points[block], indices[block], lower[block], upper[block],
                 axes[block], values[block])
    tree = gpu.build_block(sources[block], view)
    ...
```

`gpu.build_block_into(points, view, positions, work, state)` builds a tree of
any size in caller-provided global scratch memory: int32 `positions` of
shape `(2, n)`, int32 `work` of length `n` and int64 `state` of length
`n // 4 + 16`. One block does all the work, so `KDTree` is faster for large
trees.

## Conventions

### Types

gputree works in float32 and int32 throughout. Points and queries may be
any real (float or integer) arrays, on the host or the device, and are
converted to float32; radii may be Python numbers or floating arrays of any
precision and are converted to float32. Values too large for float32 become
infinite and are rejected as non-finite. Booleans and complex numbers raise
`TypeError`.

Everything returned is float32 (`data`, distances) or int32 (indices,
counts, `idx`, radius offsets), on every interface: Python, `@njit`,
scikit-learn and `gputree.cuda`. Trees hold at most 2**31 - 1 points, and a
radius search returns at most 2**31 - 2 matches; more raises
`OverflowError`. Pickles of float64 trees from earlier versions are
converted on load.

### Distances and ties

The searches are a port of cudaKDTree's stack-based traversal and use its
arithmetic, as numba-kdtree does for float32 trees:

- Points are ranked by their squared Euclidean distance, computed in
  float32 with fused multiply-adds. **Every distance gputree returns is that
  squared distance**, from every interface (k-NN and radius, host and
  device, scikit-learn and `cuda.jit`). numba-kdtree, scipy and
  scikit-learn return plain distances; take `np.sqrt` for those.
- Equal distances come in tree order. A point exactly at
  `distance_upper_bound` does not count; a point at distance `r` does.
- Only the Euclidean norm (`p = 2`) is supported for now; other values raise
  `ValueError`.

Results do not depend on the batch size. Two libraries that round
differently, such as gputree and numba-kdtree, can disagree about points
within rounding error of a radius or of a tie.

### Walks

Every batched search takes `walk="auto"`: `query`, `query_radius` (also in
`@njit` code), the scikit-learn methods and `gputree.cuda.device_query` and
`device_query_radius`. All walks return the same results:

| `walk` | How the GPU walks the tree |
| --- | --- |
| `"stack"` | One GPU thread per query (cudaKDTree's stack walk) |
| `"warp"` | One warp of 32 threads per query; serves `k <= 32` and radius searches, and raises `ValueError` for larger `k` |
| `"auto"` (default) | `k = 1` takes the stack walk; heavy trees (5 or more dimensions, or 2,097,152 points or more) take the warp walk, and the stack walk for `k > 32`; other trees take the warp walk for `16 <= k <= 32` and the stack walk otherwise, radius searches included |

The warp walk is up to 4.7 times faster on heavy trees. The stack walk is
faster for a single neighbor and for little work per query: few neighbors,
or radius searches, on small 3D trees.

### Differences from numba-kdtree

- The constructor is `KDTree(data)`: there are no `leafsize`, `compact`,
  `balanced` or `root_bbox` arguments and no `leafsize` or `root_bbox`
  attributes. The layout is fixed: leaves of 32 to 63 points split into
  buckets of 4 to 7, tight boxes, every node split at the median of its
  widest axis, and equal coordinates broken by original index.
- Distances are squared, and results are float32 and int32.
- `query_radius` returns `(indices, counts)` (and the distances first with
  `return_distance=True`), with the rows as `Rows`; `query_length` replaces
  `return_length=True`.
- `query` and `query_radius` also take `walk`, and `query` takes
  `return_sorted` (sorted by default).
- `idx` is the original index of every stored point, in the tree's bucket
  order.
- `eps` is validated and ignored, and `p` must be 2 for now.

## Examples

[examples/gputree_tour.ipynb](examples/gputree_tour.ipynb) runs gputree in
every mode (Python with NumPy or device arrays, `@njit` functions and
`cuda.jit` kernels) on a million points, times each call against scipy and
numba-kdtree, checks the results and plots them.

## Development

```sh
conda create -p "$PWD/.conda/gputree" -c conda-forge python=3.12 pip
conda activate "$PWD/.conda/gputree"
python -m pip install -c docs/dev/constraints-khulud.txt -e '.[test]'
python -m unittest discover -s tests -v                 # needs a CUDA device
python -m pip install -e '.[benchmarks]'
NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py
```

- [CHANGELOG.md](CHANGELOG.md) lists the changes between versions, including
  breaking ones.
- [DESIGN.md](DESIGN.md) explains the implementation.
- [benchmarks/RESULTS.md](benchmarks/RESULTS.md) records the benchmarks of
  0.6 and earlier versions;
  [docs/dev/TRAVERSAL_PLAN.md](docs/dev/TRAVERSAL_PLAN.md) records how the
  walks were chosen against cudaKDTree.

## License

gputree is free software under the GNU General Public License, version 3
([LICENSE](LICENSE)). Its tree walks are ported from
[cudaKDTree](https://github.com/ingowald/cudaKDTree) by Ingo Wald, which is
licensed under the Apache License 2.0; [NOTICE](NOTICE) lists what was taken
and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) holds that license.
