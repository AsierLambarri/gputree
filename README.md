# gputree

Fast k-d trees on NVIDIA GPUs, usable from plain Python, from `@numba.njit`
functions and from `@numba.cuda.jit` kernels.

```python
import numpy as np
from gputree import KDTree

points = np.random.default_rng(0).random((100_000, 3), dtype=np.float32)
tree = KDTree(points)

distances, indices, counts = tree.query(points[:5], k=8)
neighbors, counts = tree.query_radius(points[:5], r=0.01, return_sorted=True)
```

Two interfaces share one implementation:

| Class | Follows | Typical use |
| --- | --- | --- |
| `gputree.KDTree` | `numba_kdtree.KDTree` | Drop-in replacement, including inside `@njit` code |
| `gputree.sklearn.KDTree` | `sklearn.neighbors.KDTree` | `query` and `query_radius` |

`gputree.cuda` keeps whole batches on the GPU and provides device functions
for your own kernels.

## Install

You need an NVIDIA GPU with a CUDA 12 driver, and Python 3.12 or later.
gputree depends on NumPy, Numba, `numba-cuda` and `cuda-core`; it does not
need CuPy, which is only used by the tests and benchmarks.

```sh
python -m pip install .
```

To work on gputree, create the pinned development environment:

```sh
conda create -p "$PWD/.conda/gputree" -c conda-forge python=3.12 pip
conda activate "$PWD/.conda/gputree"
python -m pip install -c constraints-khulud.txt -e '.[test]'
python -m unittest discover -s tests -v
```

The tests need a physical CUDA device.

## When is it fast?

Warmed medians on an RTX 4060, uniform float32 data, queries and results on
the GPU. k-NN rows are unsorted here (sorting adds up to 8%), and radius
searches find about 32 points per query. [TRAVERSAL_PLAN.md](TRAVERSAL_PLAN.md)
compares these numbers with cudaKDTree, a Numba port of it and numba-kdtree;
[benchmarks/RESULTS.md](benchmarks/RESULTS.md) has earlier versions.

| Workload | k = 1 | k = 16 | radius |
| --- | ---: | ---: | ---: |
| 1,048,576 × 3D, 262,144 queries | 0.76 ms | 6.7 ms | 9.0 ms |
| 1,048,576 × 6D, 262,144 queries | 11.3 ms | 72.7 ms | 151 ms |
| 10,000,000 × 3D, 262,144 queries | 2.5 ms | 16.2 ms | 29.7 ms |
| 10,000,000 × 6D, 262,144 queries | 43.0 ms | 306 ms | 665 ms |
| 1,048,576 × 3D, every point as a query | | 22.6 ms | 35.2 ms |

A 1,048,576 × 6D tree builds in 12.3 ms from device input. Against
numba-kdtree on 24 CPU threads, with NumPy input and output, builds are 10
to 16 times faster and queries 1.8 to 10 times faster.

Trees are built on the GPU without a global sort, and every search runs on
the GPU. With host input and output a call also pays the copies to and from
the GPU, about 0.15 ms even for a single query. Large host batches are split
into up to 8 chunks on their own streams, so the copies of one chunk overlap
the search of another: with 1,048,576 queries on 1,048,576 points in 3D,
`query(k=16)` takes 22 ms from NumPy to NumPy against 21 ms of GPU search,
and `query_radius` 34 ms against 32 ms.

The first call in a fresh environment compiles CUDA kernels, which takes a
few seconds. Every kernel, including those of the GPU build and of sorted
radius queries, is compiled by Numba and cached on disk (in
`NUMBA_CACHE_DIR` or next to the package), so later processes start
quickly.

## Coordinate types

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

## Results

The searches are a port of cudaKDTree's stack-based traversal and use its
arithmetic, as numba-kdtree does for float32 trees:

- Points are ranked by their squared Euclidean distance, computed in
  float32 with fused multiply-adds. **Every distance gputree returns is that
  squared distance**, from every interface (k-NN and radius, host and
  device, scikit-learn and `cuda.jit`). numba-kdtree, scipy and
  scikit-learn return plain distances; take `np.sqrt` for those. The inputs
  `r` and `distance_upper_bound` stay plain distances.
- Equal distances come in tree order. A point exactly at
  `distance_upper_bound` does not count.
- k-NN rows are sorted by distance. `return_sorted=False` (on the tree's
  methods and on the device calls alike) skips the sort, which is slightly
  faster.
- Only the Euclidean norm (`p = 2`) is supported for now; other values raise
  `ValueError`.

Results do not depend on the batch size. Two libraries that round
differently, such as gputree and numba-kdtree, can disagree about points
within rounding error of a radius or of a tie. The device functions for
your own kernels compute exact float64 distances instead (see "Inside CUDA
kernels").

## How a search walks the tree

Every batched search takes `walk="auto"`: `query`, `query_radius` (also in
`@njit` code), the scikit-learn methods and `gputree.cuda.device_query` and
`device_query_radius`. All walks return the same results:

- `"stack"`: one GPU thread per query (cudaKDTree's stack walk);
- `"warp"`: one warp of 32 threads per query; it serves `k <= 32` and radius
  searches, and raises `ValueError` for larger `k`;
- `"auto"` (the default) picks one with boundaries measured on an RTX 4060:
  - `k = 1` takes the stack walk;
  - heavy trees, in 5 or more dimensions or of 2,097,152 points or more,
    take the warp walk (and the stack walk for `k > 32`);
  - other trees take the warp walk for `16 <= k <= 32` and the stack walk
    otherwise, radius searches included.

The warp walk is up to 4.7 times faster on heavy trees. The stack walk is
faster for a single neighbor and for little work per query: few neighbors,
or radius searches, on small 3D trees.

## The numba-kdtree interface

```python
from numba import njit
from gputree import KDTree

@njit
def neighbors(points, radius):
    tree = KDTree(points)  # construction runs in object mode
    return tree, tree.query_radius_parallel(points, radius, return_sorted=True)

tree, (rows, counts) = neighbors(points, 0.01)
```

- `query(X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf, return_sorted=True)`
  returns `(distances, indices, counts)` with shapes `(q, k)`, `(q, k)` and
  `(q,)`; distances are squared. Missing neighbors are `inf` and `-1`.
- `query_radius(X, r, p=2.0, eps=0.0, return_sorted=False, walk="auto",
  return_distance=False)` returns `(indices, counts)`: the matches of every
  query as `gputree.Rows`, an `(n,)` sequence of 1-D int32 arrays (the same
  rows as numba-kdtree's list), and an `(n,)` int32 array with their number.
  With `return_distance=True` it returns `(distances, indices, counts)`, the
  float32 squared distances as `Rows` in the order of `indices`.
  `return_sorted` sets the order within a row: `False` (the default) leaves
  it unspecified, which is fastest; `True` and `"index"` sort by original
  index; `"distance"` sorts by squared distance, equal distances by index.
  Rows are sorted on the GPU. Any other value raises `ValueError`.
- `query_length(X, r, p=2.0, eps=0.0, walk="auto")` returns only the counts.
  It skips listing the matches, which makes it several times faster; it
  replaces numba-kdtree's `return_length=True`.

  `Rows` holds one flat array (`rows.values`) cut at `rows.offsets`, so no
  per-query object is built: `rows[i]` returns a NumPy view when you read
  it, and `rows.counts` the row lengths. Writing to a row changes only that
  row, and any row you keep keeps the whole result in memory (copy it to
  keep it alone). `Rows` also works in `@njit` code, where `rows[i]` and
  `len(rows)` cost a slice and a subtraction; there `return_distance` must
  be a constant.
- `query_parallel` and `query_radius_parallel` are aliases, since every query
  already runs in parallel.
- Attributes: `data`, `idx`, `size`.

Trees can be passed to, built in and returned from `@njit` functions.
Inside compiled code, searches call back into Python in object mode and run
on the GPU.

Differences from numba-kdtree:

- The constructor is `KDTree(data)`: there are no `leafsize`, `compact`,
  `balanced` or `root_bbox` arguments and no `leafsize` or `root_bbox`
  attributes.
- `query` and `query_radius` also take `walk` (see "How a search walks the
  tree").
  The layout is fixed: leaves of 32 to 63 points split into buckets of 4 to
  7, tight boxes, every node split at the median of its widest axis, and
  equal coordinates broken by original index.
- `idx` is the original index of every stored point, in the tree's bucket
  order, and `size` is the number of points.
- `eps` is validated and ignored, and `p` must be 2 for now.
- `return_sorted` also exists for `query`, sorted by default.

## The scikit-learn interface

```python
from gputree.sklearn import KDTree as SklearnKDTree

counts = SklearnKDTree(points).query_radius(points[:5], 0.05, count_only=True)
```

It returns float32 squared distances and int32 indices and supports `query` (with
`sort_results`) and `query_radius`, but not kernel density or two-point
correlation. Only the Euclidean metric is supported for now: `"euclidean"`,
`"l2"`, or `"minkowski"` and `"p"` with `p = 2`.

## Device-resident batches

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

Inputs can be any objects that implement the CUDA Array Interface (Numba,
CuPy, PyTorch, ...). Results are Numba device arrays; `cupy.asarray(result)`
converts one without copying. Without a `stream`, work runs on the legacy default
stream. Device coordinates are not checked for NaN, to avoid a
synchronization. Pass `out=(distances, indices, counts)` to reuse buffers.
Radius results are `(indices, counts, offsets)`: the matching `indices` of
every query, one after another, their int32 `counts`, and int32 CSR
`offsets` with one entry per query plus a terminal entry holding the total;
`device_query_length` returns only `counts`. If you supply an
`indices` buffer that is too small, it is left untouched; `offsets` stays
valid and `offsets[-1] > len(indices)` signals the overflow. k-NN rows are
sorted unless you pass `return_sorted=False`; radius rows only with
`return_sorted=True` or `"index"` (by index) or `"distance"` (by squared
distance, then index), as on the tree's own methods. Sorting runs on the
GPU, needs a temporary int64 buffer of the size of `indices` and does not
wait for the results. `return_distance=True` returns `(distances, indices,
counts, offsets)`, the float32 squared distance of every match in the order
of `indices`; pass a `distances` buffer of the shape of `indices` to reuse
one.

## Inside CUDA kernels

```python
from numba import cuda, float64, int64
from gputree import cuda as gpu

@cuda.jit(extensions=[gpu.tree_argument])
def search(tree, queries, output):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        distances = cuda.local.array(4, float64)
        indices = cuda.local.array(4, int64)
        gpu.nearest_k(tree, queries[i], distances, indices)
        output[i, 0] = indices[0]
        output[i, 1] = gpu.radius_count(tree, queries[i], 0.01)

output = cp.empty((1000, 2), dtype=cp.int64)
search[8, 128](tree, device_points[:1000], output)
```

Device functions:

- `nearest(view, point, distance_upper_bound=inf, p=2.0)` returns
  `(squared distance, index)`.
- `nearest_k(view, point, distances, indices, distance_upper_bound=inf, p=2.0)`
  fills caller-provided arrays with squared distances and indices and
  returns the count.
- `radius_count(view, point, r, p=2.0)` counts the points within `r`.
- `radius_next(view, point, r, node=0, previous=-1, row=0, p=2.0)` enumerates
  matches one at a time and returns `(index, node, previous, row)`. Start
  with state `(0, -1, 0)` and stop at index `-1`.

They compute exact float64 distances (returned squared), break ties by
original index and accept every Minkowski norm, so they can differ from the
batched searches at near-ties. The same functions also compile inside `@njit`
code on host arrays.

Without the launch extension, pass `gpu.device_view(tree, stream)`. Keep the
tree alive until kernels that use it finish. A `DeviceView` is a named tuple
of the tree's arrays: `points, indices, lower, upper, split_axes,
split_values`.

`gpu.build_block(points, view)` builds a tree of up to 1,024 points with all
threads of one block, using shared memory. It fills a `DeviceView` of arrays
you allocate, sized with `gpu.leaf_count(n)` and `gpu.bucket_count(n)`, and
returns it. The block needs a multiple of 32 threads, and `view.points` must
not overlap `points`.

```python
import numpy as np
from numba import cuda
from gputree import cuda as gpu

n, m = 1000, 3
leaves, buckets = gpu.leaf_count(n), gpu.bucket_count(n)
view = gpu.DeviceView(
    points=cuda.device_array((n, m), np.float32),
    indices=cuda.device_array(n, np.int64),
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
found = cuda.device_array(n, np.int64)
build_and_search[1, 256](source, view, found)
```

`gpu.build_block_into(points, view, positions, work, state)` builds a tree of
any size in caller-provided global scratch memory: int32 `positions` of
shape `(2, n)`, int32 `work` of length `n` and int64 `state` of length
`n // 4 + 16`. One block does all the work, so `KDTree` is faster for large
trees.

## Benchmarks

```sh
NUMBA_NUM_THREADS=24 python benchmarks/bench.py --cpu > results.csv
python benchmarks/suite.py > suite.json
python benchmarks/heavy.py > heavy.json
```

`benchmarks/cudakdtree.cu traversal` times cudaKDTree on the matrix of
[TRAVERSAL_PLAN.md](TRAVERSAL_PLAN.md), which records the 0.4 baseline, and
`benchmarks/cukd_numba.py` is the stand-alone Numba port of cudaKDTree.
[benchmarks/RESULTS.md](benchmarks/RESULTS.md) records versions up to 0.3.
[CHANGELOG.md](CHANGELOG.md) lists the changes between versions, including
breaking ones.
[DESIGN.md](DESIGN.md) explains the implementation.
