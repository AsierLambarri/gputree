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

```sh
python -m pip install gpu-kdtree
```

The package is published as `gpu-kdtree` (the name `gputree` belongs to an
unrelated project on PyPI) and imported as `gputree`.

gputree depends on NumPy (below 2.5, which `numba-cuda` 0.30 does not
support yet), Numba, `numba-cuda` and `cuda-core`. It does not need CuPy,
which only the tests, the benchmarks and the example notebook use
(`pip install "gpu-kdtree[test]"` or `"gpu-kdtree[examples]"`).

To work on gputree, create the pinned development environment:

```sh
conda create -p "$PWD/.conda/gputree" -c conda-forge python=3.12 pip
conda activate "$PWD/.conda/gputree"
python -m pip install -c docs/dev/constraints-khulud.txt -e '.[test]'
python -m unittest discover -s tests -v
```

The tests need a physical CUDA device.

## When is it fast?

Warmed medians on an RTX 4060, uniform float32 data, queries and results on
the GPU, `walk="auto"`. k-NN rows are unsorted here (sorting adds up to 8%),
and radius searches find about 33 points per query.
[benchmarks/RESULTS.md](benchmarks/RESULTS.md) has every size from 1,000 to
10,000,000 points, both walks, the cost of Python and `@njit` calls, and
earlier versions.

| Workload | k = 1 | k = 16 | radius |
| --- | ---: | ---: | ---: |
| 1,048,576 × 3D, 262,144 queries | 0.77 ms | 5.3 ms | 8.5 ms |
| 1,048,576 × 6D, 262,144 queries | 11.3 ms | 50 ms | 118 ms |
| 10,000,000 × 3D, 262,144 queries | 2.5 ms | 6.4 ms | 11.1 ms |
| 10,000,000 × 6D, 262,144 queries | 43.5 ms | 63 ms | 154 ms |
| 1,048,576 × 3D, every point as a query | | 22 ms | 33 ms |

A 1,048,576 × 3D tree builds in 8.2 ms from device input and a 1,048,576 ×
6D tree in 11.1 ms. Against numba-kdtree on 24 CPU threads, with NumPy input
and output, builds were 10 to 16 times faster and queries 1.8 to 10 times
faster already in 0.3.

Trees are built on the GPU without a global sort, and every search runs on
the GPU. A call has a fixed cost, which matters only for small batches: a
k-NN search of one query takes about 0.04 ms on device arrays and 0.08 ms
from NumPy to NumPy, which includes the copies, and a radius search 0.11 and
0.15 ms. Large host batches are split
into up to 8 chunks on their own streams, so the copies of one chunk overlap
the search of another: with 1,048,576 queries on 1,048,576 points in 3D,
`query(k=16)` takes 24 ms from NumPy to NumPy against 22 ms of GPU search,
and `query_radius` 34 ms against 33 ms.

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
your own kernels run the same walks and return the same results (see "Inside
CUDA kernels").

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
correlation. `query_radius` returns object arrays with one array per query,
ordered by index, or by distance with `sort_results=True`; the rows are
sorted on the GPU, so sorting costs little. `count_only=True` returns only
the counts. Only the Euclidean metric is supported for now: `"euclidean"`,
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

Device functions, to call from `@cuda.jit` kernels, one thread per query:

- `nearest(view, point, distance_upper_bound=inf)` returns
  `(squared distance, index)` as `(float32, int32)`, or `(inf, -1)` if no
  point is strictly closer than the bound.
- `nearest_k(view, point, distances, indices, distance_upper_bound=inf)`
  fills a float32 array `distances` of **squared** distances and an int32
  array `indices`, both of the same length `k`, sorted by distance, and
  returns the number found as an int32. Unused slots hold `inf` and `-1`. `k`
  is not limited: the heap of candidates lives in your two arrays, so local
  arrays (`cuda.local.array`) are the faster choice for a small `k`.
- `radius_count(view, point, r)` counts the points within `r` as an int32.
- `radius_next(view, point, r, node=0, previous=-1, row=0)` enumerates the
  matches one at a time and returns `(index, node, previous, row)`, all
  int32. Start with the state `(0, -1, 0)`, pass the returned state back and
  stop when `node` is negative, which comes with index `-1`:

  ```python
  node, previous, row = 0, -1, 0
  while node >= 0:
      match, node, previous, row = gpu.radius_next(
          tree, point, r, node, previous, row
      )
      if match >= 0:
          ...  # use match
  ```

`point` is any 1-D array of at least `m` coordinates of any real dtype: a row
of a global array or a local array. Coordinates are converted to the tree's
dtype, and the bound and the radius to float32; their magnitude is used.

`nearest`, `nearest_k` and `radius_count` run the stack walk of the batched
searches, with the same result objects, so they return exactly what
`device_query(..., walk="stack")` and `device_query_length(..., walk="stack")`
return (equal distances come in tree order, a radius test is
`squared <= float32(r) ** 2`) and are as fast. (`device_query` answers
`k = 1` with a closest-point search, so `nearest_k` with `k = 1` can pick
another of several tied points; `nearest` matches it.) `radius_next` returns one
match per call, so it cannot keep a stack between calls: it runs the
stack-free walk, which remembers only a node, the node it came from and the
row it stopped at inside a bucket. Its matches come in the order of an
unsorted `device_query_radius(..., walk="stack")`. The functions exist only
for CUDA kernels; in `@njit` code use `gputree.KDTree`.

Without the launch extension, pass `gpu.device_view(tree, stream)`. Keep the
tree alive until kernels that use it finish. A `DeviceView` is a named tuple
of the tree's arrays: `points, indices, lower, upper, split_axes,
split_values`. Its *type* also carries the tree's dimension `m`, which the
device functions are compiled for. Views from `device_view`, from the
`tree_argument` extension and built on the host with `gpu.DeviceView(...)`
take it from `points.shape[1]`. Inside a kernel, construct views with
`gpu.DeviceView.for_dimensions(m)`, bound to a module-level name; a plain
`gpu.DeviceView(...)` there has no dimension, and calling a device function
with it raises a `TypingError` that says so.

`gpu.build_block(points, view)` builds a tree of up to 1,024 points with all
threads of one block, using shared memory. It fills a `DeviceView` of arrays
you allocate, sized with `gpu.leaf_count(n)` and `gpu.bucket_count(n)`
(indices are int32), and returns it, ready for the device functions of the
dimension of its type. The block needs a multiple of 32 threads, and
`view.points` must not overlap `points`.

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

## Examples

[examples/gputree_tour.ipynb](examples/gputree_tour.ipynb) runs gputree in
every mode (Python with NumPy or device arrays, `@njit` functions and
`cuda.jit` kernels) on a million points, times each call against scipy and
numba-kdtree, checks the results and plots them.

## Benchmarks

```sh
NUMBA_NUM_THREADS=24 python benchmarks/bench.py --cpu > results.csv
python benchmarks/suite.py > suite.json
python benchmarks/heavy.py > heavy.json
```

[docs/dev/TRAVERSAL_PLAN.md](docs/dev/TRAVERSAL_PLAN.md) records how the
walks were chosen against cudaKDTree, starting from the 0.4 baseline.
[benchmarks/RESULTS.md](benchmarks/RESULTS.md) records 0.6 and earlier
versions.
[CHANGELOG.md](CHANGELOG.md) lists the changes between versions, including
breaking ones.
[DESIGN.md](DESIGN.md) explains the implementation.

## License

gputree is free software under the GNU General Public License, version 3
([LICENSE](LICENSE)). Its tree walks are ported from
[cudaKDTree](https://github.com/ingowald/cudaKDTree) by Ingo Wald, which is
licensed under the Apache License 2.0; [NOTICE](NOTICE) lists what was taken
and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) holds that license.
