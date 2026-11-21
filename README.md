# gputree

Exact k-d trees on NVIDIA GPUs, usable from plain Python, from `@numba.njit`
functions and from `@numba.cuda.jit` kernels.

```python
import numpy as np
from gputree import KDTree

points = np.random.default_rng(0).random((100_000, 3), dtype=np.float32)
tree = KDTree(points)

distances, indices, counts = tree.query(points[:5], k=8)
neighbors = tree.query_radius(points[:5], r=0.01, return_sorted=True)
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

These are warmed medians from an RTX 4060 on uniform float32 data, with the
queries and results on the GPU, measured with `benchmarks/suite.py` and
`benchmarks/heavy.py`. Comparisons with earlier versions, with numba-kdtree
running on 24 CPU threads and with cudaKDTree are in
[benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Workload (resident, float32) | gputree |
| --- | ---: |
| 65,536 × 6D, 2,048 queries, k = 16 | 0.63 ms |
| 65,536 × 6D, 2,048 queries, radius | 0.45 ms |
| 65,536 × 6D, 16,384 queries, k = 16 | 3.92 ms |
| 1,048,576 × 6D, 2,048 queries, k = 16 | 0.77 ms |
| 1,048,576 × 6D, 16,384 queries, k = 16 | 4.67 ms |
| 1,048,576 × 6D, 16,384 queries, radius | 6.18 ms |
| 1,048,576 × 6D, 16,384 queries, k = 1 | 1.36 ms |
| 1,048,576 × 3D, every point as a query, k = 16 | 44.5 ms |
| Build 1,048,576 × 6D from device input | 12.3 ms |

Trees are built on the GPU without a global sort. Small trees from host data
are built on the CPU instead.

Large batches run on the GPU. Small problems whose input and output live on
the host run the same exact algorithm on the CPU, because a GPU round trip
alone costs about 0.15 ms (see "Search routes" below).

The first call in a fresh environment compiles CUDA kernels, which takes a
few seconds. Every kernel, including those of the GPU build and of sorted
radius queries, is compiled by Numba and cached on disk (in
`NUMBA_CACHE_DIR` or next to the package), so later processes start
quickly.

## Coordinate types

Coordinates must be float32 or float64. Anything else (integers, booleans,
complex numbers, float16) raises `TypeError`; nothing is converted silently.
The tree keeps the dtype of its data everywhere:

- queries and `root_bbox` must have the tree's dtype;
- returned distances, `data` and `root_bbox` have the tree's dtype;
- radii may be Python numbers or floating arrays of any precision.

In `@njit` code, a wrong dtype is a compile-time `TypingError`.

## Exact results

Every query is exact:

- Distances are evaluated in float64 with fused multiply-adds on both the CPU
  and the GPU, so every route returns bit-identical results.
- Equal distances are ordered by original index.
- Cheaper screens in the coordinates' precision only skip points and
  subtrees that are provably out of range, or accept points that are
  provably within a radius.

numba-kdtree evaluates float32 trees in float32. The two libraries can
therefore disagree about points within rounding error of a radius or of a
tie; gputree matches a float64 reference such as SciPy.

## The numba-kdtree interface

```python
from numba import njit
from gputree import KDTree

@njit
def neighbors(points, radius):
    tree = KDTree(points)  # construction runs in object mode
    return tree, tree.query_radius_parallel(points, radius, return_sorted=True)

tree, rows = neighbors(points, 0.01)
```

- `query(X, k=1, p=2.0, eps=0.0, distance_upper_bound=inf)` returns
  `(distances, indices, counts)` with shapes `(q, k)`, `(q, k)` and `(q,)`.
  Missing neighbors are `inf` and `-1`.
- `query_radius(X, r, p=2.0, eps=0.0, return_sorted=False, return_length=False)`
  returns a Numba typed list of int64 arrays. `return_length` gives
  one-element arrays with the counts. Without `return_sorted=True`, the order
  within a row is unspecified and can change with the batch size.
- `query_parallel` and `query_radius_parallel` are aliases, since every query
  already runs in parallel.
- Attributes: `data`, `idx`, `size`, `leafsize`, `root_bbox`.

Trees can be passed to, built in and returned from `@njit` functions.
Inside compiled code, small searches run natively on the CPU without the GIL.
Larger ones call back into Python in object mode and run on the GPU.

Differences from numba-kdtree:

- `leafsize` is accepted but does not change the layout, which always uses
  leaves of 32 to 63 points split into buckets of 4 to 7.
- `compact` and `balanced` are accepted but change nothing. In numba-kdtree
  they shrink cells and switch from midpoint to median splits. gputree's
  boxes are always tight, every node splits its widest axis at the median,
  and equal coordinates are always broken by original index.
- `idx` is the original index of every stored point, in the tree's bucket
  order, and `size` is the number of points.
- `eps` is validated but the search stays exact.

## The scikit-learn interface

```python
from gputree.sklearn import KDTree as SklearnKDTree

counts = SklearnKDTree(points, metric="manhattan").query_radius(points[:5], 0.05, count_only=True)
```

It keeps the coordinates' dtype and supports `query` and `query_radius` for Minkowski metrics,
but not kernel density or two-point correlation.

## Device-resident batches

```python
from numba import cuda
from gputree import cuda as gpu

device_points = cuda.to_device(points)
tree = KDTree(device_points)

distances, indices, counts = gpu.device_query(tree, device_points[:1000], k=4)
offsets, matches = gpu.device_query_radius(tree, device_points[:1000], 0.01, sort=True)
first_row = matches[offsets[0]:offsets[1]]
```

Inputs can be any objects that implement the CUDA Array Interface (Numba,
CuPy, PyTorch, ...). Results are Numba device arrays; `cupy.asarray(result)`
converts one without copying. Without a `stream`, work runs on the legacy default
stream. Device coordinates are not checked for NaN, to avoid a
synchronization. Pass `out=(distances, indices, counts)` to reuse buffers.
Radius results are CSR arrays: int64 `offsets` with one entry per query plus a
terminal entry holding the total, and the matching `indices`. If you supply an
`indices` buffer that is too small, it is left untouched; `offsets` stays
valid and `offsets[-1] > len(indices)` signals the overflow.

`gpu.explain(tree, "nearest", n_queries, k=...)` reports which search route a
call would use: `"host"`, `"warp"` or `"thread"`.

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
  `(distance, index)`.
- `nearest_k(view, point, distances, indices, distance_upper_bound=inf, p=2.0)`
  fills caller-provided arrays and returns the count.
- `radius_count(view, point, r, p=2.0)` counts the points within `r`.
- `radius_next(view, point, r, node=0, previous=-1, row=0, p=2.0)` enumerates
  matches one at a time and returns `(index, node, previous, row)`. Start
  with state `(0, -1, 0)` and stop at index `-1`.

The same functions also compile inside `@njit` code on host arrays.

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

## Configuration

```python
import gputree

gputree.set_config(host_fallback=False)       # always use the GPU
with gputree.config_context(route="thread"):  # force one route, for testing
    ...
```

Search routes (`"auto"`, the default, picks one per call):

- `host` runs small host-to-host problems on the CPU, with the per-thread
  search compiled by `numba.njit`.
- `warp` runs one warp per query and serves the Euclidean norm with
  `k <= 64`, except large k-NN batches in few dimensions. Dense radius
  batches in at most four dimensions, such as every point of the tree, are
  answered 32 queries per warp.
- `thread` runs one GPU thread per query with a short stack. It answers large
  k-NN batches in few dimensions (with `k = 1` from 16,384 queries in up to
  six dimensions) and everything the warp route does not serve.

Every route walks the same tree and returns the same results.

## Benchmarks

```sh
NUMBA_NUM_THREADS=24 python benchmarks/bench.py --cpu > results.csv
python benchmarks/suite.py > suite.json
python benchmarks/heavy.py > heavy.json
```

[benchmarks/RESULTS.md](benchmarks/RESULTS.md) records the current numbers.
[CHANGELOG.md](CHANGELOG.md) lists the changes between versions, including
breaking ones.
[DESIGN.md](DESIGN.md) explains the implementation.
