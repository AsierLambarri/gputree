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
gputree depends on NumPy, Numba, `numba-cuda`, `cuda-cccl` and `cuda-core`;
it does not need CuPy, which is only used by the tests and benchmarks.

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

These are warmed medians from an RTX 4060 on uniform float32 data, measured
with `benchmarks/bench.py`. Comparisons with numba-kdtree running on 24 CPU
threads are in [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Workload (resident, float32) | gputree |
| --- | ---: |
| 65,536 × 6D, 2,048 queries, k = 16 | 0.71 ms |
| 65,536 × 6D, 2,048 queries, radius | 0.44 ms |
| 65,536 × 6D, 16,384 queries, k = 16 | 4.49 ms |
| 1,048,576 × 6D, 2,048 queries, k = 16 | 0.96 ms |
| 1,048,576 × 6D, 16,384 queries, k = 16 | 5.60 ms |
| 1,048,576 × 6D, 16,384 queries, radius | 6.59 ms |

Building from device input takes 1.54 ms for 65,536 × 6D float32 points
(2.86 ms before 0.2), 19.8 ms for 1,048,576 × 6D (26.2 ms), 28.1 ms for the same
points in float64 (70.9 ms) and 25.1 ms with  (107.0 ms).

Large batches run on the GPU. Small problems whose input and output live on
the host run the same exact algorithm on the CPU, because a GPU round trip
alone costs about 0.15 ms (see "Search routes" below).

The first call in a fresh environment compiles CUDA kernels, which takes a
few seconds. Compiled kernels are cached on disk (in `NUMBA_CACHE_DIR` or
next to the package). The CCCL radix sort that the GPU build and sorted radius
queries use is compiled once per process, about 2 s, on the first GPU build
(more than 1,024 points from the device or 8,192 from the host) or the first
sorted GPU radius query. In our measurement, importing and running a first
build and queries took 4.6 s cold and 1.2 s warm before 0.2, and 7.2 s cold
and 3.2 s warm now.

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
- Cheaper float32 screens only skip points and subtrees that are provably out
  of range.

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

- `leafsize` is accepted but does not change the GPU layout, which always uses
  leaves of 32 to 63 points.
- `compact` orders the split axes by extent, and `balanced` breaks equal
  coordinates by index during construction. In numba-kdtree they shrink cells
  and switch from midpoint to median splits. gputree's search boxes are always
  tight and its splits are always medians.
- `idx` is the original index of every heap node, and `size` equals the
  number of points.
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
stream. Sorting radius results and the first GPU build compile a CCCL radix sort,
which takes about two seconds once per process. Device coordinates are not checked for NaN, to avoid a
synchronization. Pass `out=(distances, indices, counts)` to reuse buffers.
Radius results are CSR arrays: int64 `offsets` with one entry per query plus a
terminal entry holding the total, and the matching `indices`. If you supply an
`indices` buffer that is too small, it is left untouched; `offsets` stays
valid and `offsets[-1] > len(indices)` signals the overflow.

`gpu.explain(tree, "nearest", n_queries, k=...)` reports which search route a
call would use.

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
- `radius_next(view, point, r, node, previous, depth, p=2.0)` enumerates
  matches one at a time. Start with state `(0, -1, 0)` and stop at index `-1`.

The same functions also compile inside `@njit` code on host arrays.

`gpu.build_block(points, heap, indices, axes)` builds a tree of up to 1,024
points with all threads of one block, using shared memory, and returns a
`DeviceView`. `gpu.build_block_into(..., scratch_tags, scratch_ids)` builds a
tree of any size in caller-provided global scratch memory. Its cost grows as
O(n log³ n) per block, so `KDTree` is faster for large trees.

Without the launch extension, pass `gpu.device_view(tree, stream)`. Keep the
tree alive until kernels that use it finish.

## Configuration

```python
import gputree

gputree.set_config(host_fallback=False)       # always use the GPU
with gputree.config_context(route="heap"):    # force one route, for testing
    ...
```

Search routes:

- `host` runs small host-to-host problems on the CPU.
- `leaf` runs the warp-per-query search over 32-point leaves. It serves the
  Euclidean norm with `k <= 64`.
- `heap` runs the thread-per-query heap traversal and serves everything else.

## Benchmarks

```sh
NUMBA_NUM_THREADS=24 python benchmarks/bench.py --cpu > results.csv
```

[benchmarks/RESULTS.md](benchmarks/RESULTS.md) records the current numbers.
[CHANGELOG.md](CHANGELOG.md) lists the changes between versions, including
breaking ones.
[DESIGN.md](DESIGN.md) explains the implementation.
