# gputree

GPU k-d trees for NVIDIA CUDA with exact nearest-neighbor and point-radius
search. The tree stores one point per node in a left-balanced heap. Construction
sorts and retags on the GPU. Trees of up to 512 points build in one CUDA
block using shared scratch for point IDs and subtree tags. Larger trees
start with device-wide sorts. In 3D and 6D, cyclic-axis trees from 4,096
through 1,048,576 points finish partitioning in one CUDA block per
subtree once it fits in 512 threads. Queries support any positive
dimensionality that fits device memory, with an unrolled Euclidean
distance path for 1–6 dimensions. Selected Euclidean radius batches use
tight bounds on the top four heap levels. Selected 6D batches use a tiled
1-NN reduction when the standard traversal would expose too little parallelism.
At 65,536 float32 points and 2,048 queries, Euclidean radius lists use a
compacted tile queue. In 6D with the default construction options,
counts and selected nearest-neighbor batches share an axis-major leaf
layout with warp-parallel subtree bounds. The nearest path covers
`k=1,16,64` at 2,048 queries and `k=16,64` at 32 queries, for either
65,536 or 1,048,576 source points. The count path covers 65,536 source
points and 2,048 queries. Both paths refine uncertain float32 comparisons
in float64 to preserve exact results. The layouts are derived from the
public heap on first use, cached across streams, and excluded from
version 1 pickles.
A 6D float32 tree built with `compact=False` uses the widest predicted axis
at each level when its largest coordinate extent exceeds four times its
smallest. The policy applies at 65,536 points and, with `balanced=False`,
at 1,048,576 points.

## Install

With a CUDA 12 compatible driver and Python 3.12 or later, run
`python -m pip install .`. To reproduce the Khulud development environment
from this directory, run

```sh
conda create -p "$PWD/.conda/gputree" -c conda-forge python=3.12 pip
conda activate "$PWD/.conda/gputree"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
export CUPY_CACHE_DIR="$PWD/.cache/cupy"
export CUDA_CACHE_PATH="$PWD/.cache/cuda"
python -m pip install -c constraints-khulud.txt -e '.[test]'
python -m unittest discover -s tests -v
```

The test suite requires a physical CUDA device. CPU Numba integration
additionally needs a 64-bit Linux host, a C compiler named `cc`, and CUDA
driver headers. The CUDA 12 runtime extra supplies the headers in the tested
environment.

## CPU-facing compatibility APIs

```python
import numpy as np
from gputree import KDTree
from gputree.scipy import KDTree as SciPyKDTree

points = np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32)

tree = KDTree(points)
distances, indices, counts = tree.query(points, k=2)
rows = tree.query_radius_parallel(points, r=0.75, return_sorted=True)

scipy_tree = SciPyKDTree(points)
distance, index = scipy_tree.query(points[0])
rows = scipy_tree.query_ball_point(points, r=[0.1, 0.5, 1.0])
```

The first API preserves float32 or converts coordinates to float64. Its
nearest methods return arrays of shape `(queries, k)`, `(queries, k)`, and
`(queries,)`. Missing neighbors use index `-1` and distance `inf`. Its
radius methods return a Numba typed list of int64 arrays, with a one-element
array per query in count-only mode. The SciPy adapter converts to float64,
preserves SciPy's query shapes and rank lists, and uses the tree size as the
missing index. It supports nonperiodic nearest and point-radius queries.

The GPU layout uses a complete left-balanced heap for every tree. The
`leafsize` hint maps to 64, 128, or 256 threads per launch. `compact`
(`compact_nodes` in the SciPy adapter) orders split axes by their global
coordinate spread. `balanced` (`balanced_tree`) uses original IDs to
break ties explicitly during construction. `root_bbox` must enclose every
point. The SciPy adapter snapshots the data on the device for either
`copy_data` value. The `workers` parameter accepts valid SciPy values and
uses GPU scheduling. A valid `eps` uses exact search. Equal-distance
nearest matches are ordered by original index.

For Numba-compatible layout inspection, the first access to `idx` or `size`
builds upstream layout metadata from the original points and construction
options. Ordinary queries use the GPU tree directly.

## CUDA extension migration

| Previous entry point | Current entry point |
| --- | --- |
| `tree.query_device(X, ...)` | `gputree.cuda.query_device(tree, X, ...)` |
| `tree.query_radius_csr(X, r, ...)` | `gputree.cuda.query_radius_csr(tree, X, r, ...)` |
| `tree.device_view(stream)` | `gputree.cuda.device_view(tree, stream)` |
| Top-level `RadiusCSR`, `nearest`, `radius_count`, `radius_next` | Same names under `gputree.cuda` |

## Device queries

```python
import cupy as cp
from numba import cuda
from gputree import KDTree
from gputree import cuda as gpu_api
from gputree.cuda import nearest, radius_count

device_points = cp.asarray(points)
tree = KDTree(device_points)

distances, indices, counts = gpu_api.query_device(tree, device_points, k=2)
storage = cp.empty(32, dtype=cp.int64)
csr = gpu_api.query_radius_csr(tree, device_points, 0.9, indices=storage)
assert not csr.overflow.item()
used_indices = csr.indices[:csr.required.item()]

@cuda.jit(extensions=[gpu_api.tree_argument])
def search(view, queries, output):
    i = cuda.grid(1)
    if i < queries.shape[0]:
        distance, index = nearest(view, queries[i])
        output[i, 0] = index
        output[i, 1] = radius_count(view, queries[i], 0.9)

output = cp.empty((len(points), 2), dtype=cp.int64)
search[1, 32](tree, device_points, output)
```

Input and output buffers can implement the CUDA Array Interface. Device query
inputs must contain finite coordinates. Buffers must be on the active device,
and outputs must be writable, C-contiguous, and disjoint. Pass a tuple
`out=(distances, indices, counts)` to reuse nearest outputs.

CSR offsets are int64 and have one entry per query plus a terminal entry.
`required` and `overflow` are one-element device arrays. On overflow the
offsets report the required sizes and the index buffer stays untouched.
The radius queue returns neighbors in the packed tile order.
Supplying an index buffer lets the GPU count, scan, and fill without a host
size read. Exact automatic allocation reads the required size first.
`radius_next` supports point-wise enumeration in fused kernels. Start with
state `(0, -1, 0)`, reuse the returned state, and stop at index `-1`.

Construct the tree on the producer's current CuPy stream. The
`tree_argument` extension waits for tree readiness on the kernel's launch
stream. `device_view(tree, stream)` provides the same device representation
for kernels that take it explicitly. Order external input producers with
that same stream or an event. Keep the tree, stream, and any buffers used in
user kernels alive until the stream finishes. Pickles contain versioned heap
arrays and upload them to the active device on restore.

## Collective construction and CPU Numba

`gputree.block.build_block` is a CUDA device function. Call it from all
128 threads of a block after writing the block's coordinates. Pass separate
input and heap arrays of shape `(n, m)`, an int64 index array of length
`n`, and an int64 split-axis array of length at least `n.bit_length()`.
For `n <= 128` it returns a `DeviceView` that can be passed to and returned
from CUDA device functions. To emit a tree from a CUDA kernel, supply the
heap, index and axis buffers as outputs, then pass
`gputree.cuda.DeviceView(heap, indices, axes)` to a later launch.

```python
from numba import njit

@njit
def query_in_native_code(handle, x):
    return handle.query_radius_parallel(x, 0.9, return_sorted=True)

rows = query_in_native_code(tree, points)
```

Construction inside `@njit` and layout attribute access use a Python bridge.
An `@njit` function can receive, construct and return `KDTree` instances.
Compiled query methods call the native CUDA launcher. The explicit launcher
is also available as `gputree.cuda.compile_queries`. The host methods stage NumPy
inputs and outputs through the CUDA driver and synchronize the retained
stream. The CUDA device functions or CSR API keep pipeline data resident
when host results are unnecessary.

## Benchmarks

Run in the Khulud-pinned environment. The released CuPy KDTree baseline
requires CuPy 14 and NumPy 2, so it runs in a separate local environment.

```sh
conda create -p "$PWD/.conda/cupy-benchmark" -c conda-forge \
  python=3.12 'cuda-version=12.9' 'cupy=14.2' scipy cuda-cudart-dev cuda-cccl_linux-64
NUMBA_NUM_THREADS=4 python benchmarks/replay.py \
  --fixture ../khulud/tests/fixtures/datasets/helix_d6.npz \
  --radius 0.8 --repeat 9 --cupy-python .conda/cupy-benchmark/bin/python \
  --khulud-root ../khulud
```

The benchmark verifies CPU row parity, reports warmed median wall time,
throughput, and peak incremental CuPy allocator usage, and compares bounded
traversal, query ordering, dense cooperative scans, a Morton BVH prototype,
and block-local direct scans. Use `--points` and `--dimensions` to run a
generated workload.

`benchmarks/exact.py` compares selective heap bounds, tiled 1-NN, cooperative
subtree construction at 256 and 512 points, and contiguous leaves of 8, 16 and
32 points. It also runs SciPy, numba-kdtree and tiled exact GPU brute force.
The default matrix covers 4,096, 65,536 and 1,048,576 points, query batches
of 32 and 2,048, and uniform, clustered and anisotropic data.

```sh
NUMBA_NUM_THREADS=4 python benchmarks/exact.py \
  --points 4096 65536 --dimensions 3 6 --scipy-workers 4 \
  --backends heap-split default selective leaves leaves-warp gpu-leaves-warp scipy numba
NUMBA_NUM_THREADS=4 python benchmarks/exact.py \
  --points 4096 65536 --dimensions 3 6 --batches 1 8 32 \
  --backends heap-split tiled --operations k1 k1-finite
.conda/cupy-benchmark/bin/python benchmarks/exact.py \
  --points 65536 --dimensions 3 6 --backends cupy
python benchmarks/exact.py --fixture ../khulud/tests/fixtures/datasets/helix_d6.npz \
  --host-replay --sorted --backends heap scipy numba --operations replay-lists
```

The CSV records build, query and combined medians, peak CuPy allocations,
and validation status. Use `--dtype float64`, `--balanced` and
`--operations build` to isolate construction by dtype and tie mode. Use
`--operations upload` to measure uploading the source and packed SciPy
layout. `benchmarks/native.py` measures warmed compiled calls and both
Khulud replays. [Benchmark results](benchmarks/RESULTS.md)
