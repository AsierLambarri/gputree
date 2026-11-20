# gputree design

gputree stores a k-d tree as a complete, left-balanced heap with one point
per node. That heap is the only canonical representation: kernels written by
users read it, the CPU fallback reads a host copy, and a bucketed *leaf index*
is derived from it for batched GPU searches. Every search is exact, and every
route returns bit-identical results.

## Package layout

| Module | Role |
| --- | --- |
| `kd_tree.py`, `sklearn.py` | Public classes. They validate arguments, call the engine and format results for their library. |
| `cuda.py` | Public CUDA interface: device-resident batches, device functions, `build_block`. |
| `_config.py` | `set_config`, `get_config` and `config_context`, modeled on scikit-learn. |
| `_validation.py` | Conversion and checks of user input. |
| `_engine.py` | `Engine`: owns the heap, derived data and nearest-neighbor dispatch. |
| `_streams.py` | Stream ordering and buffer lifetimes (a mixin of `Engine`). |
| `_radius_search.py`, `_results.py` | Radius counts, lists and CSR results (a mixin of `Engine`), plus the result type and small helpers. |
| `_routing.py` | Picks the search route for each call. |
| `_build.py` | Heap construction: GPU level-by-level sort, block-level builds and the CPU builder. |
| `_arithmetic.py` | Exact distances and the conservative screening thresholds. |
| `_traversal.py` | Stack-free heap traversal, compiled for both the CPU and CUDA. Also the public device functions. |
| `_heap_search.py` | Batched heap searches: CUDA kernels and their CPU equivalents. |
| `_leaf_index.py`, `_leaf_search.py` | The leaf index and its warp-per-query kernels. |
| `_warp.py` | Warp reductions and sorted register runs. |
| `_numba_support.py`, `_cuda_support.py` | Numba typing for `@njit` callers and the kernel-argument extension. |
| `_jit.py`, `_device.py` | Dual-target compilation helpers; `cuda.core` streams, the memory pool, device arrays, CCCL sorts and scans. |
| `_adapter.py`, `_tree.py` | Shared base class and the import path used by version 1 pickles. |

Code that should run on both the CPU and the GPU is written once as a plain
Python function and registered with `_jit.jitable`. That decorator installs a
Numba overload for the `generic` target. Where the two targets must differ,
the code uses target-specific overloads: fused multiply-add, and the screening
precision for float32 or float64 inputs.

## The heap

`points[i]` holds the coordinates of node `i`, `ids[i]` its original row and
`axes[level]` the split axis shared by all nodes of a level. Node `i` has
children `2i + 1` and `2i + 2`. The left subtree of every node holds exactly
the points that sort before its pivot along its axis. The last level fills
from the left, so the heap occupies one contiguous array.

Construction (`_build.py`):

- **Axis schedule.** Axes cycle in order. When the widest extent exceeds four
  times the narrowest, each level instead splits the axis whose predicted
  extent is largest and then halves that estimate. `compact=True` cycles the
  axes in order of decreasing extent.
- **GPU build.** Each level sorts the unplaced ids by `(subtree tag,
  coordinate)`. For float32 without `balanced`, the sort key is one packed
  64-bit integer; otherwise it is a lexicographic sort. The pivot of each
  subtree becomes its node, and the others are retagged with a child. Once a
  subtree fits in 512 threads, one launch finishes all subtrees in shared
  memory with a bitonic sort.
- **Small trees.** Trees of up to 1024 points are built by one block.
- **CPU build.** Small host inputs (up to `HOST_BUILD_LIMIT = 8192` points)
  are built on the CPU instead. A quickselect on `(coordinate, index)` picks
  the same pivots in O(n log n) time, giving the same heap as a GPU build with
  `balanced=True`. The GPU copy is uploaded the first time a GPU route needs it.
- **Bounding box.** One fused kernel computes the bounding box and checks that
  every coordinate is finite.
- **`build_block`.** Exposes the block builder to user kernels, for up to 1,024
  points and any block size.

## Exact arithmetic and screens

A distance that decides a result comes from `_arithmetic.distance`. It sums
squared float64 differences with fused multiply-adds: `libdevice.fma` on the
GPU and `llvm.fma` on the CPU. The square root is taken in the normal range;
outside it, the sum is rescaled by the largest difference. The CPU fallback
and the GPU therefore agree to the last bit.

The other norms work as follows:

- `p = 1` sums absolute differences.
- `p = inf` takes the largest difference.
- Any other `p` uses `pow`, which may differ by one ulp between the CPU and
  the GPU. For that reason the host route only serves `p` in {1, 2, inf}.

Screens compute the same quantities in the coordinate precision: float32
when both the tree and the query are float32, otherwise float64. A screen may
keep a point or subtree that the exact test rejects, but it never rejects one
that the exact test accepts.

The thresholds come from the error bound of a sum of `m` rounded squares,
plus an absolute term for subnormal results:

- `outer_threshold` decides that a point or box is certainly outside a limit.
- `inner_threshold` decides that a box is certainly inside a radius.
- `plane_threshold` decides that a split plane is certainly beyond the limit.

The bounds do not assume a nonzero limit, so a zero radius or a k-NN cutoff
of zero still prunes. Any change to the arithmetic needs a matching bound.

## Search routes

`_routing.py` chooses one route per call. Every route returns identical
results, so the choice only affects speed. `gputree.cuda.explain` reports it,
and `set_config(route=...)` forces it for tests and benchmarks.

| Route | Serves | Implementation |
| --- | --- | --- |
| `host` | Input and output on the host, `p` in {1, 2, inf}, and `queries * log2(n) * m <= 2**17` with `n <= 2**20` | `_heap_search.*_host`: CPU heap traversal, parallel over queries |
| `leaf` | Euclidean norm, `k <= 64`, non-empty tree | `_leaf_search`: one warp per query over the leaf index |
| `heap` | Everything else (`p != 2`, `k > 64`, empty trees) | `_heap_search.*_device`: one thread per query over the heap |

The host limits were measured on an RTX 4060 with 24 CPU threads. Below them,
a GPU round trip, about 0.3 ms for nearest neighbors and 0.6 ms for radius
lists, costs more than the CPU search.

### Heap traversal

`_traversal.step` advances a stack-free walk that remembers only `(node,
previous, depth)`, following Wald (2022):

- arriving from the parent enters the node;
- arriving from the near child moves on to the far child, if the far side may
  still hold an answer;
- arriving from the far child returns to the parent.

The far child is visited on equality, because a point at the same distance
can still win on its index. The device functions, the batched heap kernels
and the CPU fallback all use this walker.

### Leaf index

`_leaf_index.py` cuts the heap so that each bottom subtree, a *leaf*, holds
32 to 63 points, and packs each leaf contiguously.

- **Pivot routing.** Interior pivots above the cut follow the split planes
  below them to the leaf that contains them geometrically, so leaf boxes stay
  tight.
- **Boxes.** A bottom-up reduction computes the box of every one-based node.
  Coordinates and boxes are stored axis-major, so consecutive lanes read
  consecutive memory.

The leaf index is built on first use, on the consumer's stream, and cached.

`_leaf_search.py` runs one warp per query. It walks the box hierarchy four
binary levels at a time:

1. Each lane tests one of up to 16 child boxes, and a ballot collects the
   survivors.
2. The warp descends into the survivor with the smallest box distance.
3. The lane whose number equals the current level keeps that level's remaining
   children in registers, so backtracking needs no memory.
4. When the warp returns to the level it tested last, the children's gaps are
   still in registers and are re-checked against the tightened cutoff. Older
   levels are not reloaded, because measurement showed that reloading costs
   more than it prunes.

Radius batches of at least 8192 queries (32768 below five dimensions) on trees of
2^18 points or more are processed in home-leaf order through an index
indirection in the kernels, which keeps neighboring warps on the same boxes
while counts and CSR rows stay in the caller's query order.

The k-NN search proceeds as follows:

- **Seed.** The search first scans a contiguous range around the query's home
  leaf, holding at least `2k` points.
- **Ranking.** It keeps `(distance, index)` pairs in one sorted run of 32
  registers, or two runs when `k > 32`.
- **Merging.** A few new candidates are inserted directly; a fuller batch is
  merged with a bitonic network.

Radius counts accept any box whose far corner lies inside the radius by its
range length, and test individual points only in partial leaves. Radius lists
use the same walk: a count pass, a prefix sum, then a fill pass into exact
CSR slots. Rows follow the visiting order. When sorting is requested, one
radix sort on the key `row * n + index` sorts every row on the GPU. Short CPU
rows use an insertion sort.

## Streams, lifetimes and pickling

- **Readiness.** The engine records a readiness event after construction or
  upload. `use_stream` makes the consumer stream wait for that event unless it
  has already completed. Each derived structure is built once, under a lock,
  on the first consumer's stream, with its own event. The construction stream
  is never used again, so it may be destroyed.
- **Memory and streams.** Device arrays are Numba views of buffers from the
  `cuda.core` stream-ordered memory pool (see `gputree._device`). Streams are
  `cuda.core` streams internally; callers may pass Numba, CuPy, PyTorch or
  `cuda.core` streams, objects with `__cuda_stream__`, or raw handles. The
  default is the legacy default stream. Radix sorts use CCCL (`cuda.compute`)
  with `uint64` keys and `int64` values so they compile once per process;
  prefix sums are a small Numba block-scan kernel.
- **Lifetimes.** `retain` keeps inputs, outputs and scratch buffers alive until
  the work recorded on their stream completes.
- **Devices.** The engine checks that both `cuda.core` and Numba target the tree's
  device.
- **Pickling.** Version 1 pickle state is `(1, (leafsize, compact, balanced),
  (points, ids, axes, bbox))` with host arrays. Restoring keeps the arrays on
  the host until a GPU route needs them. Import paths used by older pickles
  (`gputree.kd_tree.KDTreeType`, `gputree._tree.KDTree`) remain valid.

## `@njit` callers

A compiled tree value holds two things:

- a NRT-managed reference to the Python tree, so it can be returned to Python
  and keeps its GPU memory alive;
- host copies of the heap when the tree has at most `HOST_TREE_LIMIT` points
  and the host fallback is enabled.

Compiled `query` and `query_radius` run the CPU search natively, without the
GIL, when the routing rule allows. Otherwise they call the Python method in
object mode, which uses exactly the same routes. Construction and the
`data`, `idx`, `root_bbox` and `leafsize` attributes always use object mode,
because the tree owns Numba device arrays, which are Python objects.

## Extending gputree

- **New route or kernel.** Add it to `_routing.py` with a predicate that uses
  only information available before the launch. Make `set_config(route=...)`
  able to force it, and add it to `ROUTES` in `tests/_support.py`.
  `tests/test_exactness.py` then compares it with the brute-force oracle,
  including ties, duplicates, zero radii, finite bounds, extreme coordinates
  and odd sizes.
- **Arithmetic.** Keep every decisive comparison on `_arithmetic.distance`.
  Derive a new screening bound before using a cheaper precision.
- **Kernel cache.** Kernels use `cache=True`. Numba invalidates a cached kernel
  when its own source file changes, but not when a helper in another file
  does. After editing `_arithmetic.py`, `_traversal.py` or `_warp.py`, clear
  `NUMBA_CACHE_DIR` or the `__pycache__` folders.
- **Benchmarks.** Validate the change against the oracle, then compare it with
  the previous version using `benchmarks/bench.py`, ideally interleaving runs
  of both, because GPU clocks vary by about ±15% between runs. Record results
  in `benchmarks/RESULTS.md`.
