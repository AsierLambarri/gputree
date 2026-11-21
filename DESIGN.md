# gputree design

gputree stores one tree, the *box tree*: a balanced, bucketed k-d tree whose
nodes keep tight bounding boxes. It is the only representation. Kernels
written by users read it, the batched GPU kernels read it, and the CPU
fallback reads a host copy. Every search is exact, and every route returns
bit-identical results.

## Package layout

| Module | Role |
| --- | --- |
| `kd_tree.py`, `sklearn.py` | Public classes. They validate arguments, call the engine and format results for their library. |
| `cuda.py` | Public CUDA interface: device-resident batches, device functions, `build_block` and the array-size helpers `leaf_count` and `bucket_count`. |
| `_config.py` | `set_config`, `get_config` and `config_context`, modeled on scikit-learn. |
| `_validation.py` | Conversion and checks of user input. |
| `_engine.py` | `Engine`: owns the box tree, derived data and nearest-neighbor dispatch. |
| `_streams.py` | Stream ordering and buffer lifetimes (a mixin of `Engine`). |
| `_radius_search.py`, `_results.py` | Radius counts, lists and CSR results (a mixin of `Engine`), plus the reported bounding box and the sorting of result rows on the GPU. |
| `_routing.py` | Picks the search route for each call. |
| `_box_tree.py` | The tree layout, its size and row-range helpers, and the CPU builder. |
| `_build.py` | GPU construction: level kernels, block builds, bucket splits and `build_block`. |
| `_arithmetic.py` | Exact distances, ranking keys and the conservative screening thresholds. |
| `_traversal.py` | Stack-free walk of one thread, compiled for both the CPU and CUDA. Also the public device functions. |
| `_thread_search.py` | Batched searches with one thread per query: CUDA kernels and their CPU equivalents. |
| `_leaf_search.py` | Warp-per-query kernels and the grouped radius kernels. |
| `_warp.py` | Warp reductions and sorted register runs. |
| `_numba_support.py`, `_cuda_support.py` | Numba typing for `@njit` callers and the kernel-argument extension. |
| `_jit.py`, `_device.py` | Dual-target compilation helpers; `cuda.core` streams, the memory pool, device arrays and small helper kernels such as prefix sums. |
| `_adapter.py`, `_tree.py` | Shared base class and the import path used by version 1 pickles. |

Code that should run on both the CPU and the GPU is written once as a plain
Python function and registered with `_jit.jitable`. That decorator installs a
Numba overload for the `generic` target. Where the two targets must differ,
the code uses target-specific overloads: fused multiply-add and the bit cast
of a float64. The screening precision is chosen by the input types, float32
or float64.

## The box tree

For `n` points in `m` dimensions, the tree has `leaf_count(n)` leaves and
`bucket_count(n)` buckets, `2 ** (n.bit_length() - 6)` and
`2 ** (n.bit_length() - 3)` respectively, and at least one of each. A leaf
therefore holds 32 to 63 points (all of them when `n < 64`) and a bucket 4 to
7 (fewer when `n < 8`). In trees of at least 32 points, three more levels of
splits lie below each leaf.

Nodes are numbered from one: node 1 is the root and node `v` has children
`2v` and `2v + 1`. Leaf `j` is node `leaves + j`, and bucket `j` is node
`buckets + j`. A `DeviceView` holds six arrays:

- `points`, shape `(n, m)`, row-major: the coordinates, grouped by bucket and
  in ascending original index inside each bucket;
- `indices`, shape `(n,)`: the original index of every row;
- `lower` and `upper`, shape `(m, 2 * leaves)`: column `v` holds the exact
  per-axis minimum and maximum of the points below node `v`, for every node
  down to the leaves;
- `split_axes` and `split_values`, shape `(buckets,)`: the split of every
  inner node `v < buckets`, including the three levels inside each leaf.

Row ranges are implicit. Every level holds a power of two of nodes, and node
`j` (counted from zero) of the level `d` levels below the root starts at row
`leaf_start(j, n, d) = (j * n) >> d`. Every node owns a contiguous run of
rows that follows from `n` alone, so the tree stores no offsets. The warp
kernels still keep a small `(leaves, 2)` array of leaf row ranges, built
with the tree.

Every inner node splits on the axis of its widest extent, measured in
float64 on its tight box (the first such axis on ties). Its left child gets
the rows that the implicit ranges assign to it, about half, and takes the
points that come first in `(coordinate, original index)` order, with `-0.0`
equal to `0.0`. Every split is therefore a median by count, and equal
coordinates are always broken by original index. `split_values[v]` is the
coordinate of the first point of the right child, so a query belongs to the
right child when its coordinate is at least the split value. The layout has
no options: unlike numba-kdtree, the constructor takes no `leafsize`,
`compact`, `balanced` or `root_bbox`.

The design follows Wald's observation, in his cudaKDTree and cuBQL
libraries, that the faster variants of a GPU k-d tree store more than a
left-balanced tree with one point per node: tight boxes, which bound the
points below a node more closely than the split planes above it, and
buckets of several points. gputree adds both and keeps his stack-free walk.

Boxes stop at the leaves. Above them, the searches prune with boxes, so the
split axis can follow the data at every node at no query cost; the planes
only choose which child to visit first. Warps scan whole leaves and ignore
the buckets. Single threads walk on into the buckets, where the planes prune
as well.

### Construction

`_build.py` builds the tree on the GPU from the top down, one level at a
time, without a global sort. Splitting a node needs the point of a given
rank along its axis and a stable partition around that point.

Selection works on integer keys. Every coordinate maps to an unsigned key
that orders like the number, with `-0.0` mapped to the key of `0.0`. Rounds
of 8-bit digit histograms narrow down, for every node of the level at once,
the key prefix that holds the wanted rank. The bits that all keys of a node
share are known from its box and skipped, and a node is finished as soon as
its prefix holds a single point. Each block counts the digits of a chunk of
1,024 points, which overlaps at most two nodes, and adds them to the nodes'
histograms. The last block to finish a node picks the node's next digit.
The host launches a fixed number of rounds, four for float32 keys and eight
for float64, so the loop needs no host synchronization.

The partition then flags every point as below or equal to its node's
selected prefix, both flags packed in one 64-bit integer, and one prefix sum
over the flags gives every point its place. Points below go left, equal
points go left in index order until the left child is full, and the others
go right. The partition is stable, so both children keep the original index
order. Points and ids move to the other buffer, and the first point of each
right child records the split value.

The children's boxes are reduced from the moved points over integer keys
rather than coordinates, because integer comparisons run at full rate while
float64 ones are slow on most GPUs. Each chunk reduces partial boxes for the
children it overlaps, and one block per node combines them.

Once every node of a level holds at most 4,096 points, one thread block
finishes each node's subtree in shared memory. It runs the same selection
with 5-bit digits and partitions with warp ballots. Only 16-bit row
positions move between levels; the coordinates are gathered into the final
row-major array once, at the end. Because every partition is stable, the
leaves come out in index order without sorting. Trees of at most 4,096
points take this path from the root.

One warp per leaf then splits the leaf into buckets, in registers: each lane
holds two of the leaf's at most 63 points. At every level the warp reduces
each node's extents with shuffles, picks the widest axis, sorts each node's
points by `(key, position)` with a bitonic network in registers, records the
plane and moves the right child to the upper half of the node's slots. A
last register sort puts every bucket back in index order before the rows
are permuted in place.

Small host inputs (up to `HOST_BUILD_LIMIT = 8192` points, while the host
fallback is enabled and no GPU route is forced) are built on the CPU instead.
`build_tree_host` applies the same rule with a stable sort per node and
produces bit-identical arrays. The GPU copy is uploaded the first time a GPU
route needs it.

Before a GPU build, one fused kernel computes the bounding box, which
becomes the root's box, and checks that every coordinate is finite.

`gputree.cuda.build_block` exposes the block build and the bucket split to
user kernels for up to 1,024 points, and `build_block_into` builds trees of
any size in caller-provided scratch memory. Both fill a `DeviceView` that
the caller allocates with `leaf_count` and `bucket_count`, and both need a
multiple of 32 threads per block.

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

Results are ranked by `(distance, original index)`. Distances are compared
through their int64 bit patterns (`_arithmetic.order_key`), which order
nonnegative float64 values the same way but use integer instructions.

Screens compute cheaper quantities in the coordinate precision: float32
when both the tree and the query are float32, otherwise float64. For `p = 2`
the screen is the squared distance. For `p = 1` it is the sum of absolute
differences, and for any other norm the largest difference, which no
Minkowski distance is smaller than. A screen may keep a point or subtree
that the exact test rejects, but it never rejects one that the exact test
accepts.

The thresholds come from the error bound of a sum of `m` rounded terms, plus
an absolute term for subnormal results:

- `outer_threshold` decides that a point or box is certainly outside a limit.
- `inner_threshold` decides that a point or box is certainly inside a radius.
- `norm_thresholds` gives both for the screened norms of `p != 2`. The inner
  one exists only for `p = 1` and `p = inf`, whose screens equal the
  distance up to rounding.
- `plane_threshold` decides that a split plane is certainly beyond the limit.

A radius test accepts a point below the inner threshold without computing
its exact distance; only points between the two thresholds need it. The
bounds do not assume a nonzero limit, so a zero radius or a k-NN cutoff of
zero still prunes. Any change to the arithmetic needs a matching bound.

## Search routes

`_routing.py` chooses one route per call. Every route walks the same tree
and returns identical results, so the choice only affects speed.
`gputree.cuda.explain` reports it, and `set_config(route=...)` forces it for
tests and benchmarks.

| Route | Serves | Implementation |
| --- | --- | --- |
| `host` | Input and output on the host, `p` in {1, 2, inf}, and `queries * log2(n) * m <= 2**17` with `n <= 2**20` | `_thread_search.*_host`: the per-thread walk compiled with `numba.njit`, parallel over queries |
| `warp` | Euclidean norm, non-empty tree, and `k <= 64` for nearest neighbors, unless one thread per query is faster (see Thread searches) | `_leaf_search`: one warp per query, or 32 queries per warp for dense radius batches |
| `thread` | Large k-NN batches in few dimensions, and everything else (`p != 2`, `k > 64`, empty trees) | `_stack_search`: one GPU thread per query with a short stack |

The host limits were measured on an RTX 4060 with 24 CPU threads. Below them,
a GPU round trip, about 0.3 ms for nearest neighbors and 0.6 ms for radius
lists, costs more than the CPU search.

### Per-thread walk

`_traversal.py` walks the tree with one thread and remembers only `(node,
previous)`, following Wald (2022):

- arriving from the parent enters the node;
- arriving from the near child moves on to the far child, if the far side may
  still hold an answer;
- arriving from the far child returns to the parent.

Entering a node down to the leaves first tests its box and skips the node
when the box is out of reach. Entering a bucket hands its rows to the scan.
Any other node continues to its near child, the side of its split plane that
holds the query. So boxes prune down to the leaves and planes below them.

The tests are ordered to stay cheap. Boxes are tested only once the limit
is finite: from the start for a radius or a finite upper bound, otherwise
once `k` candidates have been found. Before that nothing can be out of
reach. When the walk comes back from a near child, the far child's plane is
tested first, one coordinate, and its box only on entering it. The far child
is visited on equality, because a point at the same distance can still win
on its index.

Buckets are scanned one point per iteration of the same loop that moves
through the tree, not in an inner loop. Threads of a warp that scan and
threads that move then stay in step, which reduces SIMT divergence.

`nearest_k` keeps the best `k` pairs in a binary max-heap in the caller's
arrays and sorts them at the end. `radius_next` returns after every match
with the state `(node, previous, row)`, where a nonzero `row` resumes the
scan inside the bucket `previous`. The device functions and the host route
use this walk; batched GPU searches use the stack walk of `_stack_search.py`
(see Thread searches).

### Warp searches

`_leaf_search.py` runs one warp per query for the Euclidean norm. It walks
the boxes four binary levels at a time:

1. Each lane tests one of up to 16 child boxes, and a ballot collects the
   survivors. Boxes are stored one row per axis, so consecutive lanes read
   consecutive memory.
2. The warp descends into the survivor with the smallest box distance.
3. The lane whose number equals the current level keeps that level's remaining
   children in registers, so backtracking needs no memory.
4. When the warp returns to the level it tested last, the children's gaps are
   still in registers and are re-checked against the tightened cutoff. Older
   levels are not reloaded, because measurement showed that reloading costs
   more than it prunes.

Leaves are scanned 32 points at a time: each lane screens one point and
refines it with the exact float64 distance if it may qualify.

The k-NN search proceeds as follows:

- **Seed.** The search follows the split planes to the query's home leaf and
  first scans the smallest ancestor's range that holds at least `2k` points.
  The walk then skips those leaves.
- **Ranking.** It keeps `(distance, index)` pairs in one sorted run of 32
  registers, or two runs when `k > 32`, comparing distances through their
  bit patterns. `k = 1` keeps a single pair.
- **Merging.** A few new candidates are inserted directly; a fuller batch is
  merged with a bitonic network.

Radius searches accept any child box whose farthest point lies inside the
radius, descend into boxes that are only partly inside, and test individual
points only in the leaves they reach. Radius batches of at least 8192
queries (32768 below five dimensions) on trees of 2^18 points or more are
processed in home-leaf order, found with a counting sort, through an index
indirection in the kernels. This keeps neighboring warps on the same boxes
while counts and CSR rows stay in the caller's query order.

Dense radius batches, with at least 32 queries per leaf in at most four
dimensions (every point of the tree, for example), use grouped kernels
instead. The queries are put in home-leaf order and each warp takes 32 of
them. The warp walks the tree once for the bounding box of its group and
the largest radius in it, copies every leaf it reaches to shared memory
once, and every lane tests its own query against that copy. From five
dimensions on, a group's box reaches so many leaves that one warp per query
is faster, as measured on an RTX 4060.

On the GPU, radius lists take a count pass, a prefix sum, then a fill pass
into exact CSR slots, with either the warp or the thread kernels. Rows
follow the visiting order. When
sorting is requested, the GPU sorts rows of up to 32 entries in the
registers of one warp and longer rows with one block, in shared memory up to
2,048 entries. Short CPU rows use an insertion sort.

### Thread searches

`_stack_search.py` runs one GPU thread per query. The walk goes to the child
on the query's side of each split plane and pushes the other child, with the
query's offset from the plane, on a per-thread stack that holds at most one
entry per level. A child taken from the stack is skipped when its offset
exceeds the cutoff or, above the leaves, when its tight box is out of reach.
Testing boxes only there was faster than testing every node on the way down.
Buckets are scanned with the same screens and exact distances as the other
searches. `k = 1` keeps the best pair in registers, `k <= 64` keeps a heap
in per-thread memory, and larger `k` ranks in the output row. Kernels are
compiled for each dimension. Batches of at least 2**18 queries, except k-NN
with `k = 1`, are first sorted by home leaf.

One thread per query does less work than a warp per query but needs enough
queries to fill the GPU, which holds about 37,000 threads on an RTX 4060. The
router therefore uses it for k-NN with `k = 1` from 16,384 queries in up to
six dimensions, and with `k <= 16` from 16,384 queries in one or two
dimensions, 131,072 in three or four and 1,048,576 in five or six. The warp
search stays faster for larger `k`, for Euclidean radius searches and in more
dimensions. Smaller (2-3 points) or larger (8-15 points) buckets changed these
searches by at most about 10% either way, so buckets keep 4 to 7 points.

## Streams, lifetimes and pickling

- **Readiness.** The engine records a readiness event after construction or
  upload. `use_stream` makes the consumer stream wait for that event unless it
  has already completed. Each derived structure, such as the coordinates in
  original order, is built once, under a lock, on the first consumer's
  stream, with its own event. The construction stream is never used again,
  so it may be destroyed.
- **Memory and streams.** Device arrays are Numba views of buffers from the
  `cuda.core` stream-ordered memory pool (see `gputree._device`). Streams are
  `cuda.core` streams internally; callers may pass Numba, CuPy, PyTorch or
  `cuda.core` streams, objects with `__cuda_stream__`, or raw handles. The
  default is the legacy default stream. Prefix sums, fills, gathers and row
  sorts are small Numba kernels, so no other GPU library is needed.
- **Lifetimes.** `retain` keeps inputs, outputs and scratch buffers alive until
  the work recorded on their stream completes.
- **Devices.** The engine checks that both `cuda.core` and Numba target the tree's
  device.
- **Pickling.** Version 2 pickle state is `(2, (points, indices, lower, upper,
  split_axes, split_values))` with host arrays. Restoring keeps the arrays on
  the host until a GPU route needs them. Version 1 pickles stored the
  construction options, a heap and a bounding box: the options and the box
  are ignored, the points are restored to original order and the box tree is
  rebuilt on the CPU. Import
  paths used by older pickles (`gputree.kd_tree.KDTreeType`,
  `gputree._tree.KDTree`) remain valid.

## `@njit` callers

A compiled tree value holds two things:

- a NRT-managed reference to the Python tree, so it can be returned to Python
  and keeps its GPU memory alive;
- host copies of the six tree arrays when the tree has at most
  `HOST_TREE_LIMIT` points and the host fallback is enabled.

Compiled `query` and `query_radius` run the CPU search natively, without the
GIL, when the routing rule allows. Otherwise they call the Python method in
object mode, which uses exactly the same routes. `size` is read natively.
Construction and the `data` and `idx` attributes
always use object mode, because the tree owns Numba device arrays, which are
Python objects.

## Extending gputree

- **New route or kernel.** Add it to `_routing.py` with a predicate that uses
  only information available before the launch. Make `set_config(route=...)`
  able to force it, and add it to `ROUTES` in `tests/_support.py`.
  `tests/test_exactness.py` then compares it with the brute-force oracle,
  including ties, duplicates, zero radii, finite bounds, extreme coordinates
  and odd sizes.
- **Layout.** The GPU builder, `build_tree_host` and `build_block` must keep
  producing the same arrays. Any change to the split rule goes into all
  three.
- **Arithmetic.** Keep every decisive comparison on `_arithmetic.distance`.
  Derive a new screening bound before using a cheaper precision.
- **Kernel cache.** Kernels use `cache=True`. Numba invalidates a cached kernel
  when its own source file changes, but not when a helper in another file
  does. After editing `_arithmetic.py`, `_box_tree.py`, `_traversal.py` or
  `_warp.py`, clear `NUMBA_CACHE_DIR` or the `__pycache__` folders.
- **Benchmarks.** Validate the change against the oracle, then compare it with
  the previous version using `benchmarks/bench.py`, ideally interleaving runs
  of both, because GPU clocks vary by about ±15% between runs. Record results
  in `benchmarks/RESULTS.md`.
