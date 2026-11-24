# gputree design

gputree stores one tree, the *box tree*: a balanced, bucketed k-d tree whose
nodes keep tight bounding boxes. It is the only representation. The batched
GPU searches and kernels written by users read it. The batched searches are
a literal port of cudaKDTree's stack-based traversal and use its arithmetic;
the device functions for user kernels compute exact float64 distances.

## Package layout

| Module | Role |
| --- | --- |
| `kd_tree.py`, `sklearn.py` | Public classes. They validate arguments, call the engine and format results for their library. |
| `cuda.py` | Public CUDA interface: device-resident batches, device functions, `build_block` and the array-size helpers `leaf_count` and `bucket_count`. |
| `_validation.py` | Conversion and checks of user input. |
| `_engine.py` | `Engine`: owns the box tree, derived data and the k-NN calls. |
| `_streams.py` | Stream ordering and buffer lifetimes (a mixin of `Engine`). |
| `_pipeline.py` | Host batches split into chunks on concurrent streams. |
| `_radius_search.py`, `_results.py` | Radius counts, rows and CSR results (a mixin of `Engine`), plus sorting rows on the GPU and the distances of radius matches. |
| `_rows.py` | `Rows`, the `(n,)` sequence of variable-length result rows, and its Numba type. |
| `_stack_search.py` | The batched GPU searches: cudaKDTree's stack walk and result objects, one thread per query. |
| `_box_tree.py` | The tree layout, its size and row-range helpers, and the CPU builder. |
| `_build.py` | GPU construction: level kernels, block builds, bucket splits and `build_block`. |
| `_arithmetic.py` | Distances: the squared distance of the batched searches, and the exact float64 distances, ranking keys and screening thresholds of the device functions. |
| `_traversal.py` | Stack-free walk of one thread, compiled for both the CPU and CUDA: the public device functions. |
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
rows that follows from `n` alone, so the tree stores no offsets. The build
also keeps a small `(leaves, 2)` array of leaf row ranges, which the warp
searches of 0.3 used; no search reads it now.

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

Boxes stop at the leaves. The device functions prune with them above the
leaves and with the split planes below. The batched searches, like
cudaKDTree's stack walk, use only the split planes, down to the buckets.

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

Every tree is built on the GPU, also from host data. `build_tree_host`
applies the same rule on the CPU with a stable sort per node and produces
bit-identical arrays; it rebuilds the trees of version 1 pickles, which are
uploaded the first time a search needs them.

Before a GPU build, one fused kernel computes the bounding box, which
becomes the root's box, and checks that every coordinate is finite.

`gputree.cuda.build_block` exposes the block build and the bucket split to
user kernels for up to 1,024 points, and `build_block_into` builds trees of
any size in caller-provided scratch memory. Both fill a `DeviceView` that
the caller allocates with `leaf_count` and `bucket_count`, and both need a
multiple of 32 threads per block.

## Batched searches

`_stack_search.py` answers every batched query, one GPU thread per query.
It is a literal port of cudaKDTree's stack-based traversal
(`traverse_default`) and of its result objects, onto the split planes of the
box tree; `benchmarks/cukd_numba.py` keeps the stand-alone port it was taken
from. There is no routing: every k-NN and radius call takes the same path.

- **Walk.** Each thread copies its query to registers (selecting among
  registers up to four dimensions, indexing above, as cudaKDTree does for
  `float3` and `vec_float`). It goes to the child on the query's side of
  every split plane and pushes the other child, with its squared distance
  from the plane, on a stack of 30 entries of `(int32 node, float32
  distance)`. A popped child is visited only when that distance is below the
  cull distance. At a bucket the walk hands the squared distance of every
  point to the result object, which returns the new cull distance.
- **Result objects.** The closest point (`FCPResult`), the `k` nearest
  (`FlexHeapCandidateList`: a max-heap of int64 keys that pack the float32
  squared distance above the row, with `k` known at run time), and radius
  count and fill (the result objects of `benchmarks/cudakdtree.cu`). Small
  heaps live in per-thread memory (16 or 64 slots); for `k > 64` the heap
  lives in the output row of indices.
- **Arithmetic.** As in cudaKDTree, the squared distance is computed in the
  coordinate type (`_arithmetic.coordinate_squared_distance`, one fused
  multiply-add per axis) and handed to the result objects as float32, also
  for float64 trees. Distances are reported squared, exactly as compared, so
  no square root is taken; equal distances come in tree order, and a radius
  test is `squared <= float32(r) ** 2`.
  The tests reproduce this arithmetic on the CPU and require the same
  distances and counts, accepting any tied neighbor.
- **Additions to cudaKDTree.** k-NN rows are sorted by distance when the walk
  ends unless the caller opts out (`return_sorted` / `sort`). The kernel
  then reads the heap out: points at a finite `distance_upper_bound` do not
  count (the bound of the API is strict), found neighbors come first, and
  the rest of the row is `inf` and `-1`.
- **Radius lists.** A count pass, a prefix sum, and a fill pass into exact
  CSR slots, in the order the walk visits the points.
- **Sorted radius rows.** When a radius search is sorted (`return_sorted=True`
  or `"index"` by original index, `"distance"` by squared distance, then
  index), the fill pass writes one int64 key per match instead of the index
  and distance: the original index above the bits of the float32 squared
  distance, or the reverse. Indices and the bit patterns of non-negative
  floats are non-negative and order like their values, so a plain ascending
  sort of the keys gives either order and carries the distance along.
  `_results.sort_keys` then sorts every CSR row in separate kernels on the
  same stream and unpacks the keys into indices and distances. A warp takes
  one row at a time: up to 64 keys are sorted in its registers (a bitonic
  network of shuffles), up to 256 in its own 2 KB of shared memory. Longer
  rows are appended to a list with an atomic counter, which a second kernel
  with a fixed grid (four blocks per multiprocessor) reads on the device and
  sorts row by row, in shared memory up to 4,096 keys and in place in global
  memory beyond. Nothing is read on the host, and unsorted fills keep their
  own kernels. In a host pipeline, each sorted chunk's fill waits on the GPU
  (an event) for the previous chunk's sort: otherwise every chunk's fill is
  ready at once and they share the GPU, so every sort, and the download
  behind it, waits for the last fill.

Two more walks can be selected with `walk=` for tests and experiments, with
the same result objects and arithmetic: literal ports of cudaKDTree's
stack-free walk (`traverse_stack_free`), which skips a node on entry when
its tight box is out of reach, and of closest-corner tracking
(`traverse_cct`), which starts from the root's tight box and cuts every
child's region from its parent's at the split plane, as cudaKDTree does.
(Projecting onto every child's tight box instead made CCT slower than the
stack walk: in 6D it reads about 24 scattered values per node and prunes
little more.) Box and corner distances accumulate with the same per-axis
fused multiply-add as point distances, so they never exceed the distance of
a point inside and pruning never drops one.

A fourth walk, `walk="warp"`, is gputree's own: one warp answers one query.
All lanes run CCT in step down to the leaves, so each split plane is one
broadcast read and the corners stay in registers; lane `t` holds stack entry
`t`, and a pop fetches it with shuffles. A leaf is scanned 32 consecutive
points at a time. The k-NN list (`k <= 32`) is sorted across the lanes (lane
`j` holds the `j`-th best key) and a point enters with a ballot, a count and
a shift; radius matches are counted and written with ballots and prefix bit
counts.

The public calls choose the walk per call with `_stack_search.select_walk`
from their `walk` argument (`"auto"` by default, `"stack"` or `"warp"`; the
CCT and stack-free walks are not offered). The boundaries of `"auto"` were
measured on an RTX 4060 for 1K to 10M points, 3D and 6D, `k` from 1 to 32 and
radius searches (`TRAVERSAL_PLAN.md`): the warp walk wins when a query has
much work (many neighbors, many dimensions, or a tree whose points outgrow the
24 MB L2, from about 2M points in 3D), and the stack walk when it has little.
So `k = 1` takes the stack walk; heavy trees (`dimensions >= 5` or
`n >= 2**21`) the warp walk; light trees the warp walk for `16 <= k <= 32`
and the stack walk otherwise, radius searches included. The warp walk never
takes `k > 32`, and forcing it with a larger `k` raises `ValueError`.

Only the Euclidean norm is supported: code for other norms (`pow`) cost every
kernel 8 to 17 registers. Kernels are compiled for each dimension and
coordinate type, and use 26 to 41 registers per thread. The warp searches,
grouped radius searches, query sorting and the CPU searches of 0.3 are kept
at the git tag `pre-traversal`; `TRAVERSAL_PLAN.md` tracks which of them come
back.

## Device functions

The device functions of `gputree.cuda` (`nearest`, `nearest_k`,
`radius_count`, `radius_next`) are the 0.3 walk of `_traversal.py`. They
accept every Minkowski norm and compute exact distances, so they can differ
from the batched searches at near-ties and on radius boundaries.

### Exact arithmetic and screens

A distance that decides a result comes from `_arithmetic.distance`. It sums
squared float64 differences with fused multiply-adds: `libdevice.fma` on the
GPU and `llvm.fma` on the CPU. The square root is taken in the normal range;
outside it, the sum is rescaled by the largest difference. Compiled for the
CPU (`numba.njit`) and the GPU, the functions agree to the last bit except
for norms that use `pow`.

The other norms work as follows:

- `p = 1` sums absolute differences.
- `p = inf` takes the largest difference.
- Any other `p` uses `pow`, which may differ by one ulp between the CPU and
  the GPU.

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
scan inside the bucket `previous`.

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
  the work recorded on their stream completes. Freed buffers return to the
  pool ordered on the legacy default stream, which does not wait for
  non-blocking streams, so temporaries that a helper drops while its kernels
  are queued (the tile totals of the prefix sum) go through
  `_device.release_after`, which keeps them until an event recorded after
  those kernels completes.
- **Host pipelines.** Searches with NumPy queries (`_pipeline.Pipeline`)
  split the batch into up to 8 chunks of at least 65,536 queries, each on its
  own non-blocking stream (cached per thread and device) that waits for the
  tree's readiness event. Every chunk's uploads and kernels are queued before
  any download, so a download into ordinary memory, which blocks the host,
  never holds back later kernels; downloads into pinned memory overlap
  freely. Each chunk holds its device buffers until the pipeline has
  synchronized every stream, also on errors; if a synchronization fails, the
  buffers are kept forever rather than freed under a running kernel. Radius
  searches count and scan every chunk first, then read each chunk's offsets
  (waiting for that chunk only) and queue its fill; once the grand total is
  known, each chunk downloads into its slice of one host array, and the chunk
  offsets are shifted into one offsets array on the host.
- **Radius rows.** Host radius results are `_rows.Rows`: a flat array and
  int32 offsets, with rows created as NumPy views only when read. A Numba
  extension type unboxes them into a struct of the two arrays, so `rows[i]`
  and `len(rows)` compile in `@njit` code. Distances are written by the fill
  kernel itself (`_fill_distance_process`, `_fill_leaf_distances`); sorted
  rows get them from their keys. `_results.match_distances` serves the
  scikit-learn interface, which computes distances for index-sorted rows.
- **Host results.** Large host results are lent pinned blocks by
  `_device.PinnedPool`. A block's owner is the base of the NumPy array and of
  its views and is held by Numba slices of it, so the block is reused only
  after the last view is freed and after the events of the copies into it.
- **Devices.** The engine checks that both `cuda.core` and Numba target the tree's
  device.
- **Pickling.** Version 2 pickle state is `(2, (points, indices, lower, upper,
  split_axes, split_values))` with host arrays. Restoring keeps the arrays on
  the host until a search needs them. Version 1 pickles stored the
  construction options, a heap and a bounding box: the options and the box
  are ignored, the points are restored to original order and the box tree is
  rebuilt on the CPU. Import
  paths used by older pickles (`gputree.kd_tree.KDTreeType`,
  `gputree._tree.KDTree`) remain valid.

## `@njit` callers

A compiled tree value holds an NRT-managed reference to the Python tree, so
it can be returned to Python and keeps its GPU memory alive, and its size.
Compiled `query` and `query_radius` call the Python methods in object mode
and run on the GPU, like Python calls; argument dtypes are checked when the
caller is compiled. Construction and the `data` and `idx` attributes also
use object mode, because the tree owns Numba device arrays, which are Python
objects. `size` is read natively.

## Extending gputree

- **New search.** Every batched call goes through `_stack_search.py`; a
  second search needs a rule, decided before the launch, for when to use it
  (see `TRAVERSAL_PLAN.md`). `tests/test_exactness.py` compares the searches
  with the brute-force oracle of `tests/_support.py`, including ties,
  duplicates, zero radii, finite bounds, extreme coordinates and odd sizes.
- **Layout.** The GPU builder, `build_tree_host` and `build_block` must keep
  producing the same arrays. Any change to the split rule goes into all
  three.
- **Arithmetic.** The batched searches rank by
  `_arithmetic.coordinate_squared_distance`, which the test oracle
  reproduces on the CPU; keep them on it. The device functions keep every
  decisive comparison on `_arithmetic.distance`; derive a new screening
  bound before they use a cheaper precision.
- **Kernel cache.** Kernels use `cache=True`. Numba invalidates a cached kernel
  when its own source file changes, but not when a helper in another file
  does. After editing `_arithmetic.py`, `_box_tree.py` or `_traversal.py`,
  clear `NUMBA_CACHE_DIR` or the `__pycache__` folders.
- **Benchmarks.** Validate the change against the oracle, then compare it with
  the previous version using `benchmarks/bench.py`, ideally interleaving runs
  of both, because GPU clocks vary by about ±15% between runs. Record results
  in `benchmarks/RESULTS.md`.
