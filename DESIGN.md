# gputree design

gputree stores one tree, the *box tree*: a balanced, bucketed k-d tree whose
nodes keep tight bounding boxes. It is the only representation. The batched
GPU searches and kernels written by users read it. The batched searches are
a literal port of cudaKDTree's stack-based traversal and use its arithmetic;
the device functions for user kernels run the same walks and arithmetic.

## Package layout

| Module | Role |
| --- | --- |
| `kd_tree.py`, `sklearn.py` | Public classes. They validate arguments, call the engine and format results for their library. |
| `cuda.py` | Public CUDA interface: device-resident batches, device functions, `DeviceView`, `build_block` and the array-size helpers `leaf_count` and `bucket_count`. |
| `_validation.py` | Conversion and checks of user input. |
| `_engine.py` | `Engine`: owns the box tree, derived data and the k-NN calls. |
| `_streams.py` | Stream ordering and buffer lifetimes (a mixin of `Engine`). |
| `_pipeline.py` | Host batches split into chunks on concurrent streams. |
| `_radius_search.py`, `_results.py` | Radius counts, rows and CSR results (a mixin of `Engine`), plus sorting rows on the GPU. |
| `_rows.py` | `Rows`, the `(n,)` sequence of variable-length result rows, and its Numba type. |
| `_stack_search.py` | The batched GPU searches: cudaKDTree's stack walk and result objects, one thread per query. The walks and result objects are factories that the device functions reuse. |
| `_device_functions.py` | The device functions of `gputree.cuda` (`nearest`, `nearest_k`, `radius_count`, `radius_next`): stubs that carry the documentation, and their CUDA overloads built from `_stack_search.py`. |
| `_box_tree.py` | The tree layout, its size and row-range helpers, `DeviceView` and the CPU builder. |
| `_build.py` | GPU construction: level kernels, block builds, bucket splits and `build_block`. |
| `_arithmetic.py` | The squared distance of the searches, in the coordinate type, with a fused multiply-add that is the same on the CPU and the GPU. |
| `_numba_support.py`, `_cuda_support.py` | Numba typing for `@njit` callers and the kernel-argument extension. |
| `_jit.py`, `_device.py` | The helper that compiles layout functions for both targets; `cuda.core` streams, the memory pool, device arrays and small helper kernels such as prefix sums. |
| `_adapter.py`, `_tree.py` | Shared base class and the import path used by version 1 pickles. |

Code that should run on both the CPU and the GPU, such as the layout helpers
of `_box_tree.py` and the squared distance, is written once as a plain Python
function and registered with `_jit.jitable`. That decorator installs a Numba
overload for the `generic` target. Where the two targets must differ, the
code uses target-specific overloads: the fused multiply-add. The precision of
a distance is chosen by the input types, float32 or float64.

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
box tree (cudaKDTree is Apache-2.0; see `NOTICE`). Each call takes the walk
that `walk` selects.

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
  count and fill (the result objects of cudaKDTree's own benchmark). Small
  heaps live in per-thread memory (16 or 64 slots); for `k > 64` the heap
  lives in a scratch row of int64 keys in global memory.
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
The stack-free walk also serves `radius_next`, see "Device functions".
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
radius searches (`docs/dev/TRAVERSAL_PLAN.md`): the warp walk wins when a query has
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
at the git tag `pre-traversal`; `docs/dev/TRAVERSAL_PLAN.md` tracks which of them come
back.

## Device functions

`_device_functions.py` holds the four functions of `gputree.cuda` that users
call inside their own `@cuda.jit` kernels, one thread per query. Each is a
Python stub that carries the documentation and raises `TypeError` when called
from Python, plus an `@overload(..., target="cuda")` implementation. There is
no CPU version: `@njit` code uses `KDTree`. An overload builds its device
code from the factories of `_stack_search.py`, cached per dimension and
coordinate type, so a kernel runs the very code of a batched search:

| Function | Walk | Result object |
| --- | --- | --- |
| `nearest` | stack | `_closest_process` |
| `nearest_k` | stack | the heap, over the caller's two arrays |
| `radius_count` | stack | `_count_process` |
| `radius_next` | stack-free | none: it stops at every match |

The first three mirror `_closest_kernel`, `_k_nearest_kernel` and
`_count_kernel` for one query: the same initial values (the squared bound or
radius in float32, the `nextafter` cull of a radius), the same read-out of the
heap, and the query copied into a local array of the tree's dtype first, as
the batched kernels hold it. Results are therefore bit-identical to
`device_query(..., walk="stack")` and `device_query_length(...,
walk="stack")`, and the speed matches them. The shape of the tree
(`depth = bucket_depth(n)`, `buckets = 1 << depth`, `boxed = 2 *
leaf_count(n)`) is computed from the number of points at every call, as
`_stack_search._tree_arguments` does on the host.

### The dimension is in the type of the view

Walks are compiled for a constant dimension, which the arrays of a view do
not provide at compile time. `DeviceView` is a subclass of the named tuple of
the six arrays with the class attribute `dimensions = None`, and
`DeviceView.for_dimensions(m)` returns a cached subclass with `dimensions =
m`. Numba types an instance as a `NamedTuple` whose `instance_class` is that
class, so an overload reads `view.instance_class.dimensions` while it
compiles and gets one version per dimension, with no change to the way views
are passed to kernels.

- `DeviceView(...)` on the host returns an instance of the subclass for
  `points.shape[1]` (`__new__` is overridden; its parameters keep the names
  of the fields, which Numba reads to construct views in kernels). A subclass
  made by `for_dimensions` checks the width of the points and raises
  `ValueError`. `_make` and so `_replace` go through the same path. Trees,
  `device_view` and the `tree_argument` extension all hand out `engine.view`,
  built that way.
- In a kernel, `View3(...)` with `View3 = DeviceView.for_dimensions(3)` bound
  to a module-level name works. A plain `DeviceView(...)` there carries no
  dimension, and the overloads raise a `TypingError` that names
  `DeviceView.for_dimensions`.
- The subclasses are named `DeviceView` (their `repr`) but pickled as
  `_box_tree._DeviceView<m>`, which the module's `__getattr__` recreates;
  Numba pickles the type of a kernel's arguments into its on-disk cache.

### The heap of `nearest_k`

The `k` nearest of a thread are a max-heap of int64 keys that pack the float32
squared distance above the tree row (`_encode`). The heap code is a set of
factories over two inline accessors, `load(keys, i)` and `store(keys, i,
key)`: `_make_heap_process`, `_make_sift_down` and `_make_sort_heap`. The
batched kernels instantiate them over one int64 array (`keys[i]`), and compile
to the same code as before. `nearest_k` passes the pair `(distances,
indices)` as `keys`, with `load` encoding `distances[i]` and `indices[i]` and
`store` decoding a key into them, so the heap lives in the caller's two
arrays and `k` has no limit. During the walk `indices` hold tree rows (-1 for
an empty slot); the read-out sorts the heap and converts rows to original
indices in place, in ascending slot order, which never overwrites a slot not
yet read.

### The state of `radius_next`

A match returns control to the caller, so the walk cannot keep a stack
between calls. It is the stack-free walk, whose position is `(node,
previous)`, plus the row it stopped at inside a bucket. The per-node move of
the batched stack-free walk is a device-function factory that both share,
`_make_stack_free_move`: arriving from the parent enters the node (the near
child, or back to the parent when the node's box is out of reach), arriving
from the near child goes on to the far child if its plane is within reach,
arriving from the far child returns to the parent.

The state `(node, previous, row)` starts as `(0, -1, 0)`. After a match it is
the bucket's parent, the bucket and the next row to scan in it, or 0 once the
bucket is finished, which a call resumes by continuing to scan rows
`row:stop` of bucket `previous`, then moving on from the parent. For a tree
of fewer than 8 points the root is the one bucket and its parent is node 0.
A finished search returns index -1 with the state `(-1, -1, 0)`. Matches
come in depth-first, near-child-first order, the order of the unsorted stack
fill: pruning by tight boxes only skips subtrees without matches. Every call
computes the tree's shape, converts the query and the radius, and starts its
loop again, which makes a full enumeration slower than `radius_count`.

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
- **Small calls.** A call of one query spends about 15 microseconds on the
  GPU, so the fixed Python work of a call (about 25 more for a device k-NN
  call, 65 for a host one) is kept short. Each public call prepares its stream once (`use_stream`; the
  engine's searches take the prepared stream), and a readiness event that has
  completed is not queried again. `_device.numba_context` answers the
  current-context lookups from a cache keyed by the driver's current context
  handle, which stays exact when the device or thread changes; the memory
  resource is read from `cuda.core` at every allocation, because each thread
  has its own `Device` object, and the application may set its own pool.
  `launch_kernel` keys its compiled kernels by the current device and by the
  dtype, dimension and layout of every array, and passes a tree's six arrays as one `LaunchArrays` prepared
  when the tree is made. Zeros and 32-bit fills are memsets, scalar radii are
  filled on the device, and results that go to ordinary memory record no
  events.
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
  rows get them from their keys. The scikit-learn interface asks for the
  same rows (sorted by index, or by distance with `sort_results`) and only
  turns them into object arrays.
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
  (see `docs/dev/TRAVERSAL_PLAN.md`). `tests/test_neighbors.py` and
  `tests/test_radius.py` compare the searches with the brute-force oracle of
  `tests/_support.py`, including ties, duplicates, zero radii, finite bounds,
  extreme coordinates, odd sizes and every walk.
- **Layout.** The GPU builder, `build_tree_host` and `build_block` must keep
  producing the same arrays. Any change to the split rule goes into all
  three.
- **Arithmetic.** The searches, batched and in kernels, rank by
  `_arithmetic.coordinate_squared_distance`, which the test oracle reproduces
  on the CPU; keep them on it. A change to a walk or a result object in
  `_stack_search.py` changes the device functions too, whose test
  (`tests/test_kernels.py`) requires results identical to the batched ones.
- **Kernel cache.** Kernels use `cache=True`. Numba invalidates a cached kernel
  when its own source file changes, but not when a helper in another file
  does. After editing `_arithmetic.py`, `_box_tree.py` or
  `_device_functions.py`, clear `NUMBA_CACHE_DIR` or the `__pycache__`
  folders.
- **Benchmarks.** Validate the change against the oracle, then compare it with
  the previous version using `benchmarks/bench.py`, ideally interleaving runs
  of both, because GPU clocks vary by about ±15% between runs. Record results
  in `benchmarks/RESULTS.md`.
