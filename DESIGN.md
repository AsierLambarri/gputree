# gputree design

gputree stores one spatial index, the *box tree*: a balanced, bucketed k-d tree
whose nodes keep tight bounding boxes down to the leaves and split planes down
to the buckets. Both the batched GPU searches and the device functions for user
`@cuda.jit` kernels read this single representation and share the same
traversal logic and float32 FMA arithmetic.

## Contents

- [Package layout](#package-layout)
- [The box tree](#the-box-tree)
- [GPU construction](#gpu-construction)
- [Batched searches](#batched-searches)
- [Device functions](#device-functions)
- [Streams, lifetimes and pickling](#streams-lifetimes-and-pickling)
- [`@njit` callers](#njit-callers)
- [Extending gputree](#extending-gputree)

## Package layout

| Module | Role |
| --- | --- |
| `kd_tree.py`, `sklearn.py` | Public tree classes (`gpuKDTree` / `KDTree`, `cpuKDTree`, and their `gputree.sklearn` counterparts). Validate inputs, dispatch to GPU `Engine` or CPU kernels, and provide zero-rebuild `to_gpu()` / `to_cpu()`. |
| `_cpu_build.py` | Zero-ping-pong in-place parallel `@numba.njit(parallel=True)` CPU tree builder (row-major root/subtree bbox, 256-bin sample-bracketed median + L2-balanced BlockQuickSelect subtrees + single-copy AoS boxes). |
| `_cpu_sort.py`, `_cpu_walks.py`, `_cpu_cell.py`, `_cpu_search.py` | Modular, dimension-agnostic CPU search engine (~4,000 LOC total across 4 focused files, zero `dim_tag` unrolling): unified dtype-polymorphic 1-D sorter (`_cpu_sort.py` serving `int32` + packed `int64` keys with zero-alloc large-row fallback), generic branch-and-bound stack walks + `@njit` kernels (`_cpu_walks.py`), generic 2-pass L2-local cell-batched SIMD engine (`_cpu_cell.py` with tile-LCA anchoring, heavy-cell work-stealing, whole-subtree `box_cell_max_d2` acceptance, 4-axis-blocked L1 SoA leaf scans, and exact `1.0x` output RSS), and thin public dispatch (`_cpu_search.py`). |
| `cpu.py`, `_cpu_functions.py` | Public zero-allocation `@numba.njit` CPU primitives (`nearest`, `nearest_k`, `radius_count`, `radius_fill`, `radius_next`), read-only zero-copy tree views (`HostView`, `host_view`), and box-tree layout helpers (`leaf_count`, `bucket_count`, `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows`) for `cpuKDTree` inside `@njit(nogil=True)` and `prange` loops, with zero CUDA imports. |
| `_object_views.py` | Cached NumPy C-API object-array view builder accelerating `gputree.sklearn.*.query_radius` (~2× faster, loaded lazily only when building `>= 64` object views). |
| `cuda.py` | Public CUDA API: device-resident batches (`device_query`, `device_query_radius` with optional `counts=`, `device_query_length` with optional `out=`), memory-pool controls (`trim_pool`, `set_pool_release_threshold`), device functions (`nearest`, `nearest_k`, `radius_count`, `radius_fill`, `radius_next`), `DeviceView`, `build_block`, `build_block_into`, and layout helpers (`leaf_count`, `bucket_count`, `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows`). |
| `_validation.py` | Input validation, float32 normalization, device-array checks and overlap verification. |
| `_engine.py` | `Engine`: owns the `BoxTree`, stream readiness, buffer retention, derived device/host caches, k-NN dispatch and pickling. |
| `_radius_search.py`, `_results.py` | Radius counts, rows and CSR results (`RadiusSearchMixin`), plus in-place segmented GPU row sorting: 32-bit `sort_indices` and paired `(distances, indices)` `sort_pairs` (zero `int64` key buffers) using hybrid register + shared-memory warp bitonic networks and tiled shared-memory merges for giant CSR rows (`> 4,096` entries). |
| `_pipeline.py` | Splits large host batches into chunks cycled across a 3-stream non-blocking ring (`Pipeline`, `RING_STREAMS = 3`), paired with `StagingRing` pinned lookahead for pageable D2H transfers. |
| `_rows.py` | `Rows`, the `(n,)` sequence of variable-length 1-D NumPy views, and its `@njit` extension type. |
| `_stack_search.py` | One-thread-per-query traversals (stack, stack-free, CCT) and result objects ported from cudaKDTree (Apache-2.0; see `NOTICE`), reused by device functions. |
| `_warp_search.py` | One-warp-per-query CCT traversal, warp min-reduction (`k = 1`), register bitonic k-NN (`k <= 64`) and ballot radius visitors. |
| `_search.py` | Walk selection (`select_walk`) and host launch dispatch (`nearest`, `count`, `fill`). |
| `_device_functions.py` | Public stubs and CUDA `@overload` implementations of `nearest`, `nearest_k`, `radius_count`, `radius_fill` and `radius_next`. |
| `_box_tree.py` | Box-tree layout math, `DeviceView` (dimension-parameterized namedtuple subclasses) and CPU reference builder (`build_tree_host`). |
| `_build.py` | GPU construction: fused bounding-box/finiteness check, top-level digit selection, block subtrees, warp bucket splits, `build_block` and `build_block_into`. |
| `_arithmetic.py` | Squared Euclidean distance with matching FMA semantics on CPU and GPU. |
| `_device.py` | `cuda.core` device/context/stream helpers, bounded stream-ordered default mempool allocations/trimming, events and host/device copies. |
| `_pinned.py` | `PinnedPool` allocator backed directly by portable `cuMemHostAlloc` / `cuMemFreeHost` (1/64th size classes, 12.5% slack reuse, LRU proactive eviction, 320 MiB idle cache ceiling, explicit trim on engine teardown), `StagingRing` lookahead D2H staging, and batched pinned downloads (`download`, `download_many`). |
| `_launch.py` | Direct `cuLaunchKernel` launcher (`launch`, `launch_kernel`) packing memref descriptors into a thread-local raw `void*[]` buffer (zero per-call `ctypes` tuple marshaling), warm direct CUBIN loader (`cuModuleLoadData` + `cuModuleGetFunction`, bypassing MLIR/Linalg compiler imports on cache hits), and pre-packed `LaunchArrays`. |
| `_primitives.py` | Small GPU array utilities: zeros, fills, contiguous float32 conversion, row scatter, and warp-shuffle prefix scans (single-block up to `8,192` items with 8 KB SMEM, multi-block beyond). |
| `_numba_support.py`, `_cuda_support.py` | `@njit` boxing/overloads for `KDTree` and the `@cuda.jit(extensions=[tree_argument])` launch hook. |
| `_jit.py`, `_adapter.py`, `_tree.py` | Dual CPU/GPU `@jitable` helper, shared `TreeAdapter` base class, and version-1 pickle compatibility shim. |

Code shared between CPU and GPU (such as the box-tree index helpers in
`_box_tree.py` and the squared distance in `_arithmetic.py`) is written once as
plain Python and decorated with `_jit.jitable`, which installs CPU and CUDA
overloads lazily when `numba` or `numba_cuda_mlir` is imported. At top-level
`import gputree`, a one-shot `sys.meta_path` hook (`_NumbaImportHook`) defers
importing `_numba_support` until `numba` is actually loaded. Combined with
direct warm CUBIN loading in `_launch.py` (`cuModuleLoadData` +
`cuModuleGetFunction`), warm plain-Python GPU processes never import `numba`,
`llvmlite`, `numba_cuda_mlir.extending`, or `_mlirDialectsLinalg.so` at all
(1.8 ms import, ~295 MB warm RSS). `_jit.register_namedtuple` registers MLIR
lowering for constructing `DeviceView` subclasses inside kernels.

## The box tree

For `n` points in `m` dimensions, the tree has `leaves = leaf_count(n)` leaves
and `buckets = bucket_count(n)` buckets: `2 ** (n.bit_length() - 6)` and
`2 ** (n.bit_length() - 3)` respectively (at least `1` of each). A leaf holds
32 to 64 points (all points when `n < 64`), and a bucket holds 4 to 8 points
(fewer when `n < 8`). Whenever `n >= 32`, three extra split levels refine each
leaf into eight buckets.

```mermaid
flowchart TD
    R["Root (node 1)<br/>tight box lower[:,1], upper[:,1]"] --> I["Inner nodes 1 .. leaves-1<br/>tight boxes + widest-axis split planes"]
    I --> L["Leaves leaves .. 2*leaves-1<br/>32-64 points each · tight boxes stop here<br/>(warp walk scans whole leaves)"]
    L --> S["3 intra-leaf split levels<br/>split_axes & split_values only"]
    S --> B["Buckets buckets .. 2*buckets-1<br/>4-8 points each, sorted by original index<br/>(thread walks scan buckets)"]
```

Nodes are 1-indexed: node `1` is the root and node `v` has children `2v` and
`2v + 1`. Leaf `j` is node `leaves + j`; bucket `j` is node `buckets + j`. A
`DeviceView` holds six float32/int32 arrays:

- `points`, shape `(n, m)`, C-contiguous float32: coordinates grouped by bucket
  and sorted by ascending original index inside each bucket;
- `indices`, shape `(n,)`, int32: original point index of every row;
- `lower`, `upper`, shape `(m, 2 * leaves)`, float32: exact per-axis min and
  max of the points under node `v`, for `1 <= v < 2 * leaves`;
- `split_axes`, shape `(buckets,)`, int32, and `split_values`, shape
  `(buckets,)`, float32: split axis and split coordinate of every inner node
  `1 <= v < buckets`, including the three levels below each leaf.

Row ranges are implicit. Every level holds a power of two of nodes, and node
`j` (0-based within level `d`) owns rows
`leaf_start(j, n, d) : leaf_start(j + 1, n, d)` where
`leaf_start(j, n, d) = (j * n) >> d`. No per-node offset array is stored.

Every inner node splits along the axis of its widest tight-box extent, measured
in float64 (`float64(upper) - float64(lower)`, breaking ties by smallest axis).
Its left child receives the points assigned to its implicit row range in
`(coordinate, original_index)` order, with `-0.0` canonicalized to `0.0`.
`split_values[v]` is the coordinate of the first point in the right child, so a
query goes right whenever `query[axis] >= split_values[v]`. The layout has no
tuning knobs (`leafsize`, `compact`, `balanced` or `root_bbox`).

This follows Ingo Wald's observation in cudaKDTree and cuBQL that tight boxes
plus multi-point buckets beat one-point-per-node left-balanced heaps on GPUs.
Boxes stop at the leaves: the stack walk prunes only with split planes down to
the buckets, the warp and CCT walks start from the root box and update a
closest corner in registers at each plane, and the stack-free walk (`radius_next`)
prunes with tight boxes down to the leaves and split planes below.

## GPU construction

`_build.py` constructs the box tree top-down on the GPU without a global or
per-level sort. Every tree (host or device input) is built on the GPU in three
stages:

```mermaid
flowchart LR
    A["1. Fused BBox &<br/>finiteness check<br/>(stays on device)"] --> B["2. Top levels (> 4,096 pts/node)<br/>8-bit digit histograms →<br/>coalesced classify + scan →<br/>scatter fused with child box partials"]
    B --> C["3. Subtrees (<= 4,096 pts)<br/>1 block/subtree in shared memory<br/>5-bit digits + warp-ballot partition"]
    C --> D["4. Leaf buckets (<= 64 pts)<br/>1 warp/leaf in registers<br/>bitonic sort + in-place permute"]
```

1. **Root box and finiteness.** `_bounding_box_kernel` reduces the root
   bounding box in shared memory (up to 64 axes in shared memory, global
   atomics beyond) while checking that every coordinate is finite. Only the
   4-byte `nonfinite` flag is read back to the host; `root_lower` and
   `root_upper` remain on the GPU.
2. **Top levels (`node_size > 4,096`).** Every coordinate maps to an
   order-preserving unsigned integer key (`-0.0` mapped to `0.0`). For each
   level:
   - *Selection (`_histogram` / `_pick`):* Each thread block processes a
     1,024-point chunk (overlapping at most two nodes) and accumulates 8-bit
     digit histograms into shared memory, skipping chunks whose overlapping
     nodes are already done. The last block finishing a node runs a 2-barrier
     warp-shuffle scan over its 256 bins to pick the digit holding the target
     median rank, skipping leading bits shared by the node's box. Launching a
     fixed 4 rounds (for float32) avoids host synchronization.
   - *Partition (`_classify` → `inclusive_scan` → `_scatter`):* `_classify`
     packs chunk-local `(less, equal)` counts into a single `uint32` and
     transposes flags through shared memory into a coalesced global write per
     chunk. After an inclusive prefix sum over chunk totals, `_scatter` moves
     points and ids stably into the ping-pong buffer, records `split_values`,
     and fuses per-chunk child bounding-box partials directly into the same
     pass so points are never re-read. `_finish_level` combines those partials
     into `lower`, `upper`, `split_axes`, and the next level's selection state.
     At `level == 0`, original ids are synthesized as `row` directly without an
     extra `arange` kernel, ping-pong buffer allocation is deferred until level
     1, and internally uploaded `source` buffers are stream-closed immediately
     after level 0.
3. **Block subtrees (`<= 4,096` points) and warp buckets (`<= 64` points).**
   Once nodes shrink to at most 4,096 points, `_build_subtrees` finishes each
   subtree in one thread block using 5-bit digit selection and warp-ballot
   stable partitions over 16-bit row indices (gathering coordinates into the
   final row-major layout once at the end). Finally, `_finish_buckets` assigns
   one warp per leaf (two points per lane) to compute the last three split
   levels via compact loop-based register bitonic/shuffle networks (`local_ops
   = 0`, keeping MLIR IR compact for 12.6× faster cold compilation and 2.7×
   lower compile RSS) and permute each bucket back into ascending
   original-index order.

`build_tree_host` in `_box_tree.py` implements the identical split rule on the
CPU and produces bit-identical arrays (verified by tests and used to upgrade
legacy version-1 pickles). `gputree.cuda.build_block` exposes the block +
bucket stages inside user kernels for up to 1,024 points; `build_block_into`
accepts caller scratch for arbitrary block sizes.

## Batched searches

Batched searches are split cleanly across three internal modules:

- **`_stack_search.py` (one thread per query).** Literal Numba CUDA port of
  cudaKDTree's stack traversal (`traverse_default`) and result objects
  (`FCPResult` and `FlexHeapCandidateList`), plus `_make_stack_free_move` for
  `gputree.cuda.radius_next`. Each thread holds its query in registers
  (register select chain up to 8 dimensions, avoiding local memory spills) and
  keeps a 30-entry `(node, plane_dist)` stack. Small k-NN heaps live in
  per-thread arrays (16 or 64 int64 keys); larger `k > 64` use a per-query
  scratch row in global memory. A cached top-of-heap threshold rejects
  out-of-range candidates before touching the heap. Within the stack walk, both
  `k = 1` and `k > 1` break equal distances by smallest tree row, so `nearest`
  and `nearest_k(k=1)` agree on ties.
- **`_warp_search.py` (one warp per query).** All 32 lanes walk the same CCT
  path down to the leaves in lockstep: each split plane is one broadcast read,
  and lane `t` holds stack entry `t` (node, corner, and cached corner distance
  so pruned pops skip corner shuffles and distance recomputation). Leaves are
  scanned 32 consecutive points at a time:
  - `k = 1` runs a 5-step warp min-reduction (`_closest_leaf`).
  - `2 <= k <= 32` keeps one sorted int64 key per lane (`_insert_leaf`);
    `33 <= k <= 64` keeps two keys per lane (`_insert_leaf_64`). When 4 or
    fewer candidates beat the `k`-th key they are inserted via ballots and
    shifts; when more than 4 qualify (such as on the home leaf), a branchless
    warp bitonic sort and half-merge inserts all 32 candidates at once.
  - Radius counts and fills use warp ballots and `popc` prefix offsets.
- **`_search.py` (walk selection and dispatch).** Public calls accept
  `walk="auto"` (default), `"stack"`, or `"warp"` (`"warp"` supports `k <= 64`
  and all radius searches). Dispatch uses two simple, zero-sync boundaries
  without any host-side density estimation:
  - **`stack` vs `warp` (`select_walk`):** radius searches (`k is None`) always
    take `"warp"`; `k > 64` always takes `"stack"`; `1 <= k <= 64` takes
    `"warp"` when `3 * dimensions + k >= 17` and `"stack"` otherwise.
  - **`warp` vs `warp + coarse_leaf` (`use_coarse_leaf`):** warp radius
    searches stop one level shallower (~64–128 pts/leaf) when `dimensions <= 5`
    to trade an inner tree level for fuller 32-lane leaf scans.

**Arithmetic.** Every squared distance is computed in float32 using fused
multiply-adds (`_arithmetic.coordinate_squared_distance`) and returned squared
with no square root. Box and corner distances use the same FMA accumulation so
lower bounds never overshoot and exactness is guaranteed. Only the Euclidean
norm (`p = 2`) is supported because generic Minkowski `pow` code adds 8–17
registers to every search kernel.

**Radius lists and GPU row sorting (`_radius_search.py`, `_results.py`).**
Radius queries run a count pass, a warp-shuffle exclusive prefix sum (`int64`
offsets), and a fill pass into CSR storage (specializing scalar `r` to avoid
per-query global loads). Index-sorted fills without distances write `int32`
indices directly and sort in place via `_results.sort_indices`. Distance-sorted
fills and sorted fills with distances sort `(distances, indices)` directly in
place via `_results.sort_pairs` (zero temporary `int64` key buffer, cutting
dense device CSR peak VRAM nearly in half). Both paths share a three-tier
bitonic network with hybrid register + shared-memory warp sorting (initial
32-wide sorts and trailing 5-step merges run in warp registers):

- `<= 64` entries per row: sorted entirely in warp registers (1–2 entries per
  lane);
- `<= 512` (`int32`) or `<= 256` (`(d2, idx)` pair) entries: sorted by one warp
  in 8 KB shared memory with register-accelerated 32-element stages;
- longer rows: queued via an atomic counter for a fixed-grid block pass (in
  32 KB shared memory up to 8,192 `int32` / 4,096 pairs, and tiled
  shared-memory bitonic merges for strides `< 4,096` on giant rows beyond),
  skipped when total matches fit in the warp tier.

## Device functions

`_device_functions.py` provides five CUDA device functions (`nearest`,
`nearest_k`, `radius_count`, `radius_fill`, `radius_next`) for
`@numba_cuda_mlir.cuda.jit` kernels. Each is a documented Python stub (raising
`TypeError` on host calls) paired with a `numba_cuda_mlir.extending.overload`
built directly from `_stack_search.py`:

| Function | Walk | Result object |
| --- | --- | --- |
| `nearest` | stack | `_closest_process` |
| `nearest_k` | stack | max-heap over caller's `(distances, indices)` pair |
| `radius_count` | stack | `_count_process` |
| `radius_fill` | stack | `_bounded_fill_process` / `_bounded_fill_distance_process` into caller's `(indices, distances=None)` |
| `radius_next` | stack-free | stateful iterator yielding one match per call (optionally with `return_distance=True`) |

Because `nearest`, `nearest_k`, `radius_count` and `radius_fill` reuse the
exact device factories of `_stack_search.py`, their outputs are bit-identical
to `device_query(..., walk="stack")`, `device_query_length(..., walk="stack")`
and `device_query_radius(..., walk="stack", return_sorted=False)` at the same
speed.

- **Compile-time dimension via `DeviceView`.** `DeviceView` subclasses a 6-field
  namedtuple with `dimensions = None`, and `DeviceView.for_dimensions(m)`
  caches a subclass carrying `dimensions = m` (pickled via module `__getattr__`
  for Numba's disk cache). Host-constructed views (`device_view`,
  `tree_argument`, `DeviceView(...)`) automatically select the subclass for
  `points.shape[1]`; kernels construct views with a module-level
  `DeviceView.for_dimensions(m)` alias so Numba compiles specialized
  register-backed walks per dimension.
- **Unbounded `k` in `nearest_k`.** `_make_heap_process`, `_make_sift_down` and
  `_make_sort_heap` are parameterized by inline `(load, store)` accessors.
  Batched kernels back the heap with a single `int64` array; `nearest_k` backs
  it directly with the caller's `(distances, indices)` arrays, imposing no
  upper limit on `k`.
- **Resumable `radius_next`.** Uses `_make_stack_free_move` from
  `_stack_search.py`, storing only `(node, previous, row)` across calls and
  yielding matches in depth-first, near-child-first order (returning
  `(squared_distance, index, node, previous, row)` when the compile-time flag
  `return_distance=True`).

## Streams, lifetimes and pickling

- **Memory, streams and context safety.** Device buffers come from `cuda.core`'s
  stream-ordered memory pool (`_device.py`), wrapped as `numba-cuda-mlir` device
  arrays. The default pool's `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` is capped on
  first context use (`max(256 MiB, total_vram // 8)`) unless configured via
  `gputree.cuda.set_pool_release_threshold`, and `Engine.__del__` never calls
  `cuMemPoolTrimTo` mid-loop (callers can reclaim retired slabs explicitly via
  `gputree.cuda.trim_pool`). Internally everything uses `cuda.core` streams,
  accepting Numba, CuPy, PyTorch, `cuda.core`, `__cuda_stream__` objects, or
  raw handles (including the legacy default `0` and per-thread default `2`).
  Per-context caches (`_launchers`, scratch singletons, `PinnedPool`,
  `Pipeline` streams) are keyed by the active CUDA context handle so
  `numba_cuda_mlir.cuda.close()` resets cleanly.
- **Readiness and amortized O(1) retention.** `Engine` records a readiness
  event after construction or upload; `use_stream` waits on it once until
  completed. Temporaries and caller inputs are kept alive via per-stream
  `deque`s (`Engine.retain` and `_device.release_after`) and reclaimed from
  the front as events complete in amortized O(1) time.
- **Direct launches and fast small calls.** `_launch.launch_kernel` caches
  compiled CUDA `CUfunction` handles, packs each tree's six arrays into one
  `LaunchArrays` (with pre-packed raw little-endian bytes), and writes per-call
  descriptors directly into a thread-local raw `void*[]` buffer for
  `cuLaunchKernel`. Single-chunk host calls (`< 131,072` queries) bypass
  `Pipeline` and finish in one `download_many` stream sync; pre-allocated async
  device searches (`device_query_radius` with `offsets`, `indices`, `counts`
  and `device_query_length` with `out`) run with zero device allocations and
  zero host syncs.
- **Multi-stream host ring pipelines (`_pipeline.py`).** Large host batches
  split into up to 8 chunks of at least 65,536 queries cycled across a 3-stream
  non-blocking ring (`RING_STREAMS = 3`), releasing chunk buffers via
  stream-ordered `close_on_stream` so uploads, searches, sorts, and pinned
  downloads overlap while bounding live VRAM to 3 concurrent chunks:

```mermaid
flowchart LR
    subgraph S0 ["Stream 0 (Chunk 0)"]
        direction LR
        H0["H2D upload"] --> K0["Search / Sort"] --> D0["D2H pinned"]
    end
    subgraph S1 ["Stream 1 (Chunk 1)"]
        direction LR
        H1["H2D upload"] --> K1["Search / Sort"] --> D1["D2H pinned"]
    end
    subgraph S2 ["Stream 2 (Chunk 2)"]
        direction LR
        H2["H2D upload"] --> K2["Search / Sort"] --> D2["D2H pinned"]
    end
    S0 -. "sorted radius:<br/>fill waits on prev sort" .-> S1
    S1 -. "sorted radius:<br/>fill waits on prev sort" .-> S2
```

  Every chunk holds its device buffers until its stream synchronizes (including
  on exceptions). Large host outputs come from `_pinned.PinnedPool`, backed
  directly by portable `cuMemHostAlloc` / `cuMemFreeHost` (avoiding
  `numba-cuda-mlir` deferred pinned-page retention) with 1/64th page-aligned
  size classes, up to 12.5% slack reuse, and proactive LRU eviction capped at
  320 MiB idle; each pinned block's owner is attached as the NumPy array base
  and returned to the pool only after all views and copy events complete.
- **Radius `Rows` and scikit-learn.** Host radius queries return `_rows.Rows`
  (a flat C-contiguous array + `int64` offsets; views created lazily on indexing,
  unboxed natively in `@njit`). `gputree.sklearn.KDTree` requests sorted `Rows`
  and wraps them into an object array of views.
- **Pickling.** Version-2 pickle state stores `(2, (points, indices, lower,
  upper, split_axes, split_values))` on the host and uploads lazily on first
  use. `gputree.sklearn.KDTree` also pickles `(metric, p)`. Legacy version-1
  and float64 pickles rebuild automatically into float32/int32 box trees via
  `build_tree_host`, preserving the `gputree.kd_tree.KDTreeType` and
  `gputree._tree.KDTree` import paths.

## `@njit` callers

`_numba_support.py` supports both tree classes inside `@numba.njit`:

- **`cpuKDTree`** unboxes its five host NumPy arrays and `size` directly into a
  native `StructModel` and runs construction, `data`, `idx`, `size`, `query`,
  `query_radius`, and `query_length` **100% natively in nopython mode** (zero
  `objmode`). Overloads use `prefer_literal=True` and `inline="always"` to
  validate constant `p`, `eps`, `walk`, and `return_sorted` at compile time
  (avoiding UTF-8 runtime string compilation) and dispatch out-of-line via
  external C symbols (`_ReloadKernel`) into pre-cached specialized kernels
  (17.5× smaller caller LLVM IR, ~0.8 s warm `@njit` compile).
- **`gpuKDTree` (`KDTree`)** boxes an NRT-managed struct holding a reference to
  the Python tree and its integer `size`. `size` is read natively; construction,
  `data`, `idx`, `query`, `query_radius`, and `query_length` run through Numba
  object mode onto the GPU at full speed, with compile-time dtype and
  constant-argument checks.
- **`gputree.cpu` primitives & read-only views (`_cpu_functions.py`).** Exposes
  `HostView`, `host_view(tree)` (zero-copy read-only views of `points`,
  `indices`, `boxes`, `split_axes`, `split_values` enforced read-only in both
  NumPy and Numba), box-tree layout helpers (`leaf_count`, `bucket_count`,
  `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows`), and `nearest`,
  `nearest_k`, `radius_count`, `radius_fill`, and `radius_next` directly for
  `cpuKDTree` inside `@njit(nogil=True)` and `prange` loops with zero NRT heap
  allocations.
  Each `@overload(..., inline="always")` borrows the tree's 5 arrays and caller
  arrays with null `meminfo` (`_borrow_tree`, `_borrow_array`) so LLVM deletes
  every in-loop atomic `NRT_incref`/`NRT_decref` across threads, uses
  entry-block non-zeroing stack `alloca` (`_stack_i32_64`, `_stack_f32_64`) for
  traversal stacks, applies whole-subtree box-max acceptance in `radius_count`
  and `radius_fill`, and invokes an out-of-line `_raise_dim_mismatch` helper so
  inlined `radius_next` keeps `prange` fully parallel with zero
  `NumbaPerformanceWarning`.
- **`Rows`** unboxes natively to `(values, offsets)` so `len(rows)`, `rows[i]`,
  and `rows.counts` compile to direct slices and subtractions without entering
  Python.

## Extending gputree

- **New searches.** Batched dispatch goes through `_search.py`, with
  thread-per-query kernels in `_stack_search.py` and warp kernels in
  `_warp_search.py`. Validate every change against the brute-force float32 FMA
  oracle in `tests/_support.py` (`tests/test_neighbors.py` and
  `tests/test_radius.py`).
- **Tree layout.** `_build.py`, `_box_tree.build_tree_host`, and `build_block`
  must stay bit-for-bit identical (checked in `tests/test_building.py`).
- **Arithmetic.** Keep batched searches and device functions on
  `_arithmetic.coordinate_squared_distance`; `tests/test_kernels.py` verifies
  bit-for-bit equality between device functions and `walk="stack"`.
- **Numba disk cache.** Kernels use `cache=True`. Numba invalidates a cached
  kernel when its own file changes, but not when imported helpers change; clear
  `__pycache__` (or `NUMBA_CACHE_DIR`) after editing `_arithmetic.py`,
  `_box_tree.py`, `_jit.py`, or `_device_functions.py`.
- **Benchmarks.** Measure changes with `benchmarks/suite.py`,
  `benchmarks/heavy.py`, `benchmarks/compare.py`, and `benchmarks/bench.py`,
  ideally interleaving runs because GPU boost clocks can drift ±15%. Record
  updates in `benchmarks/RESULTS.md`.
