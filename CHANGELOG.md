# Changelog

## 0.20.0 (2026-12-30)

First consolidated pre-1.0 alpha baseline combining the unified GPU + CPU
box-tree architecture, zero-allocation `@njit` & CUDA kernel APIs, and
streamlined documentation:

- **Unified GPU + CPU box-tree backend (`gpuKDTree` / `cpuKDTree`):**
  Shared balanced box-tree layout with zero-rebuild `.to_gpu()` / `.to_cpu()`,
  `numba-kdtree` and `gputree.sklearn` interfaces, lazy zero-Numba GPU import
  and zero-CUDA CPU execution.
- **Full `gputree.cpu` ↔ `gputree.cuda` kernel & view parity:**
  Zero-allocation per-query primitives (`nearest`, `nearest_k`, `radius_count`,
  `radius_fill`, `radius_next(..., return_distance=...)`), zero-copy tree views
  (`HostView` / `host_view` and `DeviceView` / `device_view`), and `@jitable`
  box-tree layout helpers (`leaf_count`, `bucket_count`, `leaf_depth`,
  `bucket_depth`, `leaf_start`, `node_rows`).
- **Lean, maintainable internals:**
  Zero-sync 2-boundary GPU walk dispatch, in-place 32-bit/paired GPU CSR
  sorting, explicit CUDA pool controls (`trim_pool`,
  `set_pool_release_threshold`), and modular dimension-agnostic CPU search
  engines.
- **Documentation:**
  Streamlined `README.md` for concise onboarding and moved the detailed API
  reference into `docs/USAGE.md`.

## 0.13.4 (2026-12-30)

- **CUDA kernel API parity with `gputree.cpu` (`gputree.cuda`):**
  - Added `gputree.cuda.radius_fill(view, point, r, indices, distances=None)`
    for single-pass radius fills into caller-owned 1-D local, shared, or global
    buffers, safely truncating at capacity and always returning the exact total
    match count (`int32`).
  - Added compile-time constant `return_distance=False` option to
    `gputree.cuda.radius_next(...)`, returning
    `(squared_distance, index, node, previous, row)` when `True` (with
    `float32(inf)` on termination) and preserving the 4-tuple when `False`.
  - Re-exported the `@jitable` box-tree layout helpers `leaf_depth`,
    `bucket_depth`, `leaf_start`, and `node_rows` on `gputree.cuda` alongside
    `leaf_count` and `bucket_count` (preserving zero Numba/CUDA import cost for
    plain-Python callers).

## 0.13.3 (2026-12-30)

- **Read-only CPU tree views & layout helpers (`gputree.cpu`):** Added
  `HostView`, `host_view(tree)` (mirroring `gputree.cuda.DeviceView` /
  `device_view` for both `gputree.cpuKDTree` and `gputree.sklearn.cpuKDTree`,
  callable from Python or directly inside `@njit(nogil=True)` with zero-copy
  read-only views of `points`, `indices`, `boxes`, `split_axes`,
  `split_values`), plus `@jitable` layout helpers (`leaf_count`, `bucket_count`,
  `leaf_depth`, `bucket_depth`, `leaf_start`, `node_rows`) for custom subtree /
  interior-box algorithms.

## 0.13.2 (2026-12-30)

Profiling-driven runtime, async/zero-sync GPU, spatially-coherent CPU, pool
control, and zero-allocation `@njit` CPU primitives upgrade (Tiers 0, 1, and 2).

### New Public APIs (Tier 1 & Tier 2)

- **Zero-allocation CPU `@njit` primitives (`gputree.cpu`):** New submodule
  mirroring `gputree.cuda`'s per-query device functions for `cpuKDTree` inside
  `@numba.njit` and `prange` loops with **0 NRT heap allocations/query**, zero
  in-loop atomic refcount traffic, exact 0-ULP float32 FMA parity,
  cross-process `@njit(cache=True)` reload, and zero CUDA imports:
  - `gputree.cpu.nearest(tree, point, distance_upper_bound=math.inf)`
  - `gputree.cpu.nearest_k(tree, point, distances, indices, distance_upper_bound=math.inf)`
  - `gputree.cpu.radius_count(tree, point, r)` (with O(1) root pruning and
    whole-subtree box acceptance)
  - `gputree.cpu.radius_fill(tree, point, r, indices, distances=None)` (single-pass
    into caller buffers, exact total count on overflow, whole-subtree fill)
  - `gputree.cpu.radius_next(tree, point, r, node=0, previous=-1, row=0, return_distance=False)`
    (stack-free 3-int-state streaming iterator, zero CSR memory)
- **Zero-allocation GPU radius buffers (`gputree.cuda`):** Added optional
  `counts=` parameter to `device_query_radius` and `out=` parameter to
  `device_query_length`, enabling tiled GPU radius searches with **zero device
  allocations and zero host synchronizations**.
- **Explicit CUDA memory-pool controls (`gputree.cuda`):** Added
  `gputree.cuda.trim_pool(min_bytes_to_keep=0, *, device=None)` and
  `gputree.cuda.set_pool_release_threshold(threshold, *, device=None)`.

### Performance & Internals (Tier 0)

- **Eliminated mid-loop VRAM slab thrashing (`_engine.py`, `_device.py`):**
  Removed synchronous `trim_default_pool()` from `Engine.__del__` so iterative
  GPU tree rebuilds retain warm pooled slabs while
  `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` bounds idle VRAM automatically.
- **2.02× faster `launch_kernel` & single-block scan up to 8K (`_launch.py`,
  `_primitives.py`):** Packed MLIR memref descriptors directly into a
  thread-local raw `void*[]` buffer (`9.26 → 4.58 µs/call` on 51-param search
  launches; `100K × 3D` GPU build `0.780 → 0.714 ms`, **1.09× faster**) and
  extended single-block `inclusive_scan`/`exclusive_offsets` up to `8,192`
  items (1 launch instead of 3 on 4K–8K tiles, unified on `_scan_tile`).
- **Zero-sync 2-boundary GPU walk dispatch & GPU maintainability cleanup
  (`_search.py`, `_radius_search.py`, `_stack_search.py`, `_warp_search.py`,
  `_results.py`, `_engine.py`, `_build.py`):** Removed **~740 net lines** of
  dead GPU walks/legacy `int64` key fills, duplicated `_results.py` bitonic
  helpers (preserving exact 40/29/40/34 hardware register counts and 0 B local
  memory), and the entire host-side density-estimation + 11-constant heuristic
  table, replacing walk dispatch with two zero-sync boundaries (`k is None` or
  `3 * d + k >= 17` for `k <= 64` → `"warp"`, else `"stack"`; `d <= 5` on warp
  radius → `coarse_leaf`):
  - Eliminates all hidden host syncs and filamentary density mis-guesses on
    pre-allocated async GPU calls (`cosmicweb.csv` 4K-tiled `walk="auto"`:
    `12.18 → 11.86 ms`, full 281K zero-alloc `8.99 ms`).
  - Speeds up standard `1M × 3D` GPU radius (`34.3 → 31.7 ms`, **1.08×**).
- **Spatially-coherent CPU cell batching & modular CPU maintainability refactor
  (`_cpu_sort.py`, `_cpu_walks.py`, `_cpu_cell.py`, `_cpu_search.py`):**
  Anchored tile routing at the tile bounding box's lowest common ancestor
  (`_find_lca_from_bbox`) with adaptive cell depths (`_choose_tile_cell_depths`)
  and flat work-stealing task splitting (`_build_cell_tasks`) for Morton/ROI
  tiles, then split the 8,659-LOC `_cpu_search.py` monolith into 4 focused,
  100% dimension-agnostic modules (**4,691 net LOC removed, −54%**):
  - Unified all 4 sorting implementations into one dtype-polymorphic 1-D
    introsort/heapsort (`_cpu_sort.py`, serving both `int32` and packed `int64`
    keys with zero-alloc pair-heapsort fallback for rows `> 4,096`).
  - Removed all 17 `@overload(..., dim_tag)` dimension specializations
    (`1..8` vs `0`), 2D/3D `use_cand` candidate buffering, and all 3 speculative
    1-pass / tiny-batch shortcuts (`cell_collect_tile`, `collect_runner`,
    `tiny_rows_runner`) — leaving 2 clean generic engines (stack walk + exact
    `1.0x`-RSS 2-pass cell-batched SIMD) and **9× fewer** compiled/cached
    variants.
  - Enabled generic whole-subtree `box_cell_max_d2` acceptance for all
    dimensions, 4-axis-blocked fused SoA leaf evaluation, and zero inner-loop
    array sub-slicing (`0` `NRT_MemInfo_alloc` across all parfor bodies),
    speeding up `8D/12D/20D` k-NN & counts by **1.07×–1.55×** and cutting
    multi-dimension peak RSS by **3.1×–3.5×**.
- **Fast scalar `as_radii` (`_validation.py`):** Zero-NumPy scalar fast path in
  `as_radii` eliminating per-call array overhead on repeated small/1-point
  radius queries (and `gputree.cpu.radius_fill` runs **7.7× faster** with
  **0** NRT allocations inside `@njit`).

## 0.13.1 (2026-12-27)

General-dimension CPU cell-batched engine release: replaces all hardcoded `6D`
CPU paths with a unified dimension-general engine matching `gpuKDTree`'s
architecture, accelerating `4D–20D+` (including `1M × 6D` by **1.52×** and
clustered `12D–20D` by up to **3.0×**) with zero public API changes.

### Performance & Generality — CPU (`cpuKDTree`)

- **Unified general-dimension CPU engine (`_cpu_build.py`, `_cpu_search.py`):**
  Removed every hardcoded `6D` branch (`impl6`, `_count_leaf_6d_boxed`,
  `_cell_fill_block_leaf6d`) and generalized `_dim_key(m)` to compile-time
  `1 <= m <= 8` (matching `gpuKDTree`'s register cutoff) plus one generic AVX2
  kernel for `m >= 9` (`m <= 128`), with row-major generic bbox construction in
  `_cpu_build.py` and exact monotonic 4-axis early-exit leaf pruning for
  `m >= 8`.
- **Vectorized query-block box pruning (`_q_box_min_d2_block`):** Flipped the
  per-leaf query-to-box lower-bound loop to broadcast box bounds across all
  `m_blk` SoA queries per axis (**6.6× faster** than strided generic loops and
  **2.3× faster** than the previous hand-unrolled `6D` loop) for every
  dimension.
- **Tiled 1-pass cell-batched radius collector (`_make_cell_collect_tile_runner`):**
  For non-2D/3D dimensions (`1D` and `m >= 4`) within the sample-estimated edge
  budget (`<= 48M` ids / `24M` ids+d2), walks the high-D tree once per tile
  instead of twice while keeping temporary tile staging RAM bounded and falling
  back automatically to exact `1.0×`-RSS 2-pass cell-batched search on dense
  graphs:
  - `1M × 6D` (`compare.py`, `1M` queries): k-NN **722 → 553 ms** (**1.31×**),
    radius **964 → 550 ms** (**1.75×**), total **1.71 → 1.13 s** (**1.52×
    faster** than `0.13.0`, **5.64×** vs `numba-kdtree`, **6.40×** vs `scipy`;
    `446 MB` peak RSS).
  - Uniform `4D–20D` (`n = 100k`): strict speedups across every dimension
    (`6D` **1.15×**, `8D` **1.20×**, `12D` **1.13×**, `20D` **1.16×** vs
    `0.13.0`; `4D/5D` **2.7×** faster than `numba-kdtree`).
  - Clustered `8D–20D` (`n = 100k`, `20k` queries): **1.39×–3.00× faster** than
    `0.13.0` (**5.2×–8.2×** vs `numba-kdtree`, **3.9×–6.1×** vs `scipy`).

### Stability & Hygiene

- **Explicit initialization of 1-element atomic work-stealing cursors
  (`_cpu_search.py`, `_cpu_build.py`):** Replaced `np.zeros(1, dtype=np.int32)`
  inside `@njit(parallel=True)` kernels with `np.empty(1, dtype=np.int32);
  cursor[0] = np.int32(0)`, avoiding a Numba 1-element parfor initialization
  bug and eliminating redundant 1-element OpenMP barriers.
- **Expanded SciPy parity tests (`tests/test_scipy.py`):** Added cell-batched
  CPU parity tests across `4D, 8D, 12D, 20D` with mixed in-distribution and
  out-of-distribution queries.

## 0.13.0 (2026-12-27)

Profiling-driven CPU, GPU, memory, startup, and stability release (100% public
API invariant; verified across 502 `scipy.spatial.cKDTree` parity checks and 12
diverse real-world/synthetic datasets).

### Stability

- **Unique cached `@njit` factory symbols (`_cpu_search.py`):** Gave every
  cached factory specialization a distinct `__name__` / `__qualname__` via
  `_compile_cached`, fixing a deterministic `RuntimeError`/`SystemError` when
  switching `return_sorted=True → False` across cached CPU searches while
  preserving 100% cross-process disk cache hits.

### Performance & Memory — GPU (`gpuKDTree`, `gputree.cuda`)

- **Lookahead pageable D2H via `StagingRing` & `PinnedPool` hygiene
  (`_pinned.py`, `_pipeline.py`, `_radius_search.py`, `_engine.py`):** Replaced
  blocking pageable D2H stalls on dense `return_distance=True` host queries
  with a small pinned `StagingRing` lookahead pipeline and fixed `PinnedPool`
  eviction/trimming on tree destruction:
  - Dense `500k × 3D` (~150 hits) `dist+d2` host query: **110.3 → 73.7 ms**
    (**1.50× faster**) with pool reserved VRAM **576 → 320 MB** (**1.80×
    lower**).
  - Varying-size multi-query workflow RSS: **-98 MB active** (`732 → 633 MB`)
    and **-195 MB** after `del tree` (`732 → 536 MB`).
- **In-place paired GPU sort (`sort_pairs`) & bounded CUDA default mempool
  (`_results.py`, `_radius_search.py`, `_device.py`, `_engine.py`):** Replaced
  the temporary `int64` key buffer on distance-sorted and `return_distance=True`
  radius queries with in-place `(distances, indices)` paired warp/block bitonic
  networks (`<= 40` regs, `0 B` spill) plus shared-memory tiling for giant CSR
  rows (`> 4,096` matches), and capped idle CUDA mempool retention + trimmed on
  `Engine.__del__`:
  - Device dense `500k × 3D` `dist+d2` peak VRAM: **1,115 → 565.5 MB**
    (**1.97× smaller**).
  - Giant-row OOD (`max_hits = 29,367`) `dev_rad_dist_retd`: **48.6 → 24.5 ms**
    (**1.98× faster**).
  - `10M × 3D` idle VRAM after `del tree`: **384 → 256 MB** (**-128 MB**).
- **Local upper-tree box-density `walk="auto"` & pre-allocated radius fill
  (`_search.py`, `_radius_search.py`):** Estimated expected radius hits from
  actual level-10 subtree box volumes (instead of global root bounding volume)
  with dimension-scaled thresholds (`32` in 3D, `128` in 1D/2D, `16` in 4D) and
  reused that estimate for pre-allocated `device_query_radius`:
  - Eliminated clustered/multimodal `walk="auto"` misselections across all 12
    diverse datasets (walk-selection gap within `[-1.7%, +1.0%]` of oracle;
    `blobs40` `+281.7% → +0.6%`, up to **3.9× faster**).
  - Pre-allocated async `device_query_radius` (`1M × 3D`): **29.9 → 26.3 ms**
    (**1.14× faster**).
- **Direct `cuLaunchKernel` dispatch & chunked host finite validation
  (`_launch.py`, `_validation.py`):** Bypassed Python wrapper overhead on hot
  kernel launches and validated host arrays in 64 KiB chunks:
  - Single-query (`q = 1`) GPU latency: device **~0.04 ms** (`36–39 µs`),
    NumPy **~0.07 ms** (`67–76 µs`).
  - `1M × 3D` `as_queries` finite-check temp RAM: **2,930 → 64.5 KiB**
    (**45.4× lower**).

### Performance & Memory — CPU (`cpuKDTree`)

- **L2-local cell-batched traversal on `T = 1` (`_cpu_search.py`):** Removed
  the single-thread bypass that skipped cell batching when `n_threads == 1`:
  - `1M × 3D` pinned P-core `T = 1`: `query_length` **1,189 → 479 ms**
    (**2.48×**), `k = 16` **1,723 → 1,103 ms** (**1.56×**), `radius`
    **1,601 → 1,262 ms** (**1.27×**).
- **Packed bucket sort & block-sliced `d2` for distance-sorted radius
  (`_cpu_search.py`):** Replaced generic sorting and full-array temporary
  distance buffers with a packed bucket sort and per-block `d2` slices:
  - Dense `500k × 3D` `return_sorted="distance"` (`return_distance=False`):
    **355 → 192 ms** (**1.85× faster**; **1.5×–4.56× faster** on diverse
    clustered/6D datasets).
- **256-bin pivot selection, row-major bbox, lock-free work-stealing & OOD
  guards (`_cpu_build.py`, `_cpu_search.py`):** Improved CPU build scaling
  (`10M × 3D` `275 → 240 ms`, `5M × 3D` `103.6 → 94.3 ms` and `-61 MB` RSS,
  `T = 8` `1M × 3D` `36.6 → 25.1 ms` = **1.46×**), heterogeneous P+E thread
  scaling (**1.07×–1.13×** across `T = 12..24`), and added cell-pile-up guards
  for out-of-distribution queries (`shifted_ood` `24T` `query_length`
  **10.9×**, `k = 16` **5.79×**).
- **`nogil=True` serial kernels & work-adaptive parallel cutoffs
  (`_cpu_search.py`):** Eliminated the `q = 63` latency cliff (`k = 16`
  **56.5 → 23.8 µs**, **2.37×**; `radius` **115.1 → 45.2 µs**, **2.55×**) and
  cut GIL occupancy at `q = 16` by **6.5×** (`100% → 15.4%`).

### Performance — `gputree.sklearn`, Startup & `@njit`

- **Cached NumPy C-API object-view builder (`_object_views.py`,
  `sklearn.py`):** Replaced Python per-row view loops in `query_radius` with a
  cached Numba C-API helper:
  - `100k × 3D` `query_radius`: GPU **18.5 / 34.6 → 9.9 / 17.8 ms**
    (**1.86×–1.94×**), CPU **28.0 / 44.2 → 18.7 / 26.7 ms** (**1.50×–1.66×**;
    up to **3.22×** on diverse datasets).
- **Deferred CPU Numba imports & out-of-line `@njit` dispatch (`__init__.py`,
  `kd_tree.py`, `_numba_support.py`):** Deferred `numba` / `llvmlite` loading
  behind a one-shot `_NumbaImportHook` so plain-Python GPU users never import
  `numba` or `llvmlite`, and dispatched `@njit` CPU kernels out-of-line via
  external symbols (`_ReloadKernel`):
  - `import gputree`: **107 → 1.84 ms** (**58× faster**, `27.6 MB` HWM).
  - Plain-Python GPU warm start: **0.414 → 0.351 s**, warm RSS **-50 to -76 MB**
    (`371 → 295 MB` on `gpu_dev`, `642 → 588 MB` on dense host radius).
  - `@njit` end-to-end warm compile: **3.30 → 0.84 s** (**3.93× faster**,
    LLVM IR per caller reduced **17.5×**).

## 0.12.0 (2026-12-23)

Compile-time, compile-RSS, warm GPU RSS, and multi-call pinned-memory hygiene
release (strict Pareto parity or improvements across all 26 CPU/GPU speed, peak
RSS, and peak VRAM benchmarks, with zero public API changes).

### GPU compile time, compile RSS & warm GPU RSS

- **Compact loop-based `_finish_buckets` networks (`_build.py`):** Replaced the
  6-diamond unrolled 21-stage `_sort_slots` and `_block_extremes` chains with
  compact register bitonic/shuffle loops (`local_ops = 0`, `malloc = 0`,
  bit-identical output and identical build throughput):
  - `_finish_buckets` cold compile: **17.59 → 1.40 s** (**12.6× faster**).
  - `gpuKDTree` cold build: **22.34 → 7.17 s** (**3.12× faster**); cold total
    **28.54 → 12.23 s** (**2.33× faster**).
  - GPU cold compile peak RSS (`VmHWM`): **1,702 → 630 MB** (**2.70× smaller**,
    **-1.07 GB**).
- **Direct warm CUBIN loading & deferred MLIR overloads (`_launch.py`, `_jit.py`,
  `_arithmetic.py`, `_build.py`, `_stack_search.py`, `_warp_search.py`,
  `_engine.py`, `cuda.py`):** Deferred `numba_cuda_mlir.extending` overload
  registration behind `register_cuda_hook` + lazy `cuda.py` PEP 562 exports and
  loaded cached CUBINs directly via `cuModuleLoadData` + `cuModuleGetFunction`
  on warm cache hits, bypassing `MLIRDispatcher.compile()` and
  `_mlirDialectsLinalg.so` completely when warm:
  - Warm GPU build: **0.276 → 0.152 s** (**1.82× faster**); warm GPU total
    **0.542 → 0.414 s** (**1.31× faster**).
  - Warm process host RSS (`VmHWM`) dropped by **-42 to -51 MB** across all 14
    `gpu` and `gpu_dev` benchmarks (`413 → 371 MB`, `397 → 354 MB`,
    `692 → 642 MB`).

### CPU & `@njit` compile times

- **Deduplicated CPU subtree runner (`_cpu_build.py`):** Unified the two
  `prange` loops inside `_make_subtree_runner` into one bounded multi-pass
  `prange` (preserving full `Literal[dim_tag]` specialization and runtime
  throughput), replaced the nested binary searches in `_select_top_pivots` with
  flat `n_nodes <= 8` scans, and removed the dead `_build_top_levels_inplace`
  duplication:
  - `cpuKDTree` cold build: **14.12 → 11.17 s** (**1.26× faster**); cold total
    **18.45 → 15.47 s**.
- **Lean native `@njit` kernels & compile-time parameter folding
  (`_cpu_build.py`, `_cpu_search.py`, `_numba_support.py`):** Consolidated
  `build_tree_cpu_njit` onto one shared parallel/serial builder, replaced 10
  monolithic `@njit` search functions with 3 scalar-only `@cache` factories
  (`njit_knn_kernel`, `njit_radius_counts_kernel`, `njit_radius_fill_kernel`)
  using out-of-line range workers, and added `prefer_literal=True` +
  `inline="always"` compile-time validation of `p`, `eps`, `walk`, `k`, and
  `return_sorted` (eliminating UTF-8 runtime string compilation and double
  method compilation):
  - `@njit` end-to-end cold compile: **44.44 → 15.68 s** (**2.83× faster**,
    **4.37× vs `0.10.1`**); cold compile RSS **611 → 379 MB** (**1.61×
    smaller**).
  - `@njit` end-to-end warm compile: **7.51 → 3.30 s** (**2.28× faster**,
    **3.88× vs `0.10.1`**).

### Pinned host memory hygiene

- **Direct `cuMemHostAlloc` / `cuMemFreeHost` LRU `PinnedPool` (`_pinned.py`):**
  Replaced `numba_cuda_mlir.cuda.pinned_array` (which retained evicted host
  pages in Linux RSS after GC) with portable CUDA driver `cuMemHostAlloc` /
  `cuMemFreeHost` allocations, tightened size-class rounding from 1/16th to
  1/64th (4 KiB page-aligned) with up to 12.5% slack reuse, lowered the idle
  cache ceiling from 512 MiB to 320 MiB, and proactively evicted stale LRU
  blocks before allocating new pinned blocks:
  - Multi-call GPU workflow (`k-NN 1M` → `radius 500k×150` → `radius 1M×32`):
    live RSS **910 → 502 MB** (**-408 MB**) and peak HWM **917 → 669 MB**
    (**-248 MB**) with **0.0% repeated-call speed loss**.
  - Single-call dense radius (`500k × 3D`, ~150 hits) peak HWM cut an extra
    **-8 MB** (`650 → 642 MB`, **-51 MB vs `0.11.0`**).

## 0.11.0 (2026-12-23)

Zero-compromise CPU, GPU, memory, and compile-time optimization release (strict
Pareto improvements across all 26 CPU/GPU speed, peak RSS, and peak VRAM
benchmarks, with zero public API changes).

### Performance — CPU (`cpuKDTree`)

- **Zero-ping-pong in-place parallel CPU builder (`_cpu_build.py`):** Replaced
  the multi-pass ping-pong indirect builder with a read-only root-box scan,
  1-pass sample-bracketed exact median selection (with compact 32-bit radix
  fallback), Level-0 direct scatter (`source -> (packed, ids)`), Levels 1–3
  in-place parallel block-swap partitioning, and L2-balanced branchless
  BlockQuickSelect subtrees with 3-way Dutch National Flag duplicate fallback
  and zero `NRT_MemInfo_alloc` inside `prange`. Dropped permanent SoA
  `_lower`/`_upper` storage in favor of single-copy AoS `boxes` `(2*leaves, 2, m)`.
  - `1M × 3D` build: **25.4 → 18.3 ms** (**1.39×**, **6.5× faster than
    numba-kdtree**); peak RSS **376 → 208 MB** (**1.81× smaller**).
  - `10M × 3D` build: **404 → 279 ms** (**1.45×**, **5.8× faster than
    numba-kdtree**, **14.0× faster than scipy**).
- **2-level L2-local cell-batched CPU traversal (`_cpu_search.py`):** Added
  hierarchical query-cell routing, SoA candidate buffering with hoisted
  per-cell index sorting (2D/3D), per-leaf box-pruned AVX2 leaf scans (6D),
  own-leaf SoA warm-start k-NN, hoisted 512B-padded scratch (zero per-iteration
  allocations), and in-place 1-pass radius compaction + `resize`:
  - `1M × 3D` `query_length` (~32 hits): **104.5 → 35.9 ms** (**2.91×**), peak
    RSS **367 → 215 MB** (**1.70× smaller**).
  - `500k × 3D` dense self-radius (~150 hits): **305 → 105 ms** (**2.92×**),
    peak RSS **617 → 470 MB** (**1.31× smaller**).
  - `1M × 3D` `k = 16`: **117.6 → 94.2 ms** (**1.25×**, **3.6× faster than
    numba-kdtree**); `1M × 6D` `k = 16`: **767 → 503 ms** (**1.52×**, **3.0×
    faster than numba-kdtree**).
  - `1M × 3D` radius (`sort=distance, return_distance=True`): **290 → 155 ms**
    (**1.87×**); unsorted/index-sorted peak RSS cut **1.87×–1.99×** (`654 →
    349 MB` in 3D, `720 → 361 MB` in 6D).

### Performance — GPU (`gpuKDTree`)

- **3-stream ring pipeline with stream-ordered VRAM release (`_pipeline.py`,
  `_engine.py`, `_radius_search.py`):** Cycled large host-query chunks across a
  3-stream non-blocking ring (`RING_STREAMS = 3`) with immediate async
  `close_on_stream` recycling, cutting host-query peak VRAM by **3.0×–14.7×**
  while preserving full H2D/compute/D2H overlap:
  - `1M × 3D` `k = 16` host VRAM: **154 → 36.3 MB** (**4.25× smaller**).
  - `500k × 3D` dense self-radius (`~150 hits`, sorted) host VRAM: **846 →
    57.5 MB** (**14.7× smaller**) and **54.8 → 34.7 ms** (**1.58× faster**).
- **In-place 32-bit CSR index sort & hybrid register warp bitonic sort
  (`_results.py`):** Index-sorted radius searches without distances now sort
  `indices` in place via `sort_indices` (zero `int64` key allocation), and both
  `sort_indices` and `sort_keys` execute initial 32-wide sorts and trailing
  5-step merges in warp registers (`local_ops = 0`):
  - `500k × 3D` dense device CSR (`sort=index`): **52.1 → 25.5 ms** (**2.05×
    faster**), VRAM **840 → 291 MB** (**2.89× smaller**).
- **Density-aware radius walks & warp traversal upgrades (`_search.py`,
  `_warp_search.py`, `_radius_search.py`):** Cached root bounding-box
  log-volume during build (zero extra syncs/VRAM) to dispatch dense light-tree
  radius counts (`expected_hits >= 40`) and fills (`mean_hits >= 16`) onto the
  warp walk, enabled coarse (~2×) warp leaves in `<= 4D` above 64 hits, and
  added float32 `cull` pre-filtering in `_insert_leaf` / `_insert_leaf_64`:
  - `500k × 3D` dense device CSR (unsorted): **42.8 → 20.0 ms** (**2.14×
    faster**); `10M × 3D` device total vs C++ `cudaKDTree`: **8.0× faster**
    (`104 ms` vs `830 ms`).
- **Leaner GPU tree builds (`_build.py`):** Packed chunk-local scan counts into
  `uint32` and deferred ping-pong buffer allocation until level 1 while
  releasing owned uploaded `source` immediately after level 0 (`5M × 3D` build
  VRAM **281 → 187 MB**, **1.50× smaller**; **30.5 → 29.0 ms**).

### Startup, compile times & code quality

- **True lazy CUDA registration (`_jit.py`):** Deferred `numba_cuda_mlir`
  loading until GPU code is actually invoked, cutting `import gputree` from
  **0.395 → 0.107 s** (**3.69× faster**) and base RSS from **244 → 102 MB**
  (**2.40× smaller**).
- **Faster cold and warm JIT compilation:** Scalar-only `@cache` factories
  (100% warm disk-cache hits), compact serial radix fallback, and consolidated
  parallel subtree builders cut `cpuKDTree` cold start **23.8 → 18.4 s**
  (**1.29×**), warm start **0.596 → 0.307 s** (**1.94×**), cold `@njit`
  end-to-end **68.5 → 44.4 s** (**1.54×**), and warm `@njit` **12.8 → 7.5 s**
  (**1.70×**).
- **Compiler-verified code hardening:** Eliminated all bare `while True:` loops
  across `src/gputree/`, removed dead helpers/constants, and verified zero
  `NRT_MemInfo_alloc` in CPU `prange` gufuncs and zero `malloc` / `.extern
  .shared` / local-memory spills in PTX across all modified CUDA kernels.

## 0.10.1 (2026-12-11)

### Changed

- Changed CSR radius offsets (`Rows.offsets`, `gputree.cuda.device_query_radius`
  `offsets`, and internal GPU/CPU radius fill & sort kernels) from `int32` to
  **`int64`**, supporting neighborhood graphs with more than `2**31 - 2` total
  edges without overflow.

## 0.10.0 (2026-12-04)

### New

- Added **`gputree.cpuKDTree`** and **`gputree.sklearn.cpuKDTree`**: a pure-Python
  + `@numba.njit(parallel=True)` CPU backend sharing the exact same balanced
  box-tree layout and API as the GPU backend, with **zero CUDA requirement**
  (runs on Linux, macOS, and Windows).
  - Exported explicit **`gpuKDTree`** and **`cpuKDTree`** classes in both
    `gputree` and `gputree.sklearn`, while keeping **`KDTree = gpuKDTree`** and
    **`KDTreeType = gpuKDTree`** as backward-compatible aliases.
  - Added zero-rebuild RAM ↔ VRAM transfers via **`cpu_tree.to_gpu()`** and
    **`gpu_tree.to_cpu()`** (moving the 6 shared box-tree arrays directly).
  - Parallelism is enabled by default via Numba `prange` and controlled globally
    through `numba.set_num_threads()` / `NUMBA_NUM_THREADS`, with an automatic
    serial fast path for tiny batches (`< 64` queries).
  - **100% native `nopython` `@njit` support** for `cpuKDTree` (zero `objmode`
    transitions) including `cpuKDTree(data)`, `query`, `query_radius` (returning
    native `Rows`), `query_length`, `data`, `idx`, and `size`.
  - Lazy CUDA imports across `_jit.py`, `_validation.py`, `_adapter.py`,
    `kd_tree.py`, and `sklearn.py`, plus platform-marked CUDA dependencies in
    `pyproject.toml` (`; sys_platform == "linux"`), so CPU-only environments
    import and run `cpuKDTree` without `numba-cuda-mlir` or a CUDA driver.

### Performance

- **`cpuKDTree` (24 threads, NumPy in/out, 1M queries):** Beats both
  `numba-kdtree` and `scipy cKDTree` on every single operation across
  `100k×3D`, `1M×3D`, `10M×3D`, and `1M×6D`:
  - **Build:** **2.9×–5.6× faster** than `numba-kdtree` (`1M×3D`: **24.1 ms**
    vs `134 ms`; `1M×6D`: **33.3 ms** vs `139 ms`) using parallel top-level
    radix histogram selection + L2-resident indirect subtree introselect and
    AoS bounding-box packing.
  - **k-NN (`k = 16`):** **1.8×–2.5× faster** than `numba-kdtree` (`1M×3D`:
    **142 ms** vs `355 ms`; `1M×6D`: **1.24 s** vs `2.28 s`) with zero-malloc
    chunked traversal and register-pinned dimension overloads.
  - **Radius (~32 matches):** **3.3×–4.3× faster** than `numba-kdtree` and
    **3.9×–11.2× faster** than `scipy` (`1M×3D`: **146 ms** vs `628 ms` /
    `1.49 s`; `1M×6D`: **1.17 s** vs `4.53 s`) using a sample-sized optimistic
    1-pass chunked collector with automatic exact refill on skewed chunks.
- **`gpuKDTree` `walk="auto"` tuning (`numba-cuda-mlir 0.6.1` + `lto=True`):**
  Extended small-batch (`<= 4,096` queries) `"warp"` dispatch to radius
  searches (**1.1×–3.4× faster** small-batch radius), lowered the 3D/4D light
  tree `"warp"` threshold to `k >= 8` (**1.05×–1.27× faster**), and enabled
  `"warp"` for all 6D+ `k = 1` queries (**1.14×–1.46× faster**).

## 0.9.0 (2026-12-02)

### Breaking changes

- Migrated the GPU compiler backend from `numba-cuda` (now in maintenance mode
  and capped at Python 3.14 / NumPy `<2.5` / Numba `<0.67`) to NVIDIA's
  `numba-cuda-mlir` (`>=0.6.1`) with CUDA 13 (`[cu13]`, requires driver
  `>= r580`).
  - Plain Python, `gputree.sklearn.KDTree`, and `@numba.njit` callers require
    no code changes.
  - Custom CUDA kernels calling `gputree.cuda` device functions or using
    `gpu.tree_argument` should switch `from numba import cuda` to
    `from numba_cuda_mlir import cuda` (and scalar types from
    `numba_cuda_mlir.types`), and can pass `lto=True` to `@cuda.jit(...)` for
    whole-program device LTO.

### New

- Added full support for **Python 3.12–3.15**, **NumPy 2.5**, **Numba 0.68**,
  **`numba-cuda-mlir` 0.6.1**, and **CUDA 13** (`cuda-core[cu13]>=1.3`).
- Updated `_launch.py` fast `cuda.core.launch` dispatch to pack MLIR memref
  descriptors (`(allocated_ptr, aligned_ptr, offset, *shape, *element_strides)`)
  directly, keeping small-call launch overhead at ~1.6 µs.
- Made CuPy completely optional in the test suite and `examples/gputree_tour.ipynb`
  so tests and examples run end-to-end in a minimal zero-CuPy environment.

### Performance

Measured on an NVIDIA GeForce RTX 4060 (CUDA 13.5) against `0.8.0` (`numba-cuda 0.30.4`):

- **Whole-program device LTO (`lto=True`) and MLIR-aligned kernels:** Enabled
  `@cuda.jit(cache=True, lto=True)` across all GPU kernels (routing through
  NVVM LTO-IR and `nvJitLink -lto` instead of `ptxas -c` relocatable mode),
  adopted `cuda.selp`, `cuda.laneid`, `cuda.experimental.inline_ptx("membar.gl;")`,
  and branchless `brev`+`clz` bit-scanning, eliminated all MLIR `memref<1xT>`
  local-memory spills (`0 B` local memory across every build, warp, and sort
  kernel), and cut register pressure nearly in half across all major kernels.
- **GPU tree construction:** Specialized ordered keys to `uint32` for `float32`,
  compacted `_build_subtrees` shared memory (41 KB → 29 KB, reaching 100% SM
  occupancy), switched to power-of-2 chunking, and removed dead shuffles in
  `_finish_buckets`. Device builds improved by **1.35×–1.59×** vs `0.8.0`
  (`1M × 3D`: 6.98 → **4.40 ms**; `1M × 6D`: 9.50 → **7.02 ms**; `4M × 3D`:
  27.88 → **19.13 ms**).
- **k-NN, radius, and sorting:** Warp k-NN and radius searches improved by
  **1.11×–1.20×** vs `0.8.0` (`1M × 6D` `k = 16`: 1.79 → **1.56 ms**; `k = 64`:
  3.60 → **3.16 ms**; radius: 7.99 → **6.72 ms**; `1M × 3D` self k-NN: 16.71 →
  **14.39 ms**; host sorted lists: 1.38 → **1.12 ms**). End-to-end NumPy runs
  at 1M × 3D are now **34× faster than scipy** (and **52× at 10M points**), and
  device runs beat C++ `cudaKDTree` in every tested size and dimension.

### Fixes and hardening

- Fixed a cross-process disk-cache miss across all 9 search kernels in
  `_warp_search.py` and `_stack_search.py` caused by `numba-cuda-mlir` hashing
  per-process random `MLIRDispatcher._uuid` values in `__closure__`, by
  dispatching via module-level `@extending.overload(..., prefer_literal=True)`
  functions keyed by deterministic integer IDs (100% warm disk-cache hit, zero
  duplicate `.nbc` files, `<100 ms` warm ops).
- Hardened all GPU kernels for safety by construction: provably bounded,
  overflow-safe `uint32`/`uint64` loops and index guards near
  `MAX_POINTS = 2**31 - 1`, strict matching scalar widths on every `cuda.selp`
  call (avoiding `numba-cuda-mlir 0.6.1`'s mixed-width zero-extension bug),
  `build_block_into` support for `n > 32767` (removed `int16` truncation) and
  `n == 0` dtype handling without memory loads, `_results.py` bitonic shift
  overflow fix at `padded == 2**31`, and exact finite `distance_upper_bound`
  parity in `_closest_kernel`.

## 0.8.0 (2026-11-30)

### Documentation and benchmarks

- Added the RTX 4060 CPU/GPU comparison chart (`docs/assets/benchmark.png`) and
  overhauled `README.md` with PyPI-safe absolute GitHub URLs, updated
  benchmarks, a zero-CuPy CUDA kernel snippet, and collapsible `build_block`
  reference.
- Updated `DESIGN.md` with a table of contents, Mermaid architecture diagrams,
  and the modular `_device` / `_pinned` / `_launch` / `_primitives` /
  `_stack_search` / `_warp_search` / `_search` layout.
- Fixed heading hierarchy and added `0.7.0` tables in `benchmarks/RESULTS.md`,
  removed internal `docs/dev/` scratch notes, and refreshed
  `examples/gputree_tour.ipynb` (with a `gputree.sklearn.KDTree` demo and zero
  warning or local-path leaks).
- Removed CuPy imports from `benchmarks/bench.py`, fixed its squared-distance
  validation and `0.6+` radius API calls, and cleaned up `benchmarks/compare.py`.

## 0.7.0 (2026-11-30)

### New

- `walk="warp"` now supports up to `k <= 64` (two sorted keys per warp lane)
  in addition to a dedicated 5-step warp min-reduction for `k = 1`, with
  `walk="auto"` routing `16 <= k <= 64`, small k-NN batches (`<= 4,096`
  queries), and heavy 5D+ `k = 1` queries to the warp walk.
- Added PEP 484 type annotations across the public API (`gputree.KDTree`,
  `gputree.sklearn.KDTree`, `gputree.cuda`, `gputree.Rows`, `DeviceView`) and
  shipped a `py.typed` marker (PEP 561).

### Performance

Measured on an NVIDIA GeForce RTX 4060 against `0.6.0`:

- **6D and warp searches:** Eliminated 6D local-memory spills by extending
  register coordinate selection to 8 dimensions, cached corner distances on the
  warp stack to skip shuffles on pruned pops, and added branchless warp bitonic
  merge on high-hit leaves. On 1M × 6D (1M queries, NumPy in/out), `k = 16`
  dropped from 192 to 114 ms (**1.68×**) and radius from 428 to 239 ms
  (**1.79×**); `k = 64` (16K queries on 1M × 6D) dropped from 14.7 to 3.6 ms
  (**4.09×**), and `k = 64` (2K queries) from 6.62 to 0.59 ms (**11.3×**).
- **GPU construction:** Fused child bounding-box partials into `_scatter`,
  rewrote `_classify` with coalesced shared-memory writes, replaced 16-barrier
  scans in `_pick` with 2-barrier warp-shuffle scans, and rewrote
  `_bounding_box_kernel` to reduce in shared memory without a host round-trip.
  Device builds dropped from 8.7 to 6.3 ms at 1M × 3D (**1.39×**), 11.7 to
  8.6 ms at 1M × 6D (**1.36×**), and 88.5 to 69.2 ms at 10M × 3D (**1.28×**).
- **Radius, sorting & dispatch:** Specialized scalar-radius kernels, replaced
  prefix-sum tile scans with 2-barrier warp-shuffle scans, skipped long-row
  sort passes when total matches `<= 256`, switched per-stream buffer retention
  to amortized O(1) `deque`s, and bypassed `Pipeline` for single-chunk host
  queries via a single-sync `download_many`.

### Fixed

- Fixed high-dimensional (`m > 32`) root bounding-box initialization and
  `m > 65,536` striding in `_build.py`, plus a PTX memory-consistency hazard
  when resetting digit histograms.
- Fixed `gputree.sklearn.KDTree` pickling and copying so `metric` and `p` are
  preserved, and restricted `valid_metrics` to the supported Euclidean metrics.
- Fixed `walk="stack"` vs `walk="warp"` / `nearest_k(k=1)` tie-breaking,
  `int32` warp query indexing overflow, `MAX_POINTS` overflow guards in radius
  fills/sorts, `NaN` early exits in traversals and `nearest_k`/`radius_next`,
  and `DeviceView` validation on non-2D `points`.
- Hardened `bool`/`complex`/non-floating input validation for `k` and `r`,
  stream-ordered host-to-device query and 1-element device radius conversion,
  `Rows` sliced `repr` and `@njit(cache=True)` pickling, and per-context cache
  keying across CUDA context changes.

## 0.6.0 (2026-11-25)

The first release on PyPI, as `gpu-kdtree` (imported as `gputree`), under the
GNU General Public License, version 3. The tree walks ported from cudaKDTree
keep its Apache-2.0 notice (see [`NOTICE`](NOTICE)).

### Breaking changes

The device functions for `@cuda.jit` kernels (`gputree.cuda.nearest`,
`nearest_k`, `radius_count` and `radius_next`) are rebuilt on the batched
searches. `nearest`, `nearest_k` and `radius_count` run the stack walk with
the result objects of `device_query` and `device_query_length`, in float32
with int32 indices and counts, and return exactly what those return with
`walk="stack"`. `radius_next` runs the float32 stack-free walk, because it
must resume after every match. The tree's dimension is now compile-time
information that the type of a `DeviceView` carries.

| Before | Now | What to do |
| --- | --- | --- |
| Exact float64 distances, equal distances ordered by original index, so results could differ from the batched searches at near-ties and on radius boundaries | The batched searches' arithmetic: float32 squared distances, equal distances in tree order, a radius test `squared <= float32(r) ** 2`; results identical to `device_query(..., walk="stack")` and `device_query_length(..., walk="stack")` | Nothing for most uses. Compare with the batched results instead of exact ones. |
| `p` argument on all four functions (any Minkowski norm) | Removed: Euclidean only, like the rest of the package | Delete the argument; passing it is a `TypingError` at compile time. |
| `nearest_k` took float64 `distances` and int64 `indices` | `distances` must be float32 and `indices` int32, of the same length `k`; other dtypes are a `TypingError` | Allocate them as `cuda.local.array(k, float32)` and `cuda.local.array(k, int32)`, or take rows of float32 and int32 arrays. |
| `nearest` and `radius_next` returned float64 and int64, `radius_count` an int64 | `nearest` returns `(float32, int32)`, `radius_count` an int32 and `radius_next` four int32 | Nothing: arrays that receive them convert, and a loop can keep its Python integers as the state. |
| The functions also compiled inside `@njit` code, on host views | CUDA kernels only; any other call raises `TypeError` | In `@njit` code use `gputree.KDTree`. |
| `DeviceView` was a plain named tuple, and kernels built views with `gpu.DeviceView(...)` | The type of a view carries the dimension `m`. Views from `device_view`, from `tree_argument` and built on the host with `DeviceView(...)` take it from `points.shape[1]`; kernels build views with `View3 = DeviceView.for_dimensions(3)` bound to a module-level name | Replace `gpu.DeviceView(...)` inside kernels by the class of the dimension. A plain `DeviceView(...)` in a kernel makes the device functions raise a `TypingError` that names `for_dimensions`. `build_block` and `build_block_into` return the view they are given, so its type is the one that the search functions see. Allocate `indices` as int32. |

### New

- `benchmarks/compare.py` times builds, k-NN and radius searches against
  scipy, numba-kdtree and pykdtree on all CPU threads; the README shows its
  results and a comparison with cudaKDTree.
- `DeviceView.for_dimensions(m)` returns the view class of trees in `m`
  dimensions, and `DeviceView.dimensions` (`None` for `DeviceView` itself) and
  `view.dimensions` give it. A `DeviceView(...)` made on the host with
  `points` of width `m` is an instance of that class, and a class made by
  `for_dimensions(m)` raises `ValueError` for points of another width.
- `nearest_k` has no limit on `k`: the heap of candidates lives in the two
  arrays that the caller passes.
- `walk="auto"` on every batched search: `KDTree.query`, `query_radius` and
  `query_length` (also in `@njit` code), the scikit-learn `query` and
  `query_radius`, and `gputree.cuda.device_query`, `device_query_radius` and
  `device_query_length`. `"stack"` runs one
  thread per query, `"warp"` one warp per query (`k <= 32`; a larger `k`
  raises `ValueError`), and `"auto"` picks one from the tree's size and
  dimension and from `k`.
- `return_sorted="distance"` on radius searches (`KDTree.query_radius`,
  `query_radius_parallel` and `gputree.cuda.device_query_radius`, also in
  `@njit` code): every row is sorted by squared distance, equal distances by
  original index. `return_sorted` on radius searches now takes `False` (the
  default, unsorted), `True` or `"index"` (by original index, as before) and
  `"distance"`; any other value raises `ValueError`.

### Changed

- **Every returned distance is now the squared Euclidean distance**: k-NN
  and radius, host and device, the scikit-learn interface and the
  `cuda.jit` functions `nearest` and `nearest_k`. The searches compare
  squared distances, so no square root is taken and no rounding is added.
  numba-kdtree, scipy and scikit-learn return plain distances; take
  `np.sqrt` where those are needed. `r` and `distance_upper_bound` are still
  plain distances.
- float32 and int32 throughout. Points, queries and radii of any real dtype
  are converted to float32 (float64 trees are gone); every result is float32
  (distances, `data`) or int32 (indices, counts, `idx`, radius offsets) in
  Python, `@njit`, scikit-learn and `gputree.cuda`. Device output buffers
  passed with `out=`, `offsets=` or `indices=` must be int32 where they were
  int64. Pickled float64 trees are converted on load.
- `gputree.cuda.device_query` and `device_query_radius` take `return_sorted`
  instead of `sort`, as the tree's `query` and `query_radius` do.
- Radius searches always return indices and counts, with distances optional
  and first, in k-NN's order:
  - `KDTree.query_radius` returns `(indices, counts)`, or
    `(distances, indices, counts)` with the new `return_distance=True`.
    `indices` and `distances` are `gputree.Rows`, an `(n,)` sequence of 1-D
    arrays that are views of one flat array (`rows.values`, cut at
    `rows.offsets`) created only when read, instead of Numba typed lists;
    `counts` is an `(n,)` int32 array. `Rows` can be passed to, used in and
    returned from `@njit` code, where `return_distance` must be a constant.
  - `gputree.cuda.device_query_radius` returns `(indices, counts, offsets)`
    instead of `(offsets, indices)`, or `(distances, indices, counts,
    offsets)` with `return_distance=True`, optionally into a caller's
    `distances` buffer.
- `return_length=True` is replaced by `KDTree.query_length` and
  `gputree.cuda.device_query_length`, which return only the counts and skip
  listing the matches.

### Performance

Host calls (NumPy in and out) with 1M queries on 1M points (3D, RTX 4060),
before and after the changes below:

| Call | Before | Now | GPU search |
| --- | ---: | ---: | ---: |
| `query(k=1)` | 6.7 ms | 3.7 ms | 2.9 ms |
| `query(k=16)` | 50 ms | 22 ms | 21 ms |
| `query_radius`, about 33 matches per query | 198 ms | 34 ms | 32 ms |
| `query_radius(return_distance=True)` | | 38 ms | |
| `query_length` (was `query_radius(return_length=True)`) | 132 ms | 13 ms | 12 ms |

- Results are float32 and int32, so `k = 16` sends 136 MB instead of 200.
- Radius results are flat NumPy arrays (`Rows`) instead of one typed-list
  entry per query, which cost about 35 ns to build and 7 ns to free per
  query. Large results land in pinned host buffers that a pool reuses once
  the previous result is freed.
- Batches of host queries run as a pipeline: up to 8 chunks of at least
  65,536 queries, each on its own non-blocking stream, so uploads, searches
  and downloads of different chunks overlap. Radius searches count every
  chunk, fill each one as soon as its count is read and download every chunk
  into its slice of one host array.
- Unsorted radius searches with `return_distance=True` write each distance
  in the same kernel as its index.
- Sorted radius rows use a new segmented sort on the GPU. At 1M points and
  1M queries with about 33 matches each, a search sorted by index takes
  36 ms on the device instead of 65, and 40 ms from NumPy to NumPy instead
  of 67 (with distances: 37 instead of 72, and 42 instead of 86); sorting
  by distance costs the same. The fill writes one int64 key per match
  (original index and squared distance, in the order of the sort) and
  separate kernels sort every row and unpack it into indices and distances:
  a warp sorts rows of up to 64 matches in its registers and rows of up to
  256 in shared memory, and a fixed grid of blocks sorts longer rows. Sorting
  no longer reads the result size on the host, so `device_query_radius` with
  a caller's `indices` buffer never waits for the GPU when sorting, and
  sorted `return_distance=True` searches no longer compute the distances in
  a third pass. In host pipelines, each sorted chunk's fill waits on the GPU
  for the previous chunk's sort, so sorts and downloads overlap the later
  fills. Unsorted searches are unchanged.
- The device functions for `@cuda.jit` kernels are 2.0-3.7x faster and as
  fast as the batched stack walk. One thread per query, 1M queries on 1M
  uniform points, about 33 matches per radius:

  | Function | 3D before | 3D now | 6D before | 6D now | Batched, 3D |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | `nearest` | 10.8 ms | 2.9 ms | 163 ms | 44 ms | 3.0 ms |
  | `nearest_k`, k = 5 | 23.7 ms | 9.4 ms | 333 ms | 129 ms | 9.1 ms |
  | `nearest_k`, k = 16 | 54.9 ms | 23.8 ms | 595 ms | 292 ms | 25.7 ms |
  | `radius_count` | 39.9 ms | 12.5 ms | 609 ms | 236 ms | 13.2 ms |
  | `radius_next`, every match | 111 ms | 43.9 ms | 1340 ms | 489 ms | 32.5 ms |

  The batched column is `device_query` and `device_query_length` with
  `walk="stack"`, and a complete `device_query_radius` for `radius_next`.
  `nearest_k` heaps in local arrays; heaps in rows of global arrays are
  slower for larger `k`.
- Small calls cost about half as much. A call of one query spends about
  15 µs on the GPU; the rest was Python, mostly allocating outputs (11 µs
  each, now 3-4 µs), looking up Numba's context, preparing the tree's
  arguments for every launch and preparing the stream twice. On a 1M-point
  3D tree:

  | Call, one query | Before | Now |
  | --- | ---: | ---: |
  | `device_query(k=1)` | 86 µs | 40 µs |
  | `query(k=1)`, NumPy in and out | 146 µs | 80 µs |
  | `device_query_radius` | 233 µs | 114 µs |
  | `query_radius`, NumPy in and out | 276 µs | 147 µs |
  | `query_radius(return_sorted=True)` | 363 µs | 171 µs |
  | `device_query_length` | 103 µs | 51 µs |

  Calls of 100 queries are 22-48% faster; calls of a million queries are
  unchanged.
- scikit-learn's `query_radius` runs one search that returns the distances
  and, with `sort_results=True`, sorts the rows by distance on the GPU,
  instead of a second pass for the distances and a sort on the CPU. With
  1M queries on 1M points: 14.7 s to 0.40 s with `sort_results=True`,
  518 to 404 ms with `return_distance=True`, and 272 to 228 ms for the
  indices alone; most of what remains is building the object arrays that
  scikit-learn's interface returns.
- `walk="auto"`: the public calls used the stack walk in 0.5. With
  `"auto"`, heavy work moves to the warp walk: on an RTX 4060, k-NN with
  `k = 16` and radius searches are 1.1-4.7x faster on trees in 6D and on 3D
  trees of 2M points or more (for example 307 to 66 ms for 262,144 queries
  with `k = 16` on 10M points in 6D). The measured cases where the rule
  picks the slower walk lose at most 11% (6D, `k = 4`, 262,144 queries on
  10K-100K points), except `k = 1` on 6D trees of 4M points or more, which
  keeps the stack walk although the warp walk is up to 1.7x faster.

### Fixed

- Temporaries of the CSR prefix sum (and of non-contiguous device radii)
  could return to the memory pool while their kernels were still queued on
  a non-blocking stream, which could corrupt radius offsets. They now stay
  alive until those kernels finish.
- Compiled kernels were cached without their device, so on a machine with
  several GPUs a kernel loaded for one device could be launched on another.
- Exiting Python no longer prints "Exception ignored" messages from device
  buffers freed during interpreter shutdown.
- `rows[i]` on radius `Rows` failed to compile inside a `prange` loop of an
  `@njit(parallel=True)` function, whose unsigned loop index made the row
  number a float.

## 0.5.0 (2026-11-22)

Two more tree walks, literal ports of cudaKDTree's, next to its stack walk:
the stack-free walk and closest-corner tracking (CCT). They use the same
result objects and arithmetic, and the tests check them against the same
oracle. They are internal for now (`_stack_search.WALKS`, selected with
`walk=` by the tests and benchmarks): the public calls keep the stack walk
until a rule picks the best walk for each call. There are no API changes.

### Performance

On the traversal matrix (RTX 4060, 1M and 10M uniform float32 points in 3D and 6D):

- CCT is 1.5-2.1x faster than the stack walk on 10M points in 6D, and takes
  0.91-1.04x the time of cudaKDTree's own CCT there.
- The stack walk stays the fastest on 1M points and for k-NN on 10M points
  in 3D; the stack-free walk wins only 1M x 6D k = 16, by at most 4%.

## 0.4.0 (2026-11-22)

The searches are rebuilt on cudaKDTree. Every batched k-NN and radius query
now runs one literal port of cudaKDTree's stack-based traversal and of its
result objects, on the box tree of 0.3, with cudaKDTree's arithmetic. The
search routes, the CPU searches and the exact float64 arithmetic of the
batched searches are gone. The box tree, its build and the device functions
for user kernels are unchanged, and pickles of 0.3 still load.

### Breaking changes

| 0.3 | 0.4 | What to do |
| --- | --- | --- |
| Exact results: float64 distances, equal distances ordered by original index | cudaKDTree's arithmetic: squared distances in the coordinate type, rounded to float32 (float64 trees too), equal distances in tree order, distances reported as square roots | Nothing for most uses: results match numba-kdtree up to rounding. Code that needs float64 distances or index-ordered ties can call the device functions, which stay exact. |
| Every Minkowski norm `p`; scikit-learn metrics `manhattan`, `chebyshev` and `minkowski` with any `p` | Only `p = 2` and the Euclidean scikit-learn metrics; other values raise `ValueError` | Use the Euclidean norm. Other norms may come back once the traversal rework ends. |
| `gputree.set_config`, `get_config` and `config_context`; `gputree.cuda.explain` | Removed | Delete the calls: there is one search path, so there is nothing to configure or report. |
| Small host problems searched on the CPU, small host trees built on the CPU, small `@njit` searches run natively | Every build and search runs on the GPU; `@njit` searches call back into Python in object mode | Nothing. A small call with host input and output pays a GPU round trip of about 0.15 ms. |

### New

- `return_sorted` on `KDTree.query` and `query_parallel` (also in `@njit`
  code) and `sort` on `gputree.cuda.device_query`: k-NN rows stay sorted by
  default and can skip the sort, which is slightly faster. scikit-learn's
  `sort_results`, which was ignored, is honored.

### Performance

On an RTX 4060 with 1,048,576 uniform float32 points, queries and results on
the GPU, through the public calls on the same data:

- k-NN is 1.6-1.9x faster than 0.3 in 3D. In 6D, `k = 1` is 1.1-1.2x faster
  and `k = 16` is level.
- Radius searches are slower than the warp searches of 0.3: 1.3x in 3D and
  3.2-3.5x in 6D (for example 3.5 to 12.3 ms for 16,384 queries in 6D).
  Bringing a warp search back is the next step of the rework.
- Against cudaKDTree compiled with nvcc on its own tree, gputree takes
  0.72–0.97× its time on most cases and up to 1.11× on a few. Against
  numba-kdtree on 24 CPU threads, with NumPy input and output, builds are
  10–16× and queries 1.8–10× faster.
- The search kernels use 26 to 41 registers per thread; the thread searches
  of 0.3 used 56 to 63.

## 0.3.0 (2026-11-21)

One tree instead of two. The left-balanced heap (one point per node) and the
leaf index derived from it are replaced by a single box tree: every node
splits its widest axis at the median, keeps a tight box down to leaves of 32
to 63 points, and split planes continue below each leaf to buckets of 4 to 7
points. It is built on the GPU without a global or per-level sort, so the
CCCL radix sort and its compile time are gone. Results stay exact, and
version 1 pickles still load (the tree is rebuilt from their points).

### Breaking changes

| 0.2 | 0.3 | What to do |
| --- | --- | --- |
| Routes `"host"`, `"leaf"`, `"heap"` | Routes `"host"`, `"warp"`, `"thread"` | Rename forced routes in `set_config(route=...)` and `config_context(route=...)`; `gputree.cuda.explain` returns the new names. All routes walk the same tree. |
| `gputree.cuda.DeviceView(points, indices, axes)` | `DeviceView(points, indices, lower, upper, split_axes, split_values)` | Kernels that only pass a view from `device_view` or `tree_argument` need no change. Code that builds views itself sizes the arrays with the new `gputree.cuda.leaf_count(n)` (boxes need `2 * leaf_count(n)` columns) and `gputree.cuda.bucket_count(n)` (split arrays). |
| `build_block(points, heap, indices, axes)` | `build_block(points, view)` | Allocate a `DeviceView` for `n` points and pass it; the function returns it ready for the search functions. The block must have a multiple of 32 threads. |
| `build_block_into(points, heap, indices, axes, tags, ids)` | `build_block_into(points, view, positions, work, state)` | Scratch: `positions` (int32, shape `(2, >= n)`), `work` (int32, `>= n`), `state` (int64, `>= n // 4 + 16`). |
| `radius_next(view, point, r, node, previous, depth, p)` | `radius_next(view, point, r, node, previous, row, p)` | Nothing for loops that pass the state back unchanged: the start state is still `(0, -1, 0)`. The third value is now a row, not a depth. |
| `gputree.KDTree(data, leafsize, compact, balanced, root_bbox)`, also in `@njit` code, and the `leafsize` and `root_bbox` attributes | `gputree.KDTree(data)`; no `leafsize` or `root_bbox` attribute | Delete these arguments from constructor calls; passing them raises `TypeError`. They did nothing: every node splits its widest axis at the median, equal coordinates are always broken by original index, and `root_bbox` was only checked and reported back. Compute a bounding box with `data.min(0)` and `data.max(0)`. |
| `gputree.sklearn.KDTree(X, leaf_size=40, metric=..., **kwargs)` | `gputree.sklearn.KDTree(X, metric="minkowski", **kwargs)` | Delete `leaf_size`, which did nothing; passing it raises `TypeError`. A positional second argument is now `metric`. |
| `KDTree.idx` listed the heap order | It lists the stored order (by bucket, then index) | Only code that interpreted the internal layout is affected. `size` is still the number of points. |
| Version 1 pickles | Version 2 pickles | Old pickles still load; new ones do not load in 0.2. |
| `cuda-cccl` was a runtime dependency | Removed | Nothing; every kernel is now compiled by Numba and cached on disk. |

### Changed

- **Construction.** Each level finds every node's median with a few rounds
  of 8-bit digit histograms over integer keys and splits stably with one
  scan; subtrees of up to 4,096 points are finished by one thread block, and
  one warp splits each leaf into buckets. The CPU builder for small host
  inputs produces bit-identical arrays.
- **Searches.** k-NN ranking compares distances through their integer bit
  patterns, which order the same way but avoid slow float64 instructions.
  Dense radius batches in up to four dimensions (such as every point of the
  tree) are answered 32 queries per warp. Single-thread walks prune with boxes
  down to the leaves and with planes below, and screen every norm in the
  coordinate precision before the exact float64 distance. Large k-NN batches
  in few dimensions (for `k = 1`, from 16,384 queries in up to six dimensions)
  run one thread per query with a short stack, up to 4x faster than one warp
  per query there. The thread route also serves other norms and `k > 64`; on
  1,048,576 × 6D points with 16,384 queries, p = 1 k-NN takes 16.3 ms (445 ms
  in 0.2), `k = 100` 31.0 ms (56.9 ms) and a p = inf radius search 34.6 ms
  (448 ms).
- **Sorting radius rows** uses small Numba kernels (one warp or one block per
  row) instead of a global radix sort.
- **Performance.** Compared with 0.2 on an RTX 4060 (see
  [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md)): builds are 1.6–1.9× faster at 1,048,576 points and
  2.9x at 4,194,304 (17.8 to 9.29 ms for 1,048,576 × 3D); k-NN is 1.1-2.3x
  faster, and 1.6-2.2x for `k = 1` batches of 16,384 queries; radius batches
  are unchanged (0.99-1.08x); self-queries of every point are 1.1-2.4x faster.
  A 1,048,576 × 6D float32 tree takes about 45% less device memory. A new
  process with a warm kernel cache starts in 0.6 s instead of 3.2 s; with an
  empty cache it takes 8.2 s instead of 7.2 s, because more kernels compile.

## 0.2.0 (2026-11-20)

A rewrite of the implementation. Results stay exact, and version 1 pickles
written by 0.1 still load. The public interface changed in the ways listed
under "Breaking changes".

### Breaking changes

| 0.1 | 0.2 | What to do |
| --- | --- | --- |
| `gputree.scipy.KDTree` | Removed | Use `gputree.KDTree`. Its `query` returns `(distances, indices, counts)` of shape `(q, k)` and marks missing neighbors with `-1` (SciPy uses `n`), and `query_radius` replaces `query_ball_point`. |
| `gputree.cuda.query_device` | `gputree.cuda.device_query` | Rename the call. Arguments and results are unchanged. |
| `gputree.cuda.query_radius_csr` returning `RadiusCSR` | `gputree.cuda.device_query_radius` returning `(offsets, indices)` | Unpack the tuple. The total number of matches is `offsets[-1]`. A caller-provided `indices` buffer overflowed when `offsets[-1] > len(indices)`; it is then left untouched. |
| `gputree.cuda.RadiusCSR` | Removed | See the previous row. |
| `gputree.cuda.compile_queries`, `gputree.native` | Removed | Pass the `KDTree` itself to `@njit` functions. Compiling a C launcher and a C compiler at run time are no longer needed. |
| `gputree.device`, `gputree.block` | Removed | Import the same names from `gputree.cuda`. |
| `KDTree.idx` and `KDTree.size` reported numba-kdtree's layout | They describe gputree's own tree | `idx` is the original index of every heap node, and `size` equals the number of points. Only code that interpreted numba-kdtree's internal layout is affected. |
| `leafsize` chose the CUDA block size | `leafsize` has no effect | Nothing; it is still accepted, stored and pickled for compatibility. |
| Unsorted radius rows came in a fixed order | The order within a row is unspecified | Pass `return_sorted=True` when the order matters. Rows hold the same points either way, but the unsorted order can change with the batch size. |
| Integer and other non-float coordinates were converted to float64 | Coordinates must be float32 or float64; anything else raises `TypeError` | Convert data explicitly, e.g. `data.astype(np.float64)`. In `@njit` code, the error is a compile-time `TypingError`. |
| Queries and `root_bbox` were converted to the tree's dtype | They must already have the tree's dtype | Convert queries to the tree's dtype yourself, so precision is never lost silently. Radii may still be Python numbers or floating arrays. |
| `gputree.cuda` returned CuPy arrays | `gputree.cuda` returns Numba device arrays instead of CuPy arrays | `cupy.asarray(result)` converts without copying. Any CUDA-array-interface input (CuPy, PyTorch, Numba) is still accepted. |
| CuPy was a runtime dependency | `cuda-cccl` and `cuda-core` replace CuPy | CuPy is only needed for the tests. The CCCL radix sort compiles once per process (about 2 s) on the first GPU build (more than 1,024 points from the device or 8,192 from the host) or sorted GPU radius query; cold start grew from 4.6 s to 7.2 s and warm start from 1.2 s to 3.2 s. The default stream is the legacy default stream rather than CuPy's current stream. |
| `numba-kdtree` was a runtime dependency | It is only needed for the tests | Projects that import `numba_kdtree` themselves must list it in their own dependencies. |

### New

- GPU builds from device input are 1.3-4.3x faster than the previous release: 65,536 × 6D float32 in 1.54 ms (was 2.86 ms), 1,048,576 × 6D in 19.8 ms (26.2 ms), float64 in 28.1 ms (70.9 ms) and `balanced=True` in 25.1 ms (107.0 ms).
- `gputree.sklearn.KDTree`, with the interface of `sklearn.neighbors.KDTree`.
- `gputree.set_config`, `gputree.get_config` and `gputree.config_context`, to
  turn the CPU fallback off or force a search route.
- `gputree.cuda.nearest_k`, a k-nearest-neighbor device function, and
  `distance_upper_bound` and `p` arguments for `gputree.cuda.nearest`.
- `gputree.cuda.build_block` now builds trees of up to 1,024 points with any
  block size, and `gputree.cuda.build_block_into` builds trees of any size in
  caller-provided scratch memory.
- `gputree.cuda.explain`, which reports the search route a call would use.
- A `sort` option on `gputree.cuda.device_query_radius`.

### Changed

- **No exact-shape cliffs.** Fast searches no longer depend on exact tree
  sizes, batch sizes or `k`: the fast GPU route serves any size and any
  `k <= 64` for the Euclidean norm.
- **Zero distances.** Queries at distance zero (self-queries, radius 0) no
  longer disable pruning.
- **Small problems.** Small problems with host input and output run on the
  CPU, and small trees from host data are built on the CPU.
- **Fewer differences between paths.** Every route returns bit-identical
  distances, and `@njit` callers use the same routes as Python callers.
- **Validation.** Source coordinates on the GPU are now checked to be finite,
  and `@njit` callers get the same input validation as Python callers.
- **Performance.** k-NN is a median 2.4× faster and radius searches a median
  13.8× faster than 0.1; see [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md), including the few cases
  that got slower. Compiled kernels are cached on disk, so a new process
  starts in about a second.
  Compared with the previous release on a quiet RTX 4060, single small GPU
  calls are 1.2-2x faster, resident queries with 2,048-query batches are up to
  1.5x faster, and large-batch k-NN is within ±6%. Cold start regressed (4.6 s
  to 7.2 s, 1.2 s to 3.2 s warm) because of the CCCL radix-sort JIT.
