# RTX 4060 results

## Public adapter replay

After separating the public APIs, the RTX 4060 matched all 14,834 radius
neighbors on the 500-point fixture. Khulud's compiled caller accepted the
ordinary tree object and matched all 27,500 retained neighbors with fallback.
Median build-plus-host-radius latency was 1.084 ms over 11 warmed calls.
The preceding 51-call measurement was 1.100 ms. Prebuilt host radius took
0.732 ms with gputree and 0.573 ms with numba-kdtree in the new replay.

## Small-tree performance review

On the same 500-point Khulud fixture, a single CUDA block now builds trees
of up to 512 points in shared memory. A compiled CPU loop assembles the
Numba typed lists returned by the host radius API. Each measurement below
is the median of 51 warmed, synchronized calls on the RTX 4060.

| Operation | Previous | Updated | Speedup |
| --- | ---: | ---: | ---: |
| Build from device points | 1.956 ms | 0.347 ms | 5.64× |
| Host radius on a prebuilt tree | 1.249 ms | 0.714 ms | 1.75× |
| Host build and radius | 3.298 ms | 1.100 ms | 3.00× |
| Host radius counts | 0.884 ms | 0.382 ms | 2.31× |

## Original implementation benchmark

The Khulud `helix_d6` fixture contains 500 float32 points in six dimensions.
The replay queries every point at radius 0.8. All 500 rows and 14,834 matches
agreed with numba-kdtree. The minimum, median, 95th percentile, and maximum
row sizes were 13, 30, 39, and 42. The unmodified Khulud `_query_neighbors`
function also agreed with the CPU implementation when run with a minimum
of 55 neighbors to exercise its k-NN fallback. It returned 27,500 matches.

Times are medians of 11 warmed wall-clock measurements on an RTX 4060
with driver 580.178.04 and CUDA 12.9. The CPU used four Numba threads.
`gputree` preserved float32 coordinates. The CuPy 14.2 KDTree baseline
used float64 and ran from the separate NumPy 2 environment.

| Operation | Latency | Queries/s | Peak CuPy allocation |
| --- | ---: | ---: | ---: |
| numba-kdtree build | 0.033 ms | | |
| CuPy KDTree build | 0.573 ms | | 0.066 MiB |
| gputree device build | 2.004 ms | | 0.037 MiB |
| numba-kdtree host 1-NN | 0.127 ms | 3.93 M | |
| CuPy KDTree device 1-NN | 0.497 ms | 1.01 M | 0.012 MiB |
| gputree device 1-NN | 0.203 ms | 2.46 M | 0.010 MiB |
| Tiled GPU brute-force 1-NN distance | 4.269 ms | 117 K | 3.422 MiB |
| numba-kdtree host radius | 0.572 ms | 874 K | |
| CuPy KDTree radius | 6.303 ms | 79 K | 3.218 MiB |
| gputree preallocated radius CSR | 0.528 ms | 948 K | 0.013 MiB |
| gputree split-plane radius CSR | 2.775 ms | 180 K | 0.009 MiB |
| Tiled GPU brute-force radius count | 4.244 ms | 118 K | 3.422 MiB |
| gputree host build and 1-NN | 2.340 ms | 214 K | 0.048 MiB |
| gputree host build and radius | 3.317 ms | 151 K | 0.162 MiB |
| gputree upload, build, and resident CSR | 2.593 ms | 193 K | 0.150 MiB |

The allocator column records peak live bytes allocated by CuPy during the
operation. CUDA context and compiler memory are outside that measurement.
Query-only rows also exclude resident inputs and caller-provided output.
The upload, build, and resident CSR row includes the point, tree, and result
allocations for one complete GPU workflow.

## Tuning decisions

- The warp-cooperative Euclidean radius kernel reduced preallocated CSR time
  from 2.775 ms to 0.528 ms on this fixture. Batched queries select it for
  trees of 128–1,024 points when at least 128 queries are supplied.
- Packed float32 keys reuse a per-build workspace and use a single GPU sort
  per level. Float64 and explicit ID tie-breaking use a CuPy lexicographic
  sort.
- Subtree bounds reduced warmed radius count from 1.744 ms to 0.563 ms
  at radius 0.8 and added 0.602 ms of build cost. At radius 8.0, all rows
  matched all points and bounds took 2.324 ms against 1.288 ms for the
  split-plane path. The Morton BVH prototype built in 1.004 ms and took
  0.945 ms for radius count at 0.8. Both remain benchmark variants.
- Sorting the query batch and restoring its order took 1.717 ms for
  radius count at 0.8, close to the 1.744 ms split-plane baseline.
- On 64 independent 128-point, six-dimensional trees, block-local direct
  scans beat collective build plus query for all four tested batch sizes.
  At 128 queries per block the times were 0.452 ms and 1.012 ms.

The replay favors keeping a tree resident across batches. For a single small
batch that starts with host data and returns host rows, the CPU query and
build remain faster on this fixture.

## Build and search review

The tree engine owns GPU buffers, stream dependencies, and pickle state.
Construction, nearest-neighbor search, and radius search now have separate
modules, following the division in SciPy's cKDTree. The Python and compiled
Numba callers use the same specialized batch kernels. The public CUDA view
still consists of heap points, original indices, and split axes.
[Construction](../src/gputree/_build.py) · [Nearest search](../src/gputree/_query.py) · [Radius search](../src/gputree/_query_ball.py)

- **SciPy and numba-kdtree.** SciPy splits along the widest dimension and
  scans points within leaves. Its nearest search maintains a queue of pending
  nodes ordered by minimum distance. Its radius search tracks minimum and
  maximum distances to reject or accept subtrees. numba-kdtree wraps a
  modified cKDTree and distributes independent queries with Numba `prange`.
  The gputree leaf experiment uses SciPy's widest-axis median topology and packs
  contiguous leaves for GPU traversal. Its build timings include CPU partitioning,
  packing, and upload.
  [SciPy build](https://raw.githubusercontent.com/scipy/scipy/v1.16.3/scipy/spatial/ckdtree/src/build.cxx) · [SciPy nearest](https://github.com/scipy/scipy/blob/v1.16.3/scipy/spatial/ckdtree/src/query.cxx) · [SciPy radius](https://raw.githubusercontent.com/scipy/scipy/v1.16.3/scipy/spatial/ckdtree/src/query_ball_point.cxx) · [numba-kdtree](https://github.com/mortacious/numba-kdtree)
- **CuPy and gputree.** Both use Wald's one-point-per-node, left-balanced
  heap with level-wise sort-and-retag construction and stack-free split-plane
  traversal for nonperiodic queries. CuPy reorders coordinates at each sort and maintains a sorted list of nearest
  matches. gputree sorts point IDs and gathers coordinates once. Its k-NN
  search retains matches in a max heap, ordered by distance and original ID.
  CuPy 14.2 radius queries reserve an int64 slot for every query–point pair,
  including count-only queries. gputree counts and scans before filling CSR
  output. The bounded gputree candidate adds tight boxes on internal nodes
  and can count an accepted subtree directly.
  [CuPy 14.2 GPU build and query source](https://raw.githubusercontent.com/cupy/cupy/v14.2.0/cupyx/scipy/spatial/_kdtree_utils.py)

### RTX 4060 rerun

The matrix covers 4,096 and 65,536 float32 points, uniform, clustered, and
anisotropic distributions, and independent batches of 32 and 2,048 queries
in 3D and 6D. Additional checks use 4,096 points in 2D and 16D, 1,048,576
uniform points with 32 queries, both construction dtypes and tie modes,
and the 500-point Khulud replay. The large cases use selected operations.
SciPy 1.16.3 and numba-kdtree 0.6.0 used four CPU workers. GPU query
measurements used resident inputs and include synchronization. CPU query
measurements used host inputs and results. Peak memory is incremental
CuPy allocator usage, which excludes host, context, and compiler memory.

At 65,536 points, the 512-point cooperative builder reduced median build
time by 40.4% across the matrix, with a range of 31.9–43.5%. The 256-point
builder reduced it by 37.6%, with a range of 33.0–40.3%. Both met the
15% build-improvement gate and the 5% build-plus-query gate in all 84
cases. At 1,048,576 uniform float32 points, the 512-point builder cut
build time from 29.67 to 23.49 ms in 3D and from 37.44 to 28.57 ms in 6D.

The bounded heap met both query-promotion gates in 24 of 84 cases at
65,536 points. Dense count queries benefitted in particular, while
3D k-NN and several sparse cases took longer. The bounded heap and contiguous leaves remain benchmark
candidates.

The selected default is the 512-point cooperative finish for 3D and 6D
trees from 4,096 through 1,048,576 points with cyclic axes (`compact=False`).
The build and 1-NN measurements at the range anchors cleared the
promotion gates in float32 and float64 with either tie mode. The
65,536-point distribution sweep also cleared the gates for the full
set of measured query operations. Smaller trees, other dimensionalities,
and global spread ordering retain their existing build selection.

For Khulud's sorted host radius replay, the baseline at `63db8f9`
took 1.439 ms to build and query. The reorganized engine took 1.459 ms
across 51 warmed calls, a 1.4% increase. All 14,834 radius matches
agreed with the CPU reference.

The 512-point builder also met both gates in all 108 cases at 4,096
points and all eight sampled cases at 1,048,576 points. A follow-up run
through the public default at 4,097 and 65,536 points found no
build-plus-query regression above 5% across 48 additional cases. The
size 4,097 exercises a partial last heap level.

The 8-, 16-, and 32-point leaf layouts met both query-promotion gates
in 62, 65, and 61 of the 108 cases at 4,096 points, respectively.
The prototype uses sorted insertion for its nearest matches and builds
its topology on the CPU. Its results include those design costs.

### Validation

The direct split-plane rerun for 65,536 six-dimensional points and
2,048 queries measured k=16 at 12.204 ms for the original revision and
12.214 ms after the refactor. At k=64 the times were 26.250 and 25.628 ms.
Keeping the bounded and split-plane variants separately compiled
preserves the fast traversal loop.

gputree matched SciPy's exact radius counts and sets and k-NN indices
throughout the completed synthetic runs. Tests also cover duplicate
positions, the original-index tie rule, alternate norms, boundary and
extreme radii, compiled callers, and version 1 pickle loading.
Compute Sanitizer reported zero memory, race, and synchronization
findings for the cooperative builder. The compiled Khulud replay
matched all 27,500 retained neighbors, including the k-NN fallback.

numba-kdtree's float32 dense radius counts differed on eight query rows
across five 65,536-point cases. The individual disagreements were one
neighbor each, and the affected point distances were within
\(2.72 \times 10^{-8}\) of the radius. The benchmark checks CuPy and
numba-kdtree k-NN using returned distances and the coordinates indexed
by their results, allowing close float32 distance ties.

### Cross-library latency and scratch memory

The following are warmed median query times in milliseconds for 65,536
uniform float32 points and 2,048 independent queries. Radius results
are unsorted. The cooperative column measures the promoted builder
with the standard split-plane query. CuPy radius cases ran in separate
processes to clear cached GPU allocations between cases.

| Workload | gputree split-plane | gputree cooperative | gputree bounded | SciPy | numba-kdtree | CuPy 14.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D k=16 | 0.982 | 0.993 | 2.549 | 1.540 | 1.256 | 4.636 |
| 6D k=16 | 13.896 | 12.817 | 13.516 | 6.851 | 5.331 | 147.562 |
| 3D sparse count | 1.627 | 1.387 | 1.835 | 1.448 | 1.251 | 7.824 |
| 6D sparse count | 22.649 | 22.737 | 15.984 | 8.662 | 7.583 | 111.079 |
| 3D medium count | 9.457 | 9.421 | 8.600 | 3.767 | 3.449 | 19.158 |
| 6D medium count | 159.963 | 159.151 | 74.415 | 25.506 | 26.999 | 453.502 |
| 3D dense count | 283.249 | 282.464 | 94.709 | 27.928 | 34.962 | — |
| 6D dense count | 1,476.969 | 1,493.668 | 816.289 | 167.446 | 228.326 | — |

At that size, sparse count used 0.031 MiB of incremental GPU memory in
gputree and 1,024.016 MiB in CuPy. Six-dimensional sparse neighbor rows
used 0.180 MiB in gputree and 1,665.018 MiB in CuPy. The 1,048,576-point
CuPy count with 2,048 queries would require 16 GiB of index scratch,
so the benchmark recorded it as memory-limited. CuPy dense lists and
counts were measured separately at 4,096 points.

Per-case build, query, build-plus-query, peak GPU allocation, and
validation records from the rerun are in `.cache/exact-review/`.

## Approved resident and compiled optimization plan

The baseline snapshot includes the full starting worktree, including its
local edits, at `.cache/approved-baseline/src`. The resident matrix contains
648 measured rows at 4,096 and 65,536 float32 points, with 3D and 6D uniform,
clustered and anisotropic distributions and independent batches of 32 and
2,048 queries. SciPy validates the GPU operations. The main numba-kdtree
0.6.0 comparison uses four CPU workers and host input and results. GPU
queries use resident input and results. Build-plus-query starts from
resident source data for GPU builders and includes first-use derived geometry.

| Iteration | Change and measured result |
| --- | --- |
| 1 | Native allocation reuse and generation-token handoff. The maximum warmed gain in the allocation-focused 128-point sweep was 14.5%. The workspace stays available for testing and the default retains per-call allocations. |
| 2 | Check a tight box only when considering a deferred far branch. Top-four bounds passed all float32 radius groups at the size and batch anchors. All-level bounds failed some 3D build-plus-query groups. |
| 3 | Exact 256-point tiled 1-NN. The 6D batches of 8 and 32 passed with finite and infinite upper bounds for both dtypes. The 65,536-point batch of one also passed for both dtypes. Several smaller one-query samples and 3D groups missed the gate. |
| 4–5 | Scalar and warp-cooperative scans at capacities 8, 16 and 32, followed by the GPU widest-axis median builder. The layout reached CPU k-NN parity in several 6D resident cases. First-use construction cost kept the layout in the harness. |
| 6–7 | Flatten heap subtrees into contiguous spatial tiles. Direct launch helped dense radius queries. A dimension-specific float64 distance loop for float32 sources reduced point-test overhead. |
| 8 | Warp register top-k on the same leaves. For 6D and 65,536 points, 32-point leaves took 2.330–4.984 ms for k=16 and 3.802–9.054 ms for k=64. |
| 9 | Compact accepted and intersecting radius tiles before the scan. This recovered most of the sparse-case cost and improved dense counts and lists. |
| 10 | A squared cutoff before evaluating the exact nearest distance. Top-four deferred boxes added little for uniform and clustered k-NN at this size. |
| 11 | Integrate the compacted radius-tile route with per-query radii, lazy geometry, caller-owned CSR buffers and overflow reporting. |
| 12 | Compare a one-sort Morton layout with the GPU median builder using the same leaf scanner. Morton construction took roughly 1.6–2.0 ms at 65,536 points. Its overlapping boxes increased 6D k-NN latency. |
| 13 | Choose the widest estimated split axis at each level. The 6D anisotropic squared-cutoff k=16 case fell from 8.45 to 2.05 ms. |
| 14 | Package squared-cutoff nearest search for the heavy shapes that passed the frozen gates. |
| 15 | Pack the existing heap’s lower subtrees and merge exact top-k candidates across a warp. In 6D uniform data, resident k=16 and k=64 took 5.236 and 9.559 ms with a cyclic-axis heap. |
| 16 | Group nearby query rows in Morton order and cull source tiles against their group boxes. Sorting and the extra bound checks failed to yield a consistent gain over the existing queue. |
| 17 | Package the packed-subtree nearest route with reusable geometry and finish counts. |
| 18 | Apply the widest-axis schedule only when the largest extent exceeds four times the smallest. The 6D build-plus-query guard passed at batches of 32 and 2,048. The 3D uniform batch of 32 showed regressions up to 9.6%. |
| 19 | Use a conservative float32 interval to decide clear radius matches and misses. Close and extreme values use the float64 distance predicate. |
| 20 | Compare axis-major coordinate packing and sweep tile heights. The row-packed height-eight layout gave the best uniform 6D dense count among the four heights. |

The layout comparison follows the scheduling distinction in JZ-Tree.
Its Morton hierarchy batches nearby query and source nodes into interaction
lists before cooperative point scans. The compacted gputree queue uses one
level derived from the existing heap and creates work per query and source
tile. The nearest experiments also retain the original-index tie rule while
using a small register working set for top-k. The paper reports throughput at
much larger input sizes on A100 hardware. [JZ-Tree paper](https://arxiv.org/html/2604.05885v1#S3)

### Resident dispatch

- Euclidean radius counts and lists use four upper heap levels in float32
  for 4,096–65,536 points and 32–2,048 queries, and in float64 for the tested
  batch of 128 over the same point range. Geometry is built on first use.
- For 65,536 float32 points and 2,048 queries, the compacted radius queue
  takes precedence. Both dimensions and both radius operations passed the
  frozen-baseline promotion gates across all nine density and distribution
  combinations. Results are exact sets and the CSR rows follow tile order.
- Euclidean resident 1-NN in 6D uses tiled search for 4,096–65,536 points
  and 8–32 queries, or one query at 65,536 points.
- At 65,536 float32 points and 2,048 queries with an infinite Euclidean
  upper bound, nearest search scans packed subtrees for 6D k=1, 16 and 64
  and for 3D k=64. The 3D k=1 and k=16 routes use the squared cutoff.
- A 6D float32 tree at that point count can choose a wider-axis schedule
  with `compact=False`. The cooperative builder selection still uses the
  same size and dimensionality rules.

Uniform float32 points, 65,536 points and 2,048 queries. Times are warmed
medians in milliseconds. The GPU radius validation is exact against SciPy.
The four-worker CPU radius baseline has occasional float32 boundary
disagreements documented above.

| Workload | Frozen gputree | Final gputree | numba-kdtree, 4 workers | numba-kdtree, 24 workers |
| --- | ---: | ---: | ---: | ---: |
| 3D k=16 | 1.105 | 0.888 | 1.263 | 0.593 |
| 3D sparse count | 1.558 | 0.652 | 1.189 | 0.576 |
| 3D medium count | 9.405 | 0.757 | 3.449 | 1.291 |
| 3D dense count | 277.705 | 2.363 | 34.952 | 9.951 |
| 3D dense lists | 536.008 | 4.495 | 44.126 | 13.003 |
| 6D k=16 | 13.880 | 5.953 | 5.428 | 1.648 |
| 6D k=64 | 25.292 | 9.483 | 12.294 | 3.472 |
| 6D sparse count | 22.636 | 1.401 | 7.579 | 2.388 |
| 6D medium count | 157.131 | 2.024 | 26.994 | 7.851 |
| 6D dense count | 1,455.584 | 7.231 | 229.461 | 64.980 |
| 6D dense lists | 2,785.395 | 15.744 | 238.255 | 67.454 |

The final production dispatch passed exact validation and both frozen
promotion gates in all 54 heavy matrix rows. The complete 24-worker rerun
covered those same 54 rows, including the medium-radius cases. gputree was
faster in 29 of 36 radius rows, including all 12 dense rows and all six
medium counts. The CPU was faster in all 18 k-NN rows. SciPy validated all
54 GPU rows. The CPU counts or lists differed from SciPy in 10 dense
radius rows due to the float32 boundary behavior documented above.

Uniform 6D dense counts were 31.7× faster than numba-kdtree with four workers
and 9.0× faster in the complete 24-worker rerun. The earlier 24-worker sweep
gave 9.2× on the same workload. Uniform 6D dense lists were 15.1× and 4.3×
faster in the four-worker and complete 24-worker comparisons, respectively.
The uniform 6D dense count took 10.085 ms including build and used 8.047 MiB
of incremental CuPy allocations for the query. Lists took 16.647 ms including
build and used 123.497 MiB including result storage.

### Construction and compiled host calls

At 1,048,576 uniform float32 points, the default heap built in 24.17 ms in 3D
and 27.97 ms in 6D with 72.29 MiB peak incremental CuPy allocation. The
32-point GPU median leaves built in 127.99 and 139.96 ms with 84.00 and
86.25 MiB. Uploading a prepacked SciPy 32-point leaf layout at 65,536 points
took 0.192 ms in 3D and 0.307 ms in 6D, separate from SciPy construction and
host packing. The compiled native workspaces cap retained driver allocations
at 32 MiB per handle. Driver allocations are separate from CuPy pool metrics.

A paired million-point spot check used uniform float32 data, batches of 32
and 2,048, k-NN at k=1, 16 and 64, and sparse radius counts and lists. Both
backends passed SciPy validation in all 20 cases. Against 24-worker
numba-kdtree, gputree won all 20 build-plus-query cases by 2.0–5.6×, with
the input already on the GPU. It won one query-only case, 3D k=1 at a batch
of 2,048. At that batch size in 6D, k=16 took 13.890 ms on the GPU and
4.317 ms on the CPU. Including build, those timings were 41.978 ms and
139.942 ms. Peak incremental CuPy allocation was 72.285 MiB. Raw timings
are in `.cache/approved-baseline/large-paired-24.csv`.

The warmed compiled Khulud replay took 4.079 ms versus 4.122 ms on the
frozen code. The ordinary sorted Python replay took 0.996 ms versus 0.985 ms.
Both agree with the CPU, including all 27,500 retained matches in the
compiled replay with its k-NN fallback. The CPU took 1.029 ms and 0.381 ms
for the respective warmed replays. Cold build-plus-query measurements were
within 5% of the frozen build for both replays.

On the same uniform 6D workload used for the resident comparison, with
65,536 float32 points and 2,048 queries, the public host APIs gave these
warmed query medians in milliseconds. Trees were already built, each call
took NumPy queries, and radius lists were returned sorted. Both gputree
paths matched SciPy in all five cases. numba-kdtree's dense count differed
by one on four rows, and its dense lists also differed at the boundary.

| Workload | gputree, Python | gputree, `njit` | numba-kdtree, `njit`, 24 workers |
| --- | ---: | ---: | ---: |
| k=16 | 6.149 | 13.818 | 1.670 |
| Medium count | 2.571 | 156.374 | 8.864 |
| Medium sorted lists | 10.348 | 283.931 | 9.176 |
| Dense count | 7.464 | 1,447.660 | 72.029 |
| Dense sorted lists | 559.346 | 3,344.186 | 103.613 |

The compiled handle binds the split-plane kernels. The Python host call
uses the shape-based GPU dispatch before transferring results to the host.
Raw timings and validation are in `.cache/approved-baseline/matched-host.csv`.
In a paired Python run on the dense-list case, `return_sorted=False` took
42.250 ms and `return_sorted=True` took 559.176 ms. Both returned the same
sets as SciPy, and the sorted rows matched SciPy in order. The paired timings
are in `.cache/approved-baseline/matched-host-sort.csv`.

The 21 end-to-end tests passed. The frozen snapshot generated version 1
pickles for both adapters, and the current version restored both and matched
the saved query results. Compute Sanitizer memcheck, racecheck and synccheck
reported zero issues on the new CUDA queries and benchmark layouts. Raw CSV
files and logs are in `.cache/approved-baseline/`.

## Architecture redesign round

The redesigned search uses the previous round's production routes as its
control. The snapshot is in `.cache/redesign-baseline/src`. Measurements use
one RTX 4060, float32 coordinates and independent source and query sets
generated with seed 22. Resident GPU queries start and finish on the device.
The numba-kdtree 0.6.0 comparison uses 24 CPU workers, with host input and
output. The full k-NN matrix uses 65,536 and 1,048,576 points, 3D and 6D,
uniform, clustered and anisotropic data, batches of 32 and 2,048, and
`k=1,16,64`. Timings are warmed, synchronized wall-clock medians. Build plus
query includes creation of the packed index. Device peaks report incremental
CuPy allocations. The diagnostic traversal counters exclude the initial
seed search. Each candidate validates distances, original IDs, and counts
against SciPy before timing.

| Iteration | Design | Finding |
| --- | --- | --- |
| 1 | JZ-Tree-inspired grouping over a reusable source tree. Group bounds prune subtrees, then a block shares each accepted source leaf across candidate queries. | Four-query groups lost to singleton traversal in all 72 shapes. The uniform 6D, 65,536-point, 2,048-query, k=16 case loaded 205,500 leaves at width four versus 129,888 singletons and took 30.040 versus 12.535 ms. |
| 2 | Wide hierarchy with one warp evaluating child bounds in parallel. A conservative float32 interval screens boxes and points before exact float64 refinement. | At fanout 16 the nine 6D cases at each source size and batch 2,048 passed both promotion gates. It beat the CPU in 14 of these 18 cases. The uniform 6D, 65,536-point k=16 case took 1.264 ms, versus 5.942 ms for the previous GPU route and 1.669 ms for the CPU. |
| 3 | Fuse seed selection and traversal. Keep the exact seed neighbors in registers and skip source leaves they already covered. | All 24 paired 6D cases improved, by a median 1.24× over the two-launch traversal. |
| 4 | Route interior heap pivots through their descendant split planes before packing leaves. | The same fused traversal improved in 21 of 24 paired 6D cases. For uniform 6D at a million sources and k=16, examined leaves fell from 128,271 to 113,584 at batch 2,048. |
| 5 | Assign disjoint source subtrees to multiple blocks per small-batch query and merge their exact partial rankings. | All three shard widths lost to the fused traversal in all 36 batch-of-32 cases. Stale per-shard cutoffs increased the scan work, and merging required an additional launch. |
| 6 | Use the same wide hierarchy for radius counts. Accept a fully enclosed subtree by its source range length and refine uncertain distances exactly. | At 65,536 uniform 6D points and batch 2,048, dense counts fell from 8.251 to 3.562 ms and incremental query allocations fell from 8.047 to 0.031 MiB. The CPU took 65.312 ms and differed from SciPy by one neighbor on four rows. Both GPU routes matched SciPy exactly. |
| 7 | Put the small-batch query, seed and exact shard merge in a single CUDA block. | With eight warps per query the median improvement over the fused warp path was 2.3% across the 36 batch-of-32 cases. Keeping the partial results in shared memory removed the extra launch. The shards still examined more source points and missed the promotion gate. |
| 8 | Store packed coordinates and bounds by axis so lanes can read consecutive coordinates. Cache the device views for both search operations. | Layout order alone gave a roughly 1% median gain in 6D. Sharing the geometry lets nearest search and counts reuse the same first-use allocation. |
| 9 | Extend the existing widest-predicted-axis schedule to the million-point 6D source. | On anisotropic data at batch 2,048 and k=64, examined leaves fell from 463,093 to 88,499 and query time fell from 7.057 to 2.136 ms. The 24-worker CPU took 5.228 ms. |
| 10 | Insert the few surviving exact candidates directly into the warp's ranked results. Use the existing warp sort and merge for dense runs. | Across the 12 paired 6D cases at batch 2,048 and k=16 or 64, this improved the same fused axis-major traversal by 1.12–1.33×, with a 1.21× median. Spatial pruning and the exact distance tests were identical. |

Raw measurements are in `.cache/tree-redesign/`. The grouped traversal
benchmarks and exact radius baselines can be run with
`benchmarks/dual_tree.py` and `benchmarks/exact.py`, respectively.

### Production benchmark

Warmed query medians in milliseconds on uniform 6D float32 data. The
24-worker CPU timing includes the ordinary host query call on an already
built tree. The GPU timing includes the ordinary resident API launch and
synchronizes before reading the timer. The k-NN and radius runs use 11
and 15 timed repeats, respectively. Radius is fixed across each batch
and is the median distance over a 32-query pilot to neighbor 8, 128, or
`sources // 10` for the sparse, medium, and dense workloads, respectively.

| Workload | Sources | Queries | Previous gputree | Wide gputree | numba-kdtree |
| --- | ---: | ---: | ---: | ---: | ---: |
| k=16 | 65,536 | 32 | 8.059 | 0.283 | 0.181 |
| k=16 | 65,536 | 2,048 | 5.919 | 0.749 | 1.750 |
| k=64 | 65,536 | 2,048 | 11.032 | 2.184 | 3.457 |
| k=16 | 1,048,576 | 2,048 | 13.917 | 1.061 | 4.365 |
| k=64 | 1,048,576 | 2,048 | 36.270 | 2.623 | 11.391 |
| Sparse radius count | 65,536 | 2,048 | 1.396 | 0.326 | 2.385 |
| Medium radius count | 65,536 | 2,048 | 2.027 | 0.731 | 7.931 |
| Dense radius count | 65,536 | 2,048 | 7.241 | 3.373 | 65.842 |

All 30 promoted k-NN cases passed the 15% query and 5% build-plus-query
gates. At batch 2,048, gputree beat the CPU in all 18 cases by 1.31–4.34×.
At batch 32, the CPU won all 12 promoted resident k-NN cases. With the
source already on the GPU, new gputree build plus query for uniform k=16
at batch 2,048 took 4.204 ms at 65,536 points and 31.049 ms at a million
points. The respective CPU build-plus-query medians were 8.298 and
145.972 ms from host source data.

All nine 6D radius counts passed both gates and matched SciPy. Medium
counts were 10.3–13.5× faster than the CPU across the three distributions,
with both backends returning the same counts. The uniform dense CPU count
differed by one neighbor on four rows. Uniform dense build plus query took
6.893 ms versus 10.126 ms previously on the GPU. Incremental warmed query
allocations were 0.031 MiB versus 8.047 MiB. Peak incremental CuPy
allocation for a million-point build plus k-NN was 72.285 MiB.

All twelve million-point sparse radius count and list regression cases
matched SciPy. The largest build-plus-query increase was 2.3%. On the
anisotropic workload with 2,048 queries, the widest-axis schedule reduced
query time by 5.5× for counts and 5.6× for lists. The warmed Khulud Python
and compiled replays moved from 1.015 to 1.021 ms and from 4.143 to
4.104 ms, respectively. Both validated, and all cold replay changes
were within 1%.

All 22 repository tests passed. The legacy version 1 pickles restored both
adapters and matched their saved results. The additional CUDA checks
covered uneven point counts, ties, missing neighbors, float32 extremes,
radius boundaries, and nondefault streams. Compute Sanitizer memcheck,
racecheck, and synccheck each reported zero issues.
