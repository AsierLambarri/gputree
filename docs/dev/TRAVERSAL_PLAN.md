# Traversal plan: back to basics

Branch `traversal`, 2026-11-21.

## Frozen

The tag `pre-traversal` marks the state before the rework. It is the "before"
of every benchmark, and removed code (the warp route, grouped radius, query
sorting, the CPU route) is recovered from it with
`git show pre-traversal:<file>`. The rework must not change:

- **The build.** `_build.py` and `_box_tree.py` stay untouched: same tree
  layout, same arrays, same CPU builder.
- **The public API.** `gputree.KDTree`, `gputree.sklearn.KDTree` and
  `gputree.cuda` keep their names, signatures and result formats. The
  routing functions are removed until there is more than one search path:
  `gputree.set_config`, `get_config`, `config_context` and
  `gputree.cuda.explain`. Every tree is built on the GPU, and `@njit`
  callers search through the Python tree in object mode.
- **Norms.** Like cudaKDTree, searches use the Euclidean norm only until the
  end of the rework; `p` stays in every signature, and other values raise
  `ValueError` (scikit-learn: metrics other than Euclidean). Code for other
  norms (`pow`) cost every kernel 8-17 registers, Euclidean ones included.
  The public device functions of `_traversal.py` keep every norm.
- **Results.** The searches are a literal port of cudaKDTree's stack walk
  and result objects: points are ranked by their squared distance in the
  coordinate type, rounded to float32 (float64 trees too, as cudaKDTree does
  with double points), and equal distances come in tree order. k-NN rows are
  sorted by distance unless the caller opts out. Results do not depend on the
  batch size. Exact float64 results were dropped for speed: Khulud needs raw
  speed and sorted output, which "as good as numba-kdtree or cudaKDTree"
  provides.
- **The test reference.** Results are checked against brute force
  (`tests/_support.py`) and against the public device functions of
  `_traversal.py`, which stay untouched.

## How I'd proceed, briefly

1. **Freeze what works.** Keep the box-tree build, the public API, and exact results (float64 final distances, ties broken by index). The norm split was dropped: kernels take the norm at run time.
2. **Strip the query side down to one GPU path.** Every query goes through one fused thread-per-query traversal. The warp route, the grouped radius, query sorting and the automatic CPU route come out of the code; git keeps them, and each comes back later only if it wins a measured case. The public device functions stay.
3. **Copy cudaKDTree's structure.** Write one generic walk with a pluggable result handler: closest point, k-NN heap, radius count, radius fill. Compile it per dimension, dtype, norm and handler. That leaves one module, one walk, four small handlers, and no routing.
4. **Make it lean by design, aiming for ≤ 40 registers** (full occupancy on the 4060):
   - int32 node and row numbers;
   - float32 for the walk and the screens;
   - float64 only for the final exact check of a candidate;
   - as few arrays and as little per-thread state as possible.

   We'd count registers for every kernel as we go.
5. **A small fixed benchmark against cudaKDTree:** 1M points in 3D and 6D; 16K and 262K queries; k = 1 and 16; radius. Same matrix every time, about 1–2 minutes, with timings plus register counts.
6. **Then experiment one variable at a time on that baseline:**
   - stack vs CCT vs stack-free;
   - query sorting;
   - fused vs staged;
   - a warp variant for small batches.

   Anything that wins goes in. The CPU path comes back last.

The tree itself stays as it is. It already holds everything these traversals need; at most, a traversal might ignore some of it, such as the boxes.

## Where gputree 0.3 beats cudaKDTree

From the recorded table in `benchmarks/RESULTS.md`, gputree 0.3 beats cudaKDTree's best variant **in 6D almost everywhere, and in 3D almost nowhere**. Speedup is cudaKDTree time ÷ gputree time.

### 6D (gputree faster)

| Regime | Speedup | Our route |
|---|---|---|
| Radius, 2K–16K queries, 65K and 1M points | **2.6–5.6×** | warp (+ sorted queries at 1M) |
| Self radius, 1M × 6D | **1.9×** | warp, sorted |
| k = 64, small and mid batches | **1.3–2.5×** | warp |
| k = 16, small and mid batches | **1.2–1.9×** | warp |
| Self k = 16, 1M × 6D | **1.5×** | thread |
| k = 1, 1M points, 2K queries | **1.5×** | warp |
| k = 1, 16K queries | tie at 1M, 0.77× at 65K (we lose) | thread |

### 3D (cudaKDTree faster)

- k = 1, k = 16 and radius at 2K–16K queries: cudaKDTree is **2.3–4.2× faster**. Our times here (0.14–1 ms) are close to our Python call overhead of about 0.13 ms, which cudaKDTree doesn't pay.
- k = 64: a tie at 2K queries; cudaKDTree 1.45× at 16K.
- Self-queries: cudaKDTree 1.7× (k = 16) and 1.4× (radius).

**One caveat on the radius wins:** cudaKDTree has no radius-list function. Its radius numbers come from the count and fill kernels we wrote on its generic walk, so those wins are less solid than the k-NN ones.

### The ideas behind the wins, to test one at a time on the lean baseline later

1. **Warp per query.** The 32 threads test up to 16 child boxes at once and scan a leaf 32 points at a time, and the k-NN list is spread across their registers, so there's no heap in slow memory. This produced almost every 6D win, especially large k and radius.
2. **Tight boxes on every node.** Pruning by box distance matters in 6D, where split planes alone prune poorly. cudaKDTree's CCT is a weaker form of this.
3. **Sorting queries by location** for large batches. This gave the 1M × 6D radius and self-radius wins.
4. **Grouped radius:** 32 queries share one walk and leaves are loaded into shared memory, for dense self-radius in low dimensions. It got close to cudaKDTree in 3D but didn't win.
5. **Cheap float32 check before the exact float64 distance**, which keeps exactness affordable.

So the order would be: lean thread kernel first, which should close the 3D gap. Then bring back the warp variant (idea 1) as the 6D, large-k and radius path, and add ideas 2–4 only where the benchmark shows they win.

## Point 5 baseline (2026-11-22, commit `8f62f40`)

gputree's searches are a literal port of cudaKDTree's stack walk and result
objects (see "Results" above). RTX 4060, uniform float32 data, queries and
results on the GPU, warmed medians in ms (self-queries of 10M points: one
call). Every column runs the stack walk: closest point for k = 1, a heap for
k = 16, and count, scan, total and fill for radius searches (about 32 matches
per query). gputree k = 16 is unsorted, like the others; sorting adds up to
8% on 1M points in 3D and nothing measurable elsewhere. The Numba port is
`benchmarks/cukd_numba.py`; cudaKDTree is `benchmarks/cudakdtree.cu
traversal` (nvcc, its own tree).

| Case (k = 1 / k = 16 / radius) | gputree | Numba port | cudaKDTree |
| --- | ---: | ---: | ---: |
| 1M 3D 16K | 0.079 / 0.459 / 0.822 | 0.092 / 0.426 / 0.790 | 0.097 / 0.570 / 0.738 |
| 1M 3D 262K | 0.764 / 6.68 / 8.97 | 0.772 / 6.03 / 8.71 | 0.986 / 7.51 / 8.65 |
| 1M 3D self (k = 16 / radius) | 22.6 / 35.2 | 23.1 / 34.5 | 27.3 / 34.4 |
| 1M 6D 16K | 1.04 / 4.82 / 12.3 | 1.06 / 5.00 / 12.4 | 1.39 / 6.35 / 14.3 |
| 1M 6D 262K | 11.3 / 72.7 / 151 | 11.2 / 73.3 / 147 | 15.7 / 96.3 / 194 |
| 1M 6D self (k = 16 / radius) | 276 / 578 | 278 / 576 | 360 / 752 |
| 10M 3D 16K | 0.136 / 0.708 / 1.73 | 0.148 / 0.717 / 1.78 | 0.165 / 0.928 / 2.07 |
| 10M 3D 262K | 2.46 / 16.2 / 29.7 | 2.46 / 16.2 / 29.5 | 3.11 / 18.1 / 35.7 |
| 10M 3D self (k = 16 / radius) | 594 / 1,131 | 592 / 1,118 | 658 / 1,351 |
| 10M 6D 16K | 2.73 / 17.0 / 38.1 | 2.74 / 17.3 / 36.0 | 3.70 / 17.6 / 43.4 |
| 10M 6D 262K | 43.0 / 306 / 665 | 43.0 / 308 / 635 | 51.2 / 295 / 706 |
| 10M 6D self (k = 16 / radius) | 10,787 / 24,289 | 10,786 / 22,882 | 10,429 / 26,390 |

gputree is level with the port (0.96-1.06x) except k = 16 batches on 1M
points in 3D (1.08-1.11x), where k as a run-time value and the readout loop
(counts, -1 padding, the strict bound) show; both are needed by the API.
Radius times include gputree's public call. Against cudaKDTree gputree is
0.72-0.97x in most cases and 1.02-1.11x in a few: 1M 3D radius and 10M 6D
k = 16.

Registers per thread: closest 30 (3D) / 39 (6D), k = 16 36 / 38, k = 100 40 /
41, count 38 / 40, fill 26 / 32.

Against numba-kdtree 0.6.0 on 24 CPU threads (measured at `30af981`, host to
host): builds 10-16x faster, queries 1.8-10x faster; radius rows identical,
k-NN rows identical except near-ties.

## Point 6: walks (2026-11-22, commit `dca7e3c`)

Three walks around the same result objects, literal ports of cudaKDTree's:
the stack walk (the public path), the stack-free walk (plus a tight-box test
on entry) and closest-corner tracking (CCT, starting from the root's tight
box). Same matrix, data and units as the point 5 baseline; gputree kernels
launched directly with `walk=`, k-NN unsorted; cudaKDTree from
`benchmarks/cudakdtree.cu traversal`. The fastest of the six is in bold.

| Case | gputree stack / stack-free / CCT | cudaKDTree stack / stack-free / CCT |
| --- | ---: | ---: |
| 1M 3D 16K k=1 | 0.091 / 0.163 / 0.157 | **0.087** / 0.088 / 0.107 |
| 1M 3D 16K k=16 | 0.462 / 0.645 / 0.576 | 0.514 / 0.497 / **0.447** |
| 1M 3D 16K radius | 0.741 / 1.222 / 0.834 | 0.663 / 0.697 / **0.635** |
| 1M 3D 262K k=1 | **0.848** / 1.228 / 1.464 | 0.884 / 0.881 / 1.385 |
| 1M 3D 262K k=16 | **6.687** / 7.609 / 7.817 | 7.329 / 7.086 / 7.083 |
| 1M 3D 262K radius | **8.521** / 13.9 / 9.242 | 9.147 / 11.7 / 9.352 |
| 1M 3D self k=16 | **23.0** / 28.6 / 28.3 | 28.2 / 27.6 / 26.6 |
| 1M 3D self radius | **33.4** / 54.6 / 36.0 | 35.3 / 46.3 / 37.6 |
| 1M 6D 16K k=1 | **1.038** / 2.048 / 1.357 | 1.403 / 1.557 / 1.736 |
| 1M 6D 16K k=16 | **4.835** / 7.378 / 4.960 | 6.398 / 5.700 / 6.532 |
| 1M 6D 16K radius | 12.0 / 15.3 / **9.842** | 14.6 / 14.5 / 14.9 |
| 1M 6D 262K k=1 | **10.9** / 16.1 / 19.9 | 15.9 / 13.8 / 26.1 |
| 1M 6D 262K k=16 | 73.0 / **72.7** / 80.3 | 96.8 / 80.3 / 124.5 |
| 1M 6D 262K radius | **143.5** / 150.6 / 149.0 | 198.2 / 184.8 / 232.9 |
| 1M 6D self k=16 | 276.9 / **265.6** / 298.0 | 362.0 / 305.6 / 471.9 |
| 1M 6D self radius | **563.2** / 577.1 / 577.1 | 772.0 / 696.1 / 925.9 |
| 10M 3D 16K k=1 | 0.138 / 0.260 / 0.214 | 0.167 / **0.135** / 0.178 |
| 10M 3D 16K k=16 | **0.696** / 1.007 / 0.780 | 0.929 / 0.877 / 0.783 |
| 10M 3D 16K radius | 1.654 / 2.468 / **1.514** | 2.063 / 2.028 / 1.579 |
| 10M 3D 262K k=1 | **2.459** / 2.873 / 3.379 | 3.102 / 2.529 / 3.624 |
| 10M 3D 262K k=16 | **16.3** / 20.2 / 18.1 | 18.1 / 18.6 / 17.9 |
| 10M 3D 262K radius | 29.3 / 42.4 / **25.0** | 35.7 / 37.2 / 27.6 |
| 10M 3D self k=16 | **593.3** / 732.6 / 665.1 | 660.8 / 665.3 / 657.6 |
| 10M 3D self radius | 1,105 / 1,576 / **928.5** | 1,352 / 1,376 / 1,056 |
| 10M 6D 16K k=1 | 2.727 / 4.822 / **2.319** | 3.710 / 3.735 / 2.344 |
| 10M 6D 16K k=16 | 17.0 / 21.3 / 9.156 | 17.6 / 18.6 / **8.800** |
| 10M 6D 16K radius | 37.9 / 43.9 / **17.9** | 43.5 / 44.8 / 19.2 |
| 10M 6D 262K k=1 | **42.9** / 65.6 / 51.1 | 51.3 / 47.5 / 50.7 |
| 10M 6D 262K k=16 | 306.6 / 376.5 / **207.3** | 294.9 / 317.5 / 220.4 |
| 10M 6D 262K radius | 663.4 / 770.5 / **384.8** | 706.3 / 731.7 / 400.9 |
| 10M 6D self k=16 | 10,787 / 13,626 / **7,426** | 10,435 / 11,129 / 8,150 |
| 10M 6D self radius | 24,247 / 28,971 / **14,300** | 26,405 / 26,580 / 15,138 |

Wins over the 32 cases: gputree stack 15, gputree CCT 10, cudaKDTree CCT 3,
gputree stack-free 2, cudaKDTree stack 1, cudaKDTree stack-free 1.

- gputree CCT wins large trees in 6D (10M x 6D: 1.5-2.1x faster than the
  stack walk, 0.91-1.04x of cudaKDTree's CCT) and radius on 10M x 3D.
- The stack walk wins most of 1M points in 3D and 6D and k-NN on 10M x 3D.
- The stack-free walk wins only 1M x 6D k = 16, by at most 4%.
- A first CCT that projected the query onto every child's tight box was
  slower than the stack walk everywhere (about 24 scattered reads per node
  in 6D); the literal port fixed it.

### Warp walk (2026-11-22)

A fourth walk, designed from scratch with the lessons of the first CCT: one
warp per query runs CCT in step down to the leaves (corners in registers,
the stack spread over the lanes, each split plane one broadcast read), scans
a leaf 32 consecutive points at a time, keeps the k-NN list (`k <= 32`)
sorted across the lanes and counts and writes radius matches with ballots.
Same matrix and data; at 10M points its results equal the stack walk's.

| Case | gputree stack / stack-free / CCT / warp | cudaKDTree stack / stack-free / CCT |
| --- | ---: | ---: |
| 1M 3D 16K k=1 | 0.091 / 0.163 / 0.157 / 0.197 | **0.087** / 0.088 / 0.107 |
| 1M 3D 16K k=16 | 0.462 / 0.645 / 0.576 / **0.390** | 0.514 / 0.497 / 0.447 |
| 1M 3D 16K radius | 0.741 / 1.222 / 0.834 / 0.737 | 0.663 / 0.697 / **0.635** |
| 1M 3D 262K k=1 | **0.848** / 1.228 / 1.464 / 2.826 | 0.884 / 0.881 / 1.385 |
| 1M 3D 262K k=16 | 6.687 / 7.609 / 7.817 / **5.835** | 7.329 / 7.086 / 7.083 |
| 1M 3D 262K radius | **8.521** / 13.9 / 9.242 / 8.754 | 9.147 / 11.7 / 9.352 |
| 1M 3D self k=16 | 23.0 / 28.6 / 28.3 / **20.6** | 28.2 / 27.6 / 26.6 |
| 1M 3D self radius | **33.4** / 54.6 / 36.0 / 34.7 | 35.3 / 46.3 / 37.6 |
| 1M 6D 16K k=1 | **1.038** / 2.048 / 1.357 / 1.326 | 1.403 / 1.557 / 1.736 |
| 1M 6D 16K k=16 | 4.835 / 7.378 / 4.960 / **3.146** | 6.398 / 5.700 / 6.532 |
| 1M 6D 16K radius | 12.0 / 15.3 / 9.842 / **7.617** | 14.6 / 14.5 / 14.9 |
| 1M 6D 262K k=1 | **10.9** / 16.1 / 19.9 / 20.5 | 15.9 / 13.8 / 26.1 |
| 1M 6D 262K k=16 | 73.0 / 72.7 / 80.3 / **50.1** | 96.8 / 80.3 / 124.5 |
| 1M 6D 262K radius | 143.5 / 150.6 / 149.0 / **120.3** | 198.2 / 184.8 / 232.9 |
| 1M 6D self k=16 | 276.9 / 265.6 / 298.0 / **195.1** | 362.0 / 305.6 / 471.9 |
| 1M 6D self radius | 563.2 / 577.1 / 577.1 / **483.8** | 772.0 / 696.1 / 925.9 |
| 10M 3D 16K k=1 | 0.138 / 0.260 / 0.214 / 0.206 | 0.167 / **0.135** / 0.178 |
| 10M 3D 16K k=16 | 0.696 / 1.007 / 0.780 / **0.408** | 0.929 / 0.877 / 0.783 |
| 10M 3D 16K radius | 1.654 / 2.468 / 1.514 / **0.797** | 2.063 / 2.028 / 1.579 |
| 10M 3D 262K k=1 | **2.459** / 2.873 / 3.379 / 2.983 | 3.102 / 2.529 / 3.624 |
| 10M 3D 262K k=16 | 16.3 / 20.2 / 18.1 / **6.266** | 18.1 / 18.6 / 17.9 |
| 10M 3D 262K radius | 29.3 / 42.4 / 25.0 / **11.2** | 35.7 / 37.2 / 27.6 |
| 10M 3D self k=16 | 593.3 / 732.6 / 665.1 / **237.6** | 660.8 / 665.3 / 657.6 |
| 10M 3D self radius | 1,105 / 1,576 / 928.5 / **424.0** | 1,352 / 1,376 / 1,056 |
| 10M 6D 16K k=1 | 2.727 / 4.822 / 2.319 / **1.634** | 3.710 / 3.735 / 2.344 |
| 10M 6D 16K k=16 | 17.0 / 21.3 / 9.156 / **4.008** | 17.6 / 18.6 / 8.800 |
| 10M 6D 16K radius | 37.9 / 43.9 / 17.9 / **9.929** | 43.5 / 44.8 / 19.2 |
| 10M 6D 262K k=1 | 42.9 / 65.6 / 51.1 / **25.0** | 51.3 / 47.5 / 50.7 |
| 10M 6D 262K k=16 | 306.6 / 376.5 / 207.3 / **65.9** | 294.9 / 317.5 / 220.4 |
| 10M 6D 262K radius | 663.4 / 770.5 / 384.8 / **154.3** | 706.3 / 731.7 / 400.9 |
| 10M 6D self k=16 | 10,787 / 13,626 / 7,426 / **2,412** | 10,435 / 11,129 / 8,150 |
| 10M 6D self radius | 24,247 / 28,971 / 14,300 / **5,934** | 26,405 / 26,580 / 15,138 |

Wins over the 32 cases: gputree warp 23, gputree stack 6, cudaKDTree stack,
stack-free and CCT 1 each.

- The warp walk wins every case on 10M points except `k = 1` in 3D, by
  1.4-3.1x over the next best method; k = 16 and radius on 1M points in 6D
  (1.2-1.5x); and k = 16 on 1M points in 3D (1.1-1.2x).
- The stack walk keeps `k = 1` with large batches on 1M points and 10M x 3D:
  one thread per query has less to coordinate for a single neighbor.

### Warp walk: ideas for later

The warp walk is fast enough for now; these are recorded, not planned.

Leaner (fewer registers, no local memory):

1. Drop the `far_corner` copy: the far corner differs from the current one
   in the split coordinate only, so its distance can be summed on the fly
   with that axis's term taken from the split value, in the same order and
   with the same fused multiply-adds (the bound stays safe). Saves m
   registers and a copy loop per node.
2. Select coordinates up to 8 dimensions: above 4 the query and corners are
   indexed at run time and go to local memory (48 B per thread in 6D).
   Select chains, as in 3D, keep them in registers.
3. A plane-only warp walk (cudaKDTree's stack walk in a warp): a stack entry
   is (node, plane distance), 2 registers instead of m + 1. Threads showed
   CCT wins in 6D and the plane walk in 3D; the warp could follow the same
   split, chosen at compile time by dimension.

Faster where the warp loses (`k = 1` with large batches, up to 3.3x slower
than the stack walk):

4. `k = 1` as a warp minimum: a 5-step shuffle reduction instead of the
   insert loop.
5. Teams smaller than a warp: 8 or 16 lanes per query, so one warp serves 2
   to 4 queries. With little work per query (`k = 1`, 3D) most of 32 lanes
   idle; a smaller team scans a leaf in 4 to 8 passes and keeps the GPU
   full. A compile-time team size.

Faster k-NN:

6. Fill the list in bulk: the first (home) leaf inserts up to k candidates
   one at a time (about 10 warp instructions each). A warp sort network on
   its 32 candidates and one merge would replace about 16 to 25 serial
   inserts per query (0.3 did this).
7. Prune inside leaves: late in a k-NN search the cutoff is small but whole
   leaves of 32 to 63 points are scanned; testing the corner at the leaf's
   first split could skip half a leaf at a time.

Cross-cutting, already planned: query sorting, and a single-pass radius
search (the warp could reserve output space once per leaf with one atomic
instead of walking twice).


## Walk selection (2026-11-23)

Stack, CCT and warp walks on 1K to 10M points (new runs at 1K, 10K, 100K,
2M, 4M and 8M; 1M and 10M from the tables above), 3D and 6D, `k` = 1, 4, 8,
16, 32 and radius searches with about 32 matches. CCT was the fastest once
in 102 cases (by 1%), so the choice is stack or warp. Warp time / stack
time, 262,144 queries (16,384 queries give the same picture):

| N | 3D k=1 | 3D k=4 | 3D k=8 | 3D k=16 | 3D k=32 | 3D radius | 6D k=1 | 6D k=4 | 6D k=8 | 6D k=16 | 6D k=32 | 6D radius |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1K | 4.56 | 2.39 | - | 0.90 | 0.57 | 1.49 | 1.53 | 0.99 | - | 0.88 | 0.72 | 0.87 |
| 10K | 4.40 | 2.14 | - | 0.89 | 0.59 | 1.47 | 1.85 | 1.11 | - | 0.73 | 0.58 | 0.85 |
| 100K | 4.16 | 1.94 | - | 0.87 | 0.57 | 1.13 | 1.80 | 1.11 | - | 0.67 | 0.53 | 0.74 |
| 1M | 3.33 | - | - | 0.87 | - | 1.03 | 1.87 | - | - | 0.69 | - | 0.84 |
| 2M | 2.55 | 1.33 | 1.01 | 0.77 | 0.47 | 0.78 | 1.26 | 0.62 | 0.48 | 0.39 | 0.30 | 0.49 |
| 4M | 1.93 | 0.99 | 0.77 | 0.55 | 0.33 | 0.55 | 0.94 | 0.47 | 0.37 | 0.29 | 0.22 | 0.36 |
| 8M | 1.34 | 0.70 | 0.53 | 0.38 | 0.25 | 0.38 | 0.71 | 0.37 | 0.30 | 0.23 | 0.17 | 0.28 |
| 10M | 1.21 | - | - | 0.39 | - | 0.38 | 0.58 | - | - | 0.21 | - | 0.23 |

The warp walk wins when a query has much work: more neighbors, more
dimensions, and trees whose points outgrow the 24 MB L2 (3D float32 at 2M
points). The rule of `walk="auto"` (`_stack_search.select_walk`):

1. `k = 1`: stack.
2. Heavy trees (`dimensions >= 5` or `n >= 2**21`): warp (stack for
   `k > 32`, which the warp walk does not serve).
3. Light trees: warp for `16 <= k <= 32`, stack otherwise, radius included.

`walk="warp"` with `k > 32` raises `ValueError`. Measured losses of the
rule: 6D `k = 4` with large batches on 10K-100K points (11%), and `k = 1` on
6D trees of 4M points or more (the warp walk is up to 1.7x faster there).
