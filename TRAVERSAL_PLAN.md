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
