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

## Point 5 baseline (2026-11-22, commit `30af981`)

RTX 4060, uniform float32 data, warmed medians in ms. Every GPU column runs
cudaKDTree's stack walk: closest point for k = 1, a heap for k = 16, and
count, scan, total and fill for radius searches (about 32 matches per
query). gputree k-NN is timed as the bare kernel; the public call adds about
0.07 ms. The Numba port is `benchmarks/cukd_numba.py`; cudaKDTree is
`benchmarks/cudakdtree.cu traversal` (nvcc, its own tree).

| Case | gputree | Numba port | cudaKDTree | gputree ÷ port | gputree ÷ cudaKDTree |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1M 3D 16K k=1 / k=16 / radius | 0.081 / 0.517 / 0.749 | 0.092 / 0.425 / 0.787 | 0.097 / 0.569 / 0.733 | 0.88 / 1.22 / 0.95 | 0.83 / 0.91 / 1.02 |
| 1M 3D 262K k=1 / k=16 / radius | 0.812 / 7.61 / 9.01 | 0.768 / 6.00 / 8.68 | 0.979 / 8.10 / 8.65 | 1.06 / 1.27 / 1.04 | 0.83 / 0.94 / 1.04 |
| 1M 6D 16K k=1 / k=16 / radius | 1.09 / 5.11 / 12.1 | 1.05 / 4.99 / 12.3 | 1.39 / 6.36 / 14.4 | 1.03 / 1.02 / 0.99 | 0.78 / 0.80 / 0.84 |
| 1M 6D 262K k=1 / k=16 / radius | 11.3 / 76.9 / 146 | 10.9 / 73.3 / 147 | 15.8 / 96.3 / 193 | 1.04 / 1.05 / 1.00 | 0.71 / 0.80 / 0.76 |
| 10M 3D 16K k=1 / k=16 / radius | 0.166 / 0.820 / 1.73 | 0.148 / 0.722 / 1.75 | 0.166 / 0.924 / 2.06 | 1.12 / 1.14 / 0.99 | 1.00 / 0.89 / 0.84 |
| 10M 3D 262K k=1 / k=16 / radius | 2.62 / 16.3 / 29.8 | 2.46 / 16.2 / 29.5 | 3.10 / 18.1 / 35.7 | 1.06 / 1.01 / 1.01 | 0.85 / 0.90 / 0.83 |
| 10M 6D 16K k=1 / k=16 / radius | 2.96 / 17.2 / 37.3 | 2.73 / 17.3 / 36.0 | 3.70 / 17.6 / 43.4 | 1.09 / 1.00 / 1.04 | 0.80 / 0.98 / 0.86 |
| 10M 6D 262K k=1 / k=16 / radius | 45.6 / 315 / 651 | 43.0 / 308 / 635 | 51.3 / 295 / 706 | 1.06 / 1.02 / 1.03 | 0.89 / 1.07 / 0.92 |

Registers per thread: closest 40, k = 16 37, k > 64 44-48, count 40, fill
36-37 (3D and 6D).

Against numba-kdtree 0.6.0 on 24 CPU threads, host to host: builds 10-16x
faster, queries 1.8-10x faster (radius gains are smallest because building
the host lists of rows dominates). Radius rows are identical; k-NN index rows
are identical except near-ties in 3 and 5 of 262,144 rows, and distances
differ by at most 3e-8.

Open at k = 16 against the port (up to 1.27x in 3D): the heap keeps two
arrays and two compares instead of one packed uint64, reads `ids` for every
accepted candidate (ties by original index), grows instead of starting full,
and is sorted when the walk ends.
