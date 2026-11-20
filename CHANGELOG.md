# Changelog

## 0.2.0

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
| Unsorted radius rows came in a fixed order | The order within a row is unspecified | Pass `return_sorted=True` (or `sort=True` on the device call) when the order matters. Rows hold the same points either way, but the unsorted order can change with the batch size. |
| Integer and other non-float coordinates were converted to float64 | Coordinates must be float32 or float64; anything else raises `TypeError` | Convert data explicitly, e.g. `data.astype(np.float64)`. In `@njit` code, the error is a compile-time `TypingError`. |
| Queries and `root_bbox` were converted to the tree's dtype | They must already have the tree's dtype | Convert queries to the tree's dtype yourself, so precision is never lost silently. Radii may still be Python numbers or floating arrays. |
| `numba-kdtree` was a runtime dependency | It is only needed for the tests | Projects that import `numba_kdtree` themselves must list it in their own dependencies. |

### New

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
  13.8× faster than 0.1; see `benchmarks/RESULTS.md`, including the few cases
  that got slower. Compiled kernels are cached on disk, so a new process
  starts in about a second.
