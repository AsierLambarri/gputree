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
