# Benchmark results

## 0.13.1

NVIDIA GeForce RTX 4060 (driver 580.196.07, CUDA 13.5 runtime, 8 GiB), 24-thread
Intel Core i7-13700 (8 P-cores + 8 E-cores), Python 3.15.2, NumPy 2.5.5, Numba
0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`), `cuda-core` 1.3.1, uniform
float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`:

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (NumPy)** | **0.86** | **16.5** | **30.1** | **47.5** |
|  | **gpuKDTree (device)** | **0.75** | **14.6** | **24.9** | **40.3** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.2×) |
|  | **cpuKDTree (24T)** | **3.33** | **88.2** | **85.3** | **177 (3.7×)** |
|  | numba-kdtree (24T) | 9.97 | 199 | 385 | 595 (13×) |
|  | scipy cKDTree (24T) | 17.0 | 156 | 1,244 | 1,417 (30×) |
| 1,048,576 × 3D | **gpuKDTree (NumPy)** | **5.29** | **17.9** | **34.3** | **57.5** |
|  | **gpuKDTree (device)** | **4.20** | **15.9** | **27.9** | **48.0** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.1×) |
|  | **cpuKDTree (24T)** | **17.6** | **86.3** | **109** | **213 (3.7×)** |
|  | numba-kdtree (24T) | 131 | 362 | 684 | 1,177 (20×) |
|  | scipy cKDTree (24T) | 247 | 267 | 1,420 | 1,935 (34×) |
| 10,000,000 × 3D | **gpuKDTree (NumPy)** | **61.0** | **21.4** | **42.3** | **125** |
|  | **gpuKDTree (device)** | **50.0** | **18.5** | **35.0** | **103** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 829 (8.0×) |
|  | **cpuKDTree (24T)** | **245** | **157** | **275** | **677 (5.4×)** |
|  | numba-kdtree (24T) | 1,620 | 474 | 786 | 2,879 (23×) |
|  | scipy cKDTree (24T) | 3,896 | 469 | 1,716 | 6,081 (49×) |
| 1,048,576 × 6D | **gpuKDTree (NumPy)** | **9.03** | **98.7** | **196** | **304** |
|  | **gpuKDTree (device)** | **6.54** | **94.6** | **190** | **291** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.3×) |
|  | **cpuKDTree (24T)** | **23.3** | **553** | **550** | **1,126 (3.7×)** |
|  | numba-kdtree (24T) | 137 | 2,149 | 4,063 | 6,348 (21×) |
|  | scipy cKDTree (24T) | 288 | 2,551 | 4,371 | 7,210 (24×) |

### `cpuKDTree` speedups vs `numba-kdtree` and `scipy` (24 threads)

| Points | Build vs nk / scipy | k-NN vs nk / scipy | Radius vs nk / scipy | Total vs nk / scipy |
| --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **3.00×** / 5.12× | **2.26×** / 1.77× | **4.52×** / 14.6× | **3.36×** / 8.02× |
| 1,048,576 × 3D | **7.45×** / 14.0× | **4.19×** / 3.10× | **6.28×** / 13.0× | **5.53×** / 9.09× |
| 10,000,000 × 3D | **6.62×** / 15.9× | **3.02×** / 2.98× | **2.85×** / 6.23× | **4.25×** / 8.98× |
| 1,048,576 × 6D | **5.87×** / 12.3× | **3.88×** / 4.61× | **7.39×** / 7.95× | **5.64×** / 6.40× |

### General-dimension CPU scaling (`3D–20D`, `n = 100,000`, `k = 16`, empirical ~32–60 radius hits)

Zero hardcoded `6D` special cases — unified compile-time `d <= 8` + generic AVX2 `m >= 9` cell-batched engine with vectorized `_q_box_min_d2_block` and tiled 1-pass radius collection (`0.13.0 → 0.13.1`, 24 threads, ms):

| Workload (`q`) | `cpuKDTree` `0.13.0 → 0.13.1` (B / k-NN / Rad / **Tot**) | Gain vs `0.13.0` | vs `numba-kdtree` | vs `scipy` |
| --- | --- | ---: | ---: | ---: |
| `uniform 4D` (`20k`) | **3.65 / 3.47 / 2.94 / 10.1** | — | **2.71×** (`4.05×` rad) | — |
| `uniform 5D` (`20k`) | **3.71 / 5.69 / 6.02 / 15.4** | — | **2.73×** (`3.84×` rad) | — |
| `uniform 6D` (`50k`) | `42.9 →` **37.2** (`rad 23.2 → 16.2`) | **1.15×** (`1.43×` rad) | **3.91×** (`5.84×` rad) | **4.72×** |
| `uniform 8D` (`20k`) | `83.0 →` **69.4** (`k16 34.5 → 29.4`, `rad 44.3 → 36.0`) | **1.20×** | **2.51×** (`3.32×` rad) | **2.43×** |
| `uniform 12D` (`5k`) | `175.1 →` **155.6** (`rad 106.5 → 88.3`) | **1.13×** | **1.94×** (`2.46×` rad) | **1.78×** |
| `uniform 20D` (`2k`) | `419.1 →` **361.5** (`rad 273.0 → 222.2`) | **1.16×** | **2.25×** | **1.96×** |
| `clustered 8D` (`20k`) | `49.8 →` **35.7** (`k16 21.0 → 13.0`, `rad 24.4 → 17.4`) | **1.39×** | **5.23×** (`7.48×` rad) | **3.91×** |
| `clustered 12D` (`20k`) | `154.9 →` **54.6** (`k16 68.7 → 22.7`, `rad 81.5 → 26.3`) | **2.84×** | **7.64×** (`10.6×` rad) | **5.15×** |
| `clustered 20D` (`20k`) | `238.4 →` **79.4** (`k16 103.7 → 35.4`, `rad 129.1 → 38.4`) | **3.00×** | **8.19×** (`11.6×` rad) | **6.07×** |

Isolated `1M × 6D` (`1M` queries) peak `VmHWM` RSS across build + 16-NN + 1-pass radius: **446 MB** (`1,062 ms` isolated total; **1.61× smaller RSS** than `0.10.1`).

## 0.13.0

NVIDIA GeForce RTX 4060 (driver 580.196.07, CUDA 13.5 runtime, 8 GiB), 24-thread
Intel Core i7-13700 (8 P-cores + 8 E-cores), Python 3.15.2, NumPy 2.5.5, Numba
0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`), `cuda-core` 1.3.1, uniform
float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`
(`cudaKDTree` GPU-resident reference timings are from the same RTX 4060 host):

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (NumPy)** | **0.86** | **16.5** | **30.2** | **47.6** |
|  | **gpuKDTree (device)** | **0.75** | **14.7** | **25.1** | **40.5** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.2×) |
|  | **cpuKDTree (24T)** | **3.27** | **87.2** | **85.2** | **176 (3.7×)** |
|  | numba-kdtree (24T) | 9.80 | 203 | 428 | 641 (13×) |
|  | scipy cKDTree (24T) | 16.8 | 153 | 1,237 | 1,407 (30×) |
| 1,048,576 × 3D | **gpuKDTree (NumPy)** | **5.32** | **18.1** | **34.6** | **58.1** |
|  | **gpuKDTree (device)** | **4.19** | **15.9** | **29.0** | **49.1** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.0×) |
|  | **cpuKDTree (24T)** | **22.6** | **91.4** | **107** | **221 (3.8×)** |
|  | numba-kdtree (24T) | 134 | 279 | 530 | 944 (16×) |
|  | scipy cKDTree (24T) | 235 | 271 | 1,423 | 1,929 (33×) |
| 10,000,000 × 3D | **gpuKDTree (NumPy)** | **60.6** | **20.6** | **41.9** | **123** |
|  | **gpuKDTree (device)** | **50.3** | **18.3** | **35.0** | **104** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 829 (8.0×) |
|  | **cpuKDTree (24T)** | **240** | **148** | **268** | **657 (5.3×)** |
|  | numba-kdtree (24T) | 1,627 | 473 | 839 | 2,939 (24×) |
|  | scipy cKDTree (24T) | 3,929 | 471 | 1,588 | 5,988 (49×) |
| 1,048,576 × 6D | **gpuKDTree (NumPy)** | **9.07** | **100** | **194** | **303** |
|  | **gpuKDTree (device)** | **6.68** | **94.0** | **190** | **291** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.3×) |
|  | **cpuKDTree (24T)** | **24.0** | **722** | **964** | **1,710 (5.6×)** |
|  | numba-kdtree (24T) | 138 | 2,216 | 4,369 | 6,724 (22×) |
|  | scipy cKDTree (24T) | 289 | 2,634 | 4,468 | 7,390 (24×) |

### `cpuKDTree` speedups vs `numba-kdtree` and `scipy` (24 threads)

| Points | Build vs nk / scipy | k-NN vs nk / scipy | Radius vs nk / scipy | Total vs nk / scipy |
| --- | --- | --- | --- | --- |
| 100,000 × 3D | **3.00×** / 5.14× | **2.33×** / 1.75× | **5.02×** / 14.5× | **3.65×** / 8.01× |
| 1,048,576 × 3D | **5.95×** / 10.4× | **3.06×** / 2.96× | **4.95×** / 13.3× | **4.27×** / 8.72× |
| 10,000,000 × 3D | **6.77×** / 16.3× | **3.19×** / 3.18× | **3.13×** / 5.92× | **4.47×** / 9.12× |
| 1,048,576 × 6D | **5.76×** / 12.0× | **3.07×** / 3.65× | **4.53×** / 4.63× | **3.93×** / 4.32× |

### Startup, compile times, compile RSS & warm/multi-call RSS (`0.11.0 → 0.12.0 → 0.13.0`)

Measured in isolated subprocesses with a clean temporary `NUMBA_CACHE_DIR`:

| Metric | `0.11.0` | `0.12.0` | `0.13.0` | Gain vs `0.12.0` (vs `0.11.0`) |
| --- | ---: | ---: | ---: | --- |
| `import gputree` (warm) | 107 ms | 107 ms | **1.84 ms** | **58× faster** (`27.6 MB` HWM; zero `numba`/`llvmlite`) |
| `gpuKDTree` cold build / total | 22.34 / 28.54 s | 7.17 / 12.23 s | **7.34 / 11.15 s** | **1.10× total** (2.56× vs `0.11.0`) |
| `gpuKDTree` cold compile RSS (`VmHWM`) | 1,702 MB | 630 MB | **582 MB** | **-48 MB** (**2.92× smaller** vs `0.11.0`) |
| `gpuKDTree` warm start (`import` + build + k-NN + radius) | 0.542 s | 0.414 s | **0.351 s** | **1.18× faster** (1.54× vs `0.11.0`) |
| `gpuKDTree` warm plain-Python RSS (`gpu_dev` 1M / `gpu` 500k×150) | 413 / 692 MB | 371 / 642 MB | **295 / 588 MB** | **-76 / -54 MB** (-118 / -104 MB vs `0.11.0`) |
| `gpuKDTree` multi-call pinned RSS (`VmHWM`) | 917 MB | 669 MB | **618 MB** | **-51 MB** (**-299 MB** vs `0.11.0`) |
| `@njit` end-to-end cold compile / RSS | 44.44 s / 611 MB | 15.68 s / 379 MB | **13.0 s / 364 MB** | **1.21× faster / -15 MB** (3.42× vs `0.11.0`) |
| `@njit` end-to-end warm compile (`compile+call` / `total`) | 7.51 s | 3.30 s | **0.74 s / 0.84 s** | **3.93× faster** (**8.9× vs `0.11.0`**) |

### Isolated speed, peak RSS (`VmHWM`) and peak GPU pool VRAM (`0.12.0 → 0.13.0`)

Each case measured in a fresh isolated subprocess (`VmHWM` for host RSS,
`CU_MEMPOOL_ATTR_USED_MEM_HIGH` for GPU pool peak VRAM):

| Case | `0.12.0` ms | `0.13.0` ms | `0.12.0` HWM / VRAM | `0.13.0` HWM / VRAM | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `cpu:build:1M×3D` | 18.87 | **17.77** | 207.4 MB RSS | **198.3 MB RSS** | 256-bin pivots + row-major bbox |
| `cpu:build:1M×6D` | 23.94 | 24.60 | 242.8 MB RSS | **224.0 MB RSS** | -19 MB RSS |
| `cpu:build:5M×3D` | 103.64 | **94.29** | 374.1 MB RSS | **313.5 MB RSS** | **1.10× faster**, -61 MB RSS |
| `cpu:knn:1M×3D k=1` | 24.36 | **23.48** | 223.0 MB RSS | 224.6 MB RSS | Lock-free work-stealing |
| `cpu:knn:1M×3D k=16` | 92.88 | **86.81** | 338.0 MB RSS | 344.9 MB RSS | **1.07× faster** |
| `cpu:radius:500k×3D hits=150 dist` | 355.40 | **192.26** | 470 MB RSS | 471.1 MB RSS | **1.85× faster** (packed bucket sort; up to **4.56×** diverse) |
| `gpu:build:1M×3D` | 4.49 | 5.32 | 371 RSS / 36.3 VRAM | **306 RSS** / 39.7 VRAM | **-65 MB RSS** (zero Numba) |
| `gpu:build:5M×3D` | 29.07 | **29.04** | 462 RSS / 187 VRAM | **352 RSS** / 187 VRAM | **-110 MB RSS** |
| `gpu:knn:1M×3D k=16` | 16.68 | 17.80 | 499 RSS / 36.3 VRAM | **450 RSS** / 39.7 VRAM | **-49 MB RSS** |
| `gpu:knn:1M×6D k=16` | 89.26 | 99.45 | 522 RSS / 60.0 VRAM | **475 RSS** / 65.3 VRAM | **-47 MB RSS** |
| `gpu:radius:500k×3D hits=150 index` | 35.22 | 35.26 | 642 RSS / 57.5 VRAM | **588 RSS** / 57.6 VRAM | **-54 MB RSS** |
| `gpu:radius:500k×3D hits=150 dist+d2` | 110.31 | **73.73** | 921 RSS / 576 res | **869 RSS / 320 res** | **1.50× faster**, **1.80× lower VRAM reserved** (`StagingRing`) |
| `gpu_dev:build:1M×3D` | 3.51 | 4.22 | 371 RSS / 36.3 VRAM | **295 RSS** / 39.7 VRAM | **-76 MB RSS** |
| `gpu_dev:knn:1M×3D k=16` | 14.76 | 15.94 | 372 RSS / 143 VRAM | **295 RSS** / 151.5 VRAM | **-77 MB RSS** |
| `gpu_dev:radius:500k×3D hits=150 none` | 20.01 | **20.00** | 354 RSS / 289 VRAM | **295 RSS** / 289 VRAM | **-59 MB RSS** |
| `gpu_dev:radius:500k×3D hits=150 index` | 25.45 | **25.45** | 354 RSS / 291 VRAM | **295 RSS** / 291 VRAM | **-59 MB RSS** |
| `gpu_dev:radius:500k×3D hits=150 dist+d2` | 31.2 | **29.32** | 441 RSS / 1,115 VRAM | **295 RSS / 565.5 VRAM** | **1.97× lower peak VRAM** (`sort_pairs` in-place) |

### Additional `0.13.0` highlights (diverse datasets, single-thread CPU, `sklearn`, small batches)

- **12 diverse datasets** (`hdbscan` multi-density, `sklearn` moons/swiss-roll/blobs40/s-curve/classification-6D/blobs16-8D, anisotropic filaments, heavy-tailed Student-t, quantized ties, OOD shifted queries, dense blobs):
  - GPU `walk="auto"` local upper-tree box density brought `query_length` walk-selection gaps within **`[-1.7%, +1.0%]`** of oracle best across all 12 datasets (eliminating `+281.7%` on `blobs40` and `+53.5%` on dense blobs; up to **3.9× faster**).
  - GPU giant-row tiled bitonic merge cut `shifted_ood` (`max_hits = 29,367`) `dev_rad_dist_retd` from **48.6 → 24.5 ms** (**1.98× faster**) at half the VRAM.
  - CPU distance-sorted radius improved **1.5×–4.56×** across diverse datasets (`blobs40` `1,010.5 → 221.5 ms`, `hdbscan` `23.8 → 5.5 ms`, `classification_6d` `856.5 → 237.0 ms`), and OOD cell-pile-up guards accelerated `shifted_ood` CPU `k = 16` **5.79×** (`363.9 → 62.9 ms`) and `query_length` **10.9×** (`108.8 → 10.0 ms`).
- **Single-threaded (`T = 1`) `cpuKDTree` (`1M × 3D`, pinned P-core):** `query_length` **1,189 → 479 ms** (**2.48×**), `k = 16` **1,723 → 1,103 ms** (**1.56×**), `radius` **1,601 → 1,262 ms** (**1.27×**).
- **`gputree.sklearn` `query_radius` (`100k × 3D`, cached NumPy C-API object views):** GPU `18.5 / 34.6 → 9.9 / 17.8 ms` (**1.86×–1.94×**), CPU `28.0 / 44.2 → 18.7 / 26.7 ms` (**1.50×–1.66×**; up to **3.22×** on diverse datasets).
- **Small batches (`q = 1`):** GPU device k-NN **36–39 µs**, NumPy k-NN **67–76 µs**, NumPy radius **109 µs**; CPU `q = 63` cliff eliminated (`k = 16` **56.5 → 23.8 µs**, **2.37×**; `radius` **115.1 → 45.2 µs**, **2.55×**) with `nogil=True` serial kernels (**6.5×** lower GIL occupancy at `q = 16`).

## 0.12.0

NVIDIA GeForce RTX 4060 (driver 580.178.04, CUDA 13.5 runtime, 8 GiB), 24-thread
CPU, Python 3.15.2, NumPy 2.5.5, Numba 0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`),
`cuda-core` 1.3.1, uniform float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`
(`cudaKDTree` GPU-resident reference timings are from the same RTX 4060 host):

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (NumPy)** | **0.90** | **16.6** | **28.8** | **46.3** |
|  | **gpuKDTree (device)** | **0.80** | **14.6** | **22.9** | **38.4** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.2×) |
|  | **cpuKDTree (24T)** | **3.37** | **93.6** | **86.9** | **184 (4.0×)** |
|  | numba-kdtree (24T) | 9.76 | 203 | 382 | 595 (13×) |
|  | scipy cKDTree (24T) | 17.0 | 155 | 1,233 | 1,405 (30×) |
| 1,048,576 × 3D | **gpuKDTree (NumPy)** | **5.31** | **17.9** | **33.9** | **57.2** |
|  | **gpuKDTree (device)** | **4.25** | **15.9** | **27.0** | **47.2** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.1×) |
|  | **cpuKDTree (24T)** | **20.1** | **94.7** | **115** | **230 (4.0×)** |
|  | numba-kdtree (24T) | 130 | 278 | 583 | 991 (17×) |
|  | scipy cKDTree (24T) | 239 | 273 | 1,404 | 1,915 (34×) |
| 10,000,000 × 3D | **gpuKDTree (NumPy)** | **61.2** | **21.2** | **41.4** | **124** |
|  | **gpuKDTree (device)** | **49.7** | **18.4** | **35.0** | **103** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 829 (8.0×) |
|  | **cpuKDTree (24T)** | **275** | **150** | **278** | **703 (5.7×)** |
|  | numba-kdtree (24T) | 1,620 | 472 | 804 | 2,897 (23×) |
|  | scipy cKDTree (24T) | 3,906 | 471 | 1,696 | 6,073 (49×) |
| 1,048,576 × 6D | **gpuKDTree (NumPy)** | **9.07** | **99.6** | **196** | **304** |
|  | **gpuKDTree (device)** | **6.54** | **94.6** | **190** | **291** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.3×) |
|  | **cpuKDTree (24T)** | **27.2** | **740** | **997** | **1,765 (5.8×)** |
|  | numba-kdtree (24T) | 129 | 2,163 | 4,031 | 6,323 (21×) |
|  | scipy cKDTree (24T) | 288 | 2,581 | 4,416 | 7,284 (24×) |

### `cpuKDTree` speedups vs `numba-kdtree` and `scipy` (24 threads)

| Points | Build vs nk / scipy | k-NN vs nk / scipy | Radius vs nk / scipy | Total vs nk / scipy |
| --- | --- | --- | --- | --- |
| 100,000 × 3D | **2.89×** / 5.05× | **2.17×** / 1.65× | **4.40×** / 14.2× | **3.24×** / 7.64× |
| 1,048,576 × 3D | **6.46×** / 11.9× | **2.94×** / 2.88× | **5.07×** / 12.2× | **4.31×** / 8.34× |
| 10,000,000 × 3D | **5.88×** / 14.2× | **3.15×** / 3.14× | **2.90×** / 6.11× | **4.12×** / 8.64× |
| 1,048,576 × 6D | **4.73×** / 10.6× | **2.92×** / 3.49× | **4.04×** / 4.43× | **3.58×** / 4.13× |

### Compile times, compile peak RSS & warm/multi-call GPU RSS (`0.10.1 → 0.11.0 → 0.12.0`)

Measured in isolated subprocesses with a clean temporary `NUMBA_CACHE_DIR`:

| Metric | `0.10.1` | `0.11.0` | `0.12.0` | Speedup / Reduction vs `0.11.0` (vs `0.10.1`) |
| --- | ---: | ---: | ---: | --- |
| `gpuKDTree` cold build | — | 22.34 s | **7.17 s** | **3.12× faster** |
| `gpuKDTree` cold total | 28.60 s | 28.54 s | **12.23 s** | **2.33× faster** (2.34×) |
| `gpuKDTree` cold compile RSS (`VmHWM`) | — | 1,702 MB | **630 MB** | **2.70× smaller (-1.07 GB)** |
| `gpuKDTree` warm start (load + build + k-NN + radius) | 0.544 s | 0.542 s | **0.414 s** | **1.31× faster** (warm build **1.82×**) |
| `gpuKDTree` warm host RSS (`gpu_dev` 1M×3D / `gpu` 500k×150) | 413 / 692 MB | 413 / 692 MB | **371 / 642 MB** | **-42 to -51 MB** across all 14 GPU cases |
| `gpuKDTree` multi-call pinned RSS (`k-NN 1M` → `rad 500k` → `rad 1M`) | 910 MB live (917 HWM) | 910 MB live (917 HWM) | **502 MB live (669 HWM)** | **-408 MB live / -248 MB HWM** |
| `cpuKDTree` cold build / total | — / 23.81 s | 14.12 / 18.45 s | **11.17 / 15.47 s** | **1.26× / 1.19×** (1.54× vs `0.10.1`) |
| `cpuKDTree` warm start | 0.596 s | 0.307 s | **0.310 s** | parity (1.92× vs `0.10.1`) |
| `@njit` end-to-end cold compile | 68.51 s | 44.44 s | **15.68 s** | **2.83× faster** (4.37× vs `0.10.1`) |
| `@njit` cold compile RSS (`VmHWM`) | — | 611 MB | **379 MB** | **1.61× smaller (-232 MB)** |
| `@njit` end-to-end warm compile | 12.80 s | 7.51 s | **3.30 s** | **2.28× faster** (3.88× vs `0.10.1`) |

### `0.10.1` vs `0.12.0`: speed, peak RSS (`VmHWM`) and peak GPU pool VRAM

Each case measured in a fresh isolated subprocess (`VmHWM` for host RSS,
`CU_MEMPOOL_ATTR_USED_MEM_HIGH` for GPU VRAM pool high-water mark):

| Case | `0.10.1` ms | `0.12.0` ms | Speedup | `0.10.1` HWM / VRAM | `0.12.0` HWM / VRAM | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu:build:1M×3D` | 25.41 | 18.87 | **1.35×** | 376.2 MB RSS | 207.4 MB RSS | **1.81×** |
| `cpu:build:1M×6D` | 33.99 | 23.94 | **1.42×** | 427.5 MB RSS | 242.8 MB RSS | **1.76×** |
| `cpu:build:5M×3D` | 146.09 | 103.64 | **1.41×** | 635.8 MB RSS | 374.1 MB RSS | **1.70×** |
| `cpu:knn:1M×3D k=1` | 29.84 | 24.36 | **1.23×** | 374.9 MB RSS | 223.0 MB RSS | **1.68×** |
| `cpu:knn:1M×3D k=16` | 117.56 | 92.88 | **1.27×** | 489.4 MB RSS | 338.0 MB RSS | **1.45×** |
| `cpu:knn:1M×6D k=16` | 767.32 | 513.13 | **1.50×** | 531.1 MB RSS | 373.2 MB RSS | **1.42×** |
| `cpu:count:1M×3D hits=32` | 104.52 | 35.54 | **2.94×** | 367.1 MB RSS | 215.0 MB RSS | **1.71×** |
| `cpu:radius:1M×3D hits=32 none` | 123.26 | 109.93 | **1.12×** | 654.1 MB RSS | 348.4 MB RSS | **1.88×** |
| `cpu:radius:1M×3D hits=32 index` | 156.06 | 136.40 | **1.14×** | 653.5 MB RSS | 349.2 MB RSS | **1.87×** |
| `cpu:radius:1M×3D hits=32 dist+d2` | 289.57 | 156.33 | **1.85×** | 617.1 MB RSS | 468.2 MB RSS | **1.32×** |
| `cpu:radius:500k×3D hits=150 self` | 305.02 | 103.46 | **2.95×** | 617.4 MB RSS | 469.4 MB RSS | **1.32×** |
| `cpu:radius:1M×6D hits=32 none` | 998.99 | 886.69 | **1.13×** | 719.5 MB RSS | 360.8 MB RSS | **1.99×** |
| `gpu:build:1M×3D` | 4.67 | 4.49 | **1.04×** | 413 RSS / 55.2 VRAM | 371 RSS / 36.3 VRAM | **1.11× / 1.52×** |
| `gpu:build:5M×3D` | 30.52 | 29.07 | **1.05×** | 505 RSS / 281 VRAM | 462 RSS / 187 VRAM | **1.09× / 1.50×** |
| `gpu:knn:1M×3D k=16` | 16.92 | 16.68 | **1.01×** | 545 RSS / 154 VRAM | 499 RSS / 36.3 VRAM | **1.09× / 4.25×** |
| `gpu:knn:1M×6D k=16` | 91.15 | 89.26 | **1.02×** | 568 RSS / 178 VRAM | 522 RSS / 60.0 VRAM | **1.09× / 2.97×** |
| `gpu:radius:1M×3D hits=32 none` | 30.73 | 29.10 | **1.06×** | 548 RSS / 159 VRAM | 505 RSS / 51.0 VRAM | **1.09× / 3.12×** |
| `gpu:radius:1M×3D hits=32 index` | 34.77 | 30.96 | **1.12×** | 549 RSS / 402 VRAM | 505 RSS / 51.5 VRAM | **1.09× / 7.80×** |
| `gpu:radius:500k×3D hits=150 none` | 46.22 | 34.30 | **1.35×** | 692 RSS / 295 VRAM | 642 RSS / 57.3 VRAM | **1.08× / 5.14×** |
| `gpu:radius:500k×3D hits=150 index` | 54.78 | 35.22 | **1.56×** | 692 RSS / 846 VRAM | 642 RSS / 57.5 VRAM | **1.08× / 14.7×** |
| `gpu_dev:build:1M×3D` | 3.67 | 3.51 | **1.04×** | 413 RSS / 43.7 VRAM | 371 RSS / 36.3 VRAM | **1.11× / 1.20×** |
| `gpu_dev:knn:1M×3D k=16` | 15.17 | 14.76 | **1.03×** | 413 RSS / 143 VRAM | 372 RSS / 143 VRAM | **1.11× / 1.00×** |
| `gpu_dev:radius:1M×3D hits=32 none` | 28.56 | 24.41 | **1.17×** | 414 RSS / 148 VRAM | 371 RSS / 148 VRAM | **1.11× / 1.00×** |
| `gpu_dev:radius:1M×3D hits=32 index` | 30.90 | 25.96 | **1.19×** | 415 RSS / 391 VRAM | 372 RSS / 152 VRAM | **1.12× / 2.57×** |
| `gpu_dev:radius:500k×3D hits=150 none` | 42.80 | 20.01 | **2.14×** | 397 RSS / 289 VRAM | 354 RSS / 289 VRAM | **1.12× / 1.00×** |
| `gpu_dev:radius:500k×3D hits=150 index` | 52.12 | 25.45 | **2.05×** | 397 RSS / 840 VRAM | 354 RSS / 291 VRAM | **1.12× / 2.89×** |

## 0.11.0

NVIDIA GeForce RTX 4060 (driver 580.178.04, CUDA 13.5 runtime, 8 GiB), 24-thread
CPU, Python 3.15.2, NumPy 2.5.5, Numba 0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`),
`cuda-core` 1.3.1, uniform float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`
(`cudaKDTree` GPU-resident reference timings are from the same RTX 4060 host):

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (NumPy)** | **0.89** | **16.6** | **28.9** | **46.3** |
|  | **gpuKDTree (device)** | **0.79** | **14.6** | **23.0** | **38.4** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.2×) |
|  | **cpuKDTree (24T)** | **3.35** | **95.3** | **93.3** | **192 (4.1×)** |
|  | numba-kdtree (24T) | 9.81 | 199 | 384 | 593 (13×) |
|  | scipy cKDTree (24T) | 17.0 | 155 | 1,201 | 1,374 (30×) |
| 1,048,576 × 3D | **gpuKDTree (NumPy)** | **5.30** | **17.8** | **33.0** | **56.1** |
|  | **gpuKDTree (device)** | **4.16** | **15.9** | **27.9** | **48.0** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.1×) |
|  | **cpuKDTree (24T)** | **20.2** | **93.4** | **116** | **230 (4.1×)** |
|  | numba-kdtree (24T) | 130 | 334 | 578 | 1,042 (19×) |
|  | scipy cKDTree (24T) | 238 | 261 | 1,441 | 1,940 (35×) |
| 10,000,000 × 3D | **gpuKDTree (NumPy)** | **60.9** | **21.1** | **41.1** | **123** |
|  | **gpuKDTree (device)** | **50.1** | **18.2** | **35.6** | **104** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 830 (8.0×) |
|  | **cpuKDTree (24T)** | **279** | **151** | **275** | **705 (5.7×)** |
|  | numba-kdtree (24T) | 1,617 | 473 | 827 | 2,917 (24×) |
|  | scipy cKDTree (24T) | 3,905 | 469 | 1,725 | 6,099 (50×) |
| 1,048,576 × 6D | **gpuKDTree (NumPy)** | **9.03** | **99.4** | **197** | **306** |
|  | **gpuKDTree (device)** | **6.53** | **94.9** | **190** | **292** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.3×) |
|  | **cpuKDTree (24T)** | **27.2** | **734** | **986** | **1,746 (5.7×)** |
|  | numba-kdtree (24T) | 129 | 2,172 | 4,049 | 6,350 (21×) |
|  | scipy cKDTree (24T) | 288 | 2,605 | 4,442 | 7,335 (24×) |

### `cpuKDTree` speedups vs `numba-kdtree` and `scipy` (24 threads)

| Points | Build vs nk / scipy | k-NN vs nk / scipy | Radius vs nk / scipy | Total vs nk / scipy |
| --- | --- | --- | --- | --- |
| 100,000 × 3D | **2.93×** / 5.07× | **2.09×** / 1.63× | **4.11×** / 12.9× | **3.09×** / 7.15× |
| 1,048,576 × 3D | **6.45×** / 11.8× | **3.58×** / 2.80× | **4.96×** / 12.4× | **4.53×** / 8.43× |
| 10,000,000 × 3D | **5.79×** / 14.0× | **3.14×** / 3.11× | **3.01×** / 6.27× | **4.14×** / 8.65× |
| 1,048,576 × 6D | **4.74×** / 10.6× | **2.96×** / 3.55× | **4.11×** / 4.51× | **3.64×** / 4.20× |

### `0.10.1` vs `0.11.0`: speed, peak RSS (`VmHWM`) and peak GPU pool VRAM

Each case measured in a fresh isolated subprocess (`VmHWM` for CPU RSS,
`CU_MEMPOOL_ATTR_USED_MEM_HIGH` for GPU VRAM pool high-water mark):

| Case | `0.10.1` ms | `0.11.0` ms | Speedup | `0.10.1` Mem | `0.11.0` Mem | Mem Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cpu:build:1M×3D` | 25.41 | 18.32 | **1.39×** | 376.2 MB RSS | 207.9 MB RSS | **1.81×** |
| `cpu:build:1M×6D` | 33.99 | 24.57 | **1.38×** | 427.5 MB RSS | 243.2 MB RSS | **1.76×** |
| `cpu:build:5M×3D` | 146.09 | 106.20 | **1.38×** | 635.8 MB RSS | 374.3 MB RSS | **1.70×** |
| `cpu:knn:1M×3D k=1` | 29.84 | 24.03 | **1.24×** | 374.9 MB RSS | 223.3 MB RSS | **1.68×** |
| `cpu:knn:1M×3D k=16` | 117.56 | 94.20 | **1.25×** | 489.4 MB RSS | 338.4 MB RSS | **1.45×** |
| `cpu:knn:1M×6D k=16` | 767.32 | 503.31 | **1.52×** | 531.1 MB RSS | 374.3 MB RSS | **1.42×** |
| `cpu:count:1M×3D hits=32` | 104.52 | 35.90 | **2.91×** | 367.1 MB RSS | 215.4 MB RSS | **1.70×** |
| `cpu:radius:1M×3D hits=32 none` | 123.26 | 106.38 | **1.16×** | 654.1 MB RSS | 348.9 MB RSS | **1.87×** |
| `cpu:radius:1M×3D hits=32 index` | 156.06 | 137.55 | **1.13×** | 653.5 MB RSS | 349.0 MB RSS | **1.87×** |
| `cpu:radius:1M×3D hits=32 dist+d2` | 289.57 | 155.05 | **1.87×** | 617.1 MB RSS | 468.6 MB RSS | **1.32×** |
| `cpu:radius:500k×3D hits=150 self` | 305.02 | 104.60 | **2.92×** | 617.4 MB RSS | 470.1 MB RSS | **1.31×** |
| `cpu:radius:1M×6D hits=32 none` | 998.99 | 897.47 | **1.11×** | 719.5 MB RSS | 361.1 MB RSS | **1.99×** |
| `gpu:build:1M×3D` | 4.67 | 4.48 | **1.04×** | 55.2 MB VRAM | 36.3 MB VRAM | **1.52×** |
| `gpu:build:5M×3D` | 30.52 | 28.95 | **1.05×** | 281.0 MB VRAM | 187.2 MB VRAM | **1.50×** |
| `gpu:knn:1M×3D k=16` | 16.92 | 16.52 | **1.02×** | 154.3 MB VRAM | 36.3 MB VRAM | **4.25×** |
| `gpu:knn:1M×6D k=16` | 91.15 | 91.19 | 1.00× | 178.0 MB VRAM | 60.0 MB VRAM | **2.97×** |
| `gpu:radius:1M×3D hits=32 none` | 30.73 | 29.02 | **1.06×** | 159.3 MB VRAM | 51.0 MB VRAM | **3.12×** |
| `gpu:radius:1M×3D hits=32 index` | 34.77 | 30.84 | **1.13×** | 401.5 MB VRAM | 51.5 MB VRAM | **7.80×** |
| `gpu:radius:500k×3D hits=150 none` | 46.22 | 33.74 | **1.37×** | 294.6 MB VRAM | 57.3 MB VRAM | **5.14×** |
| `gpu:radius:500k×3D hits=150 index` | 54.78 | 34.65 | **1.58×** | 845.9 MB VRAM | 57.5 MB VRAM | **14.7×** |
| `gpu_dev:build:1M×3D` | 3.67 | 3.51 | **1.05×** | 43.7 MB VRAM | 36.3 MB VRAM | **1.20×** |
| `gpu_dev:knn:1M×3D k=16` | 15.17 | 14.76 | **1.03×** | 142.9 MB VRAM | 142.9 MB VRAM | 1.00× |
| `gpu_dev:radius:1M×3D hits=32 none` | 28.56 | 24.41 | **1.17×** | 147.9 MB VRAM | 147.9 MB VRAM | 1.00× |
| `gpu_dev:radius:1M×3D hits=32 index` | 30.90 | 25.98 | **1.19×** | 390.6 MB VRAM | 151.7 MB VRAM | **2.57×** |
| `gpu_dev:radius:500k×3D hits=150 none` | 42.80 | 20.01 | **2.14×** | 289.1 MB VRAM | 289.1 MB VRAM | 1.00× |
| `gpu_dev:radius:500k×3D hits=150 index` | 52.12 | 25.45 | **2.05×** | 840.3 MB VRAM | 290.9 MB VRAM | **2.89×** |

### Startup and compile times (`0.10.1` vs `0.11.0`, clean `NUMBA_CACHE_DIR`)

| Metric | `0.10.1` | `0.11.0` | Speedup |
| --- | ---: | ---: | ---: |
| `import gputree` (warm) | 0.395 s | 0.107 s | **3.69×** |
| `cpuKDTree` cold (import + build + k-NN + radius) | 23.81 s | 18.45 s | **1.29×** |
| `cpuKDTree` warm (import + build + k-NN + radius) | 0.596 s | 0.307 s | **1.94×** |
| `@njit` end-to-end cold | 68.51 s | 44.44 s | **1.54×** |
| `@njit` end-to-end warm | 12.80 s | 7.51 s | **1.70×** |
| `gpuKDTree` cold / warm | 28.60 s / 0.544 s | 28.54 s / 0.542 s | 1.00× |

## 0.10.0

NVIDIA GeForce RTX 4060 (driver 580.178.04, CUDA 13.5 runtime, 8 GiB), 24-thread
CPU, Python 3.15.2, NumPy 2.5.5, Numba 0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`),
`cuda-core` 1.3.1, uniform float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`
(`cudaKDTree` GPU-resident reference timings are from the same RTX 4060 host):

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gpuKDTree (NumPy)** | **0.89** | **16.9** | **30.2** | **48.0** |
|  | **gpuKDTree (device)** | **0.73** | **13.0** | **24.1** | **37.8** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.3×) |
|  | **cpuKDTree (24T)** | **3.41** | **118** | **118** | **239 (5.0×)** |
|  | numba-kdtree (24T) | 9.85 | 207 | 422 | 639 (13×) |
|  | scipy cKDTree (24T) | 17.2 | 160 | 1,315 | 1,493 (31×) |
| 1,048,576 × 3D | **gpuKDTree (NumPy)** | **5.47** | **18.3** | **31.6** | **55.4** |
|  | **gpuKDTree (device)** | **4.05** | **14.3** | **30.3** | **48.7** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.1×) |
|  | **cpuKDTree (24T)** | **24.1** | **142** | **146** | **312 (5.6×)** |
|  | numba-kdtree (24T) | 134 | 355 | 628 | 1,116 (20×) |
|  | scipy cKDTree (24T) | 247 | 332 | 1,494 | 2,073 (37×) |
| 10,000,000 × 3D | **gpuKDTree (NumPy)** | **65.5** | **20.9** | **39.8** | **126** |
|  | **gpuKDTree (device)** | **54.4** | **18.9** | **37.6** | **111** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 830 (7.5×) |
|  | **cpuKDTree (24T)** | **404** | **246** | **271** | **921 (7.3×)** |
|  | numba-kdtree (24T) | 1,630 | 487 | 884 | 3,002 (24×) |
|  | scipy cKDTree (24T) | 3,967 | 477 | 1,792 | 6,236 (49×) |
| 1,048,576 × 6D | **gpuKDTree (NumPy)** | **9.22** | **101** | **200** | **311** |
|  | **gpuKDTree (device)** | **7.23** | **101** | **197** | **305** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.1×) |
|  | **cpuKDTree (24T)** | **33.3** | **1,238** | **1,173** | **2,445 (7.9×)** |
|  | numba-kdtree (24T) | 139 | 2,285 | 4,534 | 6,957 (22×) |
|  | scipy cKDTree (24T) | 293 | 2,704 | 4,543 | 7,539 (24×) |

### `cpuKDTree` speedups vs `numba-kdtree` and `scipy` (24 threads)

| Points | Build vs nk / scipy | k-NN vs nk / scipy | Radius vs nk / scipy | Total vs nk / scipy |
| --- | --- | --- | --- | --- |
| 100,000 × 3D | **2.89×** / 5.03× | **1.76×** / 1.36× | **3.58×** / 11.2× | **2.67×** / 6.24× |
| 1,048,576 × 3D | **5.56×** / 10.3× | **2.50×** / 2.34× | **4.30×** / 10.2× | **3.58×** / 6.65× |
| 10,000,000 × 3D | **4.03×** / 9.82× | **1.98×** / 1.94× | **3.26×** / 6.61× | **3.26×** / 6.77× |
| 1,048,576 × 6D | **4.16×** / 8.78× | **1.84×** / 2.18× | **3.86×** / 3.87× | **2.85×** / 3.08× |

## 0.9.0

NVIDIA GeForce RTX 4060 (driver 580.178.04, CUDA 13.5 runtime, 8 GiB), 24-thread
CPU, Python 3.15.2, NumPy 2.5.5, Numba 0.68.1, `numba-cuda-mlir` 0.6.1 (`lto=True`),
`cuda-core` 1.3.1, uniform float32 points, warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

CPU baselines (`scipy`, `numba-kdtree`, `pykdtree`) and `cudaKDTree` timings are
from the same RTX 4060 / 24-thread host; `gputree` columns are re-measured on
`0.9.0`:

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gputree (NumPy)** | **0.88** | **16.8** | **27.3** | **45.0** |
|  | **gputree (device)** | **0.73** | **12.9** | **24.6** | **38.2** |
|  | cudaKDTree (device) | 3.5 | 14.6 | 29.7 | 47.8 (1.3×) |
|  | scipy cKDTree (24T) | 17.2 | 163 | 1,177 | 1,357 (30×) |
|  | numba-kdtree (24T) | 9.66 | 203 | 387 | 600 (13×) |
|  | pykdtree (24T) | 7.03 | 137 | — | — |
| 1,048,576 × 3D | **gputree (NumPy)** | **5.15** | **17.5** | **33.4** | **56.0** |
|  | **gputree (device)** | **4.03** | **15.1** | **29.9** | **49.0** |
|  | cudaKDTree (device) | 52.9 | 15.4 | 32.2 | 101 (2.1×) |
|  | scipy cKDTree (24T) | 251 | 287 | 1,386 | 1,924 (34×) |
|  | numba-kdtree (24T) | 129 | 268 | 592 | 989 (18×) |
|  | pykdtree (24T) | 91.6 | 236 | — | — |
| 10,000,000 × 3D | **gputree (NumPy)** | **61.5** | **21.1** | **37.7** | **120** |
|  | **gputree (device)** | **51.2** | **19.0** | **35.1** | **105** |
|  | cudaKDTree (device) | 671 | 52.4 | 106 | 830 (7.9×) |
|  | scipy cKDTree (24T) | 4,123 | 488 | 1,611 | 6,221 (52×) |
|  | numba-kdtree (24T) | 1,593 | 468 | 869 | 2,931 (24×) |
|  | pykdtree (24T) | 1,269 | 449 | — | — |
| 1,048,576 × 6D | **gputree (NumPy)** | **8.76** | **103** | **199** | **310** |
|  | **gputree (device)** | **6.72** | **102** | **194** | **303** |
|  | cudaKDTree (device) | 225 | 371 | 665 | 1,261 (4.2×) |
|  | scipy cKDTree (24T) | 304 | 2,854 | 4,799 | 7,957 (26×) |
|  | numba-kdtree (24T) | 135 | 2,267 | 4,123 | 6,526 (21×) |
|  | pykdtree (24T) | 99.1 | 1,926 | — | — |

### 0.8.0 (`numba-cuda 0.30.4`) vs 0.9.0 (`numba-cuda-mlir 0.6.1`, `suite.py` & `heavy.py`)

| Case | 0.8.0 (ms) | 0.9.0 (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `build_dev_1048576_3_float32` | 6.98 | 4.40 | 1.59× |
| `build_dev_1048576_6_float32` | 9.50 | 7.02 | 1.35× |
| `build_dev_4194304_3_float32` | 27.88 | 19.13 | 1.46× |
| `build_clustered_1M_3` | 7.56 | 5.88 | 1.29× |
| `knn_1048576_6_2048_k1` | 0.168 | 0.147 | 1.14× |
| `knn_1048576_6_2048_k16` | 0.332 | 0.302 | 1.10× |
| `knn_1048576_6_2048_k64` | 0.588 | 0.520 | 1.13× |
| `knn_1048576_6_16384_k16` | 1.788 | 1.564 | 1.14× |
| `knn_1048576_6_16384_k64` | 3.598 | 3.157 | 1.14× |
| `radius_1048576_6_16384` | 7.992 | 6.724 | 1.19× |
| `knn_65536_3_16384_k64` | 0.535 | 0.482 | 1.11× |
| `self_radius_1048576_3` | 9.488 | 9.179 | 1.03× |
| `self_knn16_1048576_3` | 16.71 | 14.39 | 1.16× |
| `self_radius_1048576_6` | 83.01 | 69.30 | 1.20× |
| `self_knn16_1048576_6` | 110.4 | 98.66 | 1.12× |
| `self_knn16_262144_2` | 2.387 | 2.170 | 1.10× |
| `thread_knn_k100_1M_6` | 17.24 | 18.34 | 0.94× |
| `host_sorted_lists_8192` | 1.375 | 1.124 | 1.22× |

## 0.7.0

NVIDIA GeForce RTX 4060 (driver 580.178.04, CUDA 12.9, 8 GiB), 24-thread CPU,
Numba 0.65.1, `numba-cuda` 0.30.4, `cuda-core` 1.3.1, uniform float32 points,
warmed medians in ms.

### Against CPU libraries and cudaKDTree (1,048,576 queries, k = 16, ~32 radius matches)

Reproduced with `NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 python benchmarks/compare.py`:

| Points | Library | Build | k-NN, k = 16 | Radius | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| 100,000 × 3D | **gputree (NumPy)** | **1.03** | **19.8** | **28.3** | **49.1** |
|  | **gputree (device)** | **0.84** | **15.3** | **25.2** | **41.3** |
|  | scipy cKDTree (24T) | 17.2 | 163 | 1,177 | 1,357 (28×) |
|  | numba-kdtree (24T) | 9.66 | 203 | 387 | 600 (12×) |
|  | pykdtree (24T) | 7.03 | 137 | — | — |
| 1,048,576 × 3D | **gputree (NumPy)** | **8.06** | **21.5** | **31.7** | **61.3** |
|  | **gputree (device)** | **6.25** | **17.0** | **30.0** | **53.2** |
|  | scipy cKDTree (24T) | 251 | 287 | 1,386 | 1,924 (31×) |
|  | numba-kdtree (24T) | 129 | 268 | 592 | 989 (16×) |
|  | pykdtree (24T) | 91.6 | 236 | — | — |
| 10,000,000 × 3D | **gputree (NumPy)** | **79.3** | **24.2** | **42.9** | **146** |
|  | **gputree (device)** | **69.2** | **22.1** | **40.9** | **132** |
|  | scipy cKDTree (24T) | 4,123 | 488 | 1,611 | 6,221 (43×) |
|  | numba-kdtree (24T) | 1,593 | 468 | 869 | 2,931 (20×) |
|  | pykdtree (24T) | 1,269 | 449 | — | — |
| 1,048,576 × 6D | **gputree (NumPy)** | **11.7** | **114** | **239** | **365** |
|  | **gputree (device)** | **8.64** | **110** | **240** | **359** |
|  | scipy cKDTree (24T) | 304 | 2,854 | 4,799 | 7,957 (22×) |
|  | numba-kdtree (24T) | 135 | 2,267 | 4,123 | 6,526 (18×) |
|  | pykdtree (24T) | 99.1 | 1,926 | — | — |

### 0.6.0 baseline vs 0.7.0 (`benchmarks/suite.py` & `benchmarks/heavy.py`)

| Case | 0.6.0 (ms) | 0.7.0 (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `build_dev_1048576_3_float32` | 8.72 | 6.98 | 1.25× |
| `build_dev_1048576_6_float32` | 11.73 | 9.50 | 1.23× |
| `build_dev_4194304_3_float32` | 36.04 | 27.88 | 1.29× |
| `build_clustered_1M_3` | 10.01 | 7.56 | 1.32× |
| `knn_1048576_6_2048_k1` | 0.603 | 0.168 | 3.59× |
| `knn_1048576_6_2048_k16` | 0.492 | 0.332 | 1.48× |
| `knn_1048576_6_2048_k64` | 6.622 | 0.588 | 11.26× |
| `knn_1048576_6_16384_k16` | 3.047 | 1.788 | 1.70× |
| `knn_1048576_6_16384_k64` | 14.71 | 3.598 | 4.09× |
| `radius_1048576_6_16384` | 13.20 | 7.992 | 1.65× |
| `knn_65536_3_16384_k64` | 1.832 | 0.535 | 3.43× |
| `self_radius_1048576_3` | 10.55 | 9.488 | 1.11× |
| `self_knn16_1048576_3` | 20.24 | 16.71 | 1.21× |
| `self_radius_1048576_6` | 176.5 | 83.01 | 2.13× |
| `self_knn16_1048576_6` | 191.4 | 110.4 | 1.73× |
| `self_knn16_262144_2` | 3.439 | 2.387 | 1.44× |
| `thread_knn_k100_1M_6` | 20.57 | 17.24 | 1.19× |
| `host_sorted_lists_8192` | 2.125 | 1.375 | 1.55× |

## 0.6.0

NVIDIA GeForce RTX 4060 (driver 580.178.04), Numba 0.65.1, numba-cuda 0.30.4,
float32 points and queries drawn uniformly from the unit cube, warmed medians
in ms. The kernel tables time the searches on device-resident data without
the Python call. k-NN rows are unsorted (sorting adds up to 8%); a radius
search counts, scans and lists every match (CSR), with a radius that gives
about 33 matches per query in 3D and about 41 in 6D before edge effects
(`r = 0.02 (2**20 / n) ** (1/3)` in 3D, `0.14 (2**20 / n) ** (1/6)` in 6D).
The 10M every-point searches are single runs.

### Searches with `walk="auto"`

262,144 random queries, or every point of the tree as a query:

| Points | m | Build, device input | Build, NumPy input | k = 1 | k = 16 | Radius | Every point, k = 16 | Every point, radius |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 3 | 0.482 | 0.513 | 0.255 | 3.26 | 2.09 | 0.0346 | 0.171 |
| 1,000 | 6 | 0.484 | 0.509 | 1.97 | 7.14 | 9.86 | 0.0572 | 0.158 |
| 10,000 | 3 | 0.989 | 1.02 | 0.411 | 4.32 | 4.69 | 0.192 | 0.345 |
| 10,000 | 6 | 1.04 | 1.08 | 4.64 | 18.4 | 38.4 | 0.703 | 1.59 |
| 100,000 | 3 | 1.41 | 1.49 | 0.584 | 5 | 7.18 | 1.93 | 2.88 |
| 100,000 | 6 | 1.56 | 1.75 | 7.6 | 31 | 69.2 | 11.9 | 26.9 |
| 1,048,576 | 3 | 8.19 | 9.24 | 0.769 | 5.25 | 8.46 | 21.8 | 33.3 |
| 1,048,576 | 6 | 11.1 | 13.2 | 11.3 | 50.1 | 118 | 193 | 474 |
| 10,000,000 | 3 | 88.8 | 98.9 | 2.45 | 6.37 | 11.1 | 238 | 422 |
| 10,000,000 | 6 | 122 | 139 | 43.5 | 62.8 | 154 | 2,346 | 5,954 |

<details>
<summary>Every case with both walks</summary>

| Points | m | Queries | Search | `stack` | `warp` | `auto` picks |
| ---: | ---: | --- | --- | ---: | ---: | --- |
| 1,000 | 3 | 16,384 | k = 1 | 0.0409 | 0.1 | stack |
| 1,000 | 3 | 16,384 | k = 4 | 0.0814 | 0.144 | stack |
| 1,000 | 3 | 16,384 | k = 16 | 0.229 | 0.235 | warp |
| 1,000 | 3 | 16,384 | k = 32 | 0.499 | 0.332 | warp |
| 1,000 | 3 | 16,384 | radius | 0.325 | 0.344 | stack |
| 1,000 | 3 | 262,144 | k = 1 | 0.255 | 1.25 | stack |
| 1,000 | 3 | 262,144 | k = 4 | 0.716 | 1.92 | stack |
| 1,000 | 3 | 262,144 | k = 16 | 3.23 | 3.26 | warp |
| 1,000 | 3 | 262,144 | k = 32 | 7.95 | 4.69 | warp |
| 1,000 | 3 | 262,144 | radius | 2.09 | 3.59 | stack |
| 1,000 | 3 | every point | k = 16 | 0.0865 | 0.0346 | warp |
| 1,000 | 3 | every point | radius | 0.171 | 0.139 | stack |
| 1,000 | 6 | 16,384 | k = 1 | 0.194 | 0.216 | stack |
| 1,000 | 6 | 16,384 | k = 4 | 0.315 | 0.271 | warp |
| 1,000 | 6 | 16,384 | k = 16 | 0.621 | 0.433 | warp |
| 1,000 | 6 | 16,384 | k = 32 | 0.956 | 0.584 | warp |
| 1,000 | 6 | 16,384 | radius | 0.963 | 0.686 | warp |
| 1,000 | 6 | 262,144 | k = 1 | 1.97 | 3.12 | stack |
| 1,000 | 6 | 262,144 | k = 4 | 3.78 | 4.4 | warp |
| 1,000 | 6 | 262,144 | k = 16 | 8.27 | 7.14 | warp |
| 1,000 | 6 | 262,144 | k = 32 | 12.5 | 9.36 | warp |
| 1,000 | 6 | 262,144 | radius | 11.5 | 9.86 | warp |
| 1,000 | 6 | every point | k = 16 | 0.249 | 0.0572 | warp |
| 1,000 | 6 | every point | radius | 0.413 | 0.158 | warp |
| 10,000 | 3 | 16,384 | k = 1 | 0.0561 | 0.138 | stack |
| 10,000 | 3 | 16,384 | k = 4 | 0.117 | 0.19 | stack |
| 10,000 | 3 | 16,384 | k = 16 | 0.338 | 0.305 | warp |
| 10,000 | 3 | 16,384 | k = 32 | 0.721 | 0.435 | warp |
| 10,000 | 3 | 16,384 | radius | 0.46 | 0.559 | stack |
| 10,000 | 3 | 262,144 | k = 1 | 0.411 | 1.85 | stack |
| 10,000 | 3 | 262,144 | k = 4 | 1.31 | 2.64 | stack |
| 10,000 | 3 | 262,144 | k = 16 | 4.78 | 4.32 | warp |
| 10,000 | 3 | 262,144 | k = 32 | 10.6 | 6.47 | warp |
| 10,000 | 3 | 262,144 | radius | 4.69 | 6.95 | stack |
| 10,000 | 3 | every point | k = 16 | 0.226 | 0.192 | warp |
| 10,000 | 3 | every point | radius | 0.345 | 0.385 | stack |
| 10,000 | 6 | 16,384 | k = 1 | 0.523 | 0.559 | stack |
| 10,000 | 6 | 16,384 | k = 4 | 1.02 | 0.769 | warp |
| 10,000 | 6 | 16,384 | k = 16 | 2.08 | 1.13 | warp |
| 10,000 | 6 | 16,384 | k = 32 | 3.26 | 1.46 | warp |
| 10,000 | 6 | 16,384 | radius | 4 | 2.52 | warp |
| 10,000 | 6 | 262,144 | k = 1 | 4.64 | 8.53 | stack |
| 10,000 | 6 | 262,144 | k = 4 | 12.2 | 12.2 | warp |
| 10,000 | 6 | 262,144 | k = 16 | 25.2 | 18.4 | warp |
| 10,000 | 6 | 262,144 | k = 32 | 41.6 | 23.6 | warp |
| 10,000 | 6 | 262,144 | radius | 46.8 | 38.4 | warp |
| 10,000 | 6 | every point | k = 16 | 1.62 | 0.703 | warp |
| 10,000 | 6 | every point | radius | 3.12 | 1.59 | warp |
| 100,000 | 3 | 16,384 | k = 1 | 0.0673 | 0.153 | stack |
| 100,000 | 3 | 16,384 | k = 4 | 0.137 | 0.21 | stack |
| 100,000 | 3 | 16,384 | k = 16 | 0.385 | 0.326 | warp |
| 100,000 | 3 | 16,384 | k = 32 | 0.797 | 0.45 | warp |
| 100,000 | 3 | 16,384 | radius | 0.563 | 0.584 | stack |
| 100,000 | 3 | 262,144 | k = 1 | 0.584 | 2.22 | stack |
| 100,000 | 3 | 262,144 | k = 4 | 1.65 | 3.11 | stack |
| 100,000 | 3 | 262,144 | k = 16 | 5.69 | 5 | warp |
| 100,000 | 3 | 262,144 | k = 32 | 12.1 | 7.25 | warp |
| 100,000 | 3 | 262,144 | radius | 7.18 | 8.09 | stack |
| 100,000 | 3 | every point | k = 16 | 2.16 | 1.93 | warp |
| 100,000 | 3 | every point | radius | 2.88 | 3.14 | stack |
| 100,000 | 6 | 16,384 | k = 1 | 0.757 | 0.847 | stack |
| 100,000 | 6 | 16,384 | k = 4 | 1.69 | 1.22 | warp |
| 100,000 | 6 | 16,384 | k = 16 | 3.47 | 1.89 | warp |
| 100,000 | 6 | 16,384 | k = 32 | 5.74 | 2.52 | warp |
| 100,000 | 6 | 16,384 | radius | 7.91 | 4.58 | warp |
| 100,000 | 6 | 262,144 | k = 1 | 7.6 | 13.2 | stack |
| 100,000 | 6 | 262,144 | k = 4 | 17.8 | 19.9 | warp |
| 100,000 | 6 | 262,144 | k = 16 | 46.6 | 31 | warp |
| 100,000 | 6 | 262,144 | k = 32 | 80.1 | 41.4 | warp |
| 100,000 | 6 | 262,144 | radius | 93.4 | 69.2 | warp |
| 100,000 | 6 | every point | k = 16 | 18.1 | 11.9 | warp |
| 100,000 | 6 | every point | radius | 38.1 | 26.9 | warp |
| 1,048,576 | 3 | 16,384 | k = 1 | 0.0817 | 0.175 | stack |
| 1,048,576 | 3 | 16,384 | k = 16 | 0.413 | 0.344 | warp |
| 1,048,576 | 3 | 16,384 | radius | 0.667 | 0.654 | stack |
| 1,048,576 | 3 | 262,144 | k = 1 | 0.769 | 2.55 | stack |
| 1,048,576 | 3 | 262,144 | k = 16 | 6.05 | 5.25 | warp |
| 1,048,576 | 3 | 262,144 | radius | 8.46 | 8.94 | stack |
| 1,048,576 | 3 | every point | k = 16 | 23.3 | 21.8 | warp |
| 1,048,576 | 3 | every point | radius | 33.3 | 35.6 | stack |
| 1,048,576 | 6 | 16,384 | k = 1 | 1.08 | 1.29 | stack |
| 1,048,576 | 6 | 16,384 | k = 16 | 4.94 | 3.05 | warp |
| 1,048,576 | 6 | 16,384 | radius | 12.4 | 7.74 | warp |
| 1,048,576 | 6 | 262,144 | k = 1 | 11.3 | 20.1 | stack |
| 1,048,576 | 6 | 262,144 | k = 16 | 73.4 | 50.1 | warp |
| 1,048,576 | 6 | 262,144 | radius | 149 | 118 | warp |
| 1,048,576 | 6 | every point | k = 16 | 276 | 193 | warp |
| 1,048,576 | 6 | every point | radius | 571 | 474 | warp |
| 10,000,000 | 3 | 16,384 | k = 1 | 0.133 | 0.208 | stack |
| 10,000,000 | 3 | 16,384 | k = 16 | 0.677 | 0.408 | warp |
| 10,000,000 | 3 | 16,384 | radius | 1.61 | 0.781 | warp |
| 10,000,000 | 3 | 262,144 | k = 1 | 2.45 | 2.99 | stack |
| 10,000,000 | 3 | 262,144 | k = 16 | 15.7 | 6.37 | warp |
| 10,000,000 | 3 | 262,144 | radius | 28.9 | 11.1 | warp |
| 10,000,000 | 3 | every point | k = 16 | 569 | 238 | warp |
| 10,000,000 | 3 | every point | radius | 1,099 | 422 | warp |
| 10,000,000 | 6 | 16,384 | k = 1 | 2.82 | 1.54 | stack |
| 10,000,000 | 6 | 16,384 | k = 16 | 17.4 | 3.97 | warp |
| 10,000,000 | 6 | 16,384 | radius | 40.9 | 10.1 | warp |
| 10,000,000 | 6 | 262,144 | k = 1 | 43.5 | 24.5 | stack |
| 10,000,000 | 6 | 262,144 | k = 16 | 307 | 62.8 | warp |
| 10,000,000 | 6 | 262,144 | radius | 702 | 154 | warp |
| 10,000,000 | 6 | every point | k = 16 | 10,905 | 2,346 | warp |
| 10,000,000 | 6 | every point | radius | 25,494 | 5,954 | warp |

</details>

### Python, `@njit` and device calls

1,048,576 queries on 1,048,576 points in 3D, radius `r = 0.0197` (about 33
matches per query). "Python" and "`@njit`" take NumPy input and return NumPy
output; "Device" passes Numba device arrays to `gputree.cuda`:

| Call | Python | `@njit` | Device |
| --- | ---: | ---: | ---: |
| Build | 9.29 | 9.29 | 8.17 |
| `query(k=1)` | 3.80 | 3.77 | 3.02 |
| `query(k=16)` | 23.7 | 23.6 | 22.0 |
| `query_radius` | 34.3 | 34.3 | 32.7 |
| `query_radius(return_distance=True)` | 39.1 | 38.9 | 35.6 |
| `query_radius(return_sorted="index")` | 40.0 | | 36.4 |
| `query_radius(return_sorted="index", return_distance=True)` | 41.5 | | 36.6 |
| `query_radius(return_sorted="distance")` | 40.1 | | 36.3 |
| `query_radius(return_sorted="distance", return_distance=True)` | 41.3 | | 36.4 |
| `query_length` | 13.9 | 13.8 | 13.5 |

The fixed cost of a call, on the same tree (µs):

| Call | 1 query, NumPy | 1 query, device | 100 queries, NumPy | 100 queries, device |
| --- | ---: | ---: | ---: | ---: |
| `query(k=1)` | 80 | 40 | 114 | 70 |
| `query(k=16)` | 88 | 45 | 100 | 50 |
| `query_radius` | 147 | 114 | 325 | 289 |
| `query_radius(return_distance=True)` | 156 | 109 | 339 | 295 |
| `query_radius(return_sorted=True)` | 171 | 124 | 340 | 300 |
| `query_length` | 84 | 51 | 159 | 130 |

scikit-learn interface, 1,048,576 queries (ms): `query_radius` 228,
`return_distance=True` 404, `return_distance=True, sort_results=True` 401;
most of that is building the object arrays of per-query rows that
scikit-learn's interface returns.

### Device functions in user kernels

One thread per query, 1,048,576 queries on 1,048,576 points; `nearest_k`
keeps its heap in local arrays. The batched column is `device_query` and
`device_query_length` with `walk="stack"`, and a complete
`device_query_radius` for `radius_next`:

| Function | 3D | 6D | Batched, 3D | Batched, 6D |
| --- | ---: | ---: | ---: | ---: |
| `nearest` | 2.94 | 43.5 | 3.04 | 44.1 |
| `nearest_k`, k = 5 | 9.40 | 129 | 9.12 | 130 |
| `nearest_k`, k = 16 | 23.8 | 292 | 25.7 | 288 |
| `radius_count` | 12.5 | 236 | 13.2 | 235 |
| `radius_next`, every match | 43.9 | 489 | 32.5 | 505 |

## Box tree and thread searches (0.3)

RTX 4060, uniform float32 data unless noted, warmed medians in ms. gputree times come from `benchmarks/suite.py` and
`benchmarks/heavy.py` with queries and results on the GPU; they include the Python call, about 0.13 ms.
numba-kdtree 0.6.0 runs on 24 CPU threads with NumPy input and output. cudaKDTree (commit `37ce4c3`) is timed from
C++ with `benchmarks/cudakdtree.cu` (a harness removed in 0.6), so it pays no Python cost; it uses float32 distances (gputree computes exact
float64 distances and returns sorted rows) and returns heap-ordered (unsorted) rows for its heap variants. 0.1 is
commit `39a9cbd`, 0.2 (CuPy) is commit `6f8a7ff` and 0.2 (main) is commit `7cc6611`; their numbers are the recorded
ones in the sections below. "Search" names the 0.3 route used: `warp` (one warp per query), `thread` (one thread per
query with a short stack), `grouped` (32 queries per warp), and "sorted" when queries were first ordered by home
leaf. cudaKDTree variants: `stack` and `CCT` (closest-corner tracking) traversals of its left-balanced tree with one
thread per query; `fcp` (k = 1), `fixed` (sorted list) and `heap` candidate lists; builds use its thrust builder.
The CCT column is the cudaKDTree traversal closest to gputree's (it prunes by box distance).

### gputree versions

| Case | 0.1 | 0.2 (CuPy) | 0.2 (main) | 0.3 | 0.3 search |
| --- | ---: | ---: | ---: | ---: | --- |
| 65K × 3D | 2.69 | 2.87 | 1.54 | 1.41 | build |
| 65K × 6D | 2.79 | 2.86 | 1.54 | 1.5 | build |
| 1M × 3D | 23.4 | 24.0 | 17.8 | 9.29 | build |
| 1M × 6D | 28.4 | 26.2 | 19.8 | 12.3 | build |
| 1M × 6D, float64 | – | 70.9 | 28.1 | 15.4 | build |
| 4M × 3D | – | 141 | 105 | 36.5 | build |
| 65K × 6D, 2,048 q, k = 1 | 0.347 | 0.43 | 0.35 | 0.297 | warp |
| 65K × 6D, 2,048 q, k = 16 | 0.835 | 0.76 | 0.71 | 0.633 | warp |
| 65K × 6D, 2,048 q, k = 64 | 2.21 | 1.87 | 1.9 | 1.33 | warp |
| 65K × 6D, 2,048 q, radius | – | 0.64 | 0.44 | 0.445 | warp |
| 65K × 6D, 16,384 q, k = 1 | – | 1.78 | 1.81 | 1.02 | thread |
| 65K × 6D, 16,384 q, k = 16 | – | 4.29 | 4.49 | 3.92 | warp |
| 65K × 6D, 16,384 q, k = 64 | – | 12.6 | 13.4 | 8.95 | warp |
| 65K × 6D, 16,384 q, radius | – | 1.82 | 1.71 | 1.69 | warp |
| 1M × 6D, 2,048 q, k = 1 | 0.425 | 0.5 | 0.42 | 0.305 | warp |
| 1M × 6D, 2,048 q, k = 16 | 0.95 | 1 | 0.96 | 0.77 | warp |
| 1M × 6D, 2,048 q, k = 64 | 2.27 | 2.25 | 2.17 | 1.48 | warp |
| 1M × 6D, 2,048 q, radius | – | 1.45 | 1.23 | 1.14 | warp |
| 1M × 6D, 16,384 q, k = 1 | – | 2.33 | 2.23 | 1.36 | thread |
| 1M × 6D, 16,384 q, k = 16 | – | 5.68 | 5.6 | 4.67 | warp |
| 1M × 6D, 16,384 q, k = 64 | – | 15.0 | 14.9 | 10.1 | warp |
| 1M × 6D, 16,384 q, radius | – | 7.29 | 6.59 | 6.18 | warp, sorted |
| 65K × 3D, 2,048 q, k = 1 | 0.308 | 0.25 | 0.17 | 0.143 | warp |
| 65K × 3D, 2,048 q, k = 16 | 0.899 | 0.37 | 0.29 | 0.223 | warp |
| 65K × 3D, 2,048 q, k = 64 | 2.37 | 0.81 | 0.76 | 0.385 | warp |
| 65K × 3D, 2,048 q, radius | – | 0.43 | 0.3 | 0.291 | warp |
| 65K × 3D, 16,384 q, k = 1 | – | 0.63 | 0.57 | 0.263 | thread |
| 65K × 3D, 16,384 q, k = 16 | – | 1.5 | 1.49 | 1.03 | warp |
| 65K × 3D, 16,384 q, k = 64 | – | 4.76 | 4.99 | 2.18 | warp |
| 65K × 3D, 16,384 q, radius | – | 0.66 | 0.48 | 0.487 | warp |
| Self radius, 1M × 3D | – | – | 20.9 | 12.3 | grouped |
| Self k = 16, 1M × 3D | – | – | 85.4 | 44.5 | thread |
| Self radius, 1M × 6D | – | – | 65.4 | 60.5 | warp, sorted |
| Self k = 16, 1M × 6D | – | – | 340 | 240 | thread |

### Against numba-kdtree and cudaKDTree

| Case | gputree 0.3 (search) | numba-kdtree | cudaKDTree best (variant) | cudaKDTree CCT |
| --- | ---: | ---: | ---: | ---: |
| Build 65K × 3D | 1.41 | 6.12 | 1.99 (thrust) | – |
| Build 65K × 6D | 1.5 | 6.38 | 13.0 (thrust) | – |
| Build 1M × 3D | 9.29 | 131 | 52.3 (thrust) | – |
| Build 1M × 6D | 12.3 | 139 | 223 (thrust) | – |
| Build 4M × 3D | 36.5 | 625 | 259 (thrust) | – |
| 65K × 6D, 2,048 q, k = 1 | 0.297 (warp) | 0.693 | 0.284 (CCT·fcp) | 0.284 |
| 65K × 6D, 2,048 q, k = 16 | 0.633 (warp) | 1.45 | 1.01 (CCT·fixed) | 1.01 |
| 65K × 6D, 2,048 q, k = 64 | 1.33 (warp) | 3.16 | 2.83 (CCT·heap) | 2.83 |
| 65K × 6D, 2,048 q, radius | 0.445 (warp) | 2.46 | 1.14 (CCT) | 1.14 |
| 65K × 6D, 16,384 q, k = 1 | 1.02 (thread) | 3.2 | 0.782 (stack·fcp) | 1.36 |
| 65K × 6D, 16,384 q, k = 16 | 3.92 (warp) | 11.3 | 4.51 (stack·heap) | 4.82 |
| 65K × 6D, 16,384 q, k = 64 | 8.95 (warp) | 26.3 | 11.3 (stack·heap) | 11.8 |
| 65K × 6D, 16,384 q, radius | 1.69 (warp) | 18.1 | 4.76 (stack) | 6.17 |
| 1M × 6D, 2,048 q, k = 1 | 0.305 (warp) | 1.3 | 0.453 (CCT·fcp) | 0.453 |
| 1M × 6D, 2,048 q, k = 16 | 0.77 (warp) | 4.04 | 1.44 (CCT·fixed) | 1.44 |
| 1M × 6D, 2,048 q, k = 64 | 1.48 (warp) | 8.21 | 3.66 (CCT·heap) | 3.66 |
| 1M × 6D, 2,048 q, radius | 1.14 (warp) | 14.7 | 6.4 (CCT) | 6.4 |
| 1M × 6D, 16,384 q, k = 1 | 1.36 (thread) | 8.49 | 1.37 (stack·fcp) | 1.66 |
| 1M × 6D, 16,384 q, k = 16 | 4.67 (warp) | 29.4 | 6.26 (CCT·fixed) | 6.26 |
| 1M × 6D, 16,384 q, k = 64 | 10.1 (warp) | 61.4 | 14.4 (CCT·heap) | 14.4 |
| 1M × 6D, 16,384 q, radius | 6.18 (warp, sorted) | 111 | 33.1 (CCT) | 33.1 |
| 65K × 3D, 2,048 q, k = 1 | 0.143 (warp) | 0.287 | 0.0391 (CCT·fcp) | 0.0391 |
| 65K × 3D, 2,048 q, k = 16 | 0.223 (warp) | 0.318 | 0.0936 (CCT·fixed) | 0.0936 |
| 65K × 3D, 2,048 q, k = 64 | 0.385 (warp) | 0.857 | 0.39 (CCT·heap) | 0.39 |
| 65K × 3D, 2,048 q, radius | 0.291 (warp) | 0.541 | 0.0788 (CCT) | 0.0788 |
| 65K × 3D, 16,384 q, k = 1 | 0.263 (thread) | 0.666 | 0.0685 (stack·fcp) | 0.0812 |
| 65K × 3D, 16,384 q, k = 16 | 1.03 (warp) | 2.31 | 0.248 (CCT·fixed) | 0.248 |
| 65K × 3D, 16,384 q, k = 64 | 2.18 (warp) | 6.93 | 1.5 (CCT·heap) | 1.5 |
| 65K × 3D, 16,384 q, radius | 0.487 (warp) | 4.03 | 0.216 (CCT) | 0.216 |
| Self k = 16, 1M × 3D | 44.5 (thread) | 246 | 26.4 (CCT·heap) | 26.4 |
| Self radius, 1M × 3D | 12.3 (grouped) | 314 | 8.77 (stack) | 10.4 |
| Self k = 16, 1M × 6D | 240 (thread) | 2,089 | 361 (stack·heap) | 478 |
| Self radius, 1M × 6D | 60.5 (warp, sorted) | 1,202 | 116 (stack) | 188 |

### Choosing between warp and thread searches

A sweep over dimensions, batch sizes and `k` compared the two routes. For Euclidean k-NN the thread search is
faster for `k = 1` from 16,384 queries in 2 to 6 dimensions, for `k <= 16` from 16,384 queries in 2 dimensions,
131,072 in 3-4 and 1,048,576 in 5-6, and never for `k = 64` or Euclidean radius searches. This sets
`_thread_minimum` in `src/gputree/_routing.py`.

| Search | Thread search used from | Thread against warp |
| --- | --- | --- |
| k-NN, k = 1 | 16,384 queries in 2-6D | 1.25-4.3x faster |
| k-NN, k <= 16 | 16,384 queries in 2D; 131,072 in 3-4D; 1,048,576 in 5-6D | 3-47% faster |
| k-NN, k = 64 | never | 1.5-6.7x slower |
| Radius, Euclidean | never | warp faster or within 7%, except one 2D case |

Sorting queries by home leaf helped only at about a million queries with `k > 1` (3-17%) and slowed `k = 1` by up
to 2.4x at 16,384 queries, so batches are sorted from 2**18 queries and never for `k = 1`. With float64 trees the
thread search wins at least as often (for example 3D, 131,072 queries, `k = 1`: 3.09 against 8.47 ms), so the
float32 thresholds are safe there.

### Bucket size

Buckets of 2-3 or 8-15 points instead of 4-7 changed builds and thread searches by at most about 10-13% either way,
with no consistent winner (8-15 points: radius 5-10% faster and builds up to 13% faster, k-NN 5-10% slower), so
buckets keep 4 to 7 points.

### Cold start

A fresh process imports gputree, builds 65,536 × 6D points from device input, and runs k-NN, a radius count and a
sorted radius list. It takes 8.2 s with an empty kernel cache and 0.62 s with a warm one, against 7.2 s and 3.2 s for
0.2 (main) and 4.6 s and 1.2 s for 0.2 (CuPy). The warm start is faster because no CCCL sort compiles in each
process; the empty-cache start is 1 s slower because 0.3 compiles more kernels.

## CuPy to CCCL migration (Phases 0-5 and four tuning iterations)

Previous = commit `6f8a7ff` (CuPy); current = this work. RTX 4060, quiet GPU, interleaved runs, median of two
runs of warmed medians (ms, from `suite.py`). Resident queries use uniform float32 data. Build metrics build from
device input. `small_*` are single small calls: `host_gpu` is `KDTree.query` with NumPy input forced to the GPU,
`radius_gpu` is `query_radius` forced to the GPU, `device` is `gputree.cuda.device_query`, `host_auto` is the
automatic CPU fallback. Ratio is previous / current (above 1 is faster).

| metric | previous (ms) | current (ms) | ratio |
| --- | ---: | ---: | ---: |
| build_dev_65536_3_float32 | 2.87 | 1.54 | 1.86× |
| build_dev_65536_6_float32 | 2.86 | 1.54 | 1.86× |
| build_dev_1048576_3_float32 | 24.0 | 17.8 | 1.35× |
| build_dev_1048576_6_float32 | 26.2 | 19.8 | 1.33× |
| build_dev_1048576_6_float64 | 70.9 | 28.1 | 2.52× |
| build_dev_4194304_3_float32 | 140.6 | 104.8 | 1.34× |
| build_balanced_1M_6 | 107.0 | 25.1 | 4.27× |
| knn_65536_6_2048_k1 | 0.43 | 0.35 | 1.22× |
| knn_65536_6_2048_k16 | 0.76 | 0.71 | 1.06× |
| knn_65536_6_2048_k64 | 1.87 | 1.90 | 0.98× |
| radius_65536_6_2048 | 0.64 | 0.44 | 1.47× |
| knn_65536_6_16384_k1 | 1.78 | 1.81 | 0.99× |
| knn_65536_6_16384_k16 | 4.29 | 4.49 | 0.95× |
| knn_65536_6_16384_k64 | 12.6 | 13.4 | 0.94× |
| radius_65536_6_16384 | 1.82 | 1.71 | 1.06× |
| knn_1048576_6_2048_k1 | 0.50 | 0.42 | 1.18× |
| knn_1048576_6_2048_k16 | 1.00 | 0.96 | 1.04× |
| knn_1048576_6_2048_k64 | 2.25 | 2.17 | 1.04× |
| radius_1048576_6_2048 | 1.45 | 1.23 | 1.18× |
| knn_1048576_6_16384_k1 | 2.33 | 2.23 | 1.04× |
| knn_1048576_6_16384_k16 | 5.68 | 5.60 | 1.01× |
| knn_1048576_6_16384_k64 | 15.0 | 14.9 | 1.00× |
| radius_1048576_6_16384 | 7.29 | 6.59 | 1.11× |
| knn_65536_3_2048_k1 | 0.25 | 0.17 | 1.49× |
| knn_65536_3_2048_k16 | 0.37 | 0.29 | 1.25× |
| knn_65536_3_2048_k64 | 0.81 | 0.76 | 1.06× |
| radius_65536_3_2048 | 0.43 | 0.30 | 1.43× |
| knn_65536_3_16384_k1 | 0.63 | 0.57 | 1.11× |
| knn_65536_3_16384_k16 | 1.50 | 1.49 | 1.01× |
| knn_65536_3_16384_k64 | 4.76 | 4.99 | 0.95× |
| radius_65536_3_16384 | 0.66 | 0.48 | 1.36× |
| small_host_gpu_q1 | 0.26 | 0.16 | 1.65× |
| small_radius_gpu_q1 | 0.61 | 0.31 | 1.98× |
| small_host_auto_q1 | 0.03 | 0.03 | 1.00× |
| small_device_q1 | 0.22 | 0.13 | 1.76× |
| small_host_gpu_q32 | 0.29 | 0.18 | 1.59× |
| small_radius_gpu_q32 | 0.58 | 0.44 | 1.34× |
| small_host_auto_q32 | 0.07 | 0.07 | 1.11× |
| small_device_q32 | 0.24 | 0.20 | 1.19× |
| small_host_gpu_q512 | 0.37 | 0.28 | 1.35× |
| small_radius_gpu_q512 | 0.65 | 0.39 | 1.67× |
| small_host_auto_q512 | 0.32 | 0.32 | 1.01× |
| small_device_q512 | 0.31 | 0.24 | 1.32× |
| host_sorted_lists_8192 | 2.98 | 2.82 | 1.06× |

Cold start (fresh process: import, build 65,536 × 6D from device, k-NN, count, sorted radius): previous 4.62 s
first run and 1.24 s with a warm Numba cache; current 7.20 s and 3.17 s. The difference is the CCCL radix-sort
JIT (about 2 s), which is not cached across processes.

- Phase 1: CuPy replaced by Numba device arrays, cuda.core pool and streams, and the CCCL radix sort.
- Phase 2: per-level bit ranges and reused sort buffers.
- Phase 4: single-block builds up to 1,024 points.
- Iteration 1: pooled allocation and direct driver copies.
- Iteration 2: direct cuda.core kernel launches.
- Iteration 3: leaf size, fanout and query order sweeps; nothing kept.
- Iteration 4: spatial query order for leaf radius searches on trees of at least 2^18 points with large batches.

## 0.2 (historical)

All measurements below come from one RTX 4060 (driver 580.178.04, CUDA 12.9, 8 GiB) with a 24-thread
CPU, numba 0.65.1, numba-cuda 0.30.4, CuPy 13.6.0 and numba-kdtree 0.6.0.
Times are warmed wall-clock medians. Every GPU result was checked against SciPy before it was timed.

"Before" is the 0.1 implementation at commit `39a9cbd`. "After" is the 0.2 rewrite described in
[DESIGN.md](../DESIGN.md). The CPU column is numba-kdtree with host input and output, from the same run as
"Before". GPU columns use resident CuPy input and output (`gputree.cuda.device_query`,
`device_query_radius`, and `query_radius(..., return_length=True)` on device queries). Rerun with
`benchmarks/bench.py --cpu`.

### Summary

| Area | Result |
| --- | --- |
| k-NN, 80 cases | Median speedup 2.4×, up to 3,377×. Faster than 24-thread numba-kdtree in 60 of 80 cases. |
| Radius counts and lists, 96 cases | Median speedup 13.8×, from 1.05× to 352×. No case got slower. Faster than numba-kdtree in 77 of 96 cases. |
| Batch-size and k cliffs | Gone. At 65,536 × 6D, k = 16 takes 0.84 ms at 2,048 queries and 0.86 ms at 2,047 (it was 0.84 and 11.9 ms). k = 8 takes 0.63 ms (was 8.2 ms). |
| Zero cutoff | Self-queries with k = 1 at 1,048,576 × 6D take 0.27 ms (were 915 ms). Radius-0 counts take 0.23 ms (were 57 ms). |
| User kernels (`nearest`, `radius_count`) | 2.9–11.5× faster in 3D and 3.9–11.3× faster in 6D. |
| Construction | Faster in 22 of 32 device-input cases, by up to 2.8×. 3D and 6D trees of 4,097 to 1,048,576 points are 5–20% slower (see below). Small host inputs build on the CPU, 9× faster than the GPU at 500 points. |
| Cold start | 1.2 s per process with a warm kernel cache, against 3.2–3.6 s every time before. The first run takes 4.8 s. |
| Sorted host radius lists (65,536 × 6D, 2,048 queries, dense) | Unsorted 21.6 ms (was 42.3 ms). Sorted 39.0 ms (was 559 ms). Rows are sorted on the GPU with one radix sort, downloaded through pinned memory and split in parallel. |

### Remaining regressions

The query regressions are all under 0.2 ms in absolute terms:

- **Self-queries with k = 1 at 8,192 queries.** These take 0.39–0.47 ms, against 0.31 ms before. The old route
  for this shape was a thread-per-query heap walk, which stops almost at once when the query is an indexed
  point. The warp-per-query leaf search pays a fixed seed scan per query.
- **6D, k = 1, exactly 2,048 queries.** This takes 0.45 ms at 65,536 points and 0.55 ms at 1,048,576, against
  0.35 and 0.43 ms. The old kernel was tuned for this one shape. At kernel level the new search is 15–30% slower
  for k = 1, but 1.1–1.5× faster for k = 16 and k = 64 at 16,384 queries. Specialising dimensions, the exact
  distance, the child order and the seed bound did not close the k = 1 gap, and register counts match
  (102 against 110).

Construction from device input is 5–20% slower for 3D and 6D trees of 4,097 to 1,048,576 points (for
example, 1.59 against 1.39 ms at 4,097 × 3D, and 24.9 against 23.4 ms at 1,048,576 × 3D). The old code
used the same block finish for these two dimensions only. The rewrite uses one block sort for every
dimension and block size, and adds a synchronizing pass that checks finiteness and computes the bounding
box. Fusing that pass and inlining the compare-exchange recovered most of the 6D gap, from 35.0 to 27.8 ms
at 1,048,576 points against 28.4 ms before.

### Design measurements

Each of these was measured in isolation with CUDA events on the leaf kernels
(65,536 × 6D, 2,048 queries, k = 1 / 16 / 64, times in ms):

| Choice | Measurement | Decision |
| --- | --- | --- |
| Visit the closest child box first | Without ordering: 0.60 / 1.44 / 3.20. With ordering: 0.59 / 1.21 / 2.58. | Kept |
| Re-test saved children against the tightened cutoff | Register-only re-test: 0.433 / 0.845 / 2.243 at 65,536 points and 0.459 / 0.948 / 2.285 at 1M. Reloading older gaps: 0.425 / 0.811 / 2.090 and 0.510 / 1.051 / 2.483. | Kept the register-only re-test |
| Compile-time dimension in box and point screens | k = 16 went from 1.10 to 0.90 | Kept |
| FMA instead of separate IEEE multiply and add in exact distances | No measurable change on the GPU, and it makes the CPU match bit for bit | Kept |

### Host fallback crossover

Python-API time in ms for the CPU route against the GPU route (host input and output):

| Points × dims | 256 queries, k = 16 | 2,048 queries, k = 16 | 16,384 queries, k = 16 |
| --- | ---: | ---: | ---: |
| 4,096 × 6 | 0.23 / 0.38 | 1.37 / 0.80 | 11.2 / 4.10 |
| 65,536 × 6 | 0.38 / 0.47 | 2.77 / 1.04 | 21.9 / 5.68 |
| 65,536 × 3 | 0.10 / 0.30 | 0.43 / 0.53 | 3.39 / 2.28 |
| 1,048,576 × 3 | 0.08 / 0.31 | 0.49 / 0.53 | 4.10 / 2.30 |

The route rule `queries * log2(points) * dims <= 2**17` follows this crossover.

### Construction

Build time from device input and resident k = 16 query time for 2,048 queries (ms):

| Points | Dims | Data | Build before | Build after | k = 16 before | k = 16 after |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1,000 | 2 | uniform | 2.20 | 0.78 | 0.540 | 0.334 |
| 1,000 | 2 | anisotropic | 2.21 | 0.81 | 0.723 | 0.287 |
| 1,000 | 3 | uniform | 2.22 | 0.80 | 0.845 | 0.371 |
| 1,000 | 3 | anisotropic | 2.21 | 0.86 | 1.093 | 0.307 |
| 1,000 | 6 | uniform | 2.24 | 0.80 | 2.849 | 0.537 |
| 1,000 | 6 | anisotropic | 2.29 | 0.81 | 1.669 | 0.388 |
| 1,000 | 16 | uniform | 2.22 | 0.82 | 4.789 | 1.137 |
| 1,000 | 16 | anisotropic | 2.27 | 0.82 | 4.727 | 0.578 |
| 4,097 | 2 | uniform | 3.32 | 1.54 | 0.479 | 0.323 |
| 4,097 | 2 | anisotropic | 3.29 | 1.66 | 0.993 | 0.263 |
| 4,097 | 3 | uniform | 1.39 | 1.59 | 0.856 | 0.358 |
| 4,097 | 3 | anisotropic | 1.36 | 1.64 | 1.401 | 0.308 |
| 4,097 | 6 | uniform | 1.40 | 1.55 | 5.654 | 0.619 |
| 4,097 | 6 | anisotropic | 1.40 | 1.67 | 3.228 | 0.405 |
| 4,097 | 16 | uniform | 3.22 | 1.56 | 18.372 | 1.955 |
| 4,097 | 16 | anisotropic | 3.29 | 1.56 | 16.197 | 0.648 |
| 65,536 | 2 | uniform | 4.34 | 3.20 | 0.543 | 0.314 |
| 65,536 | 2 | anisotropic | 4.36 | 3.11 | 2.055 | 0.287 |
| 65,536 | 3 | uniform | 2.69 | 3.02 | 0.815 | 0.379 |
| 65,536 | 3 | anisotropic | 2.72 | 3.04 | 2.222 | 0.315 |
| 65,536 | 6 | uniform | 2.79 | 3.12 | 0.821 | 0.831 |
| 65,536 | 6 | anisotropic | 2.93 | 3.10 | 0.441 | 0.429 |
| 65,536 | 16 | uniform | 4.96 | 3.08 | 322.127 | 12.268 |
| 65,536 | 16 | anisotropic | 4.77 | 3.01 | 190.112 | 0.888 |
| 1,048,576 | 2 | uniform | 27.81 | 23.70 | 0.567 | 0.299 |
| 1,048,576 | 2 | anisotropic | 28.01 | 23.22 | 2.189 | 0.301 |
| 1,048,576 | 3 | uniform | 23.35 | 24.89 | 1.010 | 0.370 |
| 1,048,576 | 3 | anisotropic | 23.40 | 24.57 | 4.243 | 0.326 |
| 1,048,576 | 6 | uniform | 28.40 | 27.80 | 0.922 | 0.947 |
| 1,048,576 | 6 | anisotropic | 28.24 | 27.72 | 0.481 | 0.483 |
| 1,048,576 | 16 | uniform | 52.65 | 31.27 | 5745.423 | 97.558 |
| 1,048,576 | 16 | anisotropic | 53.90 | 30.32 | 1087.967 | 1.681 |

From host input, trees of up to 8,192 points are built on the CPU. Times in ms:

| Points | CPU build | GPU build |
| ---: | ---: | ---: |
| 500 | 0.059 | 0.545 |
| 2,048 | 0.333 | 1.201 |
| 8,192 | 1.536 | 1.802 |
| 16,384 | 3.186 | 2.068 |

### Device functions in user kernels

8,192 queries against 65,536 points, one thread per query:

| Kernel | Before (ms) | After (ms) |
| --- | ---: | ---: |
| 3D `nearest` | 0.630 | 0.217 |
| 3D `radius_count`, r = 0.03 | 3.548 | 0.308 |
| 6D `nearest` | 7.733 | 2.004 |
| 6D `radius_count`, r = 0.18 | 53.925 | 4.778 |

### All k-NN cases

Uniform float32 data. `self-knn` queries indexed points with k = 1.

<details><summary>80 cases</summary>

| Operation | Points | Dims | Queries | k | Before (ms) | After (ms) | Speedup | numba-kdtree, 24 threads (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| knn | 65,536 | 3 | 32 | 1 | 0.288 | 0.193 | 1.49× | 0.211 |
| knn | 65,536 | 3 | 32 | 16 | 0.843 | 0.217 | 3.88× | 0.024 |
| knn | 65,536 | 3 | 32 | 64 | 2.202 | 0.246 | 8.95× | 0.178 |
| knn | 65,536 | 3 | 32 | 8 | 0.566 | 0.200 | 2.83× | 0.240 |
| knn | 65,536 | 3 | 2,047 | 1 | 0.395 | 0.244 | 1.62× | 0.323 |
| knn | 65,536 | 3 | 2,047 | 16 | 1.086 | 0.379 | 2.87× | 0.301 |
| knn | 65,536 | 3 | 2,047 | 64 | 3.034 | 0.891 | 3.41× | 1.019 |
| knn | 65,536 | 3 | 2,047 | 8 | 0.722 | 0.314 | 2.30× | 0.197 |
| knn | 65,536 | 3 | 2,048 | 1 | 0.308 | 0.244 | 1.26× | 0.300 |
| knn | 65,536 | 3 | 2,048 | 16 | 0.899 | 0.388 | 2.32× | 0.532 |
| knn | 65,536 | 3 | 2,048 | 64 | 2.371 | 0.887 | 2.67× | 1.137 |
| knn | 65,536 | 3 | 2,048 | 8 | 0.764 | 0.319 | 2.39× | 0.321 |
| knn | 65,536 | 3 | 8,192 | 1 | 0.767 | 0.450 | 1.70× | 0.572 |
| knn | 65,536 | 3 | 8,192 | 16 | 2.269 | 0.962 | 2.36× | 1.374 |
| knn | 65,536 | 3 | 8,192 | 64 | 6.029 | 2.839 | 2.12× | 3.547 |
| knn | 65,536 | 3 | 8,192 | 8 | 1.461 | 0.698 | 2.09× | 0.963 |
| knn | 65,536 | 6 | 32 | 1 | 1.085 | 0.276 | 3.93× | 0.254 |
| knn | 65,536 | 6 | 32 | 16 | 0.368 | 0.374 | 0.98× | 0.172 |
| knn | 65,536 | 6 | 32 | 64 | 0.587 | 0.567 | 1.04× | 0.286 |
| knn | 65,536 | 6 | 32 | 8 | 6.577 | 0.331 | 19.87× | 0.294 |
| knn | 65,536 | 6 | 2,047 | 1 | 3.489 | 0.475 | 7.35× | 0.660 |
| knn | 65,536 | 6 | 2,047 | 16 | 11.894 | 0.858 | 13.86× | 2.390 |
| knn | 65,536 | 6 | 2,047 | 64 | 25.461 | 2.155 | 11.81× | 3.355 |
| knn | 65,536 | 6 | 2,047 | 8 | 9.626 | 0.640 | 15.04× | 1.184 |
| knn | 65,536 | 6 | 2,048 | 1 | 0.347 | 0.453 | 0.77× | 0.715 |
| knn | 65,536 | 6 | 2,048 | 16 | 0.835 | 0.839 | 1.00× | 1.616 |
| knn | 65,536 | 6 | 2,048 | 64 | 2.209 | 2.140 | 1.03× | 3.315 |
| knn | 65,536 | 6 | 2,048 | 8 | 8.173 | 0.633 | 12.91× | 1.256 |
| knn | 65,536 | 6 | 8,192 | 1 | 6.562 | 1.133 | 5.79× | 1.819 |
| knn | 65,536 | 6 | 8,192 | 16 | 26.717 | 2.592 | 10.31× | 6.532 |
| knn | 65,536 | 6 | 8,192 | 64 | 56.504 | 7.910 | 7.14× | 18.175 |
| knn | 65,536 | 6 | 8,192 | 8 | 17.811 | 1.838 | 9.69× | 4.073 |
| knn | 1,048,576 | 3 | 32 | 1 | 0.302 | 0.204 | 1.48× | 0.296 |
| knn | 1,048,576 | 3 | 32 | 16 | 0.733 | 0.213 | 3.44× | 0.025 |
| knn | 1,048,576 | 3 | 32 | 64 | 2.218 | 0.240 | 9.24× | 0.171 |
| knn | 1,048,576 | 3 | 32 | 8 | 0.479 | 0.199 | 2.41× | 0.023 |
| knn | 1,048,576 | 3 | 2,047 | 1 | 0.410 | 0.260 | 1.58× | 0.384 |
| knn | 1,048,576 | 3 | 2,047 | 16 | 1.013 | 0.388 | 2.61× | 0.626 |
| knn | 1,048,576 | 3 | 2,047 | 64 | 2.899 | 0.922 | 3.14× | 1.382 |
| knn | 1,048,576 | 3 | 2,047 | 8 | 0.713 | 0.327 | 2.18× | 0.369 |
| knn | 1,048,576 | 3 | 2,048 | 1 | 0.451 | 0.261 | 1.73× | 0.377 |
| knn | 1,048,576 | 3 | 2,048 | 16 | 1.139 | 0.395 | 2.88× | 0.688 |
| knn | 1,048,576 | 3 | 2,048 | 64 | 3.271 | 0.918 | 3.56× | 1.476 |
| knn | 1,048,576 | 3 | 2,048 | 8 | 0.770 | 0.331 | 2.33× | 0.541 |
| knn | 1,048,576 | 3 | 8,192 | 1 | 0.819 | 0.465 | 1.76× | 0.773 |
| knn | 1,048,576 | 3 | 8,192 | 16 | 2.311 | 0.945 | 2.45× | 2.148 |
| knn | 1,048,576 | 3 | 8,192 | 64 | 6.483 | 2.958 | 2.19× | 5.080 |
| knn | 1,048,576 | 3 | 8,192 | 8 | 1.530 | 0.724 | 2.11× | 1.496 |
| knn | 1,048,576 | 6 | 32 | 1 | 2.121 | 0.250 | 8.48× | 0.277 |
| knn | 1,048,576 | 6 | 32 | 16 | 0.309 | 0.330 | 0.94× | 0.212 |
| knn | 1,048,576 | 6 | 32 | 64 | 0.470 | 0.486 | 0.97× | 0.131 |
| knn | 1,048,576 | 6 | 32 | 8 | 5.802 | 0.277 | 20.95× | 0.338 |
| knn | 1,048,576 | 6 | 2,047 | 1 | 5.444 | 0.537 | 10.14× | 1.399 |
| knn | 1,048,576 | 6 | 2,047 | 16 | 13.611 | 1.083 | 12.57× | 4.330 |
| knn | 1,048,576 | 6 | 2,047 | 64 | 33.271 | 2.515 | 13.23× | 8.890 |
| knn | 1,048,576 | 6 | 2,047 | 8 | 10.024 | 0.812 | 12.34× | 3.032 |
| knn | 1,048,576 | 6 | 2,048 | 1 | 0.425 | 0.551 | 0.77× | 1.320 |
| knn | 1,048,576 | 6 | 2,048 | 16 | 0.950 | 1.069 | 0.89× | 5.817 |
| knn | 1,048,576 | 6 | 2,048 | 64 | 2.266 | 2.521 | 0.90× | 8.461 |
| knn | 1,048,576 | 6 | 2,048 | 8 | 9.358 | 0.812 | 11.52× | 3.258 |
| knn | 1,048,576 | 6 | 8,192 | 1 | 9.086 | 1.461 | 6.22× | 4.562 |
| knn | 1,048,576 | 6 | 8,192 | 16 | 31.826 | 3.355 | 9.49× | 15.111 |
| knn | 1,048,576 | 6 | 8,192 | 64 | 77.391 | 8.775 | 8.82× | 33.840 |
| knn | 1,048,576 | 6 | 8,192 | 8 | 22.220 | 2.409 | 9.22× | 11.263 |
| self-knn | 65,536 | 3 | 32 | 1 | 0.201 | 0.195 | 1.03× | 0.016 |
| self-knn | 65,536 | 3 | 2,047 | 1 | 0.219 | 0.231 | 0.95× | 0.074 |
| self-knn | 65,536 | 3 | 2,048 | 1 | 0.209 | 0.238 | 0.88× | 0.225 |
| self-knn | 65,536 | 3 | 8,192 | 1 | 0.305 | 0.388 | 0.79× | 0.453 |
| self-knn | 65,536 | 6 | 32 | 1 | 1.085 | 0.188 | 5.77× | 0.129 |
| self-knn | 65,536 | 6 | 2,047 | 1 | 0.217 | 0.244 | 0.89× | 0.286 |
| self-knn | 65,536 | 6 | 2,048 | 1 | 57.183 | 0.244 | 234.36× | 0.347 |
| self-knn | 65,536 | 6 | 8,192 | 1 | 0.310 | 0.450 | 0.69× | 0.668 |
| self-knn | 1,048,576 | 3 | 32 | 1 | 0.204 | 0.189 | 1.08× | 0.016 |
| self-knn | 1,048,576 | 3 | 2,047 | 1 | 0.229 | 0.246 | 0.93× | 0.224 |
| self-knn | 1,048,576 | 3 | 2,048 | 1 | 0.229 | 0.248 | 0.92× | 0.274 |
| self-knn | 1,048,576 | 3 | 8,192 | 1 | 0.318 | 0.417 | 0.76× | 0.552 |
| self-knn | 1,048,576 | 6 | 32 | 1 | 0.219 | 0.186 | 1.18× | 0.016 |
| self-knn | 1,048,576 | 6 | 2,047 | 1 | 0.236 | 0.258 | 0.91× | 0.347 |
| self-knn | 1,048,576 | 6 | 2,048 | 1 | 915.135 | 0.271 | 3376.88× | 0.327 |
| self-knn | 1,048,576 | 6 | 8,192 | 1 | 0.310 | 0.470 | 0.66× | 0.524 |

</details>

### All radius cases

The radius is the median distance to the 8th (sparse) or 128th (medium) neighbor, or to the
neighbor at one tenth of the points (dense), over 32 pilot queries.

<details><summary>96 cases</summary>

| Operation | Points | Dims | Queries | | Before (ms) | After (ms) | Speedup | numba-kdtree, 24 threads (ms) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| count-dense | 4,096 | 3 | 32 |  | 3.046 | 0.254 | 11.99× | 0.218 |
| count-dense | 4,096 | 3 | 2,047 |  | 4.152 | 0.471 | 8.82× | 1.820 |
| count-dense | 4,096 | 3 | 2,048 |  | 4.042 | 0.476 | 8.49× | 1.793 |
| count-dense | 4,096 | 3 | 8,192 |  | 60.620 | 1.055 | 57.46× | 6.213 |
| count-dense | 4,096 | 6 | 32 |  | 6.277 | 0.284 | 22.10× | 0.360 |
| count-dense | 4,096 | 6 | 2,047 |  | 9.009 | 0.594 | 15.17× | 6.098 |
| count-dense | 4,096 | 6 | 2,048 |  | 9.052 | 0.616 | 14.69× | 7.087 |
| count-dense | 4,096 | 6 | 8,192 |  | 250.377 | 1.741 | 143.81× | 25.577 |
| count-dense | 65,536 | 3 | 32 |  | 31.244 | 0.406 | 76.96× | 0.390 |
| count-dense | 65,536 | 3 | 2,047 |  | 47.393 | 1.068 | 44.38× | 10.947 |
| count-dense | 65,536 | 3 | 2,048 |  | 2.591 | 1.044 | 2.48× | 14.463 |
| count-dense | 65,536 | 3 | 8,192 |  | 834.392 | 3.209 | 260.02× | 54.340 |
| count-dense | 65,536 | 6 | 32 |  | 98.194 | 1.170 | 83.93× | 2.268 |
| count-dense | 65,536 | 6 | 2,047 |  | 140.818 | 3.393 | 41.50× | 64.666 |
| count-dense | 65,536 | 6 | 2,048 |  | 4.193 | 3.546 | 1.18× | 68.668 |
| count-dense | 65,536 | 6 | 8,192 |  | 4040.593 | 11.977 | 337.36× | 263.108 |
| count-medium | 4,096 | 3 | 32 |  | 1.208 | 0.240 | 5.03× | 0.174 |
| count-medium | 4,096 | 3 | 2,047 |  | 2.004 | 0.414 | 4.84× | 1.031 |
| count-medium | 4,096 | 3 | 2,048 |  | 1.792 | 0.407 | 4.40× | 1.086 |
| count-medium | 4,096 | 3 | 8,192 |  | 23.133 | 0.914 | 25.31× | 3.632 |
| count-medium | 4,096 | 6 | 32 |  | 5.563 | 0.286 | 19.45× | 0.375 |
| count-medium | 4,096 | 6 | 2,047 |  | 7.927 | 0.526 | 15.07× | 3.830 |
| count-medium | 4,096 | 6 | 2,048 |  | 8.127 | 0.552 | 14.72× | 4.048 |
| count-medium | 4,096 | 6 | 8,192 |  | 187.919 | 1.388 | 135.39× | 20.262 |
| count-medium | 65,536 | 3 | 32 |  | 1.187 | 0.236 | 5.03× | 0.088 |
| count-medium | 65,536 | 3 | 2,047 |  | 1.898 | 0.433 | 4.38× | 1.312 |
| count-medium | 65,536 | 3 | 2,048 |  | 0.986 | 0.427 | 2.31× | 1.337 |
| count-medium | 65,536 | 3 | 8,192 |  | 26.360 | 0.962 | 27.40× | 4.470 |
| count-medium | 65,536 | 6 | 32 |  | 20.307 | 0.434 | 46.79× | 0.452 |
| count-medium | 65,536 | 6 | 2,047 |  | 24.989 | 0.808 | 30.93× | 7.185 |
| count-medium | 65,536 | 6 | 2,048 |  | 0.981 | 0.880 | 1.11× | 7.919 |
| count-medium | 65,536 | 6 | 8,192 |  | 385.200 | 2.235 | 172.35× | 29.646 |
| count-sparse | 4,096 | 3 | 32 |  | 0.381 | 0.259 | 1.47× | 0.252 |
| count-sparse | 4,096 | 3 | 2,047 |  | 0.712 | 0.363 | 1.96× | 0.555 |
| count-sparse | 4,096 | 3 | 2,048 |  | 0.637 | 0.373 | 1.71× | 0.532 |
| count-sparse | 4,096 | 3 | 8,192 |  | 3.914 | 0.787 | 4.97× | 1.819 |
| count-sparse | 4,096 | 6 | 32 |  | 2.651 | 0.268 | 9.89× | 0.291 |
| count-sparse | 4,096 | 6 | 2,047 |  | 3.640 | 0.440 | 8.27× | 1.472 |
| count-sparse | 4,096 | 6 | 2,048 |  | 3.227 | 0.431 | 7.49× | 1.460 |
| count-sparse | 4,096 | 6 | 8,192 |  | 28.650 | 0.974 | 29.41× | 7.742 |
| count-sparse | 65,536 | 3 | 32 |  | 0.381 | 0.234 | 1.63× | 0.187 |
| count-sparse | 65,536 | 3 | 2,047 |  | 0.651 | 0.393 | 1.66× | 0.722 |
| count-sparse | 65,536 | 3 | 2,048 |  | 0.904 | 0.407 | 2.22× | 0.908 |
| count-sparse | 65,536 | 3 | 8,192 |  | 5.146 | 0.849 | 6.06× | 1.991 |
| count-sparse | 65,536 | 6 | 32 |  | 4.368 | 0.314 | 13.91× | 0.292 |
| count-sparse | 65,536 | 6 | 2,047 |  | 6.079 | 0.502 | 12.11× | 2.308 |
| count-sparse | 65,536 | 6 | 2,048 |  | 0.541 | 0.513 | 1.05× | 2.577 |
| count-sparse | 65,536 | 6 | 8,192 |  | 49.187 | 1.207 | 40.75× | 8.533 |
| lists-dense | 4,096 | 3 | 32 |  | 6.365 | 0.466 | 13.66× | 0.289 |
| lists-dense | 4,096 | 3 | 2,047 |  | 8.123 | 0.577 | 14.08× | 1.874 |
| lists-dense | 4,096 | 3 | 2,048 |  | 7.935 | 0.577 | 13.75× | 1.899 |
| lists-dense | 4,096 | 3 | 8,192 |  | 111.696 | 1.060 | 105.37× | 7.035 |
| lists-dense | 4,096 | 6 | 32 |  | 13.415 | 0.509 | 26.36× | 0.370 |
| lists-dense | 4,096 | 6 | 2,047 |  | 18.116 | 0.916 | 19.78× | 7.189 |
| lists-dense | 4,096 | 6 | 2,048 |  | 18.411 | 0.901 | 20.43× | 8.641 |
| lists-dense | 4,096 | 6 | 8,192 |  | 454.996 | 2.296 | 198.17× | 28.344 |
| lists-dense | 65,536 | 3 | 32 |  | 64.145 | 0.822 | 78.04× | 0.451 |
| lists-dense | 65,536 | 3 | 2,047 |  | 98.437 | 1.975 | 49.84× | 17.013 |
| lists-dense | 65,536 | 3 | 2,048 |  | 4.460 | 1.882 | 2.37× | 14.996 |
| lists-dense | 65,536 | 3 | 8,192 |  | 1598.520 | 5.891 | 271.35× | 66.475 |
| lists-dense | 65,536 | 6 | 32 |  | 206.972 | 2.538 | 81.55× | 2.041 |
| lists-dense | 65,536 | 6 | 2,047 |  | 288.051 | 6.499 | 44.32× | 66.756 |
| lists-dense | 65,536 | 6 | 2,048 |  | 16.174 | 6.803 | 2.38× | 72.324 |
| lists-dense | 65,536 | 6 | 8,192 |  | 7766.270 | 22.097 | 351.46× | 293.579 |
| lists-medium | 4,096 | 3 | 32 |  | 2.494 | 0.487 | 5.12× | 0.324 |
| lists-medium | 4,096 | 3 | 2,047 |  | 3.300 | 0.482 | 6.85× | 1.191 |
| lists-medium | 4,096 | 3 | 2,048 |  | 3.296 | 0.492 | 6.70× | 1.246 |
| lists-medium | 4,096 | 3 | 8,192 |  | 41.266 | 0.733 | 56.30× | 3.921 |
| lists-medium | 4,096 | 6 | 32 |  | 11.570 | 0.530 | 21.83× | 0.383 |
| lists-medium | 4,096 | 6 | 2,047 |  | 16.136 | 0.753 | 21.43× | 4.066 |
| lists-medium | 4,096 | 6 | 2,048 |  | 16.438 | 0.762 | 21.57× | 4.046 |
| lists-medium | 4,096 | 6 | 8,192 |  | 325.701 | 1.691 | 192.61× | 18.591 |
| lists-medium | 65,536 | 3 | 32 |  | 2.480 | 0.462 | 5.37× | 0.133 |
| lists-medium | 65,536 | 3 | 2,047 |  | 3.481 | 0.511 | 6.81× | 1.398 |
| lists-medium | 65,536 | 3 | 2,048 |  | 1.277 | 0.514 | 2.48× | 1.436 |
| lists-medium | 65,536 | 3 | 8,192 |  | 45.771 | 0.824 | 55.55× | 4.602 |
| lists-medium | 65,536 | 6 | 32 |  | 41.454 | 0.857 | 48.37× | 0.514 |
| lists-medium | 65,536 | 6 | 2,047 |  | 50.077 | 1.263 | 39.65× | 7.166 |
| lists-medium | 65,536 | 6 | 2,048 |  | 3.794 | 1.362 | 2.79× | 7.978 |
| lists-medium | 65,536 | 6 | 8,192 |  | 691.199 | 3.195 | 216.34× | 29.650 |
| lists-sparse | 4,096 | 3 | 32 |  | 0.749 | 0.504 | 1.49× | 0.289 |
| lists-sparse | 4,096 | 3 | 2,047 |  | 0.950 | 0.475 | 2.00× | 0.621 |
| lists-sparse | 4,096 | 3 | 2,048 |  | 0.897 | 0.453 | 1.98× | 0.523 |
| lists-sparse | 4,096 | 3 | 8,192 |  | 5.232 | 0.517 | 10.12× | 2.094 |
| lists-sparse | 4,096 | 6 | 32 |  | 5.266 | 0.484 | 10.88× | 0.272 |
| lists-sparse | 4,096 | 6 | 2,047 |  | 6.942 | 0.541 | 12.83× | 1.655 |
| lists-sparse | 4,096 | 6 | 2,048 |  | 6.092 | 0.510 | 11.95× | 1.538 |
| lists-sparse | 4,096 | 6 | 8,192 |  | 44.234 | 0.853 | 51.86× | 5.950 |
| lists-sparse | 65,536 | 3 | 32 |  | 0.751 | 0.459 | 1.64× | 0.160 |
| lists-sparse | 65,536 | 3 | 2,047 |  | 0.911 | 0.449 | 2.03× | 0.713 |
| lists-sparse | 65,536 | 3 | 2,048 |  | 0.991 | 0.462 | 2.15× | 0.889 |
| lists-sparse | 65,536 | 3 | 8,192 |  | 6.504 | 0.564 | 11.53× | 2.147 |
| lists-sparse | 65,536 | 6 | 32 |  | 8.820 | 0.565 | 15.61× | 0.340 |
| lists-sparse | 65,536 | 6 | 2,047 |  | 11.802 | 0.660 | 17.88× | 2.362 |
| lists-sparse | 65,536 | 6 | 2,048 |  | 2.423 | 0.666 | 3.64× | 2.606 |
| lists-sparse | 65,536 | 6 | 8,192 |  | 72.550 | 1.223 | 59.32× | 8.441 |

</details>
