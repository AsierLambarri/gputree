# gputree

**Exact balanced k-d trees for NVIDIA GPUs and multi-core CPUs — from Python,
`@numba.njit`, and `@numba_cuda_mlir.cuda.jit`.**

[![PyPI](https://img.shields.io/pypi/v/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![Python](https://img.shields.io/pypi/pyversions/gpu-kdtree)](https://pypi.org/project/gpu-kdtree/)
[![License: GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-blue)](https://github.com/AsierLambarri/gputree/blob/main/LICENSE)

`gputree` builds a single balanced box-tree representation shared across GPU
and CPU backends, exposing drop-in [`numba-kdtree`](https://github.com/mortacious/numba-kdtree)
and [`scikit-learn`](https://scikit-learn.org)-style APIs alongside low-level
`@njit` and CUDA kernel primitives.

> **Status:** Early pre-1.0 alpha (`0.20.x`). APIs and internals are still
> evolving.

## Key Features

- **Unified GPU & CPU backends:** `gpuKDTree` (aliased as `KDTree`) runs on
  NVIDIA GPUs; `cpuKDTree` runs across all CPU cores via
  `@numba.njit(parallel=True)` with zero CUDA dependencies. Move trees between
  RAM and VRAM without rebuilding via `.to_gpu()` / `.to_cpu()`.
- **Drop-in APIs:** mirrors `numba-kdtree` at top level and
  `sklearn.neighbors.KDTree` under `gputree.sklearn` (without requiring
  `scikit-learn`).
- **Compiled workflows:** zero-allocation `@njit(nogil=True)` primitives and
  read-only views in `gputree.cpu`; device-resident async batches, per-thread
  CUDA device functions, and in-kernel block builders in `gputree.cuda`.
- **Exact float32 Euclidean searches:** k-NN, radius lists, and radius counts
  over one shared balanced box-tree layout across CPU and GPU.

## Installation

```sh
pip install gpu-kdtree
```

Published on PyPI as `gpu-kdtree` and imported as `gputree`.

- **CPU (`cpuKDTree`):** Linux, macOS, and Windows; Python `>= 3.12`, NumPy
  `>= 2.0`, Numba `>= 0.68`.
- **GPU (`gpuKDTree`, `gputree.cuda`):** Linux with an NVIDIA GPU and CUDA 13
  driver (`>= r580`); pulls in `numba-cuda-mlir[cu13]` and `cuda-core[cu13]`
  automatically on Linux.

## Quick Start

### GPU (`gpuKDTree`)

```python
import numpy as np
from gputree import gpuKDTree

rng = np.random.default_rng(0)
points = rng.random((100_000, 3), dtype=np.float32)
queries = rng.random((10_000, 3), dtype=np.float32)

tree = gpuKDTree(points)
d2, indices, counts = tree.query(queries, k=16)        # squared distances
neighbors, r_counts = tree.query_radius(queries, 0.05) # gputree.Rows views
```

### CPU (`cpuKDTree`, no GPU required)

```python
import numba
import numpy as np
from gputree import cpuKDTree

numba.set_num_threads(8)
rng = np.random.default_rng(0)
points = rng.random((100_000, 3), dtype=np.float32)
queries = rng.random((10_000, 3), dtype=np.float32)

tree = cpuKDTree(points)
d2, indices, counts = tree.query(queries, k=16)        # squared distances
neighbors, r_counts = tree.query_radius(queries, 0.05) # gputree.Rows views
```

> **Note:** Returned distances are **squared** Euclidean `float32` distances
> across all interfaces (apply `np.sqrt` for plain distances). Inputs `r` and
> `distance_upper_bound` remain plain distances.

## Documentation & Development

- [Usage & API Guide](https://github.com/AsierLambarri/gputree/blob/main/docs/USAGE.md) — `Rows`, `@njit` & `gputree.cpu`, `gputree.sklearn`, `gputree.cuda` batches/kernels, and conventions.
- [Architecture (`DESIGN.md`)](https://github.com/AsierLambarri/gputree/blob/main/DESIGN.md) — box-tree layout, GPU/CPU builders, traversals, and memory pools.
- [Benchmarks (`benchmarks/RESULTS.md`)](https://github.com/AsierLambarri/gputree/blob/main/benchmarks/RESULTS.md) — GPU & CPU timings and scaling vs `scipy`, `numba-kdtree`, and `cudaKDTree`.
- [Example Notebook](https://github.com/AsierLambarri/gputree/blob/main/examples/gputree_tour.ipynb) · [Changelog](https://github.com/AsierLambarri/gputree/blob/main/CHANGELOG.md)

Run the test suite locally:

```sh
pip install -e ".[test]"
python -m unittest discover -s tests -v
```

## License

Licensed under [GPL-3.0](https://github.com/AsierLambarri/gputree/blob/main/LICENSE).
Thread-per-query CUDA traversals and candidate lists are adapted from
[cudaKDTree](https://github.com/ingowald/cudaKDTree) by Ingo Wald under the
Apache-2.0 license ([`NOTICE`](https://github.com/AsierLambarri/gputree/blob/main/NOTICE),
[`LICENSES/Apache-2.0.txt`](https://github.com/AsierLambarri/gputree/blob/main/LICENSES/Apache-2.0.txt)).
