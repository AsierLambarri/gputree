// Time cudaKDTree on the shapes of benchmarks/suite.py and benchmarks/heavy.py.
//
// cudaKDTree: https://github.com/ingowald/cudaKDTree, commit 37ce4c3. Each point
// carries its original index, as in gputree, so results report original indices.
//
// Build and run:
//
//   nvcc -O3 -std=c++17 -arch=sm_89 --expt-relaxed-constexpr -I/path/to/cudaKDTree cudakdtree.cu -o cudakdtree
//   ./cudakdtree [all|build|query|self|traversal]
//
// The program prints one JSON object per line.
#include "cukd/builder.h"
#include "cukd/fcp.h"
#include "cukd/knn.h"
#include "cukd/traverse-cct.h"
#include "cukd/traverse-default-stack-based.h"
#include "cukd/traverse-stack-free.h"
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace cukd;

template <typename P> struct PID { P p; int id; };

template <typename P> struct PID_traits : public default_data_traits<P> {
  using point_t = P;
  using point_traits = cukd::point_traits<P>;
  using data_t = PID<P>;
  using scalar_t = typename point_traits::scalar_t;
  static inline __both__ const P &get_point(const data_t &n) { return n.p; }
  static inline __both__ scalar_t get_coord(const data_t &n, int d) {
    return point_traits::get_coord(n.p, d);
  }
  enum { has_explicit_dim = false };
  static inline __both__ int get_dim(const data_t &) { return -1; }
  static inline __both__ void set_dim(data_t &, int) {}
};

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

// ---------------------------------------------------------------- kernels
template <typename P, int MODE>
__global__ void k_fcp(const PID<P> *tree, int n, const box_t<P> *bounds, const P *q, int nq,
                      int *ids, float *dist) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq) return;
  P qp = q[t];
  int i = MODE == 0   ? stackBased::fcp<PID<P>, PID_traits<P>>(qp, tree, n)
          : MODE == 1 ? cct::fcp<PID<P>, PID_traits<P>>(qp, *bounds, tree, n)
                      : stackFree::fcp<PID<P>, PID_traits<P>>(qp, tree, n, FcpSearchParams{});
  ids[t] = i < 0 ? -1 : tree[i].id;
  dist[t] = i < 0 ? INFINITY : sqrtf(sqrDistance(tree[i].p, qp));
}

template <typename P, typename CL, int MODE>
__global__ void k_knn(const PID<P> *tree, int n, const box_t<P> *bounds, const P *q, int nq,
                      int *ids, float *dist) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq) return;
  P qp = q[t];
  CL result(INFINITY);
  if (MODE == 0) stackBased::knn<CL, PID<P>, PID_traits<P>>(result, qp, tree, n);
  else if (MODE == 1) cct::knn<CL, PID<P>, PID_traits<P>>(result, qp, *bounds, tree, n);
  else stackFree::knn<CL, PID<P>, PID_traits<P>>(result, qp, tree, n);
  for (int i = 0; i < CL::num_k; i++) {
    int j = result.get_pointID(i);
    ids[(size_t)t * CL::num_k + i] = j < 0 ? -1 : tree[j].id;
    dist[(size_t)t * CL::num_k + i] = sqrtf(result.get_dist2(i));
  }
}

struct CountResult {
  float r2, cull;
  int count;
  __device__ float initialCullDist2() const { return cull; }
  __device__ float processCandidate(int, float d2) { if (d2 <= r2) count++; return cull; }
};

template <typename P> struct FillResult {
  float r2, cull;
  const PID<P> *tree;
  int *out;
  int pos;
  __device__ float initialCullDist2() const { return cull; }
  __device__ float processCandidate(int i, float d2) {
    if (d2 <= r2) out[pos++] = tree[i].id;
    return cull;
  }
};

template <typename P, typename R, int MODE>
__device__ void walk(R &r, const PID<P> *tree, int n, const box_t<P> *bounds, P qp) {
  if (MODE == 0) traverse_default<R, PID<P>, PID_traits<P>>(r, qp, tree, n);
  else if (MODE == 1) traverse_cct<R, PID<P>, PID_traits<P>>(r, qp, *bounds, tree, n);
  else traverse_stack_free<R, PID<P>, PID_traits<P>>(r, qp, tree, n);
}

template <typename P, int MODE>
__global__ void k_count(const PID<P> *tree, int n, const box_t<P> *bounds, const P *q, int nq,
                        float radius, int *counts) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq) return;
  float r2 = radius * radius;
  CountResult r{r2, nextafterf(r2, INFINITY), 0};
  walk<P, CountResult, MODE>(r, tree, n, bounds, q[t]);
  counts[t] = r.count;
}

template <typename P, int MODE>
__global__ void k_fill(const PID<P> *tree, int n, const box_t<P> *bounds, const P *q, int nq,
                       float radius, const int *offsets, int *out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nq) return;
  float r2 = radius * radius;
  FillResult<P> r{r2, nextafterf(r2, INFINITY), tree, out, offsets[t]};
  walk<P, FillResult<P>, MODE>(r, tree, n, bounds, q[t]);
}

// ---------------------------------------------------------------- helpers
static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename F> double median_ms(F f, int repeat) {
  f();
  CK(cudaDeviceSynchronize());
  std::vector<double> s;
  for (int i = 0; i < repeat; i++) {
    double t = now();
    f();
    CK(cudaDeviceSynchronize());
    s.push_back(1e3 * (now() - t));
  }
  std::sort(s.begin(), s.end());
  return s[s.size() / 2];
}

static void emit(const std::string &name, const std::string &variant, double ms, const char *check) {
  printf("{\"case\": \"%s\", \"variant\": \"%s\", \"ms\": %.4f, \"check\": \"%s\"}\n", name.c_str(),
         variant.c_str(), ms, check);
  fflush(stdout);
}

static std::vector<float> uniform(std::mt19937 &rng, size_t count) {
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<float> v(count);
  for (auto &x : v) x = u(rng);
  return v;
}

template <typename P> struct Bench {
  enum { D = point_traits<P>::num_dims };
  int n = 0;
  std::vector<float> host;  // n x D original points
  PID<P> *src = nullptr, *tree = nullptr;
  box_t<P> *bounds = nullptr;

  void setup(std::mt19937 &rng, int count) {
    n = count;
    host = uniform(rng, (size_t)n * D);
    std::vector<PID<P>> pts(n);
    for (int i = 0; i < n; i++) {
      float *f = reinterpret_cast<float *>(&pts[i].p);
      for (int d = 0; d < D; d++) f[d] = host[(size_t)i * D + d];
      pts[i].id = i;
    }
    CK(cudaMalloc(&src, n * sizeof(PID<P>)));
    CK(cudaMalloc(&tree, n * sizeof(PID<P>)));
    CK(cudaMalloc(&bounds, sizeof(box_t<P>)));
    CK(cudaMemcpy(src, pts.data(), n * sizeof(PID<P>), cudaMemcpyHostToDevice));
  }
  void build() {
    CK(cudaMemcpy(tree, src, n * sizeof(PID<P>), cudaMemcpyDeviceToDevice));
    buildTree<PID<P>, PID_traits<P>>(tree, n, bounds);
  }
  void release() { cudaFree(src); cudaFree(tree); cudaFree(bounds); }

  // brute-force k-th distance and radius count for the first `check` queries
  float kth(const float *qp, int k) const {
    std::vector<float> d(n);
    for (int i = 0; i < n; i++) {
      float s = 0;
      for (int a = 0; a < D; a++) { float t = host[(size_t)i * D + a] - qp[a]; s += t * t; }
      d[i] = s;
    }
    std::nth_element(d.begin(), d.begin() + (k - 1), d.end());
    return sqrtf(d[k - 1]);
  }
  int within(const float *qp, float r) const {
    int c = 0;
    for (int i = 0; i < n; i++) {
      float s = 0;
      for (int a = 0; a < D; a++) { float t = host[(size_t)i * D + a] - qp[a]; s += t * t; }
      c += s <= r * r;
    }
    return c;
  }

  template <typename Launch>
  void knn_variant(const std::string &name, const std::string &variant, Launch launch, int nq, int k,
                   const std::vector<float> &qhost, const std::vector<float> &expect, int repeat) {
    int *ids; float *dist;
    CK(cudaMalloc(&ids, (size_t)nq * k * sizeof(int)));
    CK(cudaMalloc(&dist, (size_t)nq * k * sizeof(float)));
    double ms = median_ms([&] { launch(ids, dist); }, repeat);
    std::vector<float> got((size_t)expect.size() * k);
    CK(cudaMemcpy(got.data(), dist, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true;
    for (size_t i = 0; i < expect.size(); i++) {
      float worst = *std::max_element(got.begin() + i * k, got.begin() + (i + 1) * k);
      ok &= fabsf(worst - expect[i]) <= 1e-5f * std::max(1.f, expect[i]);
    }
    emit(name, variant, ms, ok ? "ok" : "MISMATCH");
    cudaFree(ids); cudaFree(dist);
  }

  void queries(const std::string &tag, const std::vector<float> &qhost, int nq, const int *ks, int nks,
               float radius, int repeat, bool fixed16 = true, bool cct = true,
               bool stackfree = false) {
    P *q;
    CK(cudaMalloc(&q, (size_t)nq * sizeof(P)));
    CK(cudaMemcpy(q, qhost.data(), (size_t)nq * sizeof(P), cudaMemcpyHostToDevice));
    const int checks = 2, B = 128, G = (nq + B - 1) / B;
    for (int ki = 0; ki < nks; ki++) {
      int k = ks[ki];
      std::string name = "knn_" + tag + "_k" + std::to_string(k);
      std::vector<float> expect;
      for (int c = 0; c < checks; c++) expect.push_back(kth(&qhost[(size_t)c * D], k));
      auto run = [&](const char *v, auto kernel) {
        knn_variant(name, v, [&](int *ids, float *d) {
          kernel<<<G, B>>>(tree, n, bounds, q, nq, ids, d);
        }, nq, k, qhost, expect, repeat);
      };
      if (k == 1) {
        run("fcp_stack", k_fcp<P, 0>);
        if (cct) run("fcp_cct", k_fcp<P, 1>);
        if (stackfree) run("fcp_stackfree", k_fcp<P, 2>);
      } else if (k == 16) {
        if (fixed16) {
          run("fixed_stack", k_knn<P, FixedCandidateList<16>, 0>);
          run("fixed_cct", k_knn<P, FixedCandidateList<16>, 1>);
        }
        run("heap_stack", k_knn<P, HeapCandidateList<16>, 0>);
        if (cct) run("heap_cct", k_knn<P, HeapCandidateList<16>, 1>);
        if (stackfree) run("heap_stackfree", k_knn<P, HeapCandidateList<16>, 2>);
      } else if (k == 64) {
        run("heap_stack", k_knn<P, HeapCandidateList<64>, 0>);
        run("heap_cct", k_knn<P, HeapCandidateList<64>, 1>);
      }
    }
    if (radius > 0) {
      int expect0 = within(&qhost[0], radius);
      int *counts, *offsets, *out;
      CK(cudaMalloc(&counts, (size_t)nq * sizeof(int)));
      CK(cudaMalloc(&offsets, (size_t)(nq + 1) * sizeof(int)));
      auto lists = [&](const char *v, auto count_kernel, auto fill_kernel) {
        count_kernel<<<G, B>>>(tree, n, bounds, q, nq, radius, counts);
        CK(cudaDeviceSynchronize());
        int c0;
        CK(cudaMemcpy(&c0, counts, sizeof(int), cudaMemcpyDeviceToHost));
        double count_ms = median_ms([&] { count_kernel<<<G, B>>>(tree, n, bounds, q, nq, radius, counts); }, repeat);
        emit("count_" + tag, v, count_ms, c0 == expect0 ? "ok" : "MISMATCH");
        thrust::device_ptr<int> c(counts), o(offsets);
        thrust::exclusive_scan(c, c + nq + 0, o);
        int last, lastc;
        CK(cudaMemcpy(&last, offsets + nq - 1, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&lastc, counts + nq - 1, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMalloc(&out, (size_t)(last + lastc + 1) * sizeof(int)));
        // count, scan, read the total, allocate and fill: what a CSR radius query has to do
        double ms = median_ms([&] {
          count_kernel<<<G, B>>>(tree, n, bounds, q, nq, radius, counts);
          thrust::exclusive_scan(c, c + nq, o);
          int total;
          CK(cudaMemcpy(&total, offsets + nq - 1, sizeof(int), cudaMemcpyDeviceToHost));
          fill_kernel<<<G, B>>>(tree, n, bounds, q, nq, radius, offsets, out);
        }, repeat);
        emit("lists_" + tag, v, ms, c0 == expect0 ? "ok" : "MISMATCH");
        cudaFree(out);
      };
      lists("stack", k_count<P, 0>, k_fill<P, 0>);
      if (cct) lists("cct", k_count<P, 1>, k_fill<P, 1>);
      if (stackfree) lists("stackfree", k_count<P, 2>, k_fill<P, 2>);
      cudaFree(counts); cudaFree(offsets);
    }
    cudaFree(q);
  }
};

template <typename P> void build_case(std::mt19937 &rng, int n) {
  Bench<P> b;
  b.setup(rng, n);
  double ms = median_ms([&] { b.build(); }, 5);
  emit("build_" + std::to_string(n) + "_" + std::to_string((int)Bench<P>::D), "thrust", ms, "-");
  b.release();
}

template <typename P> void query_cases(std::mt19937 &rng, int n, float radius) {
  Bench<P> b;
  b.setup(rng, n);
  b.build();
  CK(cudaDeviceSynchronize());
  const int ks[3] = {1, 16, 64};
  for (int nq : {2048, 16384}) {
    auto qh = uniform(rng, (size_t)nq * Bench<P>::D);
    b.queries(std::to_string(n) + "_" + std::to_string((int)Bench<P>::D) + "_" + std::to_string(nq), qh, nq,
              ks, 3, radius, 9);
  }
  b.release();
}

template <typename P> void self_cases(std::mt19937 &rng, int n, float radius) {
  Bench<P> b;
  b.setup(rng, n);
  b.build();
  CK(cudaDeviceSynchronize());
  const int ks[1] = {16};
  b.queries("self_" + std::to_string(n) + "_" + std::to_string((int)Bench<P>::D), b.host, n, ks, 1, radius, 5,
            false);
  b.release();
}

// The point 5 matrix of TRAVERSAL_PLAN.md: 1M and 10M points, 16K and 262K
// queries and self-queries of every point, k = 1 and 16 (heap list only),
// and radius searches with about 32 matches per query; stack, CCT and
// stack-free walks.
template <typename P> void traversal_cases(std::mt19937 &rng, int n, float radius) {
  Bench<P> b;
  b.setup(rng, n);
  b.build();
  CK(cudaDeviceSynchronize());
  const int ks[2] = {1, 16};
  std::string size = n == (1 << 20) ? "1M" : std::to_string(n / 1000000) + "M";
  for (int nq : {16384, 262144}) {
    auto qh = uniform(rng, (size_t)nq * Bench<P>::D);
    b.queries(size + "_" + std::to_string((int)Bench<P>::D) + "_" + std::to_string(nq), qh, nq, ks, 2,
              radius, 9, false, true, true);
  }
  const int self_k[1] = {16};
  b.queries("self_" + size + "_" + std::to_string((int)Bench<P>::D), b.host, n, self_k, 1, radius,
            n > (1 << 20) ? 1 : 3, false, true, true);
  b.release();
}

int main(int argc, char **argv) {
  std::string part = argc > 1 ? argv[1] : "all";
  std::mt19937 rng(22);
  using P6 = vec_float<6>;
  if (part == "all" || part == "build") {
    build_case<float3>(rng, 65536);
    build_case<P6>(rng, 65536);
    build_case<float3>(rng, 1 << 20);
    build_case<P6>(rng, 1 << 20);
    build_case<float3>(rng, 1 << 22);
  }
  if (part == "all" || part == "query") {
    query_cases<P6>(rng, 65536, 0.18f);
    query_cases<P6>(rng, 1 << 20, 0.18f);
    query_cases<float3>(rng, 65536, 0.03f);
  }
  if (part == "traversal") {
    traversal_cases<float3>(rng, 1 << 20, 0.02f);
    traversal_cases<P6>(rng, 1 << 20, 0.14f);
    traversal_cases<float3>(rng, 10000000, 0.0093f);
    traversal_cases<P6>(rng, 10000000, 0.095f);
  }
  if (part == "all" || part == "self") {
    self_cases<float3>(rng, 1 << 20, 0.01f);
    self_cases<P6>(rng, 1 << 20, 0.08f);
  }
  return 0;
}
