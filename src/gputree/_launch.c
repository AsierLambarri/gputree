#include <cuda.h>
#include <stdint.h>

/* Match the flattened Numba CUDA ABI for C-contiguous device arrays. */
typedef struct {
    uint64_t null;
    int64_t length, itemsize;
    CUdeviceptr data;
    int64_t rows, cols, row_stride, col_stride;
} Array;

static Array array(CUdeviceptr data, int64_t rows, int64_t cols, int64_t itemsize) {
    return (Array){0, rows * cols, itemsize, data, rows, cols, cols * itemsize, itemsize};
}

#define COMMON(a) &(a).null, &(a).null, &(a).length, &(a).itemsize, &(a).data
#define ONE(a) COMMON(a), &(a).rows, &(a).itemsize
#define TWO(a) COMMON(a), &(a).rows, &(a).cols, &(a).row_stride, &(a).col_stride

enum { NEAREST, COUNT, FILL };

typedef struct {
    uint64_t context, stream;
    uint64_t nearest, count, fill;
    uint64_t points, indices, axes;
    int64_t n, m, height, itemsize;
} State;

int gputree_launch(const State *state, int mode, int64_t nq, int64_t width,
                  const void *queries, const void *radii, double p, double bound,
                  void *first, void *second, void *third) {
    if (nq == 0 || (mode == FILL && width == 0))
        return CUDA_SUCCESS;
    CUstream stream = (CUstream)(uintptr_t)state->stream;
    CUcontext old_context;
    CUresult result = cuCtxPushCurrent((CUcontext)(uintptr_t)state->context);
    if (result != CUDA_SUCCESS)
        return result;

    CUdeviceptr q = 0, r = 0, a = 0, b = 0, c = 0;
    size_t queries_bytes = nq * state->m * state->itemsize;
    size_t results_bytes = nq * width * sizeof(int64_t);
    size_t count_bytes = nq * sizeof(int64_t);
    size_t offsets_bytes = (nq + 1) * sizeof(int64_t);
    size_t indices_bytes = width * sizeof(int64_t);
    unsigned int blocks = (nq + 127) / 128;
    Array points = array(state->points, state->n, state->m, state->itemsize);
    Array ids = array(state->indices, state->n, 1, 8);
    Array axes = array(state->axes, state->height, 1, 8);

#define CHECK(call) do { result = (call); if (result != CUDA_SUCCESS) goto cleanup; } while (0)
    CHECK(cuMemAlloc(&q, queries_bytes));
    CHECK(cuMemcpyHtoD(q, queries, queries_bytes));
    Array query = array(q, nq, state->m, state->itemsize);
    if (mode == NEAREST) {
        CHECK(cuMemAlloc(&a, results_bytes));
        CHECK(cuMemAlloc(&b, results_bytes));
        CHECK(cuMemAlloc(&c, count_bytes));
        Array dists = array(a, nq, width, 8);
        Array matches = array(b, nq, width, 8);
        Array counts = array(c, nq, 1, 8);
        uint8_t inclusive = bound == __builtin_inf();
        void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(query), &p, &bound,
                        &inclusive, TWO(dists), TWO(matches), ONE(counts)};
        CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->nearest, blocks, 1, 1,
                             128, 1, 1, 0, stream, args, NULL));
        CHECK(cuStreamSynchronize(stream));
        CHECK(cuMemcpyDtoH(first, a, results_bytes));
        CHECK(cuMemcpyDtoH(second, b, results_bytes));
        CHECK(cuMemcpyDtoH(third, c, count_bytes));
    } else {
        CHECK(cuMemAlloc(&r, count_bytes));
        CHECK(cuMemcpyHtoD(r, radii, count_bytes));
        Array radius = array(r, nq, 1, 8);
        if (mode == COUNT) {
            CHECK(cuMemAlloc(&a, count_bytes));
            Array counts = array(a, nq, 1, 8);
            void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(query), ONE(radius), &p, ONE(counts)};
            CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->count, blocks, 1, 1,
                                 128, 1, 1, 0, stream, args, NULL));
            CHECK(cuStreamSynchronize(stream));
            CHECK(cuMemcpyDtoH(first, a, count_bytes));
        } else {
            CHECK(cuMemAlloc(&a, offsets_bytes));
            CHECK(cuMemAlloc(&b, indices_bytes));
            CHECK(cuMemcpyHtoD(a, first, offsets_bytes));
            Array offsets = array(a, nq + 1, 1, 8);
            Array matches = array(b, width, 1, 8);
            void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(query), ONE(radius),
                            &p, ONE(offsets), ONE(matches)};
            CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->fill, blocks, 1, 1,
                                 128, 1, 1, 0, stream, args, NULL));
            CHECK(cuStreamSynchronize(stream));
            CHECK(cuMemcpyDtoH(second, b, indices_bytes));
        }
    }
cleanup:
    if (q) cuMemFree(q);
    if (r) cuMemFree(r);
    if (a) cuMemFree(a);
    if (b) cuMemFree(b);
    if (c) cuMemFree(c);
    CUresult pop_result = cuCtxPopCurrent(&old_context);
    return result == CUDA_SUCCESS ? pop_result : result;
}
