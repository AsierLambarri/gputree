#include <cuda.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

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
enum { QUERY, RADII, DISTANCES, MATCHES, COUNTS, OFFSETS, FLAT, SLOT_COUNT };

#define WORKSPACE_LIMIT (32u * 1024u * 1024u)

typedef struct {
    CUdeviceptr data;
    size_t capacity;
} Buffer;

typedef struct {
    CUcontext context;
    pthread_mutex_t mutex;
    Buffer slots[SLOT_COUNT];
    size_t capacity;
    uint64_t generation, inputs_generation;
    int64_t inputs_rows;
} Workspace;

typedef struct {
    uint64_t context, stream;
    uint64_t nearest, count, fill;
    uint64_t points, indices, axes;
    int64_t n, m, height, itemsize;
    uint64_t lower, upper;
    int64_t internal;
    uint64_t workspace, ready;
} State;

Workspace *gputree_workspace_new(uint64_t context) {
    Workspace *workspace = calloc(1, sizeof(*workspace));
    if (!workspace)
        return NULL;
    if (pthread_mutex_init(&workspace->mutex, NULL)) {
        free(workspace);
        return NULL;
    }
    workspace->context = (CUcontext)(uintptr_t)context;
    return workspace;
}

void gputree_workspace_free(Workspace *workspace) {
    CUcontext old_context;
    if (cuCtxPushCurrent(workspace->context) == CUDA_SUCCESS) {
        for (int i = 0; i < SLOT_COUNT; ++i)
            if (workspace->slots[i].data)
                cuMemFree(workspace->slots[i].data);
        cuCtxPopCurrent(&old_context);
    }
    pthread_mutex_destroy(&workspace->mutex);
    free(workspace);
}

static CUresult buffer(Workspace *workspace, int i, size_t bytes,
                       CUdeviceptr *data, CUdeviceptr *temporary) {
    if (workspace) {
        Buffer *slot = &workspace->slots[i];
        if (bytes <= slot->capacity) {
            *data = slot->data;
            return CUDA_SUCCESS;
        }
        size_t limit = WORKSPACE_LIMIT - workspace->capacity + slot->capacity;
        if (bytes <= limit) {
            size_t capacity = slot->capacity ? slot->capacity : 256;
            while (capacity < bytes)
                capacity *= 2;
            if (capacity > limit)
                capacity = limit;
            CUdeviceptr replacement;
            CUresult result = cuMemAlloc(&replacement, capacity);
            if (result == CUDA_SUCCESS) {
                if (slot->data) {
                    result = cuMemFree(slot->data);
                    if (result != CUDA_SUCCESS) {
                        cuMemFree(replacement);
                        return result;
                    }
                }
                workspace->capacity += capacity - slot->capacity;
                *slot = (Buffer){replacement, capacity};
                *data = replacement;
                return CUDA_SUCCESS;
            }
            if (result != CUDA_ERROR_OUT_OF_MEMORY)
                return result;
        }
    }
    CUresult result = cuMemAlloc(temporary, bytes);
    if (result == CUDA_SUCCESS)
        *data = *temporary;
    return result;
}

static int size_for(int64_t rows, int64_t cols, size_t itemsize, size_t *bytes) {
    if (rows < 0 || cols <= 0 || !itemsize || rows > INT64_MAX / cols ||
        (uint64_t)cols > INT64_MAX / itemsize || (uint64_t)(rows * cols) > SIZE_MAX / itemsize)
        return 0;
    *bytes = (size_t)(rows * cols) * itemsize;
    return 1;
}

int gputree_launch(const State *state, int mode, int64_t nq, int64_t width,
                  const void *queries, const void *radii, double p, double bound,
                  void *first, void *second, void *third, uint64_t *token) {
    Workspace *workspace = (Workspace *)(uintptr_t)state->workspace;
    if (workspace && pthread_mutex_lock(&workspace->mutex))
        return CUDA_ERROR_UNKNOWN;
    uint64_t generation = 0;
    int reuse_inputs = 0;
    if (workspace) {
        reuse_inputs = mode == FILL && *token && *token == workspace->inputs_generation &&
                       nq == workspace->inputs_rows;
        workspace->inputs_generation = 0;
        if (++workspace->generation == 0)
            ++workspace->generation;
        generation = workspace->generation;
    }
    if (mode == COUNT)
        *token = 0;

    CUresult result = CUDA_SUCCESS;
    if (nq == 0 || (mode == FILL && width == 0))
        goto unlock;
    size_t bytes[SLOT_COUNT] = {0};
    int64_t blocks = nq > 0 ? 1 + (nq - 1) / 128 : 0;
    if (mode < NEAREST || mode > FILL || blocks == 0 || blocks > INT32_MAX ||
        !size_for(nq, state->m, state->itemsize, &bytes[QUERY]) ||
        !size_for(nq, 1, sizeof(int64_t), &bytes[COUNTS]) ||
        (mode == NEAREST && !size_for(nq, width, sizeof(int64_t), &bytes[MATCHES])) ||
        (mode == FILL && (nq == INT64_MAX ||
          !size_for(nq + 1, 1, sizeof(int64_t), &bytes[OFFSETS]) ||
          !size_for(width, 1, sizeof(int64_t), &bytes[FLAT])))) {
        result = CUDA_ERROR_INVALID_VALUE;
        goto unlock;
    }
    if (mode == NEAREST) {
        bytes[DISTANCES] = bytes[MATCHES];
    } else {
        bytes[RADII] = bytes[COUNTS];
        if (mode == FILL)
            bytes[COUNTS] = 0;
    }

    CUstream stream = (CUstream)(uintptr_t)state->stream;
    CUcontext old_context;
    result = cuCtxPushCurrent((CUcontext)(uintptr_t)state->context);
    if (result != CUDA_SUCCESS)
        goto unlock;

    CUdeviceptr data[SLOT_COUNT] = {0}, temporary[SLOT_COUNT] = {0};
    int used_temporary = 0, submitted = 0;
    int legacy_copies = !workspace && stream == NULL;
    Array points = array(state->points, state->n, state->m, state->itemsize);
    Array ids = array(state->indices, state->n, 1, 8);
    Array lower = array(state->lower, state->internal, state->m, state->itemsize);
    Array upper = array(state->upper, state->internal, state->m, state->itemsize);
    Array axes = array(state->axes, state->height, 1, 8);

#define CHECK(call) do { result = (call); if (result != CUDA_SUCCESS) goto cleanup; } while (0)
#define UPLOAD(slot, host) CHECK(legacy_copies ? cuMemcpyHtoD(data[slot], host, bytes[slot]) : \
                                cuMemcpyHtoDAsync(data[slot], host, bytes[slot], stream))
#define DOWNLOAD(host, slot) CHECK(legacy_copies ? cuMemcpyDtoH(host, data[slot], bytes[slot]) : \
                                  cuMemcpyDtoHAsync(host, data[slot], bytes[slot], stream))
    for (int i = 0; i < SLOT_COUNT; ++i) {
        if (bytes[i]) {
            CHECK(buffer(workspace, i, bytes[i], &data[i], &temporary[i]));
            used_temporary |= temporary[i] != 0;
        }
    }
    submitted = 1;
    if (stream == CU_STREAM_PER_THREAD)
        CHECK(cuStreamWaitEvent(stream, (CUevent)(uintptr_t)state->ready, 0));
    if (!reuse_inputs || used_temporary) {
        UPLOAD(QUERY, queries);
        if (bytes[RADII])
            UPLOAD(RADII, radii);
    }
    Array query = array(data[QUERY], nq, state->m, state->itemsize);
    if (mode == NEAREST) {
        Array dists = array(data[DISTANCES], nq, width, 8);
        Array matches = array(data[MATCHES], nq, width, 8);
        Array counts = array(data[COUNTS], nq, 1, 8);
        uint8_t inclusive = bound == __builtin_inf();
        void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(lower), TWO(upper), TWO(query), &p, &bound,
                        &inclusive, TWO(dists), TWO(matches), ONE(counts)};
        CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->nearest, blocks, 1, 1,
                             128, 1, 1, 0, stream, args, NULL));
        DOWNLOAD(first, DISTANCES);
        DOWNLOAD(second, MATCHES);
        DOWNLOAD(third, COUNTS);
    } else {
        Array radius = array(data[RADII], nq, 1, 8);
        if (mode == COUNT) {
            Array counts = array(data[COUNTS], nq, 1, 8);
            void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(lower), TWO(upper), TWO(query), ONE(radius), &p, ONE(counts)};
            CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->count, blocks, 1, 1,
                                 128, 1, 1, 0, stream, args, NULL));
            DOWNLOAD(first, COUNTS);
        } else {
            UPLOAD(OFFSETS, first);
            Array offsets = array(data[OFFSETS], nq + 1, 1, 8);
            Array matches = array(data[FLAT], width, 1, 8);
            void *args[] = {TWO(points), ONE(ids), ONE(axes), TWO(lower), TWO(upper), TWO(query), ONE(radius),
                            &p, ONE(offsets), ONE(matches)};
            CHECK(cuLaunchKernel((CUfunction)(uintptr_t)state->fill, blocks, 1, 1,
                                 128, 1, 1, 0, stream, args, NULL));
            DOWNLOAD(second, FLAT);
        }
    }
cleanup:
    if (submitted) {
        CUresult sync_result = cuStreamSynchronize(stream);
        if (result == CUDA_SUCCESS)
            result = sync_result;
    }
    for (int i = 0; i < SLOT_COUNT; ++i) {
        if (temporary[i]) {
            CUresult free_result = cuMemFree(temporary[i]);
            if (result == CUDA_SUCCESS)
                result = free_result;
        }
    }
    CUresult pop_result = cuCtxPopCurrent(&old_context);
    if (result == CUDA_SUCCESS)
        result = pop_result;
    if (result == CUDA_SUCCESS && workspace && mode == COUNT && !used_temporary) {
        workspace->inputs_rows = nq;
        workspace->inputs_generation = generation;
        *token = generation;
    }
unlock:
    if (workspace)
        pthread_mutex_unlock(&workspace->mutex);
    return result;
}
