#include <cuda_runtime.h>
#include <stdint.h>

struct DeviceBuffer {
    void *data;
    size_t capacity;
};

static cudaError_t reserve(DeviceBuffer &buffer, size_t bytes) {
    if (bytes <= buffer.capacity) {
        return cudaSuccess;
    }
    if (buffer.data != nullptr) {
        cudaError_t status = cudaFree(buffer.data);
        if (status != cudaSuccess) {
            return status;
        }
        buffer = {};
    }
    cudaError_t status = cudaMalloc(&buffer.data, bytes);
    if (status == cudaSuccess) {
        buffer.capacity = bytes;
    }
    return status;
}

static __global__ void lookup(const uint32_t *reference, uint32_t reference_count,
                              const uint32_t *query, size_t query_count, uint32_t *matches) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; index < query_count; index += step) {
        uint32_t key = query[index];
        uint32_t first = 0;
        uint32_t last = reference_count;
        while (first < last) {
            uint32_t mid = first + (last - first) / 2;
            if (reference[mid] < key) {
                first = mid + 1;
            } else {
                last = mid;
            }
        }
        matches[index] = first < reference_count && reference[first] == key ? first : UINT32_MAX;
    }
}

struct ChainAnchor {
    int32_t query_pos;
    int32_t ref_pos;
    uint32_t ref_contig;
    uint32_t tag;
};

struct ChainConfig {
    int32_t past_chain_length;
    uint32_t band;
    int32_t anchor_score;
    int32_t max_gap;
    int32_t max_linear_distance;
};

struct ChainStep {
    uint32_t previous;
    int32_t score;
};

constexpr unsigned warp_size = 32;
constexpr unsigned full_warp = UINT32_MAX;
constexpr unsigned max_blocks = 65535;

static __device__ int warp_max(int score) {
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(full_warp, score);
#else
    for (unsigned step = warp_size / 2; step != 0; step /= 2) {
        score = max(score, __shfl_xor_sync(full_warp, score, step));
    }
    return score;
#endif
}

static __global__ void chain(const ChainAnchor *anchors, const uint32_t *offsets,
                             size_t chunk_count, ChainConfig config, ChainStep *steps) {
    unsigned lane = threadIdx.x % warp_size;
    size_t chunk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / warp_size;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x / warp_size;
    for (; chunk < chunk_count; chunk += stride) {
        size_t start = offsets[chunk];
        size_t count = offsets[chunk + 1] - start;

        // Each lane holds the previous anchor and score for its slot in a 32-anchor ring.
        ChainAnchor previous_anchor{};
        int previous_score = 0;
        for (size_t tile = 0; tile < count; tile += warp_size) {
            unsigned tile_size = count - tile < warp_size ? count - tile : warp_size;
            ChainAnchor next{};
            ChainStep result{};
            if (lane < tile_size) {
                next = anchors[start + tile + lane];
            }
            for (unsigned slot = 0; slot < tile_size; ++slot) {
                uint32_t i = tile + slot;
                ChainAnchor current{
                    __shfl_sync(full_warp, next.query_pos, slot),
                    __shfl_sync(full_warp, next.ref_pos, slot),
                    __shfl_sync(full_warp, next.ref_contig, slot),
                    __shfl_sync(full_warp, next.tag, slot),
                };
                unsigned distance = ((slot - lane - 1) & (warp_size - 1)) + 1;
                int score = 0;
                if (distance <= config.band && distance <= i
                    && previous_anchor.ref_contig == current.ref_contig
                    && previous_anchor.tag == current.tag) {
                    // The host only sends eligible integer chunks, so the coordinates,
                    // valid gaps, and selectable scores fit the CPU's signed arithmetic.
                    int dq = current.query_pos - previous_anchor.query_pos;
                    int dr = current.ref_pos - previous_anchor.ref_pos;
                    if (current.tag & 1u) dr = -dr;
                    if (dq > 0 && dq <= config.past_chain_length
                        && dq <= config.max_linear_distance && dr > 0 && dr <= config.max_linear_distance) {
                        int gap = abs(dr - dq);
                        if (gap <= config.max_gap) {
                            score = max(0, config.anchor_score - gap + previous_score);
                        }
                    }
                }
                int best = warp_max(score);
                unsigned winners = __ballot_sync(full_warp, score == best && best > 0);
                if (lane == slot) {
                    uint32_t predecessor = i;
                    if (winners != 0) {
                        // The nearest predecessor wins ties. Ring slots just below the
                        // current slot precede the wrapped range in predecessor order.
                        unsigned lower = winners & ((1u << slot) - 1u);
                        unsigned winner = warp_size - 1 - __clz(lower != 0 ? lower : winners);
                        unsigned back = ((slot - winner - 1) & (warp_size - 1)) + 1;
                        predecessor = i - back;
                    }
                    result = {predecessor, best};
                    previous_anchor = next;
                    previous_score = best;
                }
            }
            if (lane < tile_size) {
                steps[start + tile + lane] = result;
            }
        }
    }
}

extern "C" int skani_cuda_probe() {
    cudaFuncAttributes attributes;
    cudaError_t status = cudaFuncGetAttributes(&attributes, lookup);
    if (status != cudaSuccess) return status;
    return cudaFuncGetAttributes(&attributes, chain);
}

extern "C" const char *skani_cuda_error_string(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

extern "C" void skani_cuda_release(DeviceBuffer *buffer) {
    if (buffer->data != nullptr) {
        cudaFree(buffer->data);
    }
}

extern "C" int skani_cuda_match(DeviceBuffer *buffers, const uint32_t *reference,
                                uint32_t reference_count, const uint32_t *query,
                                size_t query_count, uint32_t *matches) {
    const size_t query_size = query_count * sizeof(uint32_t);
    cudaError_t status = reserve(buffers[2], query_size);
    if (status != cudaSuccess) return status;

    // A null input pointer tells us the existing device copy is still current.
    if (reference != nullptr) {
        const size_t reference_size = reference_count * sizeof(uint32_t);
        status = reserve(buffers[0], reference_size);
        if (status != cudaSuccess) return status;
        status = cudaMemcpy(buffers[0].data, reference, reference_size,
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
    }
    if (query != nullptr) {
        status = reserve(buffers[1], query_size);
        if (status != cudaSuccess) return status;
        status = cudaMemcpy(buffers[1].data, query, query_size, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
    }

    constexpr unsigned threads = 256;
    size_t required_blocks = (query_count - 1) / threads + 1;
    unsigned blocks = required_blocks < max_blocks ? static_cast<unsigned>(required_blocks) : max_blocks;
    lookup<<<blocks, threads>>>(static_cast<const uint32_t *>(buffers[0].data), reference_count,
                               static_cast<const uint32_t *>(buffers[1].data), query_count,
                               static_cast<uint32_t *>(buffers[2].data));
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return cudaMemcpy(matches, buffers[2].data, query_size, cudaMemcpyDeviceToHost);
}

extern "C" int skani_cuda_chain(DeviceBuffer *buffers, ChainConfig config, const ChainAnchor *anchors,
                                size_t anchor_count, const uint32_t *offsets, size_t chunk_count,
                                ChainStep *steps) {
    const size_t anchor_size = anchor_count * sizeof(ChainAnchor);
    const size_t offset_size = (chunk_count + 1) * sizeof(uint32_t);
    const size_t result_size = anchor_count * sizeof(ChainStep);
    cudaError_t status = reserve(buffers[0], anchor_size);
    if (status != cudaSuccess) return status;
    status = reserve(buffers[1], offset_size);
    if (status != cudaSuccess) return status;
    status = reserve(buffers[2], result_size);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(buffers[0].data, anchors, anchor_size, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(buffers[1].data, offsets, offset_size, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;

    constexpr unsigned warps = 4;
    size_t required_blocks = (chunk_count - 1) / warps + 1;
    unsigned blocks = required_blocks < max_blocks ? static_cast<unsigned>(required_blocks) : max_blocks;
    chain<<<blocks, warps * warp_size>>>(static_cast<const ChainAnchor *>(buffers[0].data),
                                        static_cast<const uint32_t *>(buffers[1].data),
                                        chunk_count, config,
                                        static_cast<ChainStep *>(buffers[2].data));
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return cudaMemcpy(steps, buffers[2].data, result_size, cudaMemcpyDeviceToHost);
}
