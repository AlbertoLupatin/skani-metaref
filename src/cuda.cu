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

static __device__ uint32_t lookup_key(const uint32_t *reference, uint32_t reference_count,
                                      uint32_t key) {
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
    return first < reference_count && reference[first] == key ? first : UINT32_MAX;
}

static __global__ void lookup(const uint32_t *reference, uint32_t reference_count,
                              const uint32_t *query, size_t query_count, uint32_t *matches) {
    size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; index < query_count; index += step) {
        matches[index] = lookup_key(reference, reference_count, query[index]);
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

struct TileLookupWork {
    uint32_t reference_start;
    uint32_t reference_count;
    uint32_t query_start;
    uint32_t query_count;
    uint32_t query_index;
    uint32_t staging_start;
};

struct SeedMatch {
    uint32_t query_index;
    uint32_t reference_index;
};

enum TileBuffer { TILE_KEYS, TILE_WORK, TILE_STAGING, TILE_COUNTS, TILE_PREFIX, TILE_HITS };

constexpr unsigned tile_threads = 256;
constexpr unsigned tile_warps = tile_threads / warp_size;

static __device__ uint32_t warp_prefix(const uint32_t *warp_totals, unsigned end) {
    uint32_t total = 0;
    for (unsigned warp = 0; warp < end; ++warp) {
        total += warp_totals[warp];
    }
    return total;
}

static __global__ void lookup_tile(const uint32_t *keys, const TileLookupWork *work, size_t work_count,
                                   SeedMatch *staging, uint32_t *counts) {
    __shared__ uint32_t warp_totals[tile_warps];
    unsigned lane = threadIdx.x % warp_size;
    unsigned warp = threadIdx.x / warp_size;
    for (size_t index = blockIdx.x; index < work_count; index += gridDim.x) {
        TileLookupWork item = work[index];
        uint32_t reference_index = UINT32_MAX;
        if (threadIdx.x < item.query_count) {
            reference_index = lookup_key(keys + item.reference_start, item.reference_count,
                                         keys[item.query_start + threadIdx.x]);
        }
        bool hit = reference_index != UINT32_MAX;
        unsigned mask = __ballot_sync(full_warp, hit);
        if (lane == 0) {
            warp_totals[warp] = __popc(mask);
        }
        __syncthreads();
        if (hit) {
            uint32_t before_lane = __popc(mask & ((1u << lane) - 1u));
            uint32_t output = item.staging_start + warp_prefix(warp_totals, warp) + before_lane;
            staging[output] = {item.query_index + threadIdx.x, reference_index};
        }
        if (threadIdx.x == 0) {
            counts[index] = warp_prefix(warp_totals, tile_warps);
        }
        __syncthreads();
    }
}

// A tile contains at most a few thousand work items. One cooperative block
// can scan their counts while preserving the order of all pairs and keys.
static __global__ void lookup_tile_prefix(const uint32_t *counts, size_t work_count, uint32_t *prefix) {
    __shared__ uint32_t warp_totals[tile_warps];
    unsigned lane = threadIdx.x % warp_size;
    unsigned warp = threadIdx.x / warp_size;
    uint32_t total = 0;
    for (size_t base = 0; base < work_count; base += tile_threads) {
        size_t index = base + threadIdx.x;
        uint32_t count = index < work_count ? counts[index] : 0;
        uint32_t scan = count;
        for (unsigned distance = 1; distance < warp_size; distance *= 2) {
            uint32_t previous = __shfl_up_sync(full_warp, scan, distance);
            if (lane >= distance) {
                scan += previous;
            }
        }
        if (lane == warp_size - 1) {
            warp_totals[warp] = scan;
        }
        __syncthreads();
        if (index < work_count) {
            prefix[index] = total + warp_prefix(warp_totals, warp) + scan - count;
        }
        total += warp_prefix(warp_totals, tile_warps);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        prefix[work_count] = total;
    }
}

static __global__ void lookup_tile_scatter(const TileLookupWork *work, size_t work_count,
                                           const SeedMatch *staging, const uint32_t *prefix,
                                           SeedMatch *hits) {
    for (size_t index = blockIdx.x; index < work_count; index += gridDim.x) {
        uint32_t output = prefix[index];
        if (threadIdx.x < prefix[index + 1] - output) {
            hits[output + threadIdx.x] = staging[work[index].staging_start + threadIdx.x];
        }
    }
}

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

static __device__ void store_chain_step(ChainStep &output, ChainStep step, uint32_t) {
    output = step;
}

template <class Output>
static __device__ void store_chain_step(Output &output, ChainStep step, uint32_t index) {
    output.set_step(step, index);
}

template <class Output>
static __device__ void chain_chunk(const ChainAnchor *anchors, size_t count,
                                   ChainConfig config, Output *steps) {
    unsigned lane = threadIdx.x % warp_size;
    // Each lane holds the previous anchor and score for its slot in a 32-anchor ring.
    ChainAnchor previous_anchor{};
    int previous_score = 0;
    for (size_t tile = 0; tile < count; tile += warp_size) {
        unsigned tile_size = count - tile < warp_size ? count - tile : warp_size;
        ChainAnchor next{};
        ChainStep result{};
        if (lane < tile_size) {
            next = anchors[tile + lane];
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
                // Integer eligibility keeps coordinates, valid gaps, and
                // selectable scores within the CPU's signed arithmetic.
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
            store_chain_step(steps[tile + lane], result, tile + lane);
        }
    }
}

static __global__ void chain(const ChainAnchor *anchors, const uint32_t *offsets,
                             size_t chunk_count, ChainConfig config, ChainStep *steps) {
    size_t chunk = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / warp_size;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x / warp_size;
    for (; chunk < chunk_count; chunk += stride) {
        size_t start = offsets[chunk];
        chain_chunk(anchors + start, offsets[chunk + 1] - start, config, steps + start);
    }
}

#include "cuda_fused.cuh"

extern "C" int skani_cuda_probe() {
    cudaFuncAttributes attributes;
    cudaError_t status = cudaFuncGetAttributes(&attributes, lookup);
    if (status != cudaSuccess) return status;
    status = cudaFuncGetAttributes(&attributes, chain);
    if (status != cudaSuccess) return status;
    status = cudaFuncGetAttributes(&attributes, lookup_tile);
    if (status != cudaSuccess) return status;
    status = cudaFuncGetAttributes(&attributes, fused_chain<FusedOutput>);
    if (status != cudaSuccess) return status;
    return cudaFuncGetAttributes(&attributes, fused_chain<CompactFusedOutput>);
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

extern "C" int skani_cuda_lookup_tile(DeviceBuffer *buffers, const uint32_t *keys, size_t key_count,
                                     const TileLookupWork *work, size_t work_count, size_t query_count,
                                     uint32_t *prefix) {
    const size_t key_bytes = key_count * sizeof(uint32_t);
    const size_t work_bytes = work_count * sizeof(TileLookupWork);
    const size_t hit_bytes = query_count * sizeof(SeedMatch);
    const size_t count_bytes = work_count * sizeof(uint32_t);
    const size_t prefix_bytes = (work_count + 1) * sizeof(uint32_t);
    const size_t sizes[] = {key_bytes, work_bytes, hit_bytes, count_bytes, prefix_bytes, hit_bytes};
    for (size_t index = 0; index < sizeof(sizes) / sizeof(sizes[0]); ++index) {
        cudaError_t status = reserve(buffers[index], sizes[index]);
        if (status != cudaSuccess) return status;
    }

    cudaError_t status = cudaMemcpy(buffers[TILE_KEYS].data, keys, key_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    status = cudaMemcpy(buffers[TILE_WORK].data, work, work_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;

    const auto *device_keys = static_cast<const uint32_t *>(buffers[TILE_KEYS].data);
    const auto *device_work = static_cast<const TileLookupWork *>(buffers[TILE_WORK].data);
    auto *staging = static_cast<SeedMatch *>(buffers[TILE_STAGING].data);
    auto *counts = static_cast<uint32_t *>(buffers[TILE_COUNTS].data);
    auto *device_prefix = static_cast<uint32_t *>(buffers[TILE_PREFIX].data);
    auto *hits = static_cast<SeedMatch *>(buffers[TILE_HITS].data);
    unsigned blocks = work_count < max_blocks ? static_cast<unsigned>(work_count) : max_blocks;

    lookup_tile<<<blocks, tile_threads>>>(device_keys, device_work, work_count, staging, counts);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    lookup_tile_prefix<<<1, tile_threads>>>(counts, work_count, device_prefix);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    lookup_tile_scatter<<<blocks, tile_threads>>>(device_work, work_count, staging, device_prefix, hits);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return cudaMemcpy(prefix, device_prefix, prefix_bytes, cudaMemcpyDeviceToHost);
}

extern "C" int skani_cuda_lookup_tile_copy(DeviceBuffer *buffers, SeedMatch *hits, size_t hit_count) {
    return cudaMemcpy(hits, buffers[TILE_HITS].data, hit_count * sizeof(SeedMatch), cudaMemcpyDeviceToHost);
}
