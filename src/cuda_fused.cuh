// Included by cuda.cu so the fused path shares the exact lookup and chaining device routines.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <vector>

struct FusedPosition {
    uint32_t pos;
    uint32_t contig;
    uint32_t flags; // canonical bit 0, phase bits 8..15
};

struct FusedQueryPosition {
    FusedPosition seed;
    uint32_t key;
};

struct FusedSketch {
    uint32_t key_start, key_count, offset_start, ref_pos_start, query_pos_start, pos_count;
};

struct FusedPair {
    uint32_t reference, query, anchor_capacity;
};

struct FusedSummary {
    uint32_t anchor_start, anchor_count, keep_start, keep_count, chunk_start, chunk_count, status;
};

struct FusedOutput {
    uint32_t query_pos_index, reference_pos_index;
    ChainStep step;

    __device__ void set_indices(uint32_t query, uint32_t reference) {
        query_pos_index = query;
        reference_pos_index = reference;
    }

    __device__ void set_step(ChainStep value, uint32_t) { step = value; }
};

// The complete tile is eligible only if both indices fit 16 bits and the
// integer recurrence proves every score fits 26 bits. A predecessor is at
// most one index band (32) back, including distance zero for a self pointer.
struct CompactFusedOutput {
    uint32_t indices, step;

    __device__ void set_indices(uint32_t query, uint32_t reference) {
        indices = query | (reference << 16);
    }

    __device__ void set_step(ChainStep value, uint32_t index) {
        step = (static_cast<uint32_t>(value.score) << 6) | (index - value.previous);
    }
};

static_assert(sizeof(FusedOutput) == 16 && sizeof(CompactFusedOutput) == 8);

struct FusedTileInput {
    const uint32_t *keys;
    size_t key_count;
    const uint32_t *offsets;
    size_t offset_count;
    const FusedPosition *ref_positions;
    size_t ref_position_count;
    const FusedQueryPosition *query_positions;
    size_t query_position_count;
    const FusedSketch *sketches;
    size_t sketch_count;
    const FusedPair *pairs;
    size_t pair_count;
    ChainConfig config;
    uint32_t fragment_length;
    uint32_t compact;
    size_t query_work_count;
};

struct FusedTileOutput {
    void *anchors;
    size_t anchor_count;
    uint8_t *keep;
    size_t keep_count;
    uint32_t *chunk_ends;
    size_t chunk_count;
    uint32_t compact;
};

struct FusedDecision {
    uint32_t ref_start, count, anchor_start;
};

struct FusedDeviceTile {
    const uint32_t *keys;
    const uint32_t *offsets;
    const FusedPosition *ref_positions;
    const FusedQueryPosition *query_positions;
    const FusedSketch *sketches;
    const FusedPair *pairs;
    const uint32_t *work_starts;
    FusedDecision *decisions;
    FusedSummary *summaries;
    uint32_t *totals;
    ChainAnchor *chain_anchors;
    void *anchors;
    uint8_t *keep;
    uint32_t *chunk_ends;
    ChainConfig config;
    uint32_t fragment_length;
};

constexpr uint32_t fused_skip = UINT32_MAX;
constexpr uint32_t fused_unsupported = UINT32_MAX - 1;
constexpr uint32_t fused_chunk_limit = 4096;

static uint32_t fused_anchor_capacity(FusedPair pair, FusedSketch query) {
    return static_cast<uint32_t>(std::min<size_t>(pair.anchor_capacity, size_t{2} * query.pos_count));
}

static __global__ void fused_lookup(FusedDeviceTile tile) {
    const uint32_t pair_index = blockIdx.y;
    FusedPair pair = tile.pairs[pair_index];
    FusedSketch reference = tile.sketches[pair.reference];
    FusedSketch query = tile.sketches[pair.query];
    const uint32_t *ref_offsets = tile.offsets + reference.offset_start;
    const uint32_t *query_offsets = tile.offsets + query.offset_start;
    uint32_t work_start = tile.work_starts[pair_index];
    for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < query.pos_count;
         index += gridDim.x * blockDim.x) {
        FusedQueryPosition occurrence = tile.query_positions[query.query_pos_start + index];
        FusedDecision decision{};
        if (query_offsets[occurrence.key + 1] - query_offsets[occurrence.key] > tile.config.band) {
            decision.count = fused_skip;
        } else {
            uint32_t matched = lookup_key(tile.keys + reference.key_start, reference.key_count,
                                          tile.keys[query.key_start + occurrence.key]);
            if (matched != UINT32_MAX) {
                decision.ref_start = ref_offsets[matched];
                decision.count = ref_offsets[matched + 1] - decision.ref_start;
                if (decision.count > tile.config.band) {
                    decision.count = fused_skip;
                } else {
                    for (uint32_t j = 0; j < decision.count; ++j) {
                        if (tile.ref_positions[reference.ref_pos_start + decision.ref_start + j].pos
                            >= (1u << 31)) {
                            decision.count = fused_unsupported;
                            break;
                        }
                    }
                }
            }
        }
        tile.decisions[work_start + index] = decision;
        tile.keep[work_start + index] = decision.count < fused_unsupported;
    }
}

static __device__ uint32_t fused_query_for_anchor(const FusedDecision *decisions,
                                                  const uint8_t *keep, uint32_t count,
                                                  uint32_t anchor_index) {
    uint32_t lo = 0, hi = count;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        auto decision = decisions[mid];
        uint32_t end = decision.anchor_start + (keep[mid] ? decision.count : 0);
        if (end <= anchor_index) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// The CPU advances the endpoint once on each break, including gaps spanning
// multiple fragments. Search only later anchors to preserve that state.
static __device__ uint32_t fused_chunk_ends(const FusedDecision *decisions,
                                           const uint8_t *keep,
                                           const FusedQueryPosition *query_positions,
                                           uint32_t query_count, uint32_t anchor_count,
                                           uint32_t fragment_length, int32_t anchor_score,
                                           uint32_t *output) {
    if (anchor_count == 0) return 0;
    uint32_t first = 0;
    uint32_t rank = fused_query_for_anchor(decisions, keep, query_count, first);
    auto position = query_positions[rank].seed;
    uint64_t endpoint = uint64_t{position.pos} + fragment_length;
    uint32_t chunks = 0;
    while (first < anchor_count) {
        if (chunks == fused_chunk_limit || endpoint > UINT32_MAX) return UINT32_MAX;
        // Search occurrence coordinates directly, then recover the anchor
        // prefix at the boundary. When a previous gap left the endpoint behind
        // this anchor, consume it anyway, as the CPU already took that step.
        uint32_t end = first + 1;
        if (position.pos <= endpoint) {
            uint32_t lo = rank + 1, hi = query_count;
            while (lo < hi) {
                uint32_t mid = lo + (hi - lo) / 2;
                auto pos = query_positions[mid].seed;
                if (pos.contig == position.contig && pos.pos <= endpoint) lo = mid + 1;
                else hi = mid;
            }
            end = lo == query_count ? anchor_count : decisions[lo].anchor_start;
        }
        if (uint64_t{end - first + 1} * static_cast<uint32_t>(abs(anchor_score)) >= (1u << 30)) {
            return UINT32_MAX;
        }
        output[chunks++] = end;
        first = end;
        if (first < anchor_count) {
            rank = fused_query_for_anchor(decisions, keep, query_count, first);
            auto next = query_positions[rank].seed;
            endpoint += fragment_length;
            if (endpoint > UINT32_MAX) return UINT32_MAX;
            if (next.contig != position.contig) {
                endpoint = uint64_t{next.pos} + fragment_length;
            }
            position = next;
        }
    }
    return chunks;
}

static __global__ void fused_plan(FusedDeviceTile tile) {
    __shared__ uint32_t warp_totals[tile_warps];
    __shared__ int invalid;
    __shared__ uint32_t local_ends[fused_chunk_limit];
    __shared__ FusedSummary summary;
    unsigned lane = threadIdx.x % warp_size;
    unsigned warp = threadIdx.x / warp_size;
    if (threadIdx.x == 0) invalid = 0;
    __syncthreads();
    uint32_t pair_index = blockIdx.x;
    auto pair = tile.pairs[pair_index];
    auto query = tile.sketches[pair.query];
    auto query_positions = tile.query_positions + query.query_pos_start;
    uint32_t work_start = tile.work_starts[pair_index];
    auto decisions = tile.decisions + work_start;
    auto keep = tile.keep + work_start;
    uint32_t total = 0;
    for (uint32_t base = 0; base < query.pos_count; base += tile_threads) {
        uint32_t index = base + threadIdx.x;
        uint32_t count = 0;
        if (index < query.pos_count) {
            auto d = decisions[index];
            count = keep[index] ? d.count : 0;
            auto pos = query_positions[index].seed;
            if (d.count == fused_unsupported || (count != 0 && pos.pos >= (1u << 31))) {
                atomicExch(&invalid, 1);
            }
            // Different matched occurrences sharing a coordinate would need a
            // merge of reference groups in full Anchor order.
            for (uint32_t previous = index; count != 0 && previous != 0;) {
                --previous;
                auto prev = query_positions[previous].seed;
                if (prev.contig != pos.contig || prev.pos != pos.pos) break;
                if (keep[previous] && decisions[previous].count != 0) {
                    atomicExch(&invalid, 1);
                    break;
                }
            }
        }
        uint32_t scan = count;
        for (unsigned distance = 1; distance < warp_size; distance *= 2) {
            uint32_t previous = __shfl_up_sync(full_warp, scan, distance);
            if (lane >= distance) scan += previous;
        }
        if (lane == warp_size - 1) warp_totals[warp] = scan;
        __syncthreads();
        if (index < query.pos_count) {
            decisions[index].anchor_start = total + warp_prefix(warp_totals, warp) + scan - count;
        }
        total += warp_prefix(warp_totals, tile_warps);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        summary = {};
        summary.status = 1;
        uint32_t capacity = min(pair.anchor_capacity, 2u * query.pos_count);
        if (!invalid && total <= capacity) {
            uint32_t chunks = fused_chunk_ends(decisions, keep, query_positions, query.pos_count,
                                               total, tile.fragment_length, tile.config.anchor_score,
                                               local_ends);
            if (chunks != UINT32_MAX) {
                summary.status = 0;
                summary.anchor_count = total;
                summary.anchor_start = atomicAdd(tile.totals, total);
                summary.chunk_count = chunks;
                summary.chunk_start = atomicAdd(tile.totals + 1, chunks);
                summary.keep_start = work_start;
                summary.keep_count = query.pos_count;
            }
        }
        // Only successfully planned pairs reserve compact transfer space.
        tile.summaries[pair_index] = summary;
    }
    __syncthreads();
    for (uint32_t chunk = threadIdx.x; chunk < summary.chunk_count; chunk += blockDim.x) {
        tile.chunk_ends[summary.chunk_start + chunk] = local_ends[chunk];
    }
}

static __device__ uint32_t fused_phase(FusedPosition position) {
    return (position.flags >> 8) & 255u;
}

static __device__ bool fused_ref_less(FusedPosition a, FusedPosition b, FusedPosition query) {
    if (a.contig != b.contig) return a.contig < b.contig;
    if (a.pos != b.pos) return a.pos < b.pos;
    if (fused_phase(a) != fused_phase(b)) return fused_phase(a) < fused_phase(b);
    return ((a.flags ^ query.flags) & 1u) < ((b.flags ^ query.flags) & 1u);
}

template <class Output>
static __global__ void fused_expand(FusedDeviceTile tile) {
    uint32_t pair_index = blockIdx.y;
    auto summary = tile.summaries[pair_index];
    if (summary.status != 0 || summary.anchor_count == 0) return;
    auto pair = tile.pairs[pair_index];
    auto query = tile.sketches[pair.query];
    auto reference = tile.sketches[pair.reference];
    const auto *query_positions = tile.query_positions + query.query_pos_start;
    const auto *ref_positions = tile.ref_positions + reference.ref_pos_start;
    for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < query.pos_count;
         index += gridDim.x * blockDim.x) {
        auto d = tile.decisions[summary.keep_start + index];
        if (d.count == 0 || d.count >= fused_unsupported) continue;
        auto q = query_positions[index].seed;
        for (uint32_t r = 0; r < d.count; ++r) {
            auto ref = ref_positions[d.ref_start + r];
            uint32_t rank = 0;
            for (uint32_t j = 0; j < d.count; ++j) {
                auto other = ref_positions[d.ref_start + j];
                rank += fused_ref_less(other, ref, q)
                    || (j < r && !fused_ref_less(ref, other, q));
            }
            uint32_t output = summary.anchor_start + d.anchor_start + rank;
            uint32_t tag = (fused_phase(ref) << 16) | (fused_phase(q) << 8) | ((ref.flags ^ q.flags) & 1u);
            tile.chain_anchors[output] = {int32_t(q.pos), int32_t(ref.pos), ref.contig, tag};
            static_cast<Output *>(tile.anchors)[output].set_indices(index, d.ref_start + r);
        }
    }
}

template <class Output>
static __global__ void fused_chain(FusedDeviceTile tile) {
    auto summary = tile.summaries[blockIdx.y];
    if (summary.chunk_count == 0) return;
    auto ends = tile.chunk_ends + summary.chunk_start;
    const uint32_t warps = blockDim.x / warp_size;
    for (uint32_t chunk = blockIdx.x * warps + threadIdx.x / warp_size; chunk < summary.chunk_count;
         chunk += gridDim.x * warps) {
        uint32_t start = chunk == 0 ? 0 : ends[chunk - 1];
        uint32_t global = summary.anchor_start + start;
        chain_chunk(tile.chain_anchors + global, ends[chunk] - start, tile.config,
                    static_cast<Output *>(tile.anchors) + global);
    }
}

enum FusedBuffer {
    F_KEYS, F_OFFSETS, F_REF, F_QUERY, F_SKETCHES, F_PAIRS, F_WORK_STARTS, F_DECISIONS,
    F_SUMMARIES, F_TOTALS, F_CHAIN_ANCHORS, F_ANCHORS, F_KEEP, F_CHUNK_ENDS, F_BUFFER_COUNT
};

enum FusedTimingPhase {
    F_UPLOAD, F_LOOKUP_TIME, F_PLAN_TIME, F_EXPAND_TIME, F_CHAIN_TIME,
    F_SUMMARY_DOWNLOAD, F_RESULT_DOWNLOAD, F_TIMING_PHASES
};

struct FusedTimings {
    uint64_t upload_ns, lookup_ns, plan_ns, expand_ns, chain_ns;
    uint64_t summary_download_ns, result_download_ns, timed_tiles, dropped_samples;
};

static std::atomic<uint64_t> fused_timing_ns[F_TIMING_PHASES]{};
static std::atomic<uint64_t> fused_timed_tiles{};
static std::atomic<uint64_t> fused_dropped_samples{};

extern "C" void skani_cuda_fused_timings(FusedTimings *output) {
    *output = {
        fused_timing_ns[F_UPLOAD].load(std::memory_order_relaxed),
        fused_timing_ns[F_LOOKUP_TIME].load(std::memory_order_relaxed),
        fused_timing_ns[F_PLAN_TIME].load(std::memory_order_relaxed),
        fused_timing_ns[F_EXPAND_TIME].load(std::memory_order_relaxed),
        fused_timing_ns[F_CHAIN_TIME].load(std::memory_order_relaxed),
        fused_timing_ns[F_SUMMARY_DOWNLOAD].load(std::memory_order_relaxed),
        fused_timing_ns[F_RESULT_DOWNLOAD].load(std::memory_order_relaxed),
        fused_timed_tiles.load(std::memory_order_relaxed),
        fused_dropped_samples.load(std::memory_order_relaxed),
    };
}

struct FusedTimingEvents {
    cudaEvent_t marks[F_TIMING_PHASES]{};

    ~FusedTimingEvents() {
        for (cudaEvent_t event : marks) {
            if (event != nullptr) cudaEventDestroy(event);
        }
    }

    bool ensure(unsigned count) {
        for (unsigned i = 0; i < count; ++i) {
            if (marks[i] == nullptr && cudaEventCreate(&marks[i]) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        return true;
    }
};

class FusedTimer {
    FusedTimingEvents *events = nullptr;
    bool active = false;

    static bool requested() {
        static const bool enabled = [] {
            const char *flag = std::getenv("SKANI_GPU_TIMING");
            return flag != nullptr && flag[0] == '1' && flag[1] == '\0';
        }();
        return enabled;
    }

    bool accumulate(unsigned first_phase, unsigned count) {
        if (!active || cudaEventSynchronize(events->marks[count]) != cudaSuccess) return false;
        uint64_t elapsed_ns[F_TIMING_PHASES]{};
        for (unsigned i = 0; i < count; ++i) {
            float elapsed_ms = 0;
            if (cudaEventElapsedTime(&elapsed_ms, events->marks[i], events->marks[i + 1])
                != cudaSuccess) return false;
            const double ns = static_cast<double>(elapsed_ms) * 1e6;
            if (!std::isfinite(ns) || ns < 0 || ns >= static_cast<double>(UINT64_MAX)) return false;
            elapsed_ns[i] = static_cast<uint64_t>(ns);
        }
        for (unsigned i = 0; i < count; ++i) {
            fused_timing_ns[first_phase + i].fetch_add(elapsed_ns[i], std::memory_order_relaxed);
        }
        return true;
    }

public:
    explicit FusedTimer(unsigned mark_count) {
        if (!requested()) return;
        static thread_local FusedTimingEvents scratch;
        events = &scratch;
        active = events->ensure(mark_count);
    }

    void mark(unsigned i) {
        // The CUDA file uses the per-thread default stream for kernels and copies.
        if (active && cudaEventRecord(events->marks[i]) != cudaSuccess) {
            cudaGetLastError();
            active = false;
        }
    }

    void finish(unsigned first_phase, unsigned count, bool tile) {
        if (events == nullptr) return;
        if (!accumulate(first_phase, count)) {
            cudaGetLastError();
            fused_dropped_samples.fetch_add(1, std::memory_order_relaxed);
        } else if (tile) {
            fused_timed_tiles.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

static size_t fused_output_size(uint32_t compact) {
    return compact ? sizeof(CompactFusedOutput) : sizeof(FusedOutput);
}

extern "C" int skani_cuda_fused_tile(DeviceBuffer *buffers, const FusedTileInput *input,
                                     FusedSummary *summaries) {
    std::vector<uint32_t> work_starts;
    work_starts.reserve(input->pair_count);
    size_t anchor_capacity = 0, work_count = 0, chunk_capacity = 0, largest_query = 0;
    for (size_t index = 0; index < input->pair_count; ++index) {
        auto pair = input->pairs[index];
        auto query = input->sketches[pair.query];
        uint32_t cap = fused_anchor_capacity(pair, query);
        if (input->compact) {
            auto reference = input->sketches[pair.reference];
            if (reference.pos_count > (1u << 16) || query.pos_count > (1u << 16)
                || uint64_t{cap} * static_cast<uint32_t>(abs(input->config.anchor_score)) >= (1u << 26)
                || input->config.band > warp_size) return cudaErrorInvalidValue;
        }
        work_starts.push_back(work_count);
        work_count += query.pos_count;
        largest_query = std::max<size_t>(largest_query, query.pos_count);
        anchor_capacity += cap;
        chunk_capacity += std::min(cap, fused_chunk_limit);
    }
    if (work_count != input->query_work_count || work_count > UINT32_MAX || anchor_capacity > UINT32_MAX
        || chunk_capacity > UINT32_MAX || input->pair_count > max_blocks) return cudaErrorInvalidValue;
    if (input->pair_count == 0) return cudaSuccess;
    if (work_count == 0) {
        for (size_t i = 0; i < input->pair_count; ++i) summaries[i] = {};
        return cudaSuccess;
    }
    const size_t sizes[F_BUFFER_COUNT] = {
        input->key_count * sizeof(uint32_t), input->offset_count * sizeof(uint32_t),
        input->ref_position_count * sizeof(FusedPosition), input->query_position_count * sizeof(FusedQueryPosition),
        input->sketch_count * sizeof(FusedSketch), input->pair_count * sizeof(FusedPair),
        input->pair_count * sizeof(uint32_t), work_count * sizeof(FusedDecision),
        input->pair_count * sizeof(FusedSummary), 2 * sizeof(uint32_t),
        anchor_capacity * sizeof(ChainAnchor), anchor_capacity * fused_output_size(input->compact),
        work_count * sizeof(uint8_t), chunk_capacity * sizeof(uint32_t),
    };
    for (unsigned index = 0; index < F_BUFFER_COUNT; ++index) {
        cudaError_t status = reserve(buffers[index], sizes[index]);
        if (status != cudaSuccess) return status;
    }
    const void *uploads[] = {input->keys, input->offsets, input->ref_positions, input->query_positions,
                             input->sketches, input->pairs, work_starts.data()};
    FusedTimer timer(7);
    timer.mark(0);
    for (unsigned index = 0; index <= F_WORK_STARTS; ++index) {
        if (sizes[index] == 0) continue;
        cudaError_t status = cudaMemcpy(buffers[index].data, uploads[index], sizes[index], cudaMemcpyHostToDevice);
        if (status != cudaSuccess) return status;
    }
    cudaError_t status = cudaMemset(buffers[F_TOTALS].data, 0, sizes[F_TOTALS]);
    if (status != cudaSuccess) return status;
    timer.mark(1);
    FusedDeviceTile tile {
        static_cast<const uint32_t *>(buffers[F_KEYS].data),
        static_cast<const uint32_t *>(buffers[F_OFFSETS].data),
        static_cast<const FusedPosition *>(buffers[F_REF].data),
        static_cast<const FusedQueryPosition *>(buffers[F_QUERY].data),
        static_cast<const FusedSketch *>(buffers[F_SKETCHES].data),
        static_cast<const FusedPair *>(buffers[F_PAIRS].data),
        static_cast<const uint32_t *>(buffers[F_WORK_STARTS].data),
        static_cast<FusedDecision *>(buffers[F_DECISIONS].data),
        static_cast<FusedSummary *>(buffers[F_SUMMARIES].data),
        static_cast<uint32_t *>(buffers[F_TOTALS].data),
        static_cast<ChainAnchor *>(buffers[F_CHAIN_ANCHORS].data),
        buffers[F_ANCHORS].data,
        static_cast<uint8_t *>(buffers[F_KEEP].data),
        static_cast<uint32_t *>(buffers[F_CHUNK_ENDS].data),
        input->config, input->fragment_length,
    };
    dim3 grid(std::min<size_t>((largest_query - 1) / tile_threads + 1, max_blocks), input->pair_count);
    fused_lookup<<<grid, tile_threads>>>(tile);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    timer.mark(2);
    fused_plan<<<input->pair_count, tile_threads>>>(tile);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    timer.mark(3);
    if (input->compact) {
        fused_expand<CompactFusedOutput><<<grid, tile_threads>>>(tile);
    } else {
        fused_expand<FusedOutput><<<grid, tile_threads>>>(tile);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    timer.mark(4);
    // Spread independent chunks across CTAs without provisioning for every
    // possible singleton chunk. Extra chunks stride across the same CTAs.
    const unsigned chain_groups = std::min<size_t>((largest_query - 1) / 2048 + 1, 16);
    const dim3 chain_grid(chain_groups, input->pair_count);
    if (input->compact) {
        fused_chain<CompactFusedOutput><<<chain_grid, tile_threads>>>(tile);
    } else {
        fused_chain<FusedOutput><<<chain_grid, tile_threads>>>(tile);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    timer.mark(5);
    status = cudaMemcpy(summaries, tile.summaries, sizes[F_SUMMARIES], cudaMemcpyDeviceToHost);
    if (status != cudaSuccess) return status;
    timer.mark(6);
    timer.finish(F_UPLOAD, 6, true);
    return cudaSuccess;
}

extern "C" int skani_cuda_fused_copy(DeviceBuffer *buffers, const FusedTileOutput *output) {
    void *destinations[] = {output->anchors, output->keep, output->chunk_ends};
    const unsigned slots[] = {F_ANCHORS, F_KEEP, F_CHUNK_ENDS};
    const size_t sizes[] = {output->anchor_count * fused_output_size(output->compact), output->keep_count * sizeof(uint8_t),
                            output->chunk_count * sizeof(uint32_t)};
    if (sizes[0] == 0 && sizes[1] == 0 && sizes[2] == 0) return cudaSuccess;
    FusedTimer timer(2);
    timer.mark(0);
    for (unsigned index = 0; index < 3; ++index) {
        if (sizes[index] == 0) continue;
        if (sizes[index] > buffers[slots[index]].capacity) return cudaErrorInvalidValue;
        cudaError_t status = cudaMemcpy(destinations[index], buffers[slots[index]].data,
                                         sizes[index], cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return status;
    }
    timer.mark(1);
    timer.finish(F_RESULT_DOWNLOAD, 1, false);
    return cudaSuccess;
}
