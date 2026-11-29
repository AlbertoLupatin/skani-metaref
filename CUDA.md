# Experimental CUDA seed lookup, anchors, and chaining

The MetaRef fork can offload parts of `dist` and `triangle` to an NVIDIA GPU.
Sketch loading, marker screening, chain traceback, ANI and AF calculation, and
output run on the CPU. Device transfers and synchronization contribute to the
end-to-end runtime.

## Build and run

Use a Linux CUDA toolkit with `nvcc` and a compatible NVIDIA driver on the
execution node. If the toolkit is provided as a cluster module, load that
module for the build and the run so the CUDA runtime library is available.
The CPU build requires no CUDA toolkit.

```bash
cargo build --locked --release --features cuda
set -o pipefail
SKANI_GPU=1 SKANI_GPU_STAGE=fused target/release/skani dist -t 32 -s 0.01 --min-af 0 \
  --ql query.list --rl ref.list | pigz -p 4 > block.tsv.gz
```

If the toolkit is outside the default search path, set `CUDA_HOME` to its root
or `NVCC` to the compiler path. The build defaults to `compute_75` PTX.
Set `SKANI_CUDA_ARCH` to a toolkit-supported `compute_*` target for PTX or
an `sm_*` target for a native image. For an H100, build a native image with
CUDA Toolkit 11.8 or newer.

```bash
SKANI_CUDA_ARCH=sm_90 cargo build --locked --release --features cuda
```

The same binary uses the patched CPU path when `SKANI_GPU` is unset or set
to `0`. With `SKANI_GPU=1`, use `SKANI_GPU_STAGE` to choose the work.

| Stage | GPU work |
| --- | --- |
| `chain` (default) | Dynamic-programming scores and predecessor indices for eligible anchor chunks |
| `lookup` | Exact seed-key lookup |
| `both` | Chaining and seed-key lookup, submitted per pair |
| `tiled` | Seed-key lookup and chaining across batches of screened pairs |
| `fused` | Seed-key lookup, anchor construction, and chaining on the device for eligible pairs |

Anchor chunks outside the GPU chaining implementation's supported range
use CPU chaining in every mode that enables GPU chaining. GPU chaining
requires integer-compatible scoring, a predecessor band of at most 32,
and sorted anchors from a single query contig with positions that fit in
signed 32-bit integers. Initialization and CUDA execution errors fail the
command. A successful run reports completed CUDA seed lookups and chaining
chunks on stderr.
For a manual pipeline, use Bash `set -o pipefail` so a skani error fails the
command even if `pigz` exits successfully.

Tiled mode visits screened pairs in 4 × 8 candidate windows, grouping four
adjacent outer sketches with eight reference indices. An actual tile can
span adjacent windows and contains up to 32 pairs. Each tile uploads every
unique sketch's seed keys once and returns matches grouped by pair. A dispatch
includes device lookup and hit compaction. The CPU constructs anchors from
those matches. Eligible chaining chunks from multiple pairs are submitted
together when their scoring and band configuration match.

A tile holds up to 2 million unique input keys and 2 million effective-query
keys summed over pairs. The combined bound on expanded anchors and effective
query positions and contigs is 4 million. The anchor estimate uses the smaller
of the predecessor-band bound and a bound based on sums of squared per-key
occurrence counts. A capacity-limited or final tile can contain one pair.
Pairs with no seed keys or pairs that alone exceed the tile limits use the
CPU comparison path.

A compact lookup match contains two 32-bit indices and costs 8 bytes per hit.
Per-pair lookup returns one 32-bit index per query key at 4 bytes per key.
Above a 50% hit rate, the tiled match payload can exceed the dense per-pair
index payload. These estimates cover returned indices and exclude metadata,
uploads, and chaining transfers. Tiling aims to reduce repeated uploads and
per-pair launch costs. End-to-end throughput depends on the block measured.

Fused mode uses the same screened tiles, adds a cap of 8 million unique seed
positions, and groups pairs with matching chaining and fragment settings. The
tile uploads seed keys, occurrence offsets, and positions for each sketch's
effective reference or query role. The GPU keeps matches and expanded anchors
on the device through chaining DP. The CPU receives anchor records, kept-query
flags, chunk ends, and pair summaries for traceback and ANI/AF.

Each compact anchor record uses 8 bytes. It holds two 16-bit seed indices, a
26-bit nonnegative DP score, and a 6-bit backward predecessor distance within
the chunk. A tile uses this format when all effective sketches have at most
65,536 seed occurrences and the DP score bound fits in 26 bits. Other
eligible tiles use 16-byte records with full-width seed indices, scores, and
predecessors. Pairs that exceed the device workspace limits, contain multiple
matched query occurrences at a single coordinate, or exceed the device's
integer range use the CPU comparison path.

A host CUDA shim checked output parity and counted copy payloads for a
624-pair `dist` block with 104 queries and six references. Both lists
repeated saved sketches for the included E. coli K12 and W fixtures. The run
used four skani threads and `-s 0.01 --min-af 0`. Fused mode used compact
records for all 624 pairs with zero CPU fallbacks.

| Stage | Host to device | Device to host | Total bytes |
| --- | ---: | ---: | ---: |
| `tiled` | 431,559,768 | 360,406,256 | 791,966,024 |
| `fused` | 226,251,376 | 221,292,396 | 447,543,772 |

Fused mode reduced total copy payload by 43.5% on this fixture. It removes the
separate hit downloads and anchor uploads. Payload reduction depends on the
input's sketch reuse and seed repetition. The shim also checked `dist`
and `triangle` ANI/AF parity for both record formats, including a sketch
with more than 65,536 seed occurrences. Measure H100 throughput with the
benchmark below.

## Benchmark on the GPU node

Run both paths in the same allocation using the same saved sketch lists,
CPU thread count, and compression settings. On `shortGPUQ`, request one H100
and leave enough allocated CPU capacity for both skani and pigz. Use the
site's scheduler syntax and keep the allocation within the eight-hour limit.
Start with a representative smaller block before scheduling a production-sized
comparison.
Use scratch storage that can hold the results and the temporary parity files.
In the examples, set `SCRATCH` to an existing writable directory.

From the repository root, smoke-test with three included E. coli fixtures.

```bash
smoke=$(mktemp -d "$SCRATCH/skani-smoke.XXXXXX")
printf '%s\n' test_files/e.coli-K12.fasta test_files/e.coli-o157.fasta \
  test_files/e.coli-W.fasta > "$smoke/fasta.list"
target/release/skani sketch -t 2 -l "$smoke/fasta.list" -o "$smoke/sketches"
find "$smoke/sketches" -type f -name '*.sketch' > "$smoke/sketch.list"
scripts/benchmark_cuda.sh --stage fused target/release/skani 2 1 "$smoke" \
  dist "$smoke/sketch.list" "$smoke/sketch.list"
scripts/benchmark_cuda.sh --stage fused target/release/skani 2 1 "$smoke" \
  triangle "$smoke/sketch.list"
```

For production-shaped blocks, use the original query and reference lists.
Each invocation compares the patched CPU with one selected GPU mode. It
defaults to `chain`. Pass `--stage lookup`, `--stage both`, `--stage tiled`,
or `--stage fused` to select a different mode. To compare stages, run each
on the same input lists. The smoke test uses three sketches so the triangle
has multiple eligible pairs.

```bash
scripts/benchmark_cuda.sh --stage fused target/release/skani 32 4 "$SCRATCH" \
  dist query.list ref.list

scripts/benchmark_cuda.sh --stage fused target/release/skani 32 4 "$SCRATCH" \
  triangle input.list
```

Pass `--stock /path/to/stock/skani` before the candidate path to include
unmodified skani v0.2.2. For this fork, commit `666894c` is the v0.2.2 baseline
before the MetaRef performance patches. Use the same release build settings
for both binaries. Add `--cpu-only` with `--stock` for a parity run on a CPU node.

The script uses the MetaRef production flags `-s 0.01 --min-af 0` and times
skani piped into pigz, including initialization, input loading, and output.
Profiling and parity checks are outside the reported timings. `timings.tsv`
reports stage, elapsed wall time, nominal pairs, nominal pairs per second,
completed CUDA lookups, and completed CUDA chaining chunks. Nominal pairs
are the list-size cross product for `dist` and n(n-1)/2 for `triangle`,
before screening. The benchmark requires a positive counter for each
selected stage. For `both`, `tiled`, and `fused`, both counters must be positive.
A fused benchmark requires a fused dispatch with accepted results from at
least two pairs. It records total fused dispatches, multi-pair dispatches,
accepted GPU pairs, CPU fallback pairs, and payload bytes in both directions.
CPU fallback covers pairs outside the fusion limits and pairs whose device
results cannot be used.

A tiled run requires at least one successful launch covering multiple pairs
for each of lookup and chaining. The report includes all tiled launches,
multi-pair launches, lookup query keys, hits, and sketch arrays uploaded.
Each lookup launch counts a logical tile dispatch and can include several
device kernels. Compare uploaded arrays with two arrays per lookup pair to
estimate reuse within tiles. That reference count assumes separate uploads
for every pair. Estimate compact return bytes by multiplying hits by 8
and dense return bytes by multiplying keys by 4.

The script compares `dist` headers and all complete rows, retaining duplicate
rows and ignoring row order. It compares both dense `triangle` matrices
in order, including the AF sidecar. Each run's compressed output, logs, and
timings are retained in a new benchmark directory. During verification,
`dist` can also need space for a full uncompressed baseline and external
sort spills. Set `SKANI_BENCH_SORT_MEMORY` to adjust the sort buffer, which
defaults to `1G`.

Run a separate invocation with `SKANI_PROFILE=1` to inspect screening,
anchor construction, chaining, and ANI stage costs. The `lookup_and_record`
stage is included in `anchors` and measures seed lookup plus CPU recording of
matches. The `chain_dp` stage is included in `chaining` and measures its
dynamic-programming step. Tiled and fused modes disable the per-pair profiler
because the GPU dispatches and CPU work are shared across pairs. Use the launch
counters and end-to-end wall time for those modes. The benchmark runs CPU
first, so repeat it on the same node to see how warm file caches affect
throughput.

In a one-thread CPU profile of 3,600 nominal comparisons using repeated E. coli
fixtures, chaining DP and partitioning accounted for about 36% of comparison
wall time, and seed lookup plus match recording accounted for about 8%.
Both percentages were measured on the CPU.

### Fused stage timings

Set `SKANI_GPU_TIMING=1` in a separate fused run to report cumulative
milliseconds on stderr. Keep the flag unset when comparing end-to-end wall
times because collecting CUDA events adds overhead.

```bash
SKANI_GPU=1 SKANI_GPU_STAGE=fused SKANI_GPU_TIMING=1 \
  target/release/skani dist -t 32 -s 0.01 --min-af 0 \
  --ql query.list --rl ref.list > fused.tsv 2> fused-timing.log
```

The CUDA events cover upload, lookup, planning, anchor expansion, chaining,
and the two download phases. The host CUDA API wall time includes the
time spent waiting in the native calls, so it overlaps the event times.
The host pack and wire unpack totals measure sketch metadata packing and
result validation and decoding. The CPU tile tail measures the elapsed time
to rebuild anchors and partitions and finish ANI/AF, including any CPU
fallbacks within a scheduled tile. The rebuild and finish-ANI worker times
sum across Rayon workers and can exceed the tile tail wall time. Use the
sampled tile and dropped sample counts to check event coverage.
