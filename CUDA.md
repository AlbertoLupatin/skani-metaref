# Experimental CUDA chaining and seed lookup

The MetaRef fork can offload chaining and seed-key lookup to an NVIDIA GPU
for `dist` and `triangle`. Sketch loading, marker screening, anchor construction,
chain traceback, ANI and AF calculation, and output remain on the CPU. Device
transfers and synchronization contribute to the end-to-end runtime.

## Build and run

Use a Linux CUDA toolkit with `nvcc` and a compatible NVIDIA driver on the
execution node. If the toolkit is provided as a cluster module, load that
module for the build and the run so the CUDA runtime library is available.
The CPU build requires no CUDA toolkit.

```bash
cargo build --locked --release --features cuda
SKANI_GPU=1 SKANI_GPU_STAGE=chain target/release/skani dist -t 32 -s 0.01 --min-af 0 \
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
| `both` | Chaining and seed-key lookup |

Anchor chunks outside the GPU chaining implementation's supported range
use CPU chaining in either mode that enables GPU chaining. GPU chaining
requires integer-compatible scoring, a predecessor band of at most 32,
and sorted anchors from a single query contig with positions that fit in
signed 32-bit integers. Initialization and CUDA execution errors fail the
command. A successful run reports
completed CUDA seed lookups and completed CUDA chaining chunks on stderr.
For a manual pipeline, use Bash `set -o pipefail` so a skani error fails the
command even if `pigz` exits successfully.

## Benchmark on the GPU node

Run both paths in the same allocation using the same saved sketch lists,
CPU thread count, and compression settings. On `shortGPUQ`, request one H100
and leave enough allocated CPU capacity for both skani and pigz. Use the
site's scheduler syntax and keep the allocation within the eight-hour limit. Start with a
representative smaller block before scheduling a production-sized comparison.
Use scratch storage that can hold the results and the temporary parity files.
In the examples, set `SCRATCH` to an existing writable directory.

From the repository root, smoke-test with two included E. coli fixtures.

```bash
smoke=$(mktemp -d "$SCRATCH/skani-smoke.XXXXXX")
printf '%s\n' test_files/e.coli-K12.fasta test_files/e.coli-o157.fasta > "$smoke/fasta.list"
target/release/skani sketch -t 2 -l "$smoke/fasta.list" -o "$smoke/sketches"
find "$smoke/sketches" -type f -name '*.sketch' > "$smoke/sketch.list"
scripts/benchmark_cuda.sh target/release/skani 2 1 "$smoke" \
  dist "$smoke/sketch.list" "$smoke/sketch.list"
scripts/benchmark_cuda.sh target/release/skani 2 1 "$smoke" \
  triangle "$smoke/sketch.list"
```

For production-shaped blocks, use the original query and reference lists.
Each invocation compares the patched CPU with one selected GPU mode. It
defaults to `chain`. To measure another mode, pass `--stage lookup` or
`--stage both` in its own invocation.

```bash
scripts/benchmark_cuda.sh target/release/skani 32 4 "$SCRATCH" \
  dist query.list ref.list

scripts/benchmark_cuda.sh target/release/skani 32 4 "$SCRATCH" \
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
selected stage. For `both`, both counters must be positive.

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
dynamic-programming step. The benchmark runs CPU first, so repeat it on the
same node to see how warm file caches affect throughput.

In a one-thread CPU profile of 3,600 nominal comparisons using repeated E. coli
fixtures, chaining DP and partitioning accounted for about 36% of comparison
wall time, and seed lookup plus match recording accounted for about 8%.
Both percentages were measured on the CPU.
