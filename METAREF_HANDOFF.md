# MetaRefSGB skani handoff

Read this first. The exact production configuration is also recorded in [METAREF_USAGE.md](METAREF_USAGE.md). The workflow is already mapped below.

## Production workload

- The pipeline sketches new FASTA assemblies once in batches of 500 with `skani sketch -t T -l batch.txt -o tmp_dir`. Pairwise jobs consume saved `.sketch` files from text lists with one path per line.
- Mash selects candidate SGBs first. The main skani job compares input members of one SGB against that SGB's database members. The largest documented block was 5,111 × 9,999 (51.1 million pairs) at 61 threads on cm7 (Intel Sapphire Rapids). The original MetaRef fork sustained 12.8–13.7k pairs/s. A 10k × 10k block was estimated at 46 GB of text and 72 GB peak RSS.
- Keep query/reference orientation, list membership, and the existing block boundaries (at most 10,000 genomes per list). `triangle` and `dist` can return different values. Thread count can change TSV row order. Defaults for `-c`, `-m`, and `-k` are used.
- The small-block policy runs up to 12 jobs at once, typically 8 threads each. Large blocks use lanes of about 40 threads, with 10M+ pair blocks eligible for remote execution. Thread scaling is sublinear, so test with the allocation the pipeline actually gives the job.

```bash
skani dist -t "$T" -s 0.01 --min-af 0 --ql "$query_list" --rl "$ref_list" | pigz > block.tsv.gz
skani triangle -t "$T" -s 0.01 --min-af 0 -l "$list" | pigz > block.tri.gz
```

`-s 0.01` sets the permissive marker screen. `--min-af 0` leaves AF filtering to the pipeline, which applies 15% later. In indexed screening the existing strict threshold requires two shared markers at this setting. Preserve screening behavior as well as unrounded ANI and AF.

## Candidate and evidence

- Baseline is the original MetaRef fork at `d4b42e3`. Candidate code is commit `2f580b9` on `codex/metaref-indexed-blocks`. Both identify as skani 0.2.2. Build with `cargo build --release --locked`.
- The candidate indexes shared k-mers once per block, keeps exact lookup for other keys, reuses sorted seed coordinates, and avoids repeated allocation and candidate scans in chaining where the winner can be established exactly. It stops marker counting at the existing acceptance threshold when safe. The `dist` writer releases ranked query groups in batches so it need not hold thousands of queries' results at once.
- All 18 tests passed. A differential check of 784 ordered pairs found bit-identical ANI, AF, CI, and other result fields. The fixtures included real assemblies, repeats, and reverse-complemented contigs.
- One local end-to-end `dist` timing with the production flags, one thread, and 32 × 64 related synthetic sketches was 1.60 s for the original fork and 0.80 s for the candidate. Peak RSS was 91 MiB and 57 MiB respectively. All 2,048 TSV rows matched byte-for-byte. Neither the 61-thread speedup nor production-block peak RSS has been measured.

## Follow-up optimization

- The seed index uses `FxHashMap` for keys outside the shared table. Chaining skips interval sorting and overlap searches when there is at most one interval per chunk and the reference ranges are already disjoint and ordered. ANI estimation defers extra seed counts until the fragment can qualify for the existing correction.
- Regular sketch files up to 4 MiB are decoded from a reusable input buffer. Larger sketches use streaming deserialization. Existing `.sketch` files use the same format.

Local `dist | pigz` results against `70eaaac` used the production flags on saved sketches from synthetic
1.8 Mb assemblies. Each wall time is the median of five alternating runs per build at two skani threads
on an AMD EPYC 9V74 VM with a two-CPU quota.

| Block | Handoff build | Follow-up | Wall time reduction |
| --- | ---: | ---: | ---: |
| 48 × 96, collinear | 0.854 s | 0.721 s | 15.6% |
| 48 × 96, fragmented | 0.959 s | 0.866 s | 9.7% |
| 48 × 96, indel-heavy | 0.929 s | 0.801 s | 13.8% |
| 64 × 80, fragmented with inverted marker index | 1.075 s | 0.895 s | 16.8% |

All 19 tests passed. The benchmark headers and full TSV row multisets matched. The 22,509 raw pair
results checked across `dist` and `triangle` matched bit for bit, including confidence intervals
where requested. Production throughput and peak memory at 40–61 threads still need to be measured.

## Optional flat nucleotide sketches

`skani sketch --flat-sketches` writes the versioned standalone sketch layout from skani 0.4. Files
still use the `.sketch` extension. Legacy sketches remain the default and both layouts can share an
input list. `dist` and `triangle` build their block indexes directly from the flat seed arrays.
For AAI, use the legacy format to retain reading-frame information. The folder's `markers.bin`
continues to support this fork's `search`. [Upstream skani 0.4.0](https://github.com/bluenote-1577/skani/releases/tag/v0.4.0)

```bash
skani sketch --flat-sketches -t "$T" -l batch.txt -o tmp_dir
```

A local 64 × 80 nucleotide block gave the same printed ANI and AF on upstream 0.4 and MetaRef
`64655b6`. With one thread the comparison stage took 4.35 s upstream and 1.47 s in MetaRef.
The flat format is used with MetaRef's existing comparison code.

Separate sketch files were 43% smaller on the synthetic fixtures. The timings below are medians
of five alternating runs per build, using two threads and the production `dist | pigz` flags.
Startup includes reading all sketches and building the block indexes.

| Block | Startup, legacy → flat | Wall time, legacy → flat | Peak RSS, legacy → flat |
| --- | ---: | ---: | ---: |
| 48 × 96, collinear | 0.144 → 0.115 s | 0.733 → 0.702 s | 96 → 103 MiB |
| 64 × 80, fragmented with inverted marker index | 0.171 → 0.123 s | 0.942 → 0.908 s | 148 → 120 MiB |
| 48 × 96, indel-heavy | 0.153 → 0.112 s | 0.797 → 0.740 s | 134 → 109 MiB |

All 22 tests passed. The format comparison matched 23,021 raw pair results across `dist` and `triangle`, including
mixed-format lists and confidence intervals. Both binaries read the flat nucleotide files produced
by the other on the 64 × 80 sample. `search` returned the same 576 rows from either sketch folder.

## CPU efficiency and lane sizing

`dist` groups four queries and compares them in reference order to reuse cached seed indexes.
Each tile restores the original candidate order before the TSV is ranked, including equal-ANI
hits with a result limit. This is automatic at one or two skani threads when the block has
multiple queries and at least 32 references. The `--reference-tiling` option enables it at
higher thread counts. Chaining also pre-orients reference coordinates so its AVX2 and scalar
integer loops can use fewer instructions per predecessor.

Local results against `714af33` are medians of five alternating runs with cores pinned on the AMD
EPYC VM. The pipeline used flat sketches and `pigz -1 -p 1` within the same CPU allocation.

| Block | Pipeline CPU seconds at 1 core | Pipeline CPU seconds at 2 cores |
| --- | ---: | ---: |
| 48 × 96, collinear | 1.311 → 1.226 | 1.300 → 1.218 |
| 64 × 80, fragmented with inverted marker index | 1.598 → 1.484 | 1.588 → 1.539 |
| 48 × 96, indel-heavy | 1.403 → 1.308 | 1.350 → 1.275 |

All 22 tests passed. The 24,566 unrounded pair results matched bit for bit, including confidence
intervals, `triangle`, and tied output capped with `-n`.

On the same two cores, the optimized build finished two simultaneous one-thread jobs in
1.550 s using 2.872 CPU-seconds. Two sequential two-thread jobs took 1.521 s and used 2.933
CPU-seconds. Each schedule processed the same 9,728 pairs, and times are medians of four runs.

The Xeon Gold 6418H node has four NUMA nodes, each with 24 physical cores, two SMT threads per
core and a shared 60 MiB L3. For a 100-CPU budget, first measure four independent 23-thread
skani jobs with one compression core per job. This uses 96 physical cores. The pasted affinity
allowed CPUs 0–191. Use masks that are available in the actual job allocation.

| NUMA node | skani CPUs | Compression CPU | SMT siblings |
| --- | --- | --- | --- |
| 0 | 0–22 | 23 | 96–119 |
| 1 | 24–46 | 47 | 120–143 |
| 2 | 48–70 | 71 | 144–167 |
| 3 | 72–94 | 95 | 168–191 |

For example, on node 0:

```bash
set -o pipefail
numactl --physcpubind=0-22 --localalloc \
  skani dist -t 23 -s 0.01 --min-af 0 --ql "$query_list" --rl "$ref_list" |
  taskset -c 23 pigz -1 -p 1 > block.tsv.gz
```

At the same 96-core budget, compare one 23-thread, two 11-thread, or three 7-thread skani
jobs per socket, each with its own compression core. Run the same queue of blocks under
each split. Check free memory per node before filling all lanes with large blocks.
Measure aggregate pairs per wall second for the queue and wall time for the largest block.

To compare the two scheduling paths with the same release binary on a real block:

```bash
PIGZ_THREADS=1 PIGZ_LEVEL=1 CANDIDATE_REFERENCE_TILING=1 \
  scripts/bench_metaref_dist.sh /path/to/skani /path/to/skani \
  /path/to/query.list /path/to/ref.list 23 256
```

Record the CPU model and available instruction sets, cores per NUMA node, shared caches, and
the job's allowed CPUs. Compare total pairs per CPU-second and per wall second at the same
allocation.

## AVX-512 chaining experiment

Build the AVX2 and AVX-512 versions separately with a Rust toolchain that supports stable
AVX-512 intrinsics:

```bash
cargo build --release --locked --target-dir target/avx2
cargo build --release --locked --target-dir target/avx512 --features avx512-chaining
```

The AVX-512 version evaluates 16 predecessors per vector. It packs the integer score and
candidate order into one comparison, so equal scores select the same most recent predecessor.
It checks CPU support and score bounds at runtime and uses the existing kernels elsewhere.

Both builds passed all 23 tests. A differential run matched 24,566 unrounded results bit for
bit. Across three blocks at one and two cores on the AMD EPYC VM, median pipeline CPU time
ranged from 6.7% lower to 5.9% higher than AVX2. Sapphire Rapids throughput remains unmeasured.

Compare the two binaries on one socket before testing all four sockets together:

```bash
numactl --physcpubind=0-23 --localalloc env PIGZ_THREADS=1 PIGZ_LEVEL=1 \
  scripts/bench_metaref_dist.sh "$PWD/target/avx2/release/skani" \
  "$PWD/target/avx512/release/skani" "$query_list" "$ref_list" 23 256
```

## Exact screening and chaining shortcuts

In indexed `dist` and `triangle` blocks where two shared markers suffice, the screen uses direct
marker membership checks once only a small number of references still need a decision. It
preserves the original first-hit order for tied results. Blocks with higher thresholds use
the general marker count.

In a screening-only benchmark with 4,096 references and 1,536 query markers, one unmatched
reference made the old screen take 3.749 ms per query. Direct checks took 0.089 ms. With all
references matching, times were 0.095 and 0.099 ms respectively. These are medians of 31
single-core runs on synthetic marker sets. A separate 64 × 80 end-to-end test with one
unmatched reference showed about a 1% improvement at one core and similar timings at two.

Chaining can also skip a predecessor search when the immediately preceding anchor's gap
penalty is at most its score lead over every earlier anchor. An older anchor can gain at
most the anchor reward, so it cannot score higher. A tie goes to the most recent anchor,
as in the full search. The shortcut applies to scalar, AVX2 and AVX-512 integer chaining.

Against the screening-only build, this used 2–5% less pipeline CPU time on the fragmented
and indel-heavy synthetic blocks at one and two cores. Pipeline CPU time on the collinear
block was within 1.4% in either direction. Each result is the median of four alternating runs.

Both the default and AVX-512 builds passed all 25 tests. Each matched 29,622 unrounded
results against the prior implementation, including confidence intervals and tied output
selected with `-n`.

## Next steps

1. Run the included benchmark on an allocated cluster compute node, starting with a representative large SGB and the production thread count. Use the handoff build at `70eaaac` as the baseline to measure the follow-up optimization. Use absolute binary paths and run where relative sketch paths resolve. The final argument caps each list independently using evenly spaced entries. The script runs each binary once with `pigz`, compares the full TSV header and row multiset, and reports wall time, CPU time and skani peak RSS.

   ```bash
   scripts/bench_metaref_dist.sh /path/to/handoff/skani /path/to/candidate/skani \
     /path/to/query.list /path/to/ref.list 61 256
   ```

2. Record the script output, node model, thread allocation, and full query/reference counts. If the sample is exact and materially faster, validate one real production block before rolling out. Preserve the same query/reference lists and compare all decompressed rows with multiplicity while allowing row order to vary.
3. Use the production result to pick any further work. If the gap is mostly in the compressed pipeline, inspect output and compression throughput. If skani dominates, inspect scaling and locality with the actual node allocation before changing the code or adding a hardware-specific build. The candidate currently uses a portable release build.
