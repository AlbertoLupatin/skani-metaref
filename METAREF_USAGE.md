# How skani is run in the MetaRefSGB pipeline

Read from the pipeline source (`MetaRefSGB-code/metarefsgb`, mainly `scripts/pipeline_commons.py`,
`scripts/getclosest.py`, `scripts/pair_rule.py`) and the Oct 2026 performance report. Constants are quoted
from the code; throughput figures are from the live Jun26_definitive run on cm7 (Sapphire Rapids).
Nothing here was re-measured when this file was written.

## 1. Inputs: FASTA once, saved sketches afterwards

Genomes (FASTA) are sketched once with `skani sketch`, in batches of 500 genomes per invocation
(`SKANI_SKETCH_BATCH_SIZE`), each batch into its own temp folder and then renamed to `<genome>.sketch`:

```bash
skani sketch -t <threads_per_run> -l <batch_list.txt> -o <tmp_batch_dir>
```

Every later comparison runs on the saved `.sketch` files, never on FASTA. Database genomes already have
sketches in the release DB, so only new input genomes are sketched. Sketches are passed to `dist` and
`triangle` as text files listing one sketch path per line ("pastes", chunked, see below).

## 2. The comparison flags

All pairwise runs share one flag set (`pair_rule.SKANI_FLAGS`):

```
-s 0.01 --min-af 0
```

- `-s 0.01`: marker screen at 0.01% (about one shared marker) instead of the default 80, so every
  pair skani can measure is reported.
- `--min-af 0`: no alignment-fraction filter (default 15). AF is applied later, in the pipeline
  (`NORMAL_AF = 15`).
- `-c`, `-m`, `-k` are left at their defaults.

Output is piped straight into `pigz` and written as `.tsv.gz`.

## 3. Exact commands

Input genomes vs database members of the same SGB (assignment step, `skani_dist_block`):

```bash
skani dist -t <T> -s 0.01 --min-af 0 --ql <input_paste.txt> --rl <db_paste.txt> | pigz > <block>.tsv.gz
```

All-vs-all inside a set of genomes (local re-clustering, dereplication), one triangle per chunk, one `dist`
per pair of chunks:

```bash
skani triangle -t <T> -s 0.01 --min-af 0 -l <paste.txt> | pigz > <paste>.tri.gz
skani dist     -t <T> -s 0.01 --min-af 0 --ql <paste_i.txt> --rl <paste_j.txt> | pigz > <paste_i>__<paste_j>.tsv.gz
```

The removal pipeline uses the same `skani dist ... --ql --rl` form (output to a plain file), and a few
re-checks use `skani dist -t 1 ... --ql <list> --rl <list>` on very small sets.

## 4. Queries, references and threads in a typical job

skani is not used to search the whole database. A mash prefilter (1,000-genome input chunks against ~240k
centroids) first picks candidate SGBs; skani then compares each SGB's **input genomes against that SGB's
database members only**. So one job is "N input genomes x M members of one SGB", not "query vs entire DB".

- **Chunking:** a paste file holds at most 10,000 genomes (`CHUNK_SIZE_PER_SGB_IN`, `CHUNK_SIZE_PER_SGB_DB`,
  `CHUNK_SIZE_CENTROIDS_FROM_SCRATCH`). A bigger set becomes several blocks. This size must not change:
  skani values differ between `triangle` and `dist`.
- **Small SGBs** (`n_input x n_db < 100 x 100`, `SMALL_SGB_THRESHOLD`): most SGBs are a single block, and those under this size are treated as small. They run
  `nproc_io` (default 12) at a time, each with `max(nproc_cpu, nproc_io) // nproc_io` threads, which is
  8 threads at the default `--nproc_cpu 100`.
- **Big SGBs:** per-SGB cost spans about five orders of magnitude and one SGB can hold more than half of
  all pairs. They go through a block queue with up to 4 local lanes of 40 threads
  (`SKANI_BLOCK_MAX_LANES`, `SKANI_BLOCK_THREADS_PER_LANE`) sharing the `--nproc_cpu` budget. Blocks of at
  least 10M pairs can also run on other nodes (`--remote_skani`, default `cm4:50,cm3:50`).
- **Largest observed job:** SGB10068, blocks such as 5,111 x 9,999 = 51.1M pairs, run on a 61-thread lane:
  12.8-13.7k pairs/s with the patched build (5.1-5.5k pairs/s stock); about 66 min per block.
- Thread scaling is sublinear: relative throughput 0.29 / 0.67 / 0.88 / 1.00 / 1.12 / 1.21 at
  16 / 32 / 48 / 64 / 96 / 128 threads, nothing gained past ~128 (`SKANI_THREAD_SPEEDUP`). Thread count
  changes only the row order of the output, not the values.
- Defaults: `--nproc_cpu 100`, `--nproc_io 12`. A 10k x 10k block is ~46 GB of text and ~72 GB RSS.

Not covered: a median/percentile of input and reference counts per SGB. That needs the run's block
listing; the numbers above are the thresholds and the extremes, not a measured distribution.
