# skani 0.2.2 — MetaRef performance build

This is [skani](https://github.com/bluenote-1577/skani) v0.2.2 (Jim Shaw & Yun William Yu, MIT) with
performance patches developed for the MetaRef / MetaRefSGB pipeline. Upstream history is preserved:
the first commits are upstream's, and the whole change set is the single commit on top of tag `v0.2.2`
(`git diff v0.2.2 main`). `skani --version` still prints `skani 0.2.2`.

**Goal: identical output, less wall time.** No algorithmic or parameter change; ANI/AF values are
meant to match stock skani 0.2.2 exactly.

## What changed

Files touched: `src/chain.rs`, `src/dist.rs`, `src/params.rs`, `src/triangle.rs`, `src/types.rs`.

- flat k-mer tables with merge-join instead of hash lookups
- anchors are emitted presorted (no per-pair sort)
- integer AVX2 chaining DP (whole-chunk, lane-masked); scalar fallback when AVX2 is absent
  (runtime detection, so a portable build still runs on older CPUs)
- exact union-find for the partition vector
- bootstrap confidence intervals are only computed with `--ci` / `--detailed`

## Measured (MetaRef internal testing, not a general benchmark)

- ~2.4-2.5x faster than bioconda skani 0.2.2 on large E. coli sets (16-32 threads)
- ~2.4x on production-sized SGB distance blocks (12.8-13.7k vs 5.1-5.5k pairs/s)
- peak RSS up to ~38% higher
- output identical to stock on 5 synthetic + 5 production blocks and a multi-mode test battery;
  modes that are non-deterministic in stock skani were compared at `-t 1`
- the speed-up comes from the structural rewrite above; small local tweaks alone gave ~0%

Caveat: values depend on `triangle` vs `dist` and on query/reference orientation in stock skani too,
so do not swap one mode for the other and expect bit-identical numbers.

## Build

```bash
cargo build --release --locked
./target/release/skani --version   # skani 0.2.2
```

Requires a Rust toolchain recent enough for the locked dependency set. Do not set `-C target-cpu=native`
if the binary must run on several node types; AVX2 is selected at runtime.

## License

MIT, as upstream (see `LICENSE`). Copyright (c) 2022 Jim Shaw.
