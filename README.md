# skani for MetaRef

This version of [skani 0.2.2](https://github.com/bluenote-1577/skani/tree/v0.2.2) speeds up average nucleotide identity (ANI) and aligned fraction (AF) calculations for [MetaRefSGB](https://github.com/SegataLab/MetaRefSGB-code). The production source is pinned at [`metaref-installed-20261127`](https://github.com/AlbertoLupatin/skani-metaref/tree/metaref-installed-20261127) (`7cc5360`).

## What changed

- Sorted k-mer tables and more compact seed records reduce lookup overhead and memory use during comparisons.
- Presorted anchors and AVX2 chaining reduce the work per genome pair. A scalar fallback is available on CPUs without AVX2.

The patches are designed to preserve stock skani 0.2.2 ANI and AF values. When reproducing MetaRef results, keep the same command (`dist` or `triangle`) and query/reference orientation because they can affect results in skani 0.2.2.

## Build and run

Install a recent Rust toolchain with Cargo, a C compiler, and Make.

```sh
git clone --branch metaref-installed-20261127 https://github.com/AlbertoLupatin/skani-metaref.git
cd skani-metaref
cargo build --release --locked
./target/release/skani --version
```

```sh
# Compare a query to a reference.
./target/release/skani dist -t 8 -q query.fna -r reference.fna

# Write pairwise results as an edge list. List one FASTA or sketch path per line.
./target/release/skani triangle -t 8 -E -l genomes.txt > pairs.tsv
```

## Documentation and citation

- [MetaRefSGB usage](METAREF_USAGE.md) covers saved sketches, comparison flags, and block commands.
- [Performance notes](METAREF.md) describe the implementation and benchmark workloads.
- The [upstream skani guide](https://github.com/bluenote-1577/skani/wiki/skani-basic-usage-guide) explains commands and output columns. See [LICENSE](LICENSE) for licensing terms.

Shaw and Yu (2023). *Fast and robust metagenomic sequence comparison through sparse chaining with skani*. Nature Methods. [Paper](https://doi.org/10.1038/s41592-023-02018-3)
