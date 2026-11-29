use super::*;
use crate::cuda::{ChainConfig, FusedPairResult};
use std::sync::atomic::AtomicU64;
use std::time::Instant;

static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static MULTIPAIR_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static COMPLETED_PAIRS: AtomicUsize = AtomicUsize::new(0);
static FALLBACK_PAIRS: AtomicUsize = AtomicUsize::new(0);
static UPLOAD_BYTES: AtomicUsize = AtomicUsize::new(0);
static DOWNLOAD_BYTES: AtomicUsize = AtomicUsize::new(0);
static HOST_REBUILD_NS: AtomicU64 = AtomicU64::new(0);
static HOST_ANI_NS: AtomicU64 = AtomicU64::new(0);
static HOST_TAIL_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn print_fused_counts() {
    for (label, counter) in [
        ("launches completed", &LAUNCHES),
        ("multipair launches completed", &MULTIPAIR_LAUNCHES),
        ("pairs completed", &COMPLETED_PAIRS),
        ("fallback pairs", &FALLBACK_PAIRS),
        ("bytes uploaded", &UPLOAD_BYTES),
        ("bytes downloaded", &DOWNLOAD_BYTES),
    ] {
        eprintln!("skani: CUDA fused {}: {}", label, counter.load(Relaxed));
    }
    if cuda::fused_timing_enabled() {
        cuda::print_fused_api_timings();
        for (label, ns) in [
            ("host anchor rebuild worker wall", HOST_REBUILD_NS.load(Relaxed)),
            ("host finish ANI worker wall", HOST_ANI_NS.load(Relaxed)),
            ("host tile tail wall", HOST_TAIL_NS.load(Relaxed)),
        ] {
            cuda::print_fused_timing(label, ns);
        }
    }
}

pub(super) fn count_fallback() {
    FALLBACK_PAIRS.fetch_add(1, Relaxed);
}

fn decode(
    reference: &FlatSeeds,
    query: &FlatSeeds,
    query_contigs: usize,
    fragment_length: usize,
    result: FusedPairResult,
) -> (AnchorChunks, Vec<ChainingResult>) {
    if result.anchors.is_empty() {
        assert!(result.chunk_ends.is_empty(), "CUDA returned chunks without anchors");
        return (AnchorChunks::default(), Vec::new());
    }

    assert_eq!(
        result.kept.len(),
        query.po_positions.len(),
        "CUDA returned an invalid query-position mask length"
    );
    let mut query_positions = vec![Vec::new(); query_contigs];
    for (position, keep) in query.po_positions.iter().zip(&result.kept) {
        if *keep != 0 {
            query_positions[position.contig_index as usize].push(position.pos);
        }
    }
    let anchors: Vec<_> = result.anchors.iter().map(|anchor| {
        assert_ne!(
            result.kept[anchor.query_index as usize], 0,
            "CUDA anchor references a filtered query position",
        );
        let q = &query.po_positions[anchor.query_index as usize];
        let r = &reference.positions[anchor.reference_index as usize];
        Anchor::new(
            &(r.pos, r.contig_index),
            &(q.pos, q.contig_index),
            r.phase,
            q.phase,
            r.canonical != q.canonical,
        )
    }).collect();
    debug_assert!(anchors.windows(2).all(|pair| pair[0] <= pair[1]));
    let (chunks, lengths, seeds_in_chunk) =
        chunk_anchors_fast(&anchors, &query_positions, fragment_length)
            .expect("CUDA anchors must belong to retained query positions");

    assert_eq!(
        result.chunk_ends.len(),
        chunks.len(),
        "CUDA returned a different number of anchor chunks",
    );
    let mut start = 0;
    let mut chaining_results = Vec::with_capacity(chunks.len());
    for (chunk, &device_end) in chunks.iter().zip(&result.chunk_ends) {
        let end = start + chunk.len();
        assert_eq!(device_end as usize, end, "CUDA anchor chunk boundaries differ");
        let steps = result.anchors[start..end].iter().map(|anchor| anchor.step);
        debug_assert!(steps.clone().enumerate().all(|(index, step)| {
            step.previous as usize <= index && step.score >= 0
        }));
        chaining_results.push(replay_cuda_steps(steps, chunks.len()));
        start = end;
    }
    (AnchorChunks { chunks, lengths, seeds_in_chunk }, chaining_results)
}

fn process_group<'a, Label>(
    pending: &[(Label, TiledPair<'a>, bool)],
    indices: &[usize],
    config: ChainConfig,
    fragment_length: u32,
    results: &mut [Option<FusedPairResult>],
) {
    let mut sketches = Vec::new();
    let mut ids = FxHashMap::default();
    let mut add_sketch = |flat: &'a FlatSeeds| {
        *ids.entry(flat.cuda_id).or_insert_with(|| {
            let index = sketches.len();
            sketches.push(flat);
            index
        })
    };
    let descriptors: Vec<_> = indices.iter().map(|&index| {
        let (_, pair, switched) = &pending[index];
        let (reference, query) = pair.effective_flats(*switched);
        LookupPair { reference: add_sketch(reference), query: add_sketch(query) }
    }).collect();
    let tile = cuda::fused_pairs(&sketches, &descriptors, config, fragment_length)
        .unwrap_or_else(|err| panic!("CUDA fused comparison failed: {}", err));
    assert_eq!(indices.len(), tile.pairs.len(), "CUDA fused pair count differs");
    LAUNCHES.fetch_add(1, Relaxed);
    let completed = tile.pairs.iter().filter(|result| result.is_some()).count();
    COMPLETED_PAIRS.fetch_add(completed, Relaxed);
    MULTIPAIR_LAUNCHES.fetch_add(usize::from(completed >= 2), Relaxed);
    UPLOAD_BYTES.fetch_add(tile.upload_bytes, Relaxed);
    DOWNLOAD_BYTES.fetch_add(tile.download_bytes, Relaxed);
    CUDA_LOOKUPS.fetch_add(indices.len(), Relaxed);
    for (&index, result) in indices.iter().zip(tile.pairs) {
        if let Some(result) = &result {
            CUDA_CHAINS.fetch_add(result.chunk_ends.len(), Relaxed);
        }
        results[index] = result;
    }
}

pub(super) fn compare_pairs<'a, Label: Send>(
    pending: Vec<(Label, TiledPair<'a>, bool)>,
    emit: &mut impl FnMut(Label, AniEstResult),
) {
    let mut groups = std::collections::BTreeMap::new();
    for (index, (_, pair, _)) in pending.iter().enumerate() {
        let params = &pair.map_params;
        let Some(config) = cuda_chain_config(params, past_chain_length(params)) else {
            continue;
        };
        let Ok(fragment_length) = u32::try_from(params.fragment_length) else {
            continue;
        };
        if fragment_length == 0 {
            continue;
        }
        let key = (
            fragment_length,
            config.past_chain_length,
            config.band,
            config.anchor_score,
            config.max_gap,
            config.max_linear_distance,
        );
        let (_, indices) = groups.entry(key).or_insert_with(|| (config, Vec::new()));
        indices.push(index);
    }
    let mut results: Vec<_> = (0..pending.len()).map(|_| None).collect();
    for ((fragment_length, ..), (config, indices)) in groups {
        process_group(&pending, &indices, config, fragment_length, &mut results);
    }

    let timing = cuda::fused_timing_enabled();
    let tail_start = timing.then(Instant::now);
    let completed: Vec<_> = pending.into_par_iter().zip(results).map(
        |((label, pair, switched), result)| {
            let Some(result) = result else {
                count_fallback();
                return (label, pair.run_cpu());
            };
            let rebuild_start = timing.then(Instant::now);
            let (reference, query) = pair.effective_flats(switched);
            let query_contigs = if switched { pair.reference.contigs.len() } else { pair.query.contigs.len() };
            let (chunks, chain_results) =
                decode(reference, query, query_contigs, pair.map_params.fragment_length, result);
            cuda::record_fused_timing(&HOST_REBUILD_NS, rebuild_start);

            let ani_start = timing.then(Instant::now);
            let switched = switched || chunks.chunks.is_empty();
            let ani = finish_ani(
                pair.reference,
                pair.query,
                &chunks,
                switched,
                pair.map_params,
                chain_results,
                None,
            );
            cuda::record_fused_timing(&HOST_ANI_NS, ani_start);
            (label, ani)
        },
    ).collect();
    cuda::record_fused_timing(&HOST_TAIL_NS, tail_start);
    for (label, ani) in completed {
        emit(label, ani);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{ChainStep, FusedAnchor};

    fn sketch(name: &str, lengths: [u32; 2], entries: &[(u32, u32, u32)]) -> Sketch {
        let mut seeds = KmerSeeds::default();
        for &(key, contig, pos) in entries {
            seeds.entry(key).or_default().push(SeedPosition {
                pos,
                contig_index: contig,
                canonical: true,
                phase: 0,
            });
        }
        Sketch {
            file_name: name.into(),
            kmer_seeds_k: Some(seeds),
            contigs: vec!["a".into(), "b".into()],
            total_sequence_length: lengths.iter().map(|&len| len as usize).sum(),
            contig_lengths: lengths.to_vec(),
            ..Sketch::default()
        }
    }

    #[test]
    fn fused_decode_preserves_repeats_filtered_seeds_and_gap_chunks() {
        let reference = sketch("reference", [150, 25], &[
            (1, 0, 10), (1, 0, 13), (2, 0, 20), (3, 0, 108), (4, 0, 112),
            (5, 1, 17), (6, 0, 1), (6, 0, 2), (6, 0, 3),
        ]);
        let query = sketch("query", [130, 20], &[
            (1, 0, 10), (2, 0, 20), (3, 0, 110), (4, 0, 112), (5, 1, 17),
            (6, 0, 14), (7, 0, 7),
        ]);
        let reference_flat = FlatSeeds::from_sketch(&reference);
        let query_flat = FlatSeeds::from_sketch(&query);
        let params = MapParams {
            anchor_score: 5.0,
            max_gap_length: 5.0,
            index_chain_band: 2,
            fragment_length: 30,
            bp_chain_band: 15,
            ..MapParams::default()
        };
        let (cpu_chunks, switched) = get_anchors(
            &reference, &query, Some((&reference_flat, &query_flat)), &params, None, None,
        );
        assert!(!switched);
        let cpu_chain = chain_anchors_ani(&cpu_chunks, &params, false);

        // k1 yields two anchors. k6 is filtered by the reference repetition
        // limit, while unmatched k7 remains in the first chunk's seed list.
        let result = FusedPairResult {
            anchors: [(1, 0, 0, 0), (1, 1, 1, 0), (3, 2, 0, 5), (4, 3, 0, 0), (5, 4, 0, 0), (6, 5, 0, 0)]
                .into_iter().map(|(query_index, reference_index, previous, score)| FusedAnchor {
                    query_index,
                    reference_index,
                    step: ChainStep { previous, score },
                }).collect(),
            kept: vec![1, 1, 0, 1, 1, 1, 1],
            chunk_ends: vec![3, 4, 5, 6],
        };
        let (fused_chunks, fused_chain) = decode(
            &reference_flat, &query_flat, query.contigs.len(), params.fragment_length, result,
        );
        assert_eq!(fused_chunks.chunks, cpu_chunks.chunks);
        assert_eq!(fused_chunks.lengths, cpu_chunks.lengths);
        assert_eq!(fused_chunks.seeds_in_chunk, cpu_chunks.seeds_in_chunk);
        assert_eq!(fused_chunks.seeds_in_chunk[0], vec![7, 10, 20]);
        for (cpu, fused) in cpu_chain.iter().zip(fused_chain) {
            assert_eq!(fused.pointer_vec, cpu.pointer_vec);
            assert_eq!(fused.score_vec, cpu.score_vec);
        }
    }
}
