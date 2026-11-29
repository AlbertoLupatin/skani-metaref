//! Cross-pair scheduling for the experimental CUDA pipeline.

use super::*;

#[path = "fused.rs"]
mod fused;
pub(super) use fused::print_fused_counts;
use crate::cuda::{self, LookupPair};
use fxhash::FxHashSet;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

// Exact worst-case bound for anchor expansion, in addition to key limits.
// Packing, CPU expansion, and device buffers may hold copies simultaneously.
const MAX_TILE_ANCHOR_WORK_ITEMS: usize = 4_000_000;
pub(crate) const QUERY_WINDOW_SIZE: usize = 4;
const REFERENCE_WINDOW_SIZE: usize = 8;
const MAX_TILE_PAIRS: usize = QUERY_WINDOW_SIZE * REFERENCE_WINDOW_SIZE;
const MAX_SCREENING_WORKERS: usize = 64;
const MAX_SCREENING_CANDIDATES: usize = 1_000_000;

fn screening_lookahead(threads: usize, reference_count: usize) -> usize {
    let by_memory = MAX_SCREENING_CANDIDATES / reference_count.max(1);
    let width = threads.min(MAX_SCREENING_WORKERS).min(by_memory);
    // Preserve the original four-query traversal across lookahead boundaries.
    (width / QUERY_WINDOW_SIZE).max(1) * QUERY_WINDOW_SIZE
}

static LOOKUP_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static LOOKUP_MULTIPAIR: AtomicUsize = AtomicUsize::new(0);
static LOOKUP_QUERY_KEYS: AtomicUsize = AtomicUsize::new(0);
static LOOKUP_HITS: AtomicUsize = AtomicUsize::new(0);
static LOOKUP_SKETCHES: AtomicUsize = AtomicUsize::new(0);
static CHAIN_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
static CHAIN_MULTIPAIR: AtomicUsize = AtomicUsize::new(0);

pub(super) fn print_counts() {
    for (label, counter) in [
        ("lookup launches completed", &LOOKUP_LAUNCHES),
        ("lookup multipair launches completed", &LOOKUP_MULTIPAIR),
        ("lookup query keys processed", &LOOKUP_QUERY_KEYS),
        ("lookup hits returned", &LOOKUP_HITS),
        ("lookup sketch arrays uploaded", &LOOKUP_SKETCHES),
        ("chaining launches completed", &CHAIN_LAUNCHES),
        ("chaining multipair launches completed", &CHAIN_MULTIPAIR),
    ] {
        eprintln!("skani: CUDA tiled {}: {}", label, counter.load(Relaxed));
    }
}

/// Visits screened pairs in small windows on both axes to reuse the GPU keys
/// for query and reference sketches. Empty windows are skipped.
pub(crate) fn for_each_candidate_window(
    candidates: impl IntoIterator<Item = (usize, Vec<usize>)>,
    mut emit: impl FnMut(usize, usize),
) {
    let mut candidates: Vec<_> = candidates.into_iter()
        .map(|(query, mut refs)| {
            refs.sort_unstable();
            (query, refs.into_iter().peekable())
        })
        .collect();
    while let Some(window) = candidates.iter_mut()
        .filter_map(|(_, refs)| refs.peek().map(|reference| reference / REFERENCE_WINDOW_SIZE))
        .min()
    {
        for (query, refs) in &mut candidates {
            while let Some(reference) = refs.next_if(|reference| reference / REFERENCE_WINDOW_SIZE == window) {
                emit(*query, reference);
            }
        }
    }
}

pub(crate) struct TiledPair<'a> {
    pub(crate) reference: &'a Sketch,
    pub(crate) query: &'a Sketch,
    pub(crate) reference_flat: &'a FlatSeeds,
    pub(crate) query_flat: &'a FlatSeeds,
    pub(crate) map_params: MapParams<'a>,
}

impl<'a> TiledPair<'a> {
    fn effective_flats(&self, switched: bool) -> (&'a FlatSeeds, &'a FlatSeeds) {
        if switched {
            (self.query_flat, self.reference_flat)
        } else {
            (self.reference_flat, self.query_flat)
        }
    }

    fn run_cpu(self) -> AniEstResult {
        chain_seeds_flat_profiled(
            self.reference,
            self.query,
            self.reference_flat,
            self.query_flat,
            self.map_params,
            None,
        )
    }
}

#[derive(Clone, Copy, Default)]
struct WorkBound {
    query_keys: usize,
    input_keys: usize,
    input_positions: usize,
    anchors: usize,
    query_positions: usize,
}

impl WorkBound {
    fn new(reference: &FlatSeeds, query: &FlatSeeds, query_contigs: usize, band: usize) -> Self {
        // A matched key contributes R * Q anchors only when both R and Q are
        // at most band. Also, 2 * R * Q <= R² + Q², including unmatched keys.
        let band_bound = reference.positions.len().min(query.positions.len()).saturating_mul(band);
        let squares = u128::from(reference.repeat_square_sum()) + u128::from(query.repeat_square_sum());
        let square_bound = usize::try_from(squares / 2).unwrap_or(usize::MAX);
        let input_keys = reference.kmers().len()
            .saturating_add(if reference.cuda_id == query.cuda_id { 0 } else { query.kmers().len() });
        Self {
            query_keys: query.kmers().len(),
            input_keys,
            input_positions: reference.positions.len().saturating_add(
                if reference.cuda_id == query.cuda_id { 0 } else { query.positions.len() }
            ),
            anchors: band_bound.min(square_bound),
            query_positions: query.positions.len().saturating_add(query_contigs),
        }
    }

    fn plus(&self, other: &Self) -> Self {
        Self {
            query_keys: self.query_keys.saturating_add(other.query_keys),
            input_keys: self.input_keys.saturating_add(other.input_keys),
            input_positions: self.input_positions.saturating_add(other.input_positions),
            anchors: self.anchors.saturating_add(other.anchors),
            query_positions: self.query_positions.saturating_add(other.query_positions),
        }
    }

    fn fits(&self, fused: bool) -> bool {
        self.query_keys <= cuda::MAX_TILE_QUERY_KEYS
            && self.input_keys <= cuda::MAX_TILE_INPUT_KEYS
            && (!fused || self.input_positions <= cuda::MAX_FUSED_INPUT_POSITIONS)
            && self.anchors.saturating_add(self.query_positions) <= MAX_TILE_ANCHOR_WORK_ITEMS
    }
}

pub(crate) struct TiledPairs<'a, Label> {
    pending: Vec<(Label, TiledPair<'a>, bool)>,
    work: WorkBound,
    sketch_ids: FxHashSet<u64>,
    fused: bool,
}

impl<'a, Label: Send> TiledPairs<'a, Label> {
    pub(crate) fn new() -> Self {
        Self {
            pending: Vec::new(),
            work: WorkBound::default(),
            sketch_ids: FxHashSet::default(),
            fused: fused_cuda_enabled(),
        }
    }

    pub(crate) fn screening_lookahead(&self, reference_count: usize) -> usize {
        screening_lookahead(rayon::current_num_threads(), reference_count)
    }

    pub(crate) fn push(
        &mut self,
        label: Label,
        pair: TiledPair<'a>,
        emit: &mut impl FnMut(Label, AniEstResult),
    ) {
        if pair.reference.contig_lengths.is_empty() || pair.query.contig_lengths.is_empty() {
            self.flush(emit);
            self.emit_cpu(label, pair, emit);
            return;
        }
        let switched = anchor_orientation(pair.reference, pair.query);
        let (reference, query) = pair.effective_flats(switched);
        let query_contigs = if switched { pair.reference.contigs.len() } else { pair.query.contigs.len() };
        let work = WorkBound::new(reference, query, query_contigs, pair.map_params.index_chain_band);
        if !work.fits(self.fused) || reference.kmers().is_empty() || query.kmers().is_empty() {
            self.flush(emit);
            self.emit_cpu(label, pair, emit);
            return;
        }
        let mut additional = work;
        if self.sketch_ids.contains(&reference.cuda_id) {
            additional.input_keys -= reference.kmers().len();
            additional.input_positions -= reference.positions.len();
        }
        if query.cuda_id != reference.cuda_id && self.sketch_ids.contains(&query.cuda_id) {
            additional.input_keys -= query.kmers().len();
            additional.input_positions -= query.positions.len();
        }
        if self.pending.len() == MAX_TILE_PAIRS || !self.work.plus(&additional).fits(self.fused) {
            self.flush(emit);
            additional = work;
        }
        self.work = self.work.plus(&additional);
        self.sketch_ids.insert(reference.cuda_id);
        self.sketch_ids.insert(query.cuda_id);
        self.pending.push((label, pair, switched));
    }

    fn emit_cpu(&self, label: Label, pair: TiledPair<'a>, emit: &mut impl FnMut(Label, AniEstResult)) {
        if self.fused {
            fused::count_fallback();
        }
        emit(label, pair.run_cpu());
    }

    pub(crate) fn flush(&mut self, emit: &mut impl FnMut(Label, AniEstResult)) {
        if self.pending.is_empty() {
            return;
        }
        let pending = std::mem::take(&mut self.pending);
        let work = std::mem::take(&mut self.work);
        self.sketch_ids.clear();
        if self.fused {
            fused::compare_pairs(pending, emit);
            return;
        }
        let mut sketches = Vec::new();
        let mut ids = FxHashMap::default();
        let mut add_sketch = |flat: &'a FlatSeeds| {
            *ids.entry(flat.cuda_id).or_insert_with(|| {
                let index = sketches.len();
                sketches.push(flat.kmers());
                index
            })
        };
        let descriptors: Vec<LookupPair> = pending.iter().map(|(_, pair, switched)| {
            let (reference, query) = pair.effective_flats(*switched);
            LookupPair { reference: add_sketch(reference), query: add_sketch(query) }
        }).collect();
        let hits = cuda::lookup_pairs(&sketches, &descriptors)
            .unwrap_or_else(|err| panic!("CUDA tiled lookup failed: {}", err));
        LOOKUP_LAUNCHES.fetch_add(1, Relaxed);
        LOOKUP_MULTIPAIR.fetch_add(usize::from(pending.len() >= 2), Relaxed);
        LOOKUP_QUERY_KEYS.fetch_add(work.query_keys, Relaxed);
        LOOKUP_HITS.fetch_add(hits.matches.len(), Relaxed);
        LOOKUP_SKETCHES.fetch_add(sketches.len(), Relaxed);
        CUDA_LOOKUPS.fetch_add(pending.len(), Relaxed);

        let prepared: Vec<_> = pending.into_par_iter().enumerate().map(|(index, (label, pair, switched))| {
            let mut exact_lookup = hits.matches[hits.offsets[index]..hits.offsets[index + 1]]
                .iter().map(|hit| (hit.query_index as usize, hit.reference_index as usize));
            let (chunks, switched) = get_anchors(
                pair.reference,
                pair.query,
                Some((pair.reference_flat, pair.query_flat)),
                &pair.map_params,
                None,
                Some(PreparedLookup { switched, hits: &mut exact_lookup }),
            );
            (label, pair, chunks, switched)
        }).collect();
        drop(hits);

        let mut groups = std::collections::BTreeMap::new();
        for (pair_index, (_, pair, chunks, _)) in prepared.iter().enumerate() {
            let Some(config) = cuda_chain_config(&pair.map_params, past_chain_length(&pair.map_params)) else {
                continue;
            };
            let key = (
                config.past_chain_length,
                config.band,
                config.anchor_score,
                config.max_gap,
                config.max_linear_distance,
            );
            let group = groups.entry(key).or_insert_with(|| CudaChainBatch::new(config));
            group.push_pair(pair_index, chunks);
        }
        let mut precomputed: Vec<Vec<_>> = (0..prepared.len()).map(|_| Vec::new()).collect();
        for group in groups.into_values() {
            if group.origins.is_empty() {
                continue;
            }
            CHAIN_LAUNCHES.fetch_add(1, Relaxed);
            if group.origins.first().unwrap().pair != group.origins.last().unwrap().pair {
                CHAIN_MULTIPAIR.fetch_add(1, Relaxed);
            }
            for (pair_index, chunk_index, result) in group.solve() {
                precomputed[pair_index].push((chunk_index, result));
            }
        }

        let completed: Vec<_> = prepared.into_par_iter().zip(precomputed).map(
            |((label, pair, chunks, switched), gpu_results)| {
                let chain_results = chain_anchors_with_results(&chunks, &pair.map_params, gpu_results);
                let ani = finish_ani(
                    pair.reference, pair.query, &chunks, switched, pair.map_params, chain_results, None,
                );
                (label, ani)
            },
        ).collect();
        for (label, ani) in completed {
            emit(label, ani);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::{for_each_candidate_window, screening_lookahead};

    #[test]
    fn screening_lookahead_preserves_windows_and_caps_candidate_storage() {
        assert_eq!(screening_lookahead(1, 10), 4);
        assert_eq!(screening_lookahead(7, 10), 4);
        assert_eq!(screening_lookahead(14, 10), 12);
        assert_eq!(screening_lookahead(100, 10), 64);
        assert_eq!(screening_lookahead(64, 150_000), 4);
        assert_eq!(screening_lookahead(64, 80_000), 12);
        assert_eq!(screening_lookahead(64, 2_000_000), 4);
    }

    #[test]
    fn candidate_windows_group_sparse_lists_without_dropping_pairs() {
        let candidates = vec![
            (7, vec![16, 1, 9, 1]),
            (3, vec![30, 2, 8]),
            (4, vec![]),
            (2, vec![17, 14]),
        ];
        let mut result = vec![];
        for_each_candidate_window(candidates, |query, reference| result.push((query, reference)));
        assert_eq!(
            result,
            vec![(7, 1), (7, 1), (3, 2), (7, 9), (3, 8), (2, 14), (7, 16), (2, 17), (3, 30)]
        );
    }
}
