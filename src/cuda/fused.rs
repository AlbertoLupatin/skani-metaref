use super::{
    check, ChainConfig, ChainStep, DeviceBuffer, LookupPair, MAX_CHAIN_BAND, MAX_TILE_INPUT_KEYS,
    MAX_TILE_PAIRS, MAX_TILE_QUERY_KEYS,
};
use crate::chain::FlatSeeds;
use crate::types::SeedPosition;
use std::cell::RefCell;
use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// Bounds allocations and keeps all tile-global offsets within the native u32 ABI.
const MAX_TILE_WORK: usize = 4_000_000;
pub(crate) const MAX_FUSED_INPUT_POSITIONS: usize = 2 * MAX_TILE_WORK;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct FusedPosition {
    pos: u32,
    contig: u32,
    flags: u32,
}

impl From<&SeedPosition> for FusedPosition {
    fn from(seed: &SeedPosition) -> Self {
        Self {
            pos: seed.pos,
            contig: seed.contig_index,
            flags: u32::from(seed.canonical) | (u32::from(seed.phase) << 8),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct FusedQueryPosition {
    seed: FusedPosition,
    key: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct FusedSketch {
    key_start: u32,
    key_count: u32,
    offset_start: u32,
    ref_pos_start: u32,
    query_pos_start: u32,
    pos_count: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
struct FusedPair {
    reference: u32,
    query: u32,
    anchor_capacity: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct FusedAnchor {
    pub(crate) query_index: u32,
    pub(crate) reference_index: u32,
    pub(crate) step: ChainStep,
}

// Keep these bit positions in sync with the CUDA encoder.
const BACKWARD_BITS: u32 = 6;
const MAX_PACKED_SCORE: u64 = (1u64 << (u32::BITS - BACKWARD_BITS)) - 1;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct CompactAnchor {
    indices: u32,
    step: u32,
}

enum AnchorOutput {
    Full(Vec<FusedAnchor>),
    Compact(Vec<CompactAnchor>),
}

impl AnchorOutput {
    fn new(count: usize, compact: bool) -> Self {
        if compact {
            Self::Compact(vec![CompactAnchor::default(); count])
        } else {
            Self::Full(vec![FusedAnchor::default(); count])
        }
    }

    fn byte_count(&self) -> usize {
        match self {
            Self::Full(anchors) => std::mem::size_of_val(anchors.as_slice()),
            Self::Compact(anchors) => std::mem::size_of_val(anchors.as_slice()),
        }
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Full(anchors) => anchors.as_mut_ptr().cast(),
            Self::Compact(anchors) => anchors.as_mut_ptr().cast(),
        }
    }

    fn get(&self, offset: usize, local_index: u32) -> Option<FusedAnchor> {
        match self {
            Self::Full(anchors) => anchors.get(offset).copied(),
            Self::Compact(anchors) => {
                let anchor = anchors.get(offset)?;
                let backward = anchor.step & ((1 << BACKWARD_BITS) - 1);
                if backward as usize > MAX_CHAIN_BAND {
                    return None;
                }
                Some(FusedAnchor {
                    query_index: anchor.indices & u32::from(u16::MAX),
                    reference_index: anchor.indices >> u16::BITS,
                    step: ChainStep {
                        previous: local_index.checked_sub(backward)?,
                        score: (anchor.step >> BACKWARD_BITS) as i32,
                    },
                })
            }
        }
    }
}

fn compact_eligible(
    reference_count: u32,
    query_count: u32,
    anchor_capacity: u32,
    anchor_score: i32,
) -> bool {
    let index_limit = u32::from(u16::MAX) + 1;
    let anchor_limit = u64::from(anchor_capacity).min(2 * u64::from(query_count));
    reference_count <= index_limit
        && query_count <= index_limit
        && anchor_limit * u64::from(anchor_score.unsigned_abs()) <= MAX_PACKED_SCORE
}

pub(crate) struct FusedPairResult {
    /// Sorted anchor identities and DP steps. The predecessor is chunk-local.
    pub(crate) anchors: Vec<FusedAnchor>,
    /// One byte, either 0 or 1, per effective query position-order occurrence.
    pub(crate) kept: Vec<u8>,
    /// Exclusive anchor endpoint of each chunk, relative to this pair.
    pub(crate) chunk_ends: Vec<u32>,
}

pub(crate) struct FusedTile {
    pub(crate) pairs: Vec<Option<FusedPairResult>>,
    pub(crate) upload_bytes: usize,
    pub(crate) download_bytes: usize,
}

struct PackedTile {
    keys: Vec<u32>,
    key_offsets: Vec<u32>,
    ref_positions: Vec<FusedPosition>,
    query_positions: Vec<FusedQueryPosition>,
    sketches: Vec<FusedSketch>,
    pairs: Vec<FusedPair>,
}

impl PackedTile {
    fn new(sketches: &[&FlatSeeds], pairs: &[LookupPair], band: usize) -> Result<Self, String> {
        if pairs.len() > MAX_TILE_PAIRS || band > MAX_CHAIN_BAND || sketches.len() > 2 * pairs.len()
        {
            return Err("CUDA fused tile exceeds pair-count, sketch-count or band limits".into());
        }

        let mut roles = vec![(false, false); sketches.len()];
        for pair in pairs {
            if pair.reference >= roles.len() || pair.query >= roles.len() {
                return Err("CUDA fused tile has an invalid sketch index".into());
            }
            roles[pair.reference].0 = true;
            roles[pair.query].1 = true;
        }
        let (key_count, ref_count, query_count) = sketches.iter().zip(&roles).fold(
            (0usize, 0usize, 0usize),
            |(keys, references, queries), (sketch, &(reference, query))| {
                (
                    keys.saturating_add(sketch.kmers().len()),
                    references.saturating_add(usize::from(reference) * sketch.positions.len()),
                    queries.saturating_add(usize::from(query) * sketch.positions.len()),
                )
            },
        );
        if key_count > MAX_TILE_INPUT_KEYS
            || ref_count > MAX_FUSED_INPUT_POSITIONS
            || query_count > MAX_FUSED_INPUT_POSITIONS
        {
            return Err("CUDA fused tile exceeds its input limits".into());
        }
        let mut tile = Self {
            keys: Vec::with_capacity(key_count),
            key_offsets: Vec::with_capacity(key_count + sketches.len()),
            ref_positions: Vec::with_capacity(ref_count),
            query_positions: Vec::with_capacity(query_count),
            sketches: Vec::with_capacity(sketches.len()),
            pairs: Vec::with_capacity(pairs.len()),
        };
        for (sketch, (is_reference, is_query)) in sketches.iter().zip(roles) {
            tile.push_sketch(sketch, is_reference, is_query)?;
        }
        let mut query_keys = 0usize;
        let mut work = 0usize;
        for pair in pairs {
            let reference = &tile.sketches[pair.reference];
            let query = &tile.sketches[pair.query];
            // A retained key contributes R*Q anchors. Thus both repeat filtering
            // and the sum of squared occurrences bound total expansion.
            let square_sum = u128::from(sketches[pair.reference].repeat_square_sum())
                + u128::from(sketches[pair.query].repeat_square_sum());
            let count_bound = usize::try_from(square_sum / 2).unwrap_or(usize::MAX);
            let band_bound = reference.pos_count.min(query.pos_count) as usize * band;
            let anchor_capacity = band_bound.min(count_bound);
            query_keys += query.key_count as usize;
            work += anchor_capacity + query.pos_count as usize;
            if query_keys > MAX_TILE_QUERY_KEYS || work > MAX_TILE_WORK {
                return Err("CUDA fused tile exceeds query-key or anchor-work limits".into());
            }
            tile.pairs.push(FusedPair {
                reference: pair.reference as u32,
                query: pair.query as u32,
                anchor_capacity: anchor_capacity as u32,
            });
        }
        Ok(tile)
    }

    fn push_sketch(
        &mut self,
        sketch: &FlatSeeds,
        is_reference: bool,
        is_query: bool,
    ) -> Result<(), String> {
        let keys = sketch.kmers();
        let count = sketch.positions.len();
        if sketch.offsets.len() != keys.len() + 1
            || sketch.offsets.first() != Some(&0)
            || sketch.offsets.last().copied().map(|n| n as usize) != Some(count)
            || sketch.offsets.windows(2).any(|ends| ends[0] >= ends[1])
            || sketch.po_positions.len() != count
            || sketch.rank_of_entry.len() != count
        {
            return Err(
                "CUDA fused tile has invalid sketch ranges or exceeds its input limits".into(),
            );
        }

        let offset_start = self.key_offsets.len();
        let query_pos_start = self.query_positions.len();
        self.sketches.push(FusedSketch {
            key_start: self.keys.len() as u32,
            key_count: keys.len() as u32,
            offset_start: offset_start as u32,
            ref_pos_start: if is_reference {
                self.ref_positions.len() as u32
            } else {
                0
            },
            query_pos_start: if is_query { query_pos_start as u32 } else { 0 },
            pos_count: count as u32,
        });
        self.keys.extend_from_slice(keys);
        self.key_offsets.extend_from_slice(&sketch.offsets);
        if is_reference {
            self.ref_positions
                .extend(sketch.positions.iter().map(FusedPosition::from));
        }
        if !is_query {
            return Ok(());
        }
        self.query_positions
            .extend(sketch.po_positions.iter().map(|seed| FusedQueryPosition {
                seed: seed.into(),
                key: u32::MAX,
            }));
        let query_positions = &mut self.query_positions[query_pos_start..];
        for (key, ends) in sketch.offsets.windows(2).enumerate() {
            for &rank in &sketch.rank_of_entry[ends[0] as usize..ends[1] as usize] {
                let Some(destination) = query_positions.get_mut(rank as usize) else {
                    return Err("CUDA fused sketch contains an invalid occurrence rank".into());
                };
                if destination.key != u32::MAX {
                    return Err("CUDA fused sketch contains a duplicate occurrence rank".into());
                }
                destination.key = key as u32;
            }
        }
        Ok(())
    }

    fn upload_bytes(&self) -> usize {
        self.keys.len() * size_of::<u32>()
            + self.key_offsets.len() * size_of::<u32>()
            + self.ref_positions.len() * size_of::<FusedPosition>()
            + self.query_positions.len() * size_of::<FusedQueryPosition>()
            + self.sketches.len() * size_of::<FusedSketch>()
            + self.pairs.len() * (size_of::<FusedPair>() + size_of::<u32>())
    }
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct FusedSummary {
    anchor_start: u32,
    anchor_count: u32,
    keep_start: u32,
    keep_count: u32,
    chunk_start: u32,
    chunk_count: u32,
    status: u32,
}

#[repr(C)]
struct FusedTileInput {
    keys: *const u32,
    key_count: usize,
    offsets: *const u32,
    offset_count: usize,
    ref_positions: *const FusedPosition,
    ref_position_count: usize,
    query_positions: *const FusedQueryPosition,
    query_position_count: usize,
    sketches: *const FusedSketch,
    sketch_count: usize,
    pairs: *const FusedPair,
    pair_count: usize,
    config: ChainConfig,
    fragment_length: u32,
    compact: u32,
    query_work_count: usize,
}

#[repr(C)]
struct FusedTileOutput {
    anchors: *mut c_void,
    anchor_count: usize,
    keep: *mut u8,
    keep_count: usize,
    chunk_ends: *mut u32,
    chunk_count: usize,
    compact: u32,
}

#[derive(Default)]
#[repr(C)]
struct FusedTimings {
    upload_ns: u64,
    lookup_ns: u64,
    plan_ns: u64,
    expand_ns: u64,
    chain_ns: u64,
    summary_download_ns: u64,
    result_download_ns: u64,
    timed_tiles: u64,
    dropped_samples: u64,
}

static HOST_PACK_NS: AtomicU64 = AtomicU64::new(0);
static HOST_API_NS: AtomicU64 = AtomicU64::new(0);
static HOST_UNPACK_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fused_timing_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SKANI_GPU_TIMING").as_deref() == Ok("1"))
}

pub(crate) fn record_fused_timing(counter: &AtomicU64, start: Option<Instant>) {
    if let Some(start) = start {
        counter.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    }
}

pub(crate) fn print_fused_timing(label: &str, ns: u64) {
    eprintln!("skani: CUDA fused timing {}: {:.3} ms", label, ns as f64 / 1_000_000.0);
}

pub(crate) fn print_fused_api_timings() {
    let mut events = FusedTimings::default();
    // The native function writes a cumulative by-value snapshot to this buffer.
    unsafe { skani_cuda_fused_timings(&mut events) };
    for (label, ns) in [
        ("host pack wall", HOST_PACK_NS.load(Relaxed)),
        ("host CUDA API wall", HOST_API_NS.load(Relaxed)),
        ("host wire unpack wall", HOST_UNPACK_NS.load(Relaxed)),
        ("event upload", events.upload_ns),
        ("event lookup", events.lookup_ns),
        ("event plan", events.plan_ns),
        ("event expand", events.expand_ns),
        ("event chain", events.chain_ns),
        ("event summary download", events.summary_download_ns),
        ("event result download", events.result_download_ns),
    ] {
        print_fused_timing(label, ns);
    }
    eprintln!("skani: CUDA fused timing event tiles sampled: {}", events.timed_tiles);
    eprintln!("skani: CUDA fused timing event samples dropped: {}", events.dropped_samples);
}

extern "C" {
    fn skani_cuda_fused_tile(
        buffers: *mut DeviceBuffer,
        input: *const FusedTileInput,
        summaries: *mut FusedSummary,
    ) -> c_int;
    fn skani_cuda_fused_copy(buffers: *mut DeviceBuffer, output: *const FusedTileOutput) -> c_int;
    fn skani_cuda_fused_timings(output: *mut FusedTimings);
}

thread_local! {
    static FUSED_TILE_BUFFERS: RefCell<[DeviceBuffer; 16]> = RefCell::new(Default::default());
}

fn compact_count(ranges: impl Iterator<Item = (u32, u32)>, max: usize) -> Result<usize, String> {
    let mut ranges: Vec<_> = ranges.filter(|(_, count)| *count != 0).collect();
    ranges.sort_unstable();
    let mut end = 0usize;
    for (start, count) in ranges {
        if start as usize != end || count as usize > max.saturating_sub(end) {
            return Err("CUDA fused tile returned invalid compact output ranges".into());
        }
        end += count as usize;
    }
    Ok(end)
}

pub(crate) fn fused_pairs(
    sketches: &[&FlatSeeds],
    pairs: &[LookupPair],
    config: ChainConfig,
    fragment_length: u32,
) -> Result<FusedTile, String> {
    if pairs.is_empty() {
        return Ok(FusedTile {
            pairs: Vec::new(),
            upload_bytes: 0,
            download_bytes: 0,
        });
    }
    if fragment_length == 0 {
        return Err("CUDA fused tile requires a positive fragment length".into());
    }
    let timing = fused_timing_enabled();
    let pack_start = timing.then(Instant::now);
    let packed = PackedTile::new(sketches, pairs, config.band as usize)?;
    record_fused_timing(&HOST_PACK_NS, pack_start);
    let query_work_count = packed
        .pairs
        .iter()
        .map(|pair| packed.sketches[pair.query as usize].pos_count as usize)
        .sum();
    let compact = packed.pairs.iter().all(|pair| {
        compact_eligible(
            packed.sketches[pair.reference as usize].pos_count,
            packed.sketches[pair.query as usize].pos_count,
            pair.anchor_capacity,
            config.anchor_score,
        )
    });
    let input = FusedTileInput {
        keys: packed.keys.as_ptr(),
        key_count: packed.keys.len(),
        offsets: packed.key_offsets.as_ptr(),
        offset_count: packed.key_offsets.len(),
        ref_positions: packed.ref_positions.as_ptr(),
        ref_position_count: packed.ref_positions.len(),
        query_positions: packed.query_positions.as_ptr(),
        query_position_count: packed.query_positions.len(),
        sketches: packed.sketches.as_ptr(),
        sketch_count: packed.sketches.len(),
        pairs: packed.pairs.as_ptr(),
        pair_count: packed.pairs.len(),
        config,
        fragment_length,
        compact: u32::from(compact),
        query_work_count,
    };

    let mut summaries = vec![FusedSummary::default(); pairs.len()];
    FUSED_TILE_BUFFERS.with(|buffers| {
        let mut buffers = buffers.borrow_mut();
        // The packed ranges point into immutable host slices that remain alive
        // throughout both synchronous native calls.
        let api_start = timing.then(Instant::now);
        let status =
            unsafe { skani_cuda_fused_tile(buffers.as_mut_ptr(), &input, summaries.as_mut_ptr()) };
        record_fused_timing(&HOST_API_NS, api_start);
        check(status, "running GPU-resident anchors and chaining")?;

        let mut keep_start = 0;
        for (summary, pair) in summaries.iter().zip(&packed.pairs) {
            let query = &packed.sketches[pair.query as usize];
            if summary.status > 1
                || (summary.status == 0
                    && (summary.anchor_count > pair.anchor_capacity
                        || summary.chunk_count > summary.anchor_count
                        || summary.keep_start != keep_start
                        || summary.keep_count != query.pos_count))
            {
                return Err("CUDA fused tile returned an invalid pair summary".into());
            }
            keep_start += query.pos_count;
        }
        let capacity = packed
            .pairs
            .iter()
            .map(|pair| pair.anchor_capacity as usize)
            .sum();
        let active = || summaries.iter().filter(|summary| summary.status == 0);
        let anchor_count =
            compact_count(active().map(|s| (s.anchor_start, s.anchor_count)), capacity)?;
        let chunk_count = compact_count(
            active().map(|s| (s.chunk_start, s.chunk_count)),
            anchor_count,
        )?;
        let mut anchors = AnchorOutput::new(anchor_count, compact);
        let mut keep = vec![0u8; query_work_count];
        let mut chunk_ends = vec![0u32; chunk_count];
        let output = FusedTileOutput {
            anchors: anchors.as_mut_ptr(),
            anchor_count,
            keep: keep.as_mut_ptr(),
            keep_count: keep.len(),
            chunk_ends: chunk_ends.as_mut_ptr(),
            chunk_count,
            compact: input.compact,
        };
        // Each destination is writable for the exact compact length passed to CUDA.
        let api_start = timing.then(Instant::now);
        let status = unsafe { skani_cuda_fused_copy(buffers.as_mut_ptr(), &output) };
        record_fused_timing(&HOST_API_NS, api_start);
        check(status, "copying anchored CUDA chaining results")?;

        let unpack_start = timing.then(Instant::now);
        let pairs = summaries
            .into_iter()
            .zip(&packed.pairs)
            .map(|(summary, pair)| {
                let reference = packed.sketches[pair.reference as usize];
                let query = packed.sketches[pair.query as usize];
                unpack_pair(
                    summary,
                    reference.pos_count,
                    query.pos_count,
                    &anchors,
                    &keep,
                    &chunk_ends,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        record_fused_timing(&HOST_UNPACK_NS, unpack_start);
        Ok(FusedTile {
            pairs,
            upload_bytes: packed.upload_bytes(),
            download_bytes: input.pair_count * size_of::<FusedSummary>()
                + anchors.byte_count()
                + chunk_count * size_of::<u32>()
                + keep.len(),
        })
    })
}

fn unpack_pair(
    summary: FusedSummary,
    reference_count: u32,
    query_count: u32,
    tile_anchors: &AnchorOutput,
    tile_keep: &[u8],
    tile_chunk_ends: &[u32],
) -> Result<Option<FusedPairResult>, String> {
    if summary.status != 0 {
        return Ok(None);
    }
    fn range<T>(data: &[T], start: u32, count: u32) -> Option<&[T]> {
        if count == 0 {
            return Some(&[]);
        }
        let start = start as usize;
        data.get(start..start.checked_add(count as usize)?)
    }
    let error =
        || "CUDA fused tile returned invalid anchor IDs, chunk bounds or DP results".to_owned();
    let kept = range(tile_keep, summary.keep_start, summary.keep_count).ok_or_else(error)?;
    let chunk_ends =
        range(tile_chunk_ends, summary.chunk_start, summary.chunk_count).ok_or_else(error)?;
    if kept.len() != query_count as usize
        || kept.iter().any(|&entry| entry > 1)
        || chunk_ends.last().copied().unwrap_or(0) != summary.anchor_count
    {
        return Err(error());
    }
    let mut anchors = Vec::with_capacity(summary.anchor_count as usize);
    let mut start = 0;
    for &end in chunk_ends {
        if start >= end || end > summary.anchor_count {
            return Err(error());
        }
        for pair_index in start..end {
            let offset = (summary.anchor_start as usize)
                .checked_add(pair_index as usize)
                .ok_or_else(error)?;
            let local_index = pair_index - start;
            let anchor = tile_anchors.get(offset, local_index).ok_or_else(error)?;
            if anchor.reference_index >= reference_count
                || kept.get(anchor.query_index as usize) != Some(&1)
                || anchor.step.previous > local_index
                || anchor.step.score < 0
            {
                return Err(error());
            }
            anchors.push(anchor);
        }
        start = end;
    }
    Ok(Some(FusedPairResult {
        anchors,
        kept: kept.to_vec(),
        chunk_ends: chunk_ends.to_vec(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Sketch;

    fn flat(entries: &[(u32, &[SeedPosition])]) -> FlatSeeds {
        let mut sketch = Sketch::default();
        sketch.kmer_seeds_k = Some(
            entries
                .iter()
                .map(|&(key, seeds)| (key, seeds.iter().cloned().collect()))
                .collect(),
        );
        FlatSeeds::from_sketch(&sketch)
    }

    fn seed(contig_index: u32, pos: u32, canonical: bool, phase: u8) -> SeedPosition {
        SeedPosition {
            pos,
            canonical,
            contig_index,
            phase,
        }
    }

    #[test]
    fn packing_keeps_repeat_ranges_and_maps_each_positional_occurrence() {
        let reference = flat(&[(9, &[seed(2, 100, false, 0), seed(0, 90, true, 0)])]);
        let query = flat(&[
            (9, &[seed(0, 8, true, 2), seed(2, 3, false, 1)]),
            (3, &[seed(0, 8, false, 3)]),
        ]);
        let descriptors = [
            LookupPair {
                reference: 0,
                query: 1,
            },
            LookupPair {
                reference: 0,
                query: 1,
            },
        ];
        let tile = PackedTile::new(&[&reference, &query], &descriptors, 2).unwrap();
        assert_eq!(tile.keys, [9, 3, 9]);
        assert_eq!(tile.key_offsets, [0, 2, 0, 1, 3]);
        assert_eq!(
            tile.ref_positions,
            [
                FusedPosition {
                    pos: 100,
                    contig: 2,
                    flags: 0
                },
                FusedPosition {
                    pos: 90,
                    contig: 0,
                    flags: 1
                },
            ]
        );
        assert_eq!(
            tile.query_positions,
            [
                FusedQueryPosition {
                    seed: FusedPosition {
                        pos: 8,
                        contig: 0,
                        flags: 3 << 8
                    },
                    key: 0
                },
                FusedQueryPosition {
                    seed: FusedPosition {
                        pos: 8,
                        contig: 0,
                        flags: (2 << 8) | 1
                    },
                    key: 1
                },
                FusedQueryPosition {
                    seed: FusedPosition {
                        pos: 3,
                        contig: 2,
                        flags: 1 << 8
                    },
                    key: 1
                },
            ]
        );
        assert_eq!(tile.sketches[1].key_start, 1);
        assert_eq!(tile.sketches[1].offset_start, 2);
        assert_eq!(tile.sketches[1].pos_count, 3);
        assert_eq!(tile.pairs.len(), 2);

        let reverse = [
            descriptors[0],
            LookupPair {
                reference: 1,
                query: 0,
            },
        ];
        let tile = PackedTile::new(&[&reference, &query], &reverse, 2).unwrap();
        assert_eq!(tile.ref_positions.len(), 5);
        assert_eq!(tile.query_positions.len(), 5);
        assert_eq!(tile.sketches[1].ref_pos_start, 2);
        assert_eq!(tile.sketches[1].query_pos_start, 2);
    }

    #[test]
    fn fused_pair_uses_chunk_local_predecessors_and_preserves_no_hit_positions() {
        let summary = FusedSummary {
            anchor_count: 2,
            keep_count: 3,
            chunk_count: 2,
            ..FusedSummary::default()
        };
        let anchor = FusedAnchor {
            query_index: 0,
            reference_index: 1,
            step: ChainStep::default(),
        };
        let anchors = [
            anchor,
            FusedAnchor {
                query_index: 2,
                ..anchor
            },
        ];
        let wire = AnchorOutput::Full(anchors.to_vec());
        let actual = unpack_pair(summary, 2, 3, &wire, &[1, 1, 1], &[1, 2])
            .unwrap()
            .unwrap();
        assert_eq!(actual.anchors, anchors);
        assert_eq!(actual.kept, [1, 1, 1]);
        assert_eq!(actual.chunk_ends, [1, 2]);
        let invalid_step = FusedAnchor {
            step: ChainStep {
                previous: 1,
                score: 1,
            },
            ..anchors[1]
        };
        let invalid = AnchorOutput::Full(vec![anchor, invalid_step]);
        assert!(unpack_pair(summary, 2, 3, &invalid, &[1, 1, 1], &[1, 2]).is_err());
        assert!(unpack_pair(summary, 2, 3, &wire, &[1, 1, 0], &[1, 2]).is_err());
        assert!(unpack_pair(summary, 2, 3, &wire, &[1, 1, 1], &[2, 2]).is_err());
        assert!(unpack_pair(
            FusedSummary {
                status: 1,
                ..summary
            },
            2,
            3,
            &wire,
            &[],
            &[]
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn compact_selection_checks_largest_indices_and_worst_case_score() {
        assert!(compact_eligible(65_535, 65_535, 1, 1));
        assert!(compact_eligible(65_536, 65_536, 1, 1));
        assert!(!compact_eligible(65_537, 65_536, 1, 1));
        assert!(!compact_eligible(65_536, 65_537, 1, 1));
        assert!(compact_eligible(1, 1, 1, MAX_PACKED_SCORE as i32));
        assert!(!compact_eligible(1, 1, 1, (MAX_PACKED_SCORE + 1) as i32));
        assert_eq!(AnchorOutput::new(3, true).byte_count(), 24);
        assert_eq!(AnchorOutput::new(3, false).byte_count(), 48);
    }

    #[test]
    fn compact_decode_is_lossless_at_chunk_and_bit_boundaries() {
        let edge = CompactAnchor {
            indices: u32::MAX,
            step: ((MAX_PACKED_SCORE as u32) << BACKWARD_BITS) | 32,
        };
        let summary = FusedSummary {
            anchor_start: 2,
            anchor_count: 34,
            keep_count: 65_536,
            chunk_start: 1,
            chunk_count: 2,
            ..FusedSummary::default()
        };
        let mut records = vec![CompactAnchor::default(); 36];
        records[2 + 32] = edge;
        let wire = AnchorOutput::Compact(records);
        let kept = vec![1; 65_536];
        let ends = [11, 33, 34];
        let actual = unpack_pair(summary, 65_536, 65_536, &wire, &kept, &ends)
            .unwrap()
            .unwrap();
        assert_eq!(
            actual.anchors[32],
            FusedAnchor {
                query_index: 65_535,
                reference_index: 65_535,
                step: ChainStep {
                    previous: 0,
                    score: MAX_PACKED_SCORE as i32
                },
            }
        );
        assert_eq!(actual.anchors[33].step.previous, 0);
        assert!(unpack_pair(summary, 65_535, 65_536, &wire, &kept, &ends).is_err());
        assert!(unpack_pair(summary, 65_536, 65_536, &wire, &kept, &[11, 32, 34]).is_err());
        let invalid = AnchorOutput::Compact(vec![CompactAnchor { step: 33, ..edge }]);
        assert!(invalid.get(0, 33).is_none());
    }

    #[test]
    fn compact_device_ranges_can_arrive_out_of_order_but_must_partition_storage() {
        assert_eq!(
            compact_count([(2, 4), (100, 0), (0, 2)].into_iter(), 6).unwrap(),
            6
        );
        assert!(compact_count([(2, 4), (0, 1)].into_iter(), 6).is_err());
        assert!(compact_count([(2, 4), (0, 3)].into_iter(), 6).is_err());
        assert!(compact_count([(2, 4), (0, 2)].into_iter(), 5).is_err());
    }
}
