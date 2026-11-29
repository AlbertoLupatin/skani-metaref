mod fused;
#[cfg(test)]
pub(crate) use fused::FusedAnchor;
pub(crate) use fused::{
    fused_pairs, fused_timing_enabled, print_fused_api_timings, print_fused_timing,
    record_fused_timing, FusedPairResult, MAX_FUSED_INPUT_POSITIONS,
};

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

pub(crate) const NO_MATCH: u32 = u32::MAX;
pub(crate) const MAX_CHAIN_BAND: usize = 32;
pub(crate) const MAX_TILE_PAIRS: usize = 256;
pub(crate) const MAX_TILE_INPUT_KEYS: usize = 2_000_000;
pub(crate) const MAX_TILE_QUERY_KEYS: usize = 2_000_000;

// The CUDA lookup kernel processes one such work item per block.
const TILE_THREADS: usize = 256;

#[derive(Default)]
#[repr(C)]
struct DeviceBuffer {
    data: *mut c_void,
    capacity: usize,
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // The buffer is owned exclusively by this thread.
        unsafe { skani_cuda_release(self) };
    }
}

extern "C" {
    fn skani_cuda_probe() -> c_int;
    fn skani_cuda_error_string(status: c_int) -> *const c_char;
    fn skani_cuda_release(buffer: *mut DeviceBuffer);
    fn skani_cuda_match(
        buffers: *mut DeviceBuffer,
        reference: *const u32,
        reference_count: u32,
        query: *const u32,
        query_count: usize,
        matches: *mut u32,
    ) -> c_int;
    fn skani_cuda_chain(
        buffers: *mut DeviceBuffer,
        config: ChainConfig,
        anchors: *const ChainAnchor,
        anchor_count: usize,
        offsets: *const u32,
        chunk_count: usize,
        steps: *mut ChainStep,
    ) -> c_int;
    fn skani_cuda_lookup_tile(
        buffers: *mut DeviceBuffer,
        keys: *const u32,
        key_count: usize,
        work: *const TileLookupWork,
        work_count: usize,
        query_count: usize,
        prefix: *mut u32,
    ) -> c_int;
    fn skani_cuda_lookup_tile_copy(
        buffers: *mut DeviceBuffer,
        hits: *mut SeedMatch,
        hit_count: usize,
    ) -> c_int;
}

#[derive(Default)]
struct Workspace {
    buffers: [DeviceBuffer; 3],
    reference: Option<(u64, usize)>,
    query: Option<(u64, usize)>,
}

thread_local! {
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::default());
    static CHAIN_BUFFERS: RefCell<[DeviceBuffer; 3]> = RefCell::new(Default::default());
    static LOOKUP_TILE_BUFFERS: RefCell<[DeviceBuffer; 6]> = RefCell::new(Default::default());
}

fn check(status: c_int, operation: &str) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    // CUDA returns a valid, static error string, including for unknown codes.
    let message = unsafe { CStr::from_ptr(skani_cuda_error_string(status)) };
    Err(format!(
        "{operation}: {} (CUDA error {status})",
        message.to_string_lossy()
    ))
}

pub(crate) fn probe() -> Result<(), String> {
    check(
        unsafe { skani_cuda_probe() },
        "initializing CUDA kernels",
    )
}

/// Finds each query key in the ascending reference key list. Each ID must
/// identify exactly one immutable list for the lifetime of the process.
pub(crate) fn match_keys(
    reference_id: u64,
    reference: &[u32],
    query_id: u64,
    query: &[u32],
) -> Result<Vec<u32>, String> {
    if reference.is_empty() || query.is_empty() {
        return Ok(vec![NO_MATCH; query.len()]);
    }
    let reference_count = u32::try_from(reference.len())
        .map_err(|_| "CUDA seed lookup requires at most u32::MAX reference keys".to_owned())?;
    let mut matches = vec![NO_MATCH; query.len()];
    WORKSPACE.with(|workspace| {
        let mut workspace = workspace.borrow_mut();
        let reference_cache_key = Some((reference_id, reference.len()));
        let query_cache_key = Some((query_id, query.len()));
        let reference_ptr = if workspace.reference.take() == reference_cache_key {
            ptr::null()
        } else {
            reference.as_ptr()
        };
        let query_ptr = if workspace.query.take() == query_cache_key {
            ptr::null()
        } else {
            query.as_ptr()
        };
        // Slices remain alive through the synchronous device-to-host copy.
        let status = unsafe {
            skani_cuda_match(
                workspace.buffers.as_mut_ptr(),
                reference_ptr,
                reference_count,
                query_ptr,
                query.len(),
                matches.as_mut_ptr(),
            )
        };
        check(status, "matching seed keys on the GPU")?;
        workspace.reference = reference_cache_key;
        workspace.query = query_cache_key;
        Ok::<(), String>(())
    })?;
    Ok(matches)
}

#[repr(C)]
struct TileLookupWork {
    reference_start: u32,
    reference_count: u32,
    query_start: u32,
    query_count: u32,
    query_index: u32,
    staging_start: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LookupPair {
    pub(crate) reference: usize,
    pub(crate) query: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct SeedMatch {
    pub(crate) query_index: u32,
    pub(crate) reference_index: u32,
}

pub(crate) struct LookupTile {
    /// One start per pair, plus the end of the last pair.
    pub(crate) offsets: Vec<usize>,
    /// Only hits, in pair order, then ascending query-key index.
    pub(crate) matches: Vec<SeedMatch>,
}

/// Uploads each sorted unique key list once, even when several pairs use it.
pub(crate) fn lookup_pairs(
    sketches: &[&[u32]],
    pairs: &[LookupPair],
) -> Result<LookupTile, String> {
    if pairs.len() > MAX_TILE_PAIRS {
        return Err(format!("CUDA lookup tile supports at most {MAX_TILE_PAIRS} pairs"));
    }

    let mut key_count = 0usize;
    let mut ranges = Vec::with_capacity(sketches.len());
    for sketch in sketches {
        ranges.push((key_count, sketch.len()));
        key_count = key_count
            .checked_add(sketch.len())
            .filter(|&count| count <= MAX_TILE_INPUT_KEYS)
            .ok_or_else(|| {
                format!("CUDA lookup tile supports at most {MAX_TILE_INPUT_KEYS} input keys")
            })?;
    }

    let mut work = Vec::new();
    let mut pair_blocks = Vec::with_capacity(pairs.len() + 1);
    let mut query_total = 0usize;
    for pair in pairs {
        pair_blocks.push(work.len());
        let &(reference_start, reference_count) = ranges
            .get(pair.reference)
            .ok_or_else(|| format!("CUDA lookup tile has invalid reference index {}", pair.reference))?;
        let &(query_start, query_count) = ranges
            .get(pair.query)
            .ok_or_else(|| format!("CUDA lookup tile has invalid query index {}", pair.query))?;
        if reference_count == 0 || query_count == 0 {
            continue;
        }
        let staging_start = query_total;
        query_total = query_total
            .checked_add(query_count)
            .filter(|&count| count <= MAX_TILE_QUERY_KEYS)
            .ok_or_else(|| {
                format!("CUDA lookup tile supports at most {MAX_TILE_QUERY_KEYS} query keys")
            })?;
        for query_index in (0..query_count).step_by(TILE_THREADS) {
            work.push(TileLookupWork {
                reference_start: reference_start as u32,
                reference_count: reference_count as u32,
                query_start: (query_start + query_index) as u32,
                query_count: TILE_THREADS.min(query_count - query_index) as u32,
                query_index: query_index as u32,
                staging_start: (staging_start + query_index) as u32,
            });
        }
    }
    pair_blocks.push(work.len());
    if work.is_empty() {
        return Ok(LookupTile {
            offsets: vec![0; pairs.len() + 1],
            matches: Vec::new(),
        });
    }

    let mut keys = Vec::with_capacity(key_count);
    for sketch in sketches {
        keys.extend_from_slice(sketch);
    }
    let mut prefix = vec![0; work.len() + 1];
    LOOKUP_TILE_BUFFERS.with(|buffers| {
        let mut buffers = buffers.borrow_mut();
        // The packed ranges and work groups are bounded by the checked host
        // lengths. The native call completes the tile before copying counts.
        let status = unsafe {
            skani_cuda_lookup_tile(
                buffers.as_mut_ptr(),
                keys.as_ptr(),
                keys.len(),
                work.as_ptr(),
                work.len(),
                query_total,
                prefix.as_mut_ptr(),
            )
        };
        check(status, "looking up seed keys in a CUDA tile")?;

        let hit_count = prefix[work.len()] as usize;
        if hit_count > query_total || prefix[0] != 0 || prefix.windows(2).any(|p| p[0] > p[1]) {
            return Err("CUDA lookup tile returned invalid match offsets".to_owned());
        }
        let mut matches = vec![SeedMatch::default(); hit_count];
        if hit_count != 0 {
            let status = unsafe {
                skani_cuda_lookup_tile_copy(buffers.as_mut_ptr(), matches.as_mut_ptr(), hit_count)
            };
            check(status, "copying CUDA tile seed matches")?;
        }
        Ok(LookupTile {
            offsets: pair_blocks.iter().map(|&block| prefix[block] as usize).collect(),
            matches,
        })
    })
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ChainAnchor {
    pub(crate) query_pos: i32,
    pub(crate) ref_pos: i32,
    pub(crate) ref_contig: u32,
    pub(crate) tag: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ChainConfig {
    pub(crate) past_chain_length: i32,
    pub(crate) band: u32,
    pub(crate) anchor_score: i32,
    pub(crate) max_gap: i32,
    pub(crate) max_linear_distance: i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ChainStep {
    pub(crate) previous: u32,
    pub(crate) score: i32,
}

/// Runs the integer chaining recurrence for contiguous chunks already checked
/// against the integer CPU path's position, order, and score constraints.
pub(crate) fn chain_chunks(
    config: ChainConfig,
    anchors: &[ChainAnchor],
    offsets: &[u32],
) -> Result<Vec<ChainStep>, String> {
    if config.band as usize > MAX_CHAIN_BAND {
        return Err("CUDA chaining requires an index band of at most 32".to_owned());
    }
    let anchor_count = u32::try_from(anchors.len())
        .map_err(|_| "CUDA chaining requires at most u32::MAX anchors".to_owned())?;
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&anchor_count)
        || offsets.windows(2).any(|ends| ends[0] > ends[1])
    {
        return Err("CUDA chaining requires offsets that partition the anchor array".to_owned());
    }
    if anchors.is_empty() {
        return Ok(Vec::new());
    }

    let mut steps = vec![ChainStep::default(); anchors.len()];
    CHAIN_BUFFERS.with(|buffers| {
        // The checked offsets stay in bounds and the host arrays live through the
        // synchronous result transfer.
        let status = unsafe {
            skani_cuda_chain(
                buffers.borrow_mut().as_mut_ptr(),
                config,
                anchors.as_ptr(),
                anchors.len(),
                offsets.as_ptr(),
                offsets.len() - 1,
                steps.as_mut_ptr(),
            )
        };
        check(status, "chaining anchors on the GPU")
    })?;
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::{
        chain_chunks, lookup_pairs, match_keys, probe, ChainAnchor, ChainConfig, ChainStep,
        LookupPair, SeedMatch, NO_MATCH,
    };

    fn assert_matches(reference_id: u64, reference: &[u32], query_id: u64, query: &[u32]) {
        let expected: Vec<u32> = query
            .iter()
            .map(|key| {
                reference
                    .binary_search(key)
                    .map_or(NO_MATCH, |index| index as u32)
            })
            .collect();
        assert_eq!(
            match_keys(reference_id, reference, query_id, query).unwrap(),
            expected
        );
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU with a CUDA driver"]
    fn cuda_lookup_matches_cpu() {
        probe().unwrap();
        let reference = [0, 2, 4, 70, u32::MAX];
        let query = [u32::MAX, 1, 70, 20, 0, 4, 4, u32::MAX - 1];
        let uneven_query: Vec<u32> = (0..1031).rev().collect();

        assert_matches(1, &reference, 2, &query);
        assert_matches(1, &reference, 2, &query); // Both inputs stay resident.
        assert_matches(1, &reference, 3, &uneven_query); // Only the reference stays resident.
        assert_matches(4, &[1, 4, 5, 20, 77, 503], 3, &uneven_query); // Only the query stays resident.
        assert_matches(1, &reference, 2, &query);
        assert_matches(5, &[], 2, &query);
        assert_matches(1, &reference, 6, &[]);
    }

    #[test]
    fn empty_cuda_lookup_tiles_keep_pair_offsets() {
        let sketches = [&[0, 1][..], &[][..]];
        let pairs = [
            LookupPair { reference: 0, query: 1 },
            LookupPair { reference: 1, query: 0 },
            LookupPair { reference: 1, query: 1 },
        ];
        let tile = lookup_pairs(&sketches, &pairs).unwrap();
        assert_eq!(tile.offsets, [0, 0, 0, 0]);
        assert!(tile.matches.is_empty());
        assert!(lookup_pairs(&sketches, &[LookupPair { reference: 0, query: 2 }]).is_err());
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU with a CUDA driver"]
    fn cuda_lookup_tile_matches_cpu() {
        probe().unwrap();
        let even: Vec<u32> = (0..70_000).step_by(2).chain([u32::MAX]).collect();
        let mixed: Vec<u32> = (1..70_000).step_by(3).chain([u32::MAX]).collect();
        let odd: Vec<u32> = (1..70_000).step_by(2).collect();
        let sketches = [even.as_slice(), mixed.as_slice(), odd.as_slice(), &[]];
        let pairs = [(0, 1), (2, 0), (1, 0), (3, 1), (0, 0), (1, 3), (0, 1)]
            .map(|(reference, query)| LookupPair { reference, query });

        for batch in [&pairs[..], &pairs[2..5], &pairs[..]] {
            let mut offsets = vec![0];
            let mut expected = Vec::new();
            for pair in batch {
                expected.extend(sketches[pair.query].iter().enumerate().filter_map(
                    |(query_index, key)| {
                        let reference_index = sketches[pair.reference].binary_search(key).ok()?;
                        Some(SeedMatch {
                            query_index: query_index as u32,
                            reference_index: reference_index as u32,
                        })
                    },
                ));
                offsets.push(expected.len());
            }

            let actual = lookup_pairs(&sketches, batch).unwrap();
            assert_eq!(actual.offsets, offsets);
            assert_eq!(actual.matches, expected);
        }
    }

    fn chain_cpu(config: ChainConfig, anchors: &[ChainAnchor]) -> Vec<ChainStep> {
        let mut steps = Vec::<ChainStep>::with_capacity(anchors.len());
        for (index, current) in anchors.iter().enumerate() {
            let mut step = ChainStep {
                previous: index as u32,
                score: 0,
            };
            for previous in (index.saturating_sub(config.band as usize)..index).rev() {
                let previous_anchor = anchors[previous];
                let dq = current.query_pos - previous_anchor.query_pos;
                let dr = (current.ref_pos - previous_anchor.ref_pos)
                    * if current.tag & 1 == 1 { -1 } else { 1 };
                let gap = (dr - dq).abs();
                if current.ref_contig == previous_anchor.ref_contig
                    && current.tag == previous_anchor.tag
                    && dq > 0
                    && dq <= config.past_chain_length
                    && dq <= config.max_linear_distance
                    && dr > 0
                    && dr <= config.max_linear_distance
                    && gap <= config.max_gap
                {
                    let score = config.anchor_score - gap + steps[previous].score;
                    if score > step.score {
                        step = ChainStep {
                            previous: previous as u32,
                            score,
                        };
                    }
                }
            }
            steps.push(step);
        }
        steps
    }

    #[test]
    #[ignore = "requires an NVIDIA GPU with a CUDA driver"]
    fn cuda_chain_matches_cpu() {
        probe().unwrap();
        let mut anchors: Vec<ChainAnchor> = (0..116)
            .map(|i| ChainAnchor {
                query_pos: (i / 2) * 4,
                ref_pos: 500 - (i / 2) * 4 + (i / 12) % 4,
                ref_contig: (i / 41) as u32,
                tag: 1 | (((i / 11) % 3) as u32) << 8,
            })
            .collect();
        anchors.extend((0..68).map(|i| ChainAnchor {
            query_pos: i,
            ref_pos: i + 100,
            ref_contig: if i % 32 == 0 { 0 } else { 1 },
            tag: 0,
        }));
        let offsets = [0, 0, 116, 116, 184];
        let config = ChainConfig {
            past_chain_length: 70,
            band: 32,
            anchor_score: 10,
            max_gap: 5,
            max_linear_distance: 92,
        };
        for (band, anchor_score) in [(32, 10), (31, 10), (8, 1), (0, 10), (32, -2)] {
            let config = ChainConfig {
                band,
                anchor_score,
                ..config
            };
            let expected: Vec<_> = offsets
                .windows(2)
                .flat_map(|ends| chain_cpu(config, &anchors[ends[0] as usize..ends[1] as usize]))
                .collect();
            let actual = chain_chunks(config, &anchors, &offsets).unwrap();
            assert_eq!(
                actual, expected,
                "band {band} and anchor score {anchor_score}"
            );
            if band == 32 && anchor_score == 10 {
                // A tie selects the closest predecessor and the last lane is in-band.
                assert_eq!(
                    actual[2],
                    ChainStep {
                        previous: 1,
                        score: 10,
                    }
                );
                assert_eq!(
                    actual[116 + 64],
                    ChainStep {
                        previous: 32,
                        score: 20,
                    }
                );
            }
        }
    }
}
