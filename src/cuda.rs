use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

pub(crate) const NO_MATCH: u32 = u32::MAX;
pub(crate) const MAX_CHAIN_BAND: usize = 32;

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
    use super::{chain_chunks, match_keys, probe, ChainAnchor, ChainConfig, ChainStep, NO_MATCH};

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
