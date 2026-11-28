use rayon::{current_num_threads, current_thread_index};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const SCREEN_STRIDE: u64 = 1024;
const PAIR_STRIDE: u64 = 32;

// Mix the worker-local ordinal so repeated blocks of sketches do not pick the same
// position in each block. Always take the first observation on a worker.
fn sample(ordinal: u64, stride: u64) -> bool {
    if ordinal == 0 {
        return true;
    }
    let mixed = (ordinal ^ (ordinal >> 16)).wrapping_mul(0x7feb_352d);
    (mixed ^ (mixed >> 15)) % stride == 0
}

#[derive(Default)]
struct Timing {
    samples: AtomicU64,
    nanos: AtomicU64,
}

impl Timing {
    fn record(&self, duration: Duration) {
        self.nanos.fetch_add(duration.as_nanos() as u64, Relaxed);
        self.samples.fetch_add(1, Relaxed);
    }
}

#[repr(align(64))]
#[derive(Default)]
struct Worker {
    screen_calls: AtomicU64,
    pairs: AtomicU64,
    sampled_anchors: AtomicU64,
    screen: Timing,
    anchors: Timing,
    lookup: Timing,
    chaining: Timing,
    dp: Timing,
    ani: Timing,
}

pub(crate) struct Profile {
    workers: Vec<Worker>,
    indexed: bool,
    start: Instant,
}

impl Profile {
    pub(crate) fn new(indexed: bool) -> Option<Self> {
        if std::env::var_os("SKANI_PROFILE").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return None;
        }
        Some(Self {
            workers: (0..current_num_threads()).map(|_| Worker::default()).collect(),
            indexed,
            start: Instant::now(),
        })
    }

    fn worker(&self) -> &Worker {
        &self.workers[current_thread_index().unwrap_or(0)]
    }

    #[inline]
    pub(crate) fn screen<T>(profile: Option<&Self>, f: impl FnOnce() -> T) -> T {
        let Some(profile) = profile else {
            return f();
        };
        let worker = profile.worker();
        let call = worker.screen_calls.fetch_add(1, Relaxed);
        if profile.indexed || sample(call, SCREEN_STRIDE) {
            let start = Instant::now();
            let result = f();
            worker.screen.record(start.elapsed());
            result
        } else {
            f()
        }
    }

    pub(crate) fn pair(&self) -> Option<PairTimer<'_>> {
        let worker = self.worker();
        let pair = worker.pairs.fetch_add(1, Relaxed);
        sample(pair, PAIR_STRIDE).then(|| PairTimer {
            worker,
            start: Instant::now(),
            lookup: Duration::ZERO,
            dp: Duration::ZERO,
        })
    }

    pub(crate) fn report(&self, command: &str, possible_pairs: u128) {
        let wall_seconds = self.start.elapsed().as_secs_f64();
        let screen_calls = self.workers.iter().map(|w| w.screen_calls.load(Relaxed)).sum::<u64>();
        let pairs = self.workers.iter().map(|w| w.pairs.load(Relaxed)).sum::<u64>();
        let sampled_anchors = self.workers.iter().map(|w| w.sampled_anchors.load(Relaxed)).sum::<u64>();
        let mode = if self.indexed { "indexed" } else { "pairwise" };
        eprintln!(
            "SKANI_PROFILE command={command} screen_mode={mode} possible_pairs={possible_pairs} screen_calls={screen_calls} passed_pairs={pairs} comparison_wall_s={wall_seconds:.6} sampled_anchors={sampled_anchors}"
        );
        self.report_timing("screening", screen_calls, |w| &w.screen);
        self.report_timing("anchors", pairs, |w| &w.anchors);
        self.report_timing("lookup_and_record", pairs, |w| &w.lookup);
        self.report_timing("chaining", pairs, |w| &w.chaining);
        self.report_timing("chain_dp", pairs, |w| &w.dp);
        self.report_timing("calculate_ani", pairs, |w| &w.ani);
    }

    fn report_timing(&self, stage: &str, calls: u64, field: impl Fn(&Worker) -> &Timing) {
        let (samples, nanos) = self.workers.iter().fold((0, 0), |(samples, nanos), worker| {
            let timing = field(worker);
            (samples + timing.samples.load(Relaxed), nanos + timing.nanos.load(Relaxed))
        });
        let seconds = nanos as f64 / 1e9;
        let estimated = if samples == 0 { 0.0 } else { seconds * calls as f64 / samples as f64 };
        eprintln!(
            "SKANI_PROFILE stage={stage} calls={calls} samples={samples} sampled_thread_s={seconds:.6} estimated_thread_s={estimated:.6}"
        );
    }
}

pub(crate) struct PairTimer<'a> {
    worker: &'a Worker,
    start: Instant,
    lookup: Duration,
    dp: Duration,
}

impl PairTimer<'_> {
    pub(crate) fn lookup_finished(&mut self, start: Instant) {
        self.lookup = start.elapsed();
    }

    pub(crate) fn anchors_finished(&mut self, chunk_lengths: impl Iterator<Item = usize>) {
        self.worker.anchors.record(self.start.elapsed());
        self.worker.lookup.record(self.lookup);
        self.worker.sampled_anchors.fetch_add(chunk_lengths.sum::<usize>() as u64, Relaxed);
        self.start = Instant::now();
    }

    pub(crate) fn dp_finished(&mut self) {
        self.dp = self.start.elapsed();
    }

    pub(crate) fn chaining_finished(&mut self) {
        self.worker.chaining.record(self.start.elapsed());
        self.worker.dp.record(self.dp);
        self.start = Instant::now();
    }

    pub(crate) fn ani_finished(self) {
        self.worker.ani.record(self.start.elapsed());
    }
}
