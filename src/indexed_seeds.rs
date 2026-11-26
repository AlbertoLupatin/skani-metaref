//! Coordinate-ordered query seeds and a compact reference lookup for repeated comparisons.
use std::borrow::Cow;
use fxhash::FxHashMap;
use rayon::prelude::*;
use smallvec::SmallVec;
use crate::params::SMALL_VEC_SIZE;
use crate::sketch_format::FlatIndex;
use crate::types::{Anchor, GnPosition, SeedBits, SeedPosition, Sketch};

// The high bit identifies a range in the overflow vector. A singleton stores its
// coordinate inline, so the usual lookup needs only the hash-table entry.
const OVERFLOW: u32 = 1 << 31;
const EMPTY: u32 = u32::MAX;

// Number common k-mers in genomic order so related queries walk nearby
// reference slots. Unrepresented keys always use the exact overflow lookup.
pub(crate) struct Core(FxHashMap<SeedBits, u32>);

impl Core {
    pub(crate) fn new(sketches: &[Sketch], flat_indexes: &[Option<FlatIndex>]) -> Self {
        let mut ids = FxHashMap::default();
        let sample_count = sketches.len().min(8);
        let mut samples: Vec<_> = (0..sample_count)
            .filter_map(|i| {
                let i = i * sketches.len() / sample_count;
                let flat = flat_indexes.get(i).and_then(Option::as_ref);
                let map = sketches[i].kmer_seeds_k.as_ref();
                let count = flat.map(FlatIndex::len).or_else(|| map.map(|map| map.len()))?;
                Some((count, flat, map))
            })
            .collect();
        samples.sort_by_key(|sample| sample.0);
        let capacity = samples.get(samples.len() / 2).map_or(0, |sample| sample.0 * 2);
        for (_, flat, map) in samples.into_iter().rev() {
            let mut coords: Vec<_> = if let Some(flat) = flat {
                flat.runs().map(|(key, positions)| {
                    let p = positions[0].seed();
                    (p.contig_index, p.pos, key)
                }).collect()
            } else {
                map.unwrap().iter().filter_map(|(&key, positions)| {
                    positions.first().map(|p| (p.contig_index, p.pos, key))
                }).collect()
            };
            coords.sort_unstable();
            for (_, _, key) in coords {
                if ids.len() >= capacity { return Self(ids); }
                let next = ids.len() as u32;
                ids.entry(key).or_insert(next);
            }
        }
        Self(ids)
    }
}

#[derive(Clone)]
struct QuerySeed {
    key: SeedBits,
    core: u32,
    position: SeedPosition,
    count: u32,
}

pub(crate) struct IndexedSeeds {
    core: Vec<(u32, u32)>,
    fallback: FxHashMap<SeedBits, (u32, u32)>,
    distinct_coordinates: bool,
    repeat_ranges: Vec<std::ops::Range<usize>>,
    pub(crate) quantiles: [u32; 3],
    pub(crate) mean_length: f64,
    overflow: Vec<SeedPosition>,
    ordered: Vec<QuerySeed>,
    coordinates: Vec<Vec<GnPosition>>,
    unique: usize,
}

impl IndexedSeeds {
    pub(crate) fn from_block(
        sketches: &mut [Sketch],
        core: &Core,
        flat_indexes: Vec<Option<FlatIndex>>,
    ) -> Vec<Self> {
        if flat_indexes.iter().all(Option::is_none) {
            return sketches.par_iter_mut()
                .map(|sketch| Self::take_from_sketch(sketch, core, None))
                .collect();
        }
        debug_assert_eq!(sketches.len(), flat_indexes.len());
        sketches.par_iter_mut().zip(flat_indexes)
            .map(|(sketch, flat)| Self::take_from_sketch(sketch, core, flat))
            .collect()
    }

    fn take_from_sketch(sketch: &mut Sketch, core: &Core, flat: Option<FlatIndex>) -> Self {
        let map = sketch.kmer_seeds_k.take().unwrap_or_default();
        let unique = flat.as_ref().map_or(map.len(), FlatIndex::len);
        // A small sketch in a mixed-size panel must not allocate a table
        // sized for a large reference genome.
        let direct = core.0.len() <= unique.saturating_mul(4);
        let fallback_keys = if direct {
            if let Some(flat) = &flat {
                flat.runs().filter(|(key, _)| !core.0.contains_key(key)).count()
            } else {
                map.keys().filter(|key| !core.0.contains_key(key)).count()
            }
        } else { unique };
        let position_count = flat.as_ref().map_or_else(
            || map.values().map(|v| v.len()).sum(),
            FlatIndex::position_count,
        );
        let mut index = Self {
            core: vec![(0, EMPTY); if direct { core.0.len() } else { 0 }],
            repeat_ranges: Vec::new(),
            distinct_coordinates: true,
            quantiles: crate::chain::length_quantiles(&sketch.contig_lengths),
            mean_length: sketch.contig_lengths.iter().map(|&n| f64::from(n)).sum::<f64>() / sketch.contig_lengths.len() as f64,
            fallback: FxHashMap::with_capacity_and_hasher(fallback_keys, Default::default()),
            overflow: Vec::new(),
            coordinates: vec![Vec::new(); sketch.contigs.len()],
            ordered: Vec::with_capacity(position_count),
            unique,
        };
        let mut add_seed = |key, positions: SmallVec<[SeedPosition; SMALL_VEC_SIZE]>| {
            let count = positions.len() as u32;
            let (value, tag) = match positions.as_slice() {
                [p] if p.contig_index < (1 << 22) => {
                    (p.pos, (p.contig_index << 9) | ((p.phase as u32) << 1) | p.canonical as u32)
                }
                _ => {
                    let offset = index.overflow.len();
                    let range = index.repeat_ranges.len() as u32;
                    index.overflow.extend_from_slice(&positions);
                    index.repeat_ranges.push(offset..index.overflow.len());
                    (range, OVERFLOW)
                }
            };
            let id = core.0.get(&key).copied().unwrap_or(EMPTY);
            if direct && id != EMPTY {
                index.core[id as usize] = (value, tag);
            } else {
                index.fallback.insert(key, (value, tag));
            }
            index.ordered.extend(positions.into_iter().map(|position| QuerySeed { key, core: id, position, count }));
        };
        if let Some(flat) = flat {
            for (key, positions) in flat.runs() {
                add_seed(key, positions.iter().map(|position| position.seed()).collect());
            }
        } else {
            for (key, positions) in map {
                add_seed(key, positions);
            }
        }
        index.ordered.sort_unstable_by_key(|s| (s.position.contig_index, s.position.pos));
        for seed in &index.ordered {
            let coords = &mut index.coordinates[seed.position.contig_index as usize];
            if coords.last() == Some(&seed.position.pos) {
                index.distinct_coordinates = false;
            }
            coords.push(seed.position.pos);
        }
        index
    }

    pub(crate) fn len(&self) -> usize { self.unique }

    pub(crate) fn anchors<'a>(&self, query: &'a Self, band: usize, hit_count: &mut usize) -> (Vec<Anchor>, Vec<Cow<'a, [GnPosition]>>) {
        let mut positions: Vec<_> = query.coordinates.iter().map(|v| Cow::Borrowed(v.as_slice())).collect();
        let mut rejected = Vec::new();
        let mut anchors = Vec::with_capacity(query.ordered.len());
        let mut debug_hits = log::log_enabled!(log::Level::Debug).then(fxhash::FxHashSet::default);
        let mut group = 0;
        let mut last = None;
        for (i, seed) in query.ordered.iter().enumerate() {
            if seed.count as usize > band { rejected.push(i); continue; }
            let (value, tag) = if !self.core.is_empty() && seed.core != EMPTY {
                self.core[seed.core as usize]
            } else {
                self.fallback.get(&seed.key).copied().unwrap_or((0, EMPTY))
            };
            let q = &seed.position;
            if tag == EMPTY {
                continue;
            }
            if band == 0 || (tag == OVERFLOW && self.repeat_ranges[value as usize].len() > band) {
                rejected.push(i);
                continue;
            }
            if let Some(keys) = &mut debug_hits { keys.insert(seed.key); }
            let coord = (q.contig_index, q.pos);
            if !query.distinct_coordinates && last != Some(coord) {
                if anchors.len() - group > 1 { anchors[group..].sort_unstable(); }
                group = anchors.len();
                last = Some(coord);
            }
            if tag < OVERFLOW {
                anchors.push(Anchor::new(&(value, tag >> 9), &(q.pos, q.contig_index),
                    (tag >> 1) as u8, q.phase, (tag & 1 != 0) != q.canonical));
            } else {
                let start = anchors.len();
                for r in &self.overflow[self.repeat_ranges[value as usize].clone()] {
                    anchors.push(Anchor::new(&(r.pos, r.contig_index), &(q.pos, q.contig_index),
                        r.phase, q.phase, r.canonical != q.canonical));
                }
                if query.distinct_coordinates { anchors[start..].sort_unstable(); }
            }
        }
        if !query.distinct_coordinates && anchors.len() - group > 1 { anchors[group..].sort_unstable(); }
        // Most contigs lose no seeds to the pair-specific repeat filter.
        // Only copy a coordinate list when it actually needs deletions.
        let mut skips = rejected.as_slice();
        let mut origin = 0;
        for (contig, coords) in positions.iter_mut().enumerate() {
            let end = origin + coords.len();
            let n = skips.partition_point(|&i| i < end);
            if n != 0 {
                let mut filtered = Vec::with_capacity(coords.len() - n);
                let mut start = 0;
                for &i in &skips[..n] {
                    let idx = i - origin;
                    filtered.extend_from_slice(&query.coordinates[contig][start..idx]);
                    start = idx + 1;
                }
                filtered.extend_from_slice(&query.coordinates[contig][start..]);
                *coords = Cow::Owned(filtered);
                skips = &skips[n..];
            }
            origin = end;
            if skips.is_empty() { break; }
        }
        *hit_count = debug_hits.map_or(0, |keys| keys.len());
        (anchors, positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::KmerSeeds;

    fn position(contig_index: u32, pos: u32, phase: u8, canonical: bool) -> SeedPosition {
        SeedPosition { pos, canonical, contig_index, phase }
    }

    fn sketch(seeds: impl IntoIterator<Item = (SeedBits, Vec<SeedPosition>)>) -> Sketch {
        let mut map = KmerSeeds::default();
        for (key, occurrences) in seeds {
            map.insert(key, occurrences.into_iter().collect());
        }
        Sketch {
            kmer_seeds_k: Some(map),
            contigs: vec!["first".into(), "second".into()],
            contig_lengths: vec![1_000, 1_000],
            ..Sketch::default()
        }
    }

    #[test]
    fn anchors_preserve_duplicate_coordinates_and_filter_repeats() {
        let mut reference = sketch([
            (1, vec![position(0, 81, 2, false), position(0, 41, 1, true)]),
            (2, vec![position(0, 61, 1, true)]),
            (3, vec![position(0, 20, 0, true)]),
            (4, vec![position(0, 60, 0, true), position(0, 70, 0, true), position(0, 80, 0, true)]),
        ]);
        let mut query = sketch([
            (1, vec![position(0, 12, 3, true)]),
            (2, vec![position(0, 12, 4, false)]),
            (3, vec![position(0, 10, 0, true), position(1, 10, 0, true), position(1, 20, 0, true)]),
            (4, vec![position(0, 14, 0, true)]),
            (5, vec![position(0, 11, 0, true), position(1, 15, 0, true)]),
        ]);
        let core = Core::new(std::slice::from_ref(&reference), &[]);
        let reference = IndexedSeeds::take_from_sketch(&mut reference, &core, None);
        let query = IndexedSeeds::take_from_sketch(&mut query, &core, None);

        let (anchors, coords) = reference.anchors(&query, 2, &mut 0);
        assert_eq!(
            anchors,
            vec![
                Anchor::new(&(41, 0), &(12, 0), 1, 3, false),
                Anchor::new(&(61, 0), &(12, 0), 1, 4, true),
                Anchor::new(&(81, 0), &(12, 0), 2, 3, true),
            ]
        );
        assert_eq!(coords[0].as_ref(), &[11, 12, 12]);
        assert_eq!(coords[1].as_ref(), &[15]);
    }

    #[test]
    fn sparse_fallback_resolves_core_keys_in_both_directions() {
        let mut large = sketch((1..=20).map(|key| (key, vec![position(0, key, 0, true)])));
        let mut small = sketch([
            (1, vec![position(0, 120, 1, false)]),
            (99, vec![position(1, 130, 0, true)]),
        ]);
        let core = Core::new(std::slice::from_ref(&large), &[]);
        let large = IndexedSeeds::take_from_sketch(&mut large, &core, None);
        let small = IndexedSeeds::take_from_sketch(&mut small, &core, None);
        assert!(!large.core.is_empty());
        assert!(small.core.is_empty());

        let (anchors, coords) = large.anchors(&small, 1, &mut 0);
        assert_eq!(anchors, vec![Anchor::new(&(1, 0), &(120, 0), 0, 1, true)]);
        assert_eq!(coords[0].as_ref(), &[120]);
        assert_eq!(coords[1].as_ref(), &[130]);

        let (anchors, coords) = small.anchors(&large, 1, &mut 0);
        assert_eq!(anchors, vec![Anchor::new(&(120, 0), &(1, 0), 1, 0, true)]);
        assert_eq!(coords[0].as_ref(), (1..=20).collect::<Vec<_>>().as_slice());
        assert!(coords[1].is_empty());
    }
}
