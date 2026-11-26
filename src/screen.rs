use crate::params::*;
//use std::collections::{HashMap, HashSet};
//use std::hash::{BuildHasherDefault, Hash, Hasher};
use smallvec::SmallVec;
use crate::types::*;
use fxhash::FxHashMap;
use fxhash::FxHashSet;
use log::*;

pub fn check_small_contigs(ref_sketches: &Vec<Sketch>, query_sketches: &Vec<Sketch>){
    let mut num_small_sketches = 0;
    let mut num_large_sketches = 0;
    for sketch in ref_sketches.iter(){
        if sketch.marker_seeds.len() < SCREEN_MINIMUM_KMERS{
            num_small_sketches += 1;
        }
        else{
            num_large_sketches += 1;
        }
    }
    for sketch in query_sketches.iter(){
        if sketch.marker_seeds.len() < SCREEN_MINIMUM_KMERS{
            num_small_sketches += 1;
        }
        else{
            num_large_sketches += 1;
        }
    }
    if num_large_sketches + num_small_sketches == 0{
        return
    }
    if num_small_sketches as f64 / (num_large_sketches + num_small_sketches) as f64 > 0.25 &&
    num_small_sketches + num_large_sketches > 10_000{
        log::warn!("Lots of small genomes detected with < 20 marker k-mers. Consider -m or using --faster-small for faster runtimes.");
    }
}

//Used in search, but not in dist,triangle
pub fn screen_refs_filenames<'a>(
    identity: f64,
    kmer_to_sketch: &KmerToSketch,
    query_sketch: &Sketch,
    sketch_params: &SketchParams,
    ref_sketches: &'a Vec<Sketch>
) -> Vec<&'a String>{
    let mut count_hash_map = FxHashMap::default();
    for marker in query_sketch.marker_seeds.iter() {
        if kmer_to_sketch.contains_key(marker) {
            for sketch_id in kmer_to_sketch[marker].iter() {
                let count = count_hash_map.entry(sketch_id).or_insert(0);
                *count += 1;
            }
        }
    }
    //Use fixed K value for AA markers, but flexible ones for DNA because saturation less of an
    //issue.
    let k = if sketch_params.use_aa {
        K_MARKER_AA
    } else {
        K_MARKER_DNA
    };
    let cutoff = identity.powi(k as i32);
    trace!("cutoff screening val {}",cutoff);
    let ret = count_hash_map
        .iter()
        .filter(|x| {
            *x.1 > usize::max((cutoff 
                * usize::min(
                    ref_sketches[**x.0 as usize].marker_seeds.len(),
                    query_sketch.marker_seeds.len(),
                ) as f64) as usize,1)
        })
        .map(|x| &ref_sketches[**x.0 as usize].file_name)
        .collect();
    ret

}

///Quickly check marker k-mers and see
///if the max-contain ANI is > screen_val.
///If rescue_small is enabled, genomes with < 20 markers 
///always pass the filter. Otherwise, at least 1 marker
///needs to be shared between the genomes to return `true`.
pub fn check_markers_quickly(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    screen_val: f64,
    rescue_small: bool,
) -> bool{

    if screen_val == 0.{
        return true;
    }
    
    let seeds1;
    let seeds2;
    let min_card;
    if query_sketch.marker_seeds.len() > ref_sketch.marker_seeds.len(){
        seeds1 = &ref_sketch.marker_seeds;
        seeds2 = &query_sketch.marker_seeds;
        min_card = ref_sketch.marker_seeds.len();
    }
    else{
        seeds2 = &ref_sketch.marker_seeds;
        seeds1 = &query_sketch.marker_seeds;
        min_card = query_sketch.marker_seeds.len();
    }
    if min_card < SCREEN_MINIMUM_KMERS && rescue_small{
        return true;
    }

    if min_card == 0{
        if !rescue_small{
            return false;
        }
        else{
            return true;
        }
    }

    assert!(ref_sketch.amino_acid == query_sketch.amino_acid);
    let k = if ref_sketch.amino_acid{K_MARKER_AA} else {K_MARKER_DNA};

    let ratio = screen_val.powi(k.try_into().unwrap()) * min_card as f64;
    let mut ratio = ratio as usize;

    if ratio == 0{
        ratio = 1;
    }

    let mut intersect_len = 0;
    for marker_seed1 in seeds1.iter(){
        if seeds2.contains(marker_seed1){
            intersect_len += 1;
        }
        if intersect_len >= ratio{
            return true;
        }
    }
    trace!("Ratio {}, intersect_len {}, min_card {}", ratio, intersect_len, min_card);
    false
}

///Screen used in triangle, dist, but not search.
///Returns the indices of sketches in ref_sketch that
///pass the filter, using an inverted-index. If `rescue_small` is true,
///query genomes with < 20 k-mers have every reference genome passing the filter.
pub fn screen_refs(
    identity: f64,
    kmer_to_sketch: &KmerToSketch,
    query_sketch: &Sketch,
    sketch_params: &SketchParams,
    ref_sketches: &Vec<Sketch>,
    rescue_small: bool,
) -> FxHashSet<usize> {
    screen_refs_impl(identity, kmer_to_sketch, query_sketch, sketch_params, ref_sketches,
                     rescue_small, false)
}

// Callers build the index from these exact references. That makes a direct
// marker lookup equivalent to scanning a posting list for a reference ID.
pub(crate) fn screen_refs_for_block(
    identity: f64,
    kmer_to_sketch: &KmerToSketch,
    query_sketch: &Sketch,
    sketch_params: &SketchParams,
    ref_sketches: &[Sketch],
    rescue_small: bool,
) -> FxHashSet<usize> {
    screen_refs_impl(identity, kmer_to_sketch, query_sketch, sketch_params, ref_sketches,
                     rescue_small, true)
}

fn screen_refs_impl(
    identity: f64,
    kmer_to_sketch: &KmerToSketch,
    query_sketch: &Sketch,
    sketch_params: &SketchParams,
    ref_sketches: &[Sketch],
    rescue_small: bool,
    direct_tail: bool,
) -> FxHashSet<usize> {
    let mut count_hash_map = FxHashMap::default();
    //Don't screen when the input sketch is too small.
    if query_sketch.marker_seeds.len() < 20 && rescue_small{
        return (0..ref_sketches.len()).collect();
    }
    let k = if sketch_params.use_aa { K_MARKER_AA } else { K_MARKER_DNA };
    let cutoff = identity.powi(k as i32);
    // With a tiny screening threshold the existing strict comparison is
    // count > 1 for every reference (min_cardinality <= query cardinality).
    // Stop counting a reference at two. Closely related blocks often finish
    // before most of the query's marker posting lists need to be read.
    if ref_sketches.len() >= 32 && cutoff * (query_sketch.marker_seeds.len() as f64) < 2.0 {
        let mut counts = vec![0u8; ref_sketches.len()];
        let mut seen = FxHashMap::default();
        let mut passed = 0;
        let mut markers = query_sketch.marker_seeds.iter();
        let tail_limit = (ref_sketches.len() / 64).max(1);
        while let Some(marker) = markers.next() {
            if let Some(ids) = kmer_to_sketch.get(marker) {
                for id in ids {
                    let count = &mut counts[*id as usize];
                    match *count {
                        0 => {
                            // Preserve the original hash-map insertion order:
                            // equal-ANI hits can be printed in this order.
                            seen.insert(*id, ());
                            *count = 1;
                        }
                        1 => { *count = 2; passed += 1; }
                        _ => {}
                    }
                }
                let unresolved = counts.len() - passed;
                if unresolved == 0 { break; }
                if direct_tail && unresolved <= tail_limit {
                    finish_marker_screen(markers, ref_sketches, &mut counts, &mut seen);
                    break;
                }
            }
        }
        return seen.keys().filter(|&&id| counts[id as usize] == 2).map(|&id| id as usize).collect();
    }

    for marker in &query_sketch.marker_seeds {
        if let Some(ids) = kmer_to_sketch.get(marker) {
            for sketch_id in ids {
                *count_hash_map.entry(sketch_id).or_insert(0) += 1;
            }
        }
    }
    let ret = count_hash_map
        .iter()
        .filter(|x| {
            *x.1 > usize::max((cutoff 
                * usize::min(
                    ref_sketches[**x.0 as usize].marker_seeds.len(),
                    query_sketch.marker_seeds.len(),
                ) as f64) as usize,1)
        })
        .map(|x| **x.0 as usize)
        .collect();
    ret
}

fn finish_marker_screen<'a>(
    markers: impl Iterator<Item = &'a MarkerBits> + Clone,
    ref_sketches: &[Sketch],
    counts: &mut [u8],
    seen: &mut FxHashMap<u32, ()>,
) {
    let mut first_hits = Vec::new();
    for (id, (sketch, count)) in ref_sketches.iter().zip(counts).enumerate() {
        if *count == 2 { continue; }
        for (rank, marker) in markers.clone().enumerate() {
            if sketch.marker_seeds.contains(marker) {
                if *count == 0 {
                    first_hits.push((rank, id as u32));
                }
                *count += 1;
                if *count == 2 { break; }
            }
        }
    }
    // Posting lists visit markers in query order and reference IDs in order
    // within a marker. Preserve that first-hit order for tied ANI results.
    first_hits.sort_unstable();
    for (_, id) in first_hits {
        seen.insert(id, ());
    }
}

pub fn kmer_to_sketch_from_refs(ref_sketches: &Vec<Sketch>) -> KmerToSketch {
//    let max_size: usize = ref_sketches.iter().map(|x| x.marker_seeds.len()).sum::<usize>();
    let mut ret = KmerToSketch::default();
    //ret.reserve(max_size);
    for (i, ref_sketch) in ref_sketches.iter().enumerate() {
        for kmer in ref_sketch.marker_seeds.iter() {
            let sketch_set = ret.entry(*kmer).or_insert(SmallVec::<[u32; KMER_SK_SMALL_VEC_SIZE]>::new());
            sketch_set.push(i as u32);
        }
    }

//    debug!("{} unique marker k-mers found", ret.len());
//    let mut kmer_stats = vec![];
//    for kmer in ret.keys(){
//        kmer_stats.push(ret[kmer].len());
//    }
//    kmer_stats.sort_unstable();
//    let l = kmer_stats.len();
//    debug!("{} - 10, {} - 50, {} - MAX", kmer_stats[l*1/10], kmer_stats[l/2], kmer_stats[l-1]);
    ret
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_marker_tail_preserves_passes_and_first_hit_order() {
        let query = Sketch {
            marker_seeds: (0..128).collect(),
            ..Sketch::default()
        };
        let markers: Vec<_> = query.marker_seeds.iter().copied().collect();
        let mut refs = vec![query.clone(); 320];
        refs[0].marker_seeds.clear();
        refs[1].marker_seeds = [markers[0], markers[80]].into_iter().collect();
        refs[2].marker_seeds = [markers[1]].into_iter().collect();
        refs[3].marker_seeds = [markers[99], markers[100]].into_iter().collect();
        refs[4].marker_seeds = [markers[7], markers[115]].into_iter().collect();

        let index = kmer_to_sketch_from_refs(&refs);
        let params = SketchParams::default();
        let expected = screen_refs(0.0001, &index, &query, &params, &refs, false);
        let actual = screen_refs_for_block(0.0001, &index, &query, &params, &refs, false);

        assert_eq!(actual.len(), 318);
        assert!(!actual.contains(&0));
        assert!(!actual.contains(&2));
        assert!(actual.iter().eq(expected.iter()));
    }
}
