use crate::indexed_seeds::IndexedSeeds;
use crate::params::*;
use gbdt::gradient_boost::GBDT;
use crate::types::*;
use bio::data_structures::interval_tree::IntervalTree;
use crate::regression;

use fxhash::FxHashMap;
use log::*;
use std::borrow::Cow;
use std::ops::Range;
use smallvec::SmallVec;

fn switch_qr(med_ctg_len_r: f64, med_ctg_len_q: f64, q_sk_len: f64,r_sk_len: f64, query_file_name: &str, ref_file_name: &str)-> bool{
    let score_query = q_sk_len
        * (f64::min(med_ctg_len_q, 300000.));
    let score_ref = r_sk_len
        * (f64::min(med_ctg_len_r, 300000.));
    if score_query == score_ref{
        query_file_name > ref_file_name
    }
    else{
        score_query > score_ref
    }
}

fn std_deviation(estimates: &[(f64, usize)]) -> f64 {
    if estimates.is_empty() {
        return 0.0;
    }
    let count = estimates.len() as f64;
    let mean = estimates.iter().map(|&(ani, _)| ani).sum::<f64>() / count;
    let variance = estimates.iter().map(|&(ani, _)| {
        let diff = mean - ani;
        diff * diff
    }).sum::<f64>() / count;
    variance.sqrt()
}

fn bootstrap_interval(ani_ests: &[(f64, usize)]) -> (f64, f64, f64) {
    let std = std_deviation(ani_ests);
    let mut res = vec![];
    let mut mult_ani_ests = vec![];
    fastrand::seed(7);
    let num_samp = ani_ests.len();
    //Return no confidence interval if number of samples is too small. 
    if num_samp < 10 {
        return (0.,1., std);
    }
    for (ani,mult) in ani_ests.iter(){
        for _ in 0..*mult{
            mult_ani_ests.push(ani);
        }
    }
    let iters = 100;
    for _ in 0..iters{
        let mut rand_vec = vec![];
        rand_vec.reserve(num_samp);
        for _ in 0..num_samp{
            rand_vec.push(fastrand::usize(..mult_ani_ests.len()));
        }
        let sum = rand_vec.into_iter().map(|x| mult_ani_ests[x]).sum::<f64>();
        res.push(sum/(num_samp as f64));
    }
    res.sort_by(|x,y| x.partial_cmp(y).unwrap());
    (res[iters * 5 / 100 - 1],res[iters * 95 / 100 - 1], std)

}

pub fn map_params_from_sketch <'a>(
    ref_sketch: &Sketch,
    amino_acid: bool,
    command_params: &CommandParams,
    model_opt: &'a Option<GBDT>
) -> MapParams<'a> {
    let max_gap_length = if amino_acid{D_MAX_GAP_LENGTH_AAI} else {D_MAX_GAP_LENGTH};
    let anchor_score = if amino_acid{D_ANCHOR_SCORE_AAI} else {D_ANCHOR_SCORE_ANI};
    let min_anchors = if amino_acid{D_MIN_ANCHORS_AAI} else {D_MIN_ANCHORS_ANI};
    let min_length_cover = if amino_acid{MIN_LENGTH_COVER_AAI} else {MIN_LENGTH_COVER};
    let fragment_length = fragment_length_formula(ref_sketch.total_sequence_length, amino_acid);
    let length_cutoff = fragment_length;
    let mut frac_cover_cutoff = command_params.min_aligned_frac;
    if frac_cover_cutoff < 0.{
        if amino_acid {
            frac_cover_cutoff = D_FRAC_COVER_CUTOFF_AA.parse::<f64>().unwrap()/100.;
        } else {
            frac_cover_cutoff = D_FRAC_COVER_CUTOFF.parse::<f64>().unwrap()/100.;
        }
    }
    let length_cover_cutoff = 5000000;
    let bp_chain_band = if amino_acid {BP_CHAIN_BAND_AAI} else {BP_CHAIN_BAND};
    let index_chain_band = bp_chain_band/ref_sketch.c;
    let min_score = min_anchors as f64 * anchor_score * 0.75;
//    let min_score = 0.;
    let k = ref_sketch.k;
    let model;
    if let Some(m) = model_opt{
        model = Some(m);
    }
    else{
        model = None
    }
    MapParams {
        fragment_length,
        max_gap_length,
        anchor_score,
        min_anchors,
        length_cutoff,
        frac_cover_cutoff,
        length_cover_cutoff,
        index_chain_band,
        k,
        amino_acid,
        min_score,
        robust: command_params.robust,
        median: command_params.median,
        bp_chain_band,
        min_length_cover,
        model,
        need_ci: command_params.est_ci || command_params.detailed_out,
    }
}

pub fn chain_seeds(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    map_params: MapParams,
) -> AniEstResult {
    chain_seeds_impl(ref_sketch, query_sketch, SeedTables::Maps, map_params)
}

/// Same result as `chain_seeds`, with the k-mer tables of both sketches given as pre-flattened,
/// k-mer-sorted arrays (built once per sketch with FlatSeeds::from_sketch). The anchors are then
/// collected by a sequential merge of the two sorted k-mer lists instead of one random hash probe
/// per query k-mer. (MetaRef patch.)
pub fn chain_seeds_flat(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    ref_flat: &FlatSeeds,
    query_flat: &FlatSeeds,
    map_params: MapParams,
) -> AniEstResult {
    chain_seeds_impl(ref_sketch, query_sketch, SeedTables::Flat(ref_flat, query_flat), map_params)
}

#[derive(Clone, Copy)]
enum SeedTables<'a> {
    Maps,
    Flat(&'a FlatSeeds, &'a FlatSeeds),
    Indexed(&'a IndexedSeeds, &'a IndexedSeeds),
}

pub(crate) fn chain_seeds_indexed(
    reference: &Sketch, query: &Sketch, ref_index: &IndexedSeeds, query_index: &IndexedSeeds,
    params: MapParams,
) -> AniEstResult {
    chain_seeds_impl(reference, query, SeedTables::Indexed(ref_index, query_index), params)
}

fn chain_seeds_impl(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: SeedTables,
    map_params: MapParams,
) -> AniEstResult {
    let (anchor_chunks, switched) = get_anchors(ref_sketch, query_sketch, flats, &map_params);
    let mut good_intervals = chain_intervals(anchor_chunks.chunks.iter().map(|f| &anchor_chunks.anchors[f.anchors.clone()]), &map_params);
    let good_interval_chunks =
        get_nonoverlapping_chains(&mut good_intervals, anchor_chunks.chunks.len());
    let quantiles = match flats {
        SeedTables::Indexed(r, q) => Some((r.quantiles, q.quantiles)),
        _ => None,
    };
    let mut ani = calculate_ani(
        &good_interval_chunks,
        ref_sketch,
        query_sketch,
        &anchor_chunks,
        &map_params,
        switched,
        quantiles,
    );
    if let Some(model) = map_params.model{
        regression::predict_from_ani_res(&mut ani, model);
    }
    ani
}

/// Count positions in the union of closed intervals. The remaining suffix
/// excludes positions already counted, including duplicates at shared endpoints.
fn covered_seed_count(mut seeds: &[GnPosition], ranges: &mut [(GnPosition, GnPosition)]) -> usize {
    ranges.sort_unstable();
    let mut count = 0;
    for &(start, stop) in ranges.iter() {
        seeds = &seeds[seeds.partition_point(|&pos| pos < start)..];
        let covered = seeds.partition_point(|&pos| pos <= stop);
        count += covered;
        seeds = &seeds[covered..];
    }
    count
}

pub(crate) fn length_quantiles(lengths: &[u32]) -> [u32; 3] {
    if lengths.is_empty() { return [0; 3]; }
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    [10, 50, 90].map(|percent| sorted[sorted.len() * percent / 100])
}

fn calculate_ani(
    int_chunks: &[SmallVec<[ChainInterval; 1]>],
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    anchor_chunks: &Fragments,
    map_params: &MapParams,
    switched: bool,
    quantiles: Option<([u32; 3], [u32; 3])>,
) -> AniEstResult {
    let k = map_params.k;
    let mut ani_ests = vec![];
    let c = ref_sketch.c as GnPosition;
    let sensitive_af;
    if c < 200{
        sensitive_af = true;
    }
    else{
        sensitive_af = false;
    }
    let mut _num_good_chunks = 0;
    let mut _all_anchors_total = 0;
    let mut total_query_bases = 0;
    let mut total_ref_range = 0;
    let mut leftmost_interval = &ChainInterval::default();
    let mut rightmost_interval = &ChainInterval::default();
    let mut avg_chain_int_len = 0;
    let mut num_chains = 0;
    let mut covered_ranges = SmallVec::<[(GnPosition, GnPosition); 4]>::new();
    for (i, intervals) in int_chunks.iter().enumerate() {
        let mut total_anchors = 0;
        let mut total_bases_contained_query = 0;
        let mut _total_bases_contained_ref = 0;
        let mut total_range_query = (GnPosition::MAX, GnPosition::MIN);
        let mut total_range_ref = (GnPosition::MAX, GnPosition::MIN);
        for int in intervals {
            total_anchors += int.num_anchors;

            if int.interval_on_query.0 < total_range_query.0 {
                total_range_query.0 = int.interval_on_query.0;
                leftmost_interval = int;
            }
            if int.interval_on_query.1 > total_range_query.1 {
                total_range_query.1 = int.interval_on_query.1;
                rightmost_interval = int;
            }
            if int.interval_on_ref.0 < total_range_ref.0 {
                total_range_ref.0 = int.interval_on_ref.0;
            }
            if int.interval_on_ref.1 > total_range_ref.1 {
                total_range_ref.1 = int.interval_on_ref.1;
            }
            if !switched {
                total_bases_contained_query += int.interval_on_query.1 - int.interval_on_query.0
                    + map_params.k as GnPosition
                    + 2 * c;
                _total_bases_contained_ref += int.interval_on_ref.1 - int.interval_on_ref.0
                    + map_params.k as GnPosition
                    + 2 * c;
            } else {
                total_bases_contained_query += int.interval_on_ref.1 - int.interval_on_ref.0
                    + map_params.k as GnPosition
                    + 2 * c;
                _total_bases_contained_ref += int.interval_on_query.1 - int.interval_on_query.0
                    + map_params.k as GnPosition
                    + 2 * c;
            }

            if sensitive_af{
                total_query_bases +=  int.query_range_len() - int.overlap + 2 * c + k as GnPosition;
                total_ref_range +=  int.query_range_len() - int.overlap + 2 * c + k as GnPosition;
            }

            avg_chain_int_len += int.query_range_len() - int.overlap + 2 * c + k as GnPosition;
            num_chains += 1;
        }

        if total_anchors == 0{
            continue;
        }

        if  total_range_query.1 - total_range_query.0 < map_params.min_length_cover as GnPosition{
            continue;
        }

        if !sensitive_af{
            total_query_bases += total_range_query.1 - total_range_query.0 + 2 * c + map_params.k as GnPosition;
            total_ref_range += total_range_query.1 - total_range_query.0 + 2 * c + map_params.k as GnPosition;
        }

        let seeds = anchor_chunks.seeds(i);
        let mut left_spacing_est =  0;
        let mut right_spacing_est = 0;
        let switched_ref_sketch;
        let switched_query_sketch;
        if switched{
            switched_query_sketch = &ref_sketch;
            switched_ref_sketch = &query_sketch;
        }
        else{
            switched_ref_sketch = &ref_sketch;
            switched_query_sketch = &query_sketch;
        }

        let ref_ctg_len = switched_ref_sketch.contig_lengths[leftmost_interval.ref_contig];
        trace!("switched ref ctg len {},id {}", ref_ctg_len, leftmost_interval.ref_contig);
        let q_ctg_len = switched_query_sketch.contig_lengths[leftmost_interval.query_contig];
        trace!("switched query ctg len {},id {}", q_ctg_len, leftmost_interval.query_contig);


        //TODO this was for testing... don't use this mechanism
        let extend = 0;
        if leftmost_interval.reverse_chain{
            let ref_ctg_len =switched_ref_sketch.contig_lengths[leftmost_interval.ref_contig];
            if ref_ctg_len - leftmost_interval.interval_on_ref.1 < extend{
                left_spacing_est = ref_ctg_len - leftmost_interval.interval_on_ref.1;
            }
        }
        else{
            //Clipped
            if leftmost_interval.interval_on_ref.0 < extend{
                left_spacing_est = leftmost_interval.interval_on_ref.0;
            }
        }
        if rightmost_interval.reverse_chain{
            if rightmost_interval.interval_on_ref.0 < extend{
                right_spacing_est = rightmost_interval.interval_on_ref.0;
            }
        }
        else{
            let ref_ctg_len = switched_ref_sketch.contig_lengths[rightmost_interval.ref_contig];
            trace!("{},{}",ref_ctg_len, rightmost_interval.ref_contig);
//                dbg!(ref_ctg_len, rightmost_interval);
//                dbg!(query_sketch.contig_lengths[leftmost_interval.ref_contig], leftmost_interval);
            if ref_ctg_len - rightmost_interval.interval_on_ref.1 < extend{
                right_spacing_est = ref_ctg_len - rightmost_interval.interval_on_ref.1;
            }
        }
//        dbg!(right_spacing_est, left_spacing_est);
        
        let mut anchors_in_chunk_considered = seeds.len();
        // Only shorter nucleotide alignments can use the seed-coverage correction.
        if !map_params.amino_acid
            && total_bases_contained_query > c * 4
            && total_range_query.1 - total_range_query.0 < (CHUNK_SIZE_DNA * 9 / 10) as GnPosition
        {
            let first = seeds.partition_point(|&pos| {
                pos < total_range_query.0.saturating_sub(left_spacing_est)
            });
            let upper_lower_seeds = seeds[first..].partition_point(|&pos| {
                pos <= total_range_query.1 + right_spacing_est
            });
            if anchors_in_chunk_considered as f64 > 1.05 * upper_lower_seeds as f64 {
                covered_ranges.clear();
                covered_ranges.extend(intervals.iter().map(|interval| {
                    let start = (interval.interval_on_query.0 as i32 - c as i32).max(0) as u32;
                    (start, interval.interval_on_query.1 + c)
                }));
                let num_seeds_in_intervals = covered_seed_count(seeds, &mut covered_ranges);
                let putative_ani = (total_anchors as f64 / num_seeds_in_intervals as f64)
                    .powf(1. / k as f64);
                if putative_ani > 0.950 {
                    trace!("putative ani filter {} -> {}", anchors_in_chunk_considered, upper_lower_seeds);
                    anchors_in_chunk_considered = upper_lower_seeds;
                }
            }
        }

        let ml_hits = if map_params.amino_acid {
            f64::min(
                1.,
                total_anchors as f64 / anchors_in_chunk_considered as f64 * 6.,
            )
        } else {
            f64::min(
                1.,
                total_anchors as f64 / anchors_in_chunk_considered as f64,
            )
        };
        let ani_est = if map_params.amino_acid {
            f64::powf(ml_hits, 1. / k as f64)
        } else {
            f64::powf(ml_hits, 1. / k as f64)
        };

        //        total_bases_contained_query =
        //            total_range_query.1 - total_range_query.0 + map_params.k as GnPosition;
        //        total_bases_contained_ref =
        //            total_range_query.1 - total_range_query.0 + map_params.k as GnPosition;
        //
        //        total_query_range += total_bases_contained_query;
        //        total_ref_range += total_bases_contained_ref;

        //        ani_ests.push((ani_est, anchor_chunks.seeds_in_chunk[i]));
        if map_params.amino_acid {
//            ani_ests.push((ani_est, seeds.len() / 6));
            ani_ests.push((ani_est, seeds.len() / 6));
//            ani_ests.push((ani_est, 1));
        } else {
            //ani_ests.push((ani_est, seeds.len()));
            ani_ests.push((ani_est, anchors_in_chunk_considered));
        }
        //                        ani_ests.push((ani_est, upper_lower_seeds));
        trace!(
            "Ani est fragment {}, total range {:?}, total anchors {}, seeds in fragment {:?},",
            ani_est,
            total_range_query,
            total_anchors,
            seeds.len(),
        );
        trace!(
            "Intervals {:?}, Num Anchors in Interval {}, Total Anchors {}",
            &intervals,
            intervals[0].num_anchors,
            total_anchors
        );
        _all_anchors_total += total_anchors;
        _num_good_chunks += 1;
    }
    ani_ests.sort_by(|x, y| x.partial_cmp(y).unwrap());

    if ani_ests.is_empty() || num_chains == 0 {
        let mut ret = AniEstResult::default();
        ret.ani = f32::NAN;
        return ret;
    }
    avg_chain_int_len /= num_chains;
    let mut total_multiplicitiy = 0;
    for ani in ani_ests.iter(){
        total_multiplicitiy += ani.1;
    }
    let lower;
    let upper;
    if map_params.median{
        lower = 0.499;
        upper = 0.501;
    } else if map_params.robust{
        lower = 0.10;
        upper = 0.90;
    } else {
        lower = 0.;
        upper = 1.;
    }

//    for ani_est in ani_ests.iter(){
//        println!("{},{}", ani_est.0, ani_est.1);
//    }

    let mut lower_i = 0;
    let mut upper_i = ani_ests.len()-1;
    let mut changed_l = false;
    let mut _changed_u = false;

    let mut curr_sum = 0;
    for (i,ani) in ani_ests.iter().enumerate(){
        curr_sum += ani.1;
        if curr_sum >= ((total_multiplicitiy as f64) * lower) as usize && !changed_l{
            lower_i = i;
            changed_l = true;
        }
        if curr_sum >= ((total_multiplicitiy as f64) * upper) as usize && !_changed_u{
            upper_i = i+1;
            _changed_u = true;
            break;
        }
    }

    let mut total_multiplicitiy = 0;
    let mut weighted_avg = 0.;
    for i in lower_i..upper_i{
        weighted_avg += ani_ests[i].0 * ani_ests[i].1 as f64;
        total_multiplicitiy += ani_ests[i].1;
        //        weighted_avg += ani_ests[i].0 * (ani_ests[i].1 as f64);
        //        total_weight_interval += ani_ests[i].1;
    }
    //    let mut final_ani = weighted_avg / total_weight_interval as f64;
    let mut final_ani = weighted_avg / total_multiplicitiy as f64;

//    let (upper, lower) = z_interval(&ani_ests);
    // The resampled CI is only ever printed with --ci/--detailed; std (regression feature) is the same
    // std_deviation bootstrap_interval computes before resampling. (MetaRef patch.)
    let ci_std = if map_params.need_ci {
        bootstrap_interval(&ani_ests)
    } else {
        (0., 1., std_deviation(&ani_ests))
    };
    let ci = (ci_std.0, ci_std.1);
    let std = ci_std.2;
    let covered_query = f64::min(
        1.,
        total_query_bases as f64 / query_sketch.total_sequence_length as f64,
    );
    let covered_ref = f64::min(
        1.,
        total_ref_range as f64 / ref_sketch.total_sequence_length as f64,
    );
    
    let q_string = &query_sketch.file_name;
    let id_string = if map_params.amino_acid { "AAI" } else { "ANI" };
    trace!("Total 1-to-1 aligned bases: {}", total_query_bases);
    //println!("{}",total_query_bases);
    debug!(
        "Query {} Ref {} - {} {}, +/- = {}/{}. ",
        q_string,
        ref_sketch.file_name,
        id_string,
        final_ani,
        ci.0,
        ci.1,
    );

    if map_params.amino_acid{
        if covered_query < map_params.frac_cover_cutoff  || covered_ref < map_params.frac_cover_cutoff
        {
            final_ani = -1.;
        }
    }
    else if covered_query < map_params.frac_cover_cutoff  && covered_ref < map_params.frac_cover_cutoff
    {
        final_ani = -1.;
    }

    let (contig_quants_r, contig_quants_q) = quantiles.unwrap_or_else(|| (
        length_quantiles(&ref_sketch.contig_lengths), length_quantiles(&query_sketch.contig_lengths),
    ));

    AniEstResult {
        ani: final_ani as f32,
        align_fraction_query: covered_query as f32,
        align_fraction_ref: covered_ref as f32,
        ref_file: ref_sketch.file_name.clone(),
        query_file: query_sketch.file_name.clone(),
        query_contig: query_sketch.contigs[0].clone(),
        ref_contig: ref_sketch.contigs[0].clone(),
        num_contigs_r: ref_sketch.contigs.len() as u32,
        num_contigs_q: query_sketch.contigs.len() as u32,
        ci_upper: ci.1 as f32,
        ci_lower: ci.0 as f32,
        aai: map_params.amino_acid,
        quant_90_contig_len_q: contig_quants_q[2] as f32,
        quant_90_contig_len_r: contig_quants_r[2] as f32,
        quant_50_contig_len_q: contig_quants_q[1] as f32,
        quant_50_contig_len_r: contig_quants_r[1] as f32,
        quant_10_contig_len_q: contig_quants_q[0] as f32,
        quant_10_contig_len_r: contig_quants_r[0] as f32,
        std: std as f32,
        avg_chain_int_len,
        total_bases_covered: total_query_bases,
    }
}

#[inline]
pub fn score_anchors(anchor_curr: &Anchor, anchor_past: &Anchor, map_params: &MapParams) -> f64 {
    if anchor_curr.query_phase != anchor_past.query_phase
        || anchor_curr.ref_phase != anchor_past.ref_phase
    {
        return f64::MIN;
    }
    if anchor_curr.reverse_match != anchor_past.reverse_match {
        return f64::MIN;
    }
    if anchor_curr.ref_pos == anchor_past.ref_pos || anchor_curr.query_pos == anchor_past.query_pos
    {
        return f64::MIN;
    }
    let acqpf64 = anchor_curr.query_pos as f64;
    let apqpf64 = anchor_past.query_pos as f64;
    let acrpf64 = anchor_curr.ref_pos as f64;
    let aprpf64 = anchor_past.ref_pos as f64;

    let d_q = (acqpf64 - apqpf64).abs();
    let d_r;
    if anchor_curr.reverse_match {
        d_r = aprpf64 - acrpf64;
    } else {
        d_r = acrpf64 - aprpf64;
    }

    if d_q > D_MAX_LIN_LENGTH || d_r > D_MAX_LIN_LENGTH {
        return f64::MIN;
    }

    if d_r <= 0. {
        return f64::MIN;
    }

    let gap = (d_r - d_q).abs();
    if gap > map_params.max_gap_length {
        return f64::MIN;
    }
    //    let ol_q = f64::max(0., map_params.k as f64 - d_q);
    //    let ol_r = f64::max(0., map_params.k as f64 - d_r);
    //    let ol = f64::max(ol_q, ol_r);
    //    return map_params.anchor_score * (1. - ol / map_params.k as f64) - gap;
    map_params.anchor_score - gap
}





/// A sketch's k-mer table flattened into k-mer-sorted arrays (MetaRef patch): `kmers` ascending,
/// the positions of kmers[i] are positions[offsets[i]..offsets[i+1]], in the order they had in the
/// hash map's SmallVec. Built once per sketch and shared by every pair it takes part in.
#[derive(Default)]
pub struct FlatSeeds {
    pub kmers: Vec<SeedBits>,
    pub offsets: Vec<u32>,
    pub positions: Vec<SeedPosition>,
    /// the same seeds as `positions`, ordered by (contig_index, pos)
    pub po_positions: Vec<SeedPosition>,
    /// for each entry of `positions` (k-mer order), its index in `po_positions`
    pub rank_of_entry: Vec<u32>,
}

impl FlatSeeds {
    pub fn from_sketch(sketch: &Sketch) -> FlatSeeds {
        let map = match sketch.kmer_seeds_k.as_ref() {
            Some(m) => m,
            None => return FlatSeeds { kmers: vec![], offsets: vec![0], positions: vec![], po_positions: vec![], rank_of_entry: vec![] },
        };
        let mut kmers: Vec<SeedBits> = map.keys().copied().collect();
        radix_sort_u32(&mut kmers);
        let mut offsets = Vec::with_capacity(kmers.len() + 1);
        let mut positions = Vec::with_capacity(map.values().map(|v| v.len()).sum());
        offsets.push(0u32);
        for kmer in kmers.iter() {
            positions.extend(map[kmer].iter().cloned());
            offsets.push(positions.len() as u32);
        }
        // Cache the coordinate in the sort record. The entry index breaks ties
        // exactly as in k-mer order without indirect loads during comparisons.
        let mut pos_order: Vec<_> = positions.iter().enumerate().map(|(entry, pos)| {
            let coordinate = (u64::from(pos.contig_index) << 32) | u64::from(pos.pos);
            (coordinate, entry as u32)
        }).collect();
        pos_order.sort_unstable();
        let mut po_positions = Vec::with_capacity(positions.len());
        let mut rank_of_entry = vec![0u32; positions.len()];
        for (_, entry) in pos_order {
            rank_of_entry[entry as usize] = po_positions.len() as u32;
            po_positions.push(positions[entry as usize].clone());
        }
        FlatSeeds { kmers, offsets, positions, po_positions, rank_of_entry }
    }

    #[inline(always)]
    pub fn positions_of(&self, i: usize) -> &[SeedPosition] {
        &self.positions[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

#[inline(always)]
fn bits_needed(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// Sorts exactly like `anchors.sort_unstable()` (derived Ord: query_contig, query_pos, ref_contig,
/// ref_pos, ref_phase, query_phase, reverse_match). Each anchor is packed into an integer key with
/// the fields in that order of significance, using only as many bits per field as this anchor set
/// needs; the packing is an order-preserving bijection, and anchors with equal keys are equal in
/// every field, so the sorted sequence is the same one. u64 keys are radix-sorted; if the fields
/// need more than 64 bits, u128 keys with sort_unstable; more than 128, the original sort.
fn sort_anchors_exact(anchors: &mut Vec<Anchor>) {
    let (mut mqc, mut mqp, mut mrc, mut mrp, mut mrph, mut mqph) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    for a in anchors.iter() {
        mqc = mqc.max(a.query_contig);
        mqp = mqp.max(a.query_pos);
        mrc = mrc.max(a.ref_contig);
        mrp = mrp.max(a.ref_pos);
        mrph = mrph.max(a.ref_phase as u32);
        mqph = mqph.max(a.query_phase as u32);
    }
    let (bqc, bqp, brc, brp, brph, bqph) =
        (bits_needed(mqc), bits_needed(mqp), bits_needed(mrc), bits_needed(mrp), bits_needed(mrph), bits_needed(mqph));
    let s_qph = 1u32;
    let s_rph = s_qph + bqph;
    let s_rp = s_rph + brph;
    let s_rc = s_rp + brp;
    let s_qp = s_rc + brc;
    let s_qc = s_qp + bqp;
    let total = s_qc + bqc;
    let mask = |b: u32| -> u128 { if b == 0 { 0 } else { (1u128 << b) - 1 } };
    let pack = |a: &Anchor| -> u128 {
        (a.reverse_match as u128)
            | ((a.query_phase as u128) << s_qph)
            | ((a.ref_phase as u128) << s_rph)
            | ((a.ref_pos as u128) << s_rp)
            | ((a.ref_contig as u128) << s_rc)
            | ((a.query_pos as u128) << s_qp)
            | ((a.query_contig as u128) << s_qc)
    };
    let unpack = |k: u128, a: &mut Anchor| {
        a.reverse_match = (k & 1) == 1;
        a.query_phase = ((k >> s_qph) & mask(bqph)) as u8;
        a.ref_phase = ((k >> s_rph) & mask(brph)) as u8;
        a.ref_pos = ((k >> s_rp) & mask(brp)) as u32;
        a.ref_contig = ((k >> s_rc) & mask(brc)) as u32;
        a.query_pos = ((k >> s_qp) & mask(bqp)) as u32;
        a.query_contig = ((k >> s_qc) & mask(bqc)) as u32;
    };
    if total <= 64 {
        let mut keys: Vec<u64> = anchors.iter().map(|a| pack(a) as u64).collect();
        radix_sort_u64(&mut keys, total);
        for (a, k) in anchors.iter_mut().zip(keys.into_iter()) {
            unpack(k as u128, a);
        }
    } else if total <= 128 {
        let mut keys: Vec<u128> = anchors.iter().map(|a| pack(a)).collect();
        radix_sort_u128(&mut keys, total);
        for (a, k) in anchors.iter_mut().zip(keys.into_iter()) {
            unpack(k, a);
        }
    } else {
        anchors.sort_unstable();
    }
}

/// LSD radix sort of u64 keys on their low `bits` bits (the rest are zero), 8 bits per pass;
/// passes where every key has the same digit are skipped.

/// LSD radix sort of u32 values, 8 bits per pass, skipping passes where all values share the digit.
/// Same result as sort_unstable (integers have a unique sorted order). (MetaRef patch.)
fn radix_sort_u32(v: &mut Vec<u32>) {
    let n = v.len();
    if n < 64 {
        v.sort_unstable();
        return;
    }
    let mut tmp = vec![0u32; n];
    let mut src_is_v = true;
    for p in 0..4u32 {
        let shift = p * 8;
        let (src, dst): (&mut [u32], &mut [u32]) = if src_is_v { (&mut v[..], &mut tmp[..]) } else { (&mut tmp[..], &mut v[..]) };
        let mut counts = [0usize; 256];
        for &x in src.iter() {
            counts[((x >> shift) & 0xff) as usize] += 1;
        }
        if counts.iter().any(|&c| c == n) {
            continue;
        }
        let mut sum = 0;
        for c in counts.iter_mut() {
            let t = *c;
            *c = sum;
            sum += t;
        }
        for &x in src.iter() {
            let d = ((x >> shift) & 0xff) as usize;
            dst[counts[d]] = x;
            counts[d] += 1;
        }
        src_is_v = !src_is_v;
    }
    if !src_is_v {
        v.copy_from_slice(&tmp);
    }
}


/// LSD radix sort of u128 keys on their low `bits` bits, 8 bits per pass, constant digits skipped.
/// Same result as sort_unstable. (MetaRef patch.)
fn radix_sort_u128(keys: &mut Vec<u128>, bits: u32) {
    let n = keys.len();
    if n < 64 {
        keys.sort_unstable();
        return;
    }
    let mut tmp = vec![0u128; n];
    let passes = (bits + 7) / 8;
    let mut src_is_keys = true;
    for p in 0..passes {
        let shift = p * 8;
        let (src, dst): (&mut [u128], &mut [u128]) = if src_is_keys { (&mut keys[..], &mut tmp[..]) } else { (&mut tmp[..], &mut keys[..]) };
        let mut counts = [0usize; 256];
        for &k in src.iter() {
            counts[((k >> shift) & 0xff) as usize] += 1;
        }
        if counts.iter().any(|&c| c == n) {
            continue;
        }
        let mut sum = 0;
        for c in counts.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &k in src.iter() {
            let d = ((k >> shift) & 0xff) as usize;
            dst[counts[d]] = k;
            counts[d] += 1;
        }
        src_is_keys = !src_is_keys;
    }
    if !src_is_keys {
        keys.copy_from_slice(&tmp);
    }
}

fn radix_sort_u64(keys: &mut Vec<u64>, bits: u32) {
    let n = keys.len();
    if n < 2 {
        return;
    }
    let mut tmp = vec![0u64; n];
    let passes = (bits + 7) / 8;
    let mut src_is_keys = true;
    for p in 0..passes {
        let shift = p * 8;
        let (src, dst): (&mut [u64], &mut [u64]) = if src_is_keys { (&mut keys[..], &mut tmp[..]) } else { (&mut tmp[..], &mut keys[..]) };
        let mut counts = [0usize; 256];
        for &k in src.iter() {
            counts[((k >> shift) & 0xff) as usize] += 1;
        }
        if counts.iter().any(|&c| c == n) {
            continue;
        }
        let mut sum = 0;
        for c in counts.iter_mut() {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for &k in src.iter() {
            let d = ((k >> shift) & 0xff) as usize;
            dst[counts[d]] = k;
            counts[d] += 1;
        }
        src_is_keys = !src_is_keys;
    }
    if !src_is_keys {
        keys.copy_from_slice(&tmp);
    }
}


struct Fragment {
    anchors: Range<usize>,
    contig: usize,
    seeds: Range<usize>,
}

#[derive(Default)]
struct Fragments<'a> {
    anchors: Vec<Anchor>,
    positions: Vec<Cow<'a, [GnPosition]>>,
    chunks: Vec<Fragment>,
}

impl<'a> Fragments<'a> {
    fn new(anchors: Vec<Anchor>, positions: Vec<Cow<'a, [GnPosition]>>, length: u32) -> Self {
        let mut chunks = Vec::new();
        if let Some(first) = anchors.first() {
            let mut start = 0;
            let mut seed_start = 0;
            let mut end_pos = first.query_pos + length;
            loop {
                let contig = anchors[start].query_contig;
                // The original loop accepts the first anchor even after a gap
                // longer than one fragment, then advances the endpoint once.
                let end = start + 1 + anchors[start + 1..].partition_point(|a| {
                    a.query_contig == contig && a.query_pos <= end_pos
                });
                let last = end == anchors.len();
                let seed_limit = if last { anchors[end - 1].query_pos } else { end_pos };
                let coords = &positions[contig as usize];
                let seed_end = seed_start + coords[seed_start..].partition_point(|&p| p <= seed_limit);
                chunks.push(Fragment { anchors: start..end, contig: contig as usize, seeds: seed_start..seed_end });
                if last { break; }
                start = end;
                if anchors[start].query_contig == contig {
                    end_pos += length;
                    seed_start = seed_end;
                } else {
                    end_pos = anchors[start].query_pos + length;
                    seed_start = 0;
                }
            }
        }
        Self { anchors, positions, chunks }
    }

    fn seeds(&self, i: usize) -> &[GnPosition] {
        let fragment = &self.chunks[i];
        &self.positions[fragment.contig][fragment.seeds.clone()]
    }
}

fn get_anchors<'a>(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: SeedTables<'a>,
    map_params: &MapParams,
) -> (Fragments<'a>, bool) {
    let k = map_params.k;
    let indexed_positions;
    let switched;
    if ref_sketch.contig_lengths.is_empty() || query_sketch.contig_lengths.is_empty(){
        return (Fragments::default(), true);
    }
//    let score_query = query_sketch.total_sequence_length as f64
//    let score_ref = ref_sketch.total_sequence_length as f64
//        * (ref_sketch.total_sequence_length as f64 / ref_sketch.contigs.len() as f64).ln();
//
    let mean = |s: &Sketch| s.contig_lengths.iter().map(|&n| f64::from(n)).sum::<f64>() / s.contig_lengths.len() as f64;
    let (mean_ctg_len_r, mean_ctg_len_q) = match flats {
        SeedTables::Indexed(r, q) => (r.mean_length, q.mean_length),
        _ => (mean(ref_sketch), mean(query_sketch)),
    };

    let query_length_markers_proxy;
    let ref_length_markers_proxy;

    if query_sketch.total_sequence_length > 100_000 && ref_sketch.total_sequence_length > 100_000{
        query_length_markers_proxy = query_sketch.marker_seeds.len() as f64 * query_sketch.c as f64;
        ref_length_markers_proxy = ref_sketch.marker_seeds.len() as f64 * ref_sketch.c as f64;
    }
    else{
        query_length_markers_proxy = query_sketch.total_sequence_length as f64;
        ref_length_markers_proxy = ref_sketch.total_sequence_length as f64;
    }
    if switch_qr(mean_ctg_len_r,mean_ctg_len_q, query_length_markers_proxy, ref_length_markers_proxy, &query_sketch.file_name, &ref_sketch.file_name){
        switched = true;
    } else {
        switched = false;
    }
    let contigs = if switched { ref_sketch.contigs.len() } else { query_sketch.contigs.len() };
    let mut query_positions_all = if matches!(flats, SeedTables::Indexed(..)) { Vec::new() } else { vec![Vec::new(); contigs] };
    let mut anchors = vec![];
    let mut query_kmers_with_hits = 0;
    let mut presorted = false;
    let n_kmers_ref;
    let n_kmers_query;
    if let SeedTables::Indexed(ref_index, query_index) = flats {
        let (fr, fq) = if switched { (query_index, ref_index) } else { (ref_index, query_index) };
        n_kmers_ref = fr.len();
        n_kmers_query = fq.len();
        let pair = fr.anchors(fq, map_params.index_chain_band, &mut query_kmers_with_hits);
        anchors = pair.0;
        indexed_positions = Some(pair.1);
        presorted = true;
    } else if let SeedTables::Flat(ref_flat, query_flat) = flats {
        indexed_positions = None;
        // Effective ref/query after switch_qr, exactly as the hash-map branch below picks them.
        let (fr, fq) = if switched { (query_flat, ref_flat) } else { (ref_flat, query_flat) };
        n_kmers_ref = fr.kmers.len();
        n_kmers_query = fq.kmers.len();
        // Same three cases per query k-mer as the hash-map loop below (too repetitive in the query:
        // skip; absent from the ref: positions only; present: skip if too repetitive in the ref,
        // else positions + anchors), decided once per k-mer by merging the two sorted k-mer lists.
        // Then the query's seeds are walked in (contig, position) order, so positions and anchors
        // come out already in the order the original sort puts them in: positions sorted per contig,
        // anchors sorted by (query_contig, query_pos); anchors sharing a query position (one k-mer
        // occurrence matching several ref positions) are put in full Ord order below.
        const SKIP: u64 = u64::MAX;
        const NOHIT: u64 = u64::MAX - 1;
        // matched[t]: the decision for the seed at position-order index t (written in k-mer order):
        // SKIP, NOHIT, or the hit's ref position range packed as (start << 32) | count, so the walk
        // below reads the ref positions directly without going back through the k-mer index.
        let mut matched = vec![NOHIT; fq.po_positions.len()];
        // Two-pointer merge of the sorted k-mer lists; for each query k-mer the same decision as
        // before (SKIP if too repetitive in the query; else hit/SKIP/NOHIT by the ref lookup).
        let band_u = map_params.index_chain_band;
        let (qk, rk) = (&fq.kmers, &fr.kmers);
        let (nq, nr) = (qk.len(), rk.len());
        let (mut qi, mut j) = (0usize, 0usize);
        while qi < nq {
            let a = qk[qi];
            let b = if j < nr { rk[j] } else { SeedBits::MAX };
            let j_valid = j < nr;
            let adv_q = !j_valid || a <= b;
            let adv_r = j_valid && a >= b;
            if adv_q {
                let (e0, e1) = (fq.offsets[qi] as usize, fq.offsets[qi + 1] as usize);
                let m = if e1 - e0 > band_u {
                    SKIP
                } else if j_valid && a == b {
                    let n_r = (fr.offsets[j + 1] - fr.offsets[j]) as usize;
                    if n_r > band_u {
                        SKIP
                    } else {
                        query_kmers_with_hits += 1;
                        ((fr.offsets[j] as u64) << 32) | (n_r as u64)
                    }
                } else {
                    NOHIT
                };
                if m != NOHIT {
                    for e in e0..e1 {
                        matched[fq.rank_of_entry[e] as usize] = m;
                    }
                }
            }
            qi += adv_q as usize;
            j += adv_r as usize;
        }
        anchors.reserve(fq.positions.len());
        let mut group_start = 0usize;
        let mut last_key: (u32, u32) = (u32::MAX, u32::MAX);
        // pre-size the per-contig position lists (upper bound: the contig's seed count)
        {
            let mut t0 = 0;
            while t0 < fq.po_positions.len() {
                let c = fq.po_positions[t0].contig_index;
                let mut t1 = t0;
                while t1 < fq.po_positions.len() && fq.po_positions[t1].contig_index == c {
                    t1 += 1;
                }
                query_positions_all[c as usize].reserve(t1 - t0);
                t0 = t1;
            }
        }
        const PF: usize = 16;
        for (t, qpos) in fq.po_positions.iter().enumerate() {
            #[cfg(target_arch = "x86_64")]
            {
                if t + PF < matched.len() {
                    let mf = matched[t + PF];
                    if mf < NOHIT {
                        // SAFETY: start indexes into fr.positions (a valid hit range); prefetch is a hint.
                        unsafe {
                            std::arch::x86_64::_mm_prefetch(
                                fr.positions.as_ptr().add((mf >> 32) as usize) as *const i8,
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                }
            }
            let m = matched[t];
            if m == SKIP {
                continue;
            }
            query_positions_all[qpos.contig_index as usize].push(qpos.pos);
            if m != NOHIT {
                let key = (qpos.contig_index, qpos.pos);
                if key != last_key {
                    if anchors.len() - group_start > 1 {
                        anchors[group_start..].sort_unstable();
                    }
                    group_start = anchors.len();
                    last_key = key;
                }
                let start = (m >> 32) as usize;
                let count = (m & 0xffff_ffff) as usize;
                for rpos in &fr.positions[start..start + count] {
                    anchors.push(Anchor::new(
                        &(rpos.pos, rpos.contig_index),
                        &(qpos.pos, qpos.contig_index),
                        rpos.phase,
                        qpos.phase,
                        rpos.canonical != qpos.canonical,
                    ));
                }
            }
        }
        if anchors.len() - group_start > 1 {
            anchors[group_start..].sort_unstable();
        }
        presorted = true;
    } else {
    indexed_positions = None;
    let kmer_seeds_ref;
    let kmer_seeds_query;
    if switched {
        kmer_seeds_ref = query_sketch.kmer_seeds_k.as_ref().unwrap();
        kmer_seeds_query = ref_sketch.kmer_seeds_k.as_ref().unwrap();
    } else {
        kmer_seeds_ref = ref_sketch.kmer_seeds_k.as_ref().unwrap();
        kmer_seeds_query = query_sketch.kmer_seeds_k.as_ref().unwrap();
    }
    n_kmers_ref = kmer_seeds_ref.len();
    n_kmers_query = kmer_seeds_query.len();
    for (canon_kmer, query_pos) in kmer_seeds_query.iter() {
        if query_pos.len() > map_params.index_chain_band{
            continue;
        }
        let contains = kmer_seeds_ref.contains_key(canon_kmer);

        if !contains {
            for qpos in query_pos.iter() {
                query_positions_all[qpos.contig_index as usize].push(qpos.pos);
            }
        } else {
            let ref_pos = &kmer_seeds_ref[canon_kmer];

            if ref_pos.len() > map_params.index_chain_band{
                continue;
            }

            for qpos in query_pos.iter() {
                query_positions_all[qpos.contig_index as usize].push(qpos.pos);
            }

            query_kmers_with_hits += 1;
            for qpos in query_pos {
                for rpos in ref_pos {
                    anchors.push(Anchor::new(
                        &(rpos.pos, rpos.contig_index),
                        &(qpos.pos, qpos.contig_index),
                        rpos.phase,
                        qpos.phase,
                        rpos.canonical != qpos.canonical,
                    ));
                }
            }
        }
    }
    }
    if anchors.is_empty() {
        debug!(
            "no anchors found for {}, {}",
            &ref_sketch.file_name, &query_sketch.file_name
        );
        return (Fragments::default(), true);
    }
    if !presorted {
        sort_anchors_exact(&mut anchors);
        for query_position_vec in query_positions_all.iter_mut() {
            radix_sort_u32(query_position_vec);
        }
    }
    debug!(
        "Ref seeds len {}, Query seeds len {}, Anchors {}, Seeds hit query {}, Est {}, Ref_file {}, Query_file {}",
        n_kmers_ref,
        n_kmers_query,
        anchors.len(),
        query_kmers_with_hits,
        f64::powf(
            (query_kmers_with_hits as f64) / (n_kmers_query as f64),
            1. / (k as f64)
        ),
        ref_sketch.file_name,
        query_sketch.file_name,
    );
    let positions = indexed_positions.unwrap_or_else(|| query_positions_all.into_iter().map(Cow::Owned).collect());
    (Fragments::new(anchors, positions, map_params.fragment_length as u32), switched)
}


#[derive(Default)]
struct DpScratch {
    q: Vec<i32>,
    r: Vec<i32>,
    rc: Vec<u32>,
    tag: Vec<u32>,
    sc: Vec<i32>,
    ns: Vec<i32>,
}

/// Check the distance, strand, phase, and gap of an adjacent link.
/// When the gap fits the latest score's lead over every earlier score,
/// no older predecessor can beat this link even with a zero gap.
#[inline]
fn adjacent_gap(
    prev: &Anchor,
    curr: &Anchor,
    max_distance: u32,
    ref_limit: i32,
    gap_limit: i32,
) -> Option<i32> {
    let dq = curr.query_pos - prev.query_pos;
    if dq == 0 || dq > max_distance
        || curr.ref_contig != prev.ref_contig || curr.reverse_match != prev.reverse_match
        || curr.ref_phase != prev.ref_phase || curr.query_phase != prev.query_phase
    {
        return None;
    }
    let dr = if curr.reverse_match {
        prev.ref_pos as i32 - curr.ref_pos as i32
    } else {
        curr.ref_pos as i32 - prev.ref_pos as i32
    };
    if dr <= 0 || dr > ref_limit {
        return None;
    }
    let gap = (dr - dq as i32).abs();
    (gap <= gap_limit).then_some(gap)
}

/// The per-anchor loop of chain_dp_int for a whole chunk, compiled with AVX2 so the 8-wide
/// candidate window is inlined. Same arithmetic and selection as the scalar loop.
/// The winning index is found with a compare/movemask on the stored score vectors
/// (highest lane holding the maximum = largest j). (MetaRef patch.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dp_chunk_avx2(anchor_chunk: &[Anchor], s: &mut DpScratch, past_chain_length: u32, band: usize, a_int: i32,
                        g_int: i32, lin_int: i32, pointer_vec: &mut [usize], score_vec: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = anchor_chunk.len();
    let v_a = _mm256_set1_epi32(a_int);
    let v_g = _mm256_set1_epi32(g_int);
    // A single lane comparison enforces both limits on the query distance.
    let max_distance = past_chain_length.min(lin_int as u32);
    let v_query_limit = _mm256_set1_epi32(max_distance as i32);
    let v_lin = _mm256_set1_epi32(lin_int);
    let v_zero = _mm256_setzero_si256();
    let v_min = _mm256_set1_epi32(i32::MIN);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let q_ptr = s.q.as_ptr();
    let r_ptr = s.r.as_ptr();
    let rc_ptr = s.rc.as_ptr();
    let tag_ptr = s.tag.as_ptr();
    let mut nsv: [__m256i; 4] = [v_min; 4];
    let mut earlier_peak = 0;
    let mut last_score = 0;
    for i in 0..n {
        if i > 0 && band > 0 && a_int > 0 && last_score >= earlier_peak {
            let gap_limit = g_int.min(last_score - earlier_peak);
            if let Some(gap) = adjacent_gap(&anchor_chunk[i - 1], &anchor_chunk[i], max_distance,
                                            lin_int, gap_limit) {
                earlier_peak = last_score;
                last_score += a_int - gap;
                s.sc[i] = last_score;
                score_vec[i] = last_score as f64;
                pointer_vec[i] = i - 1;
                continue;
            }
        }
        earlier_peak = earlier_peak.max(last_score);
        let lo = i.saturating_sub(band);
        let w = i - lo;
        let v_cq = _mm256_set1_epi32(*q_ptr.add(i));
        let v_cr = _mm256_set1_epi32(*r_ptr.add(i));
        let v_crc = _mm256_set1_epi32(*rc_ptr.add(i) as i32);
        let v_ctag = _mm256_set1_epi32(*tag_ptr.add(i) as i32);
        let v_w = _mm256_set1_epi32(w as i32);
        let blocks = (w + 7) / 8;
        let mut v_max = v_min;
        let sc_ptr = s.sc.as_ptr();
        for b in 0..blocks {
            let o = lo + b * 8;
            let q = _mm256_loadu_si256(q_ptr.add(o) as *const __m256i);
            let r = _mm256_loadu_si256(r_ptr.add(o) as *const __m256i);
            let rc = _mm256_loadu_si256(rc_ptr.add(o) as *const __m256i);
            let tg = _mm256_loadu_si256(tag_ptr.add(o) as *const __m256i);
            let sc = _mm256_loadu_si256(sc_ptr.add(o) as *const __m256i);
            let dq = _mm256_sub_epi32(v_cq, q);
            let dr = _mm256_sub_epi32(v_cr, r);
            let gap = _mm256_abs_epi32(_mm256_sub_epi32(dr, dq));
            let mut valid = _mm256_and_si256(_mm256_cmpeq_epi32(rc, v_crc), _mm256_cmpeq_epi32(tg, v_ctag));
            valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(q, v_cq), valid);
            valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dq, v_query_limit), valid);
            valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dr, v_lin), valid);
            valid = _mm256_and_si256(_mm256_cmpgt_epi32(dr, v_zero), valid);
            valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(gap, v_g), valid);
            let idx = _mm256_add_epi32(lane, _mm256_set1_epi32((b * 8) as i32));
            valid = _mm256_and_si256(_mm256_cmpgt_epi32(v_w, idx), valid);
            let v = _mm256_add_epi32(_mm256_sub_epi32(v_a, gap), sc);
            let ns = _mm256_blendv_epi8(v_min, v, valid);
            v_max = _mm256_max_epi32(v_max, ns);
            nsv[b] = ns;
        }
        let hi = _mm256_extracti128_si256(v_max, 1);
        let m4 = _mm_max_epi32(hi, _mm256_castsi256_si128(v_max));
        let m2 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0b01_00_11_10));
        let m1 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, 0b10_11_00_01));
        let m = _mm_cvtsi128_si32(m1);
        let mut best = 0i32;
        let mut best_prev_index = i;
        if m > 0 {
            let v_m = _mm256_set1_epi32(m);
            let mut b = blocks;
            while b > 0 {
                b -= 1;
                let mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(nsv[b], v_m))) as u32;
                if mask != 0 {
                    let lane_k = 31 - mask.leading_zeros();
                    best = m;
                    best_prev_index = lo + b * 8 + lane_k as usize;
                    break;
                }
            }
        }
        *s.sc.as_mut_ptr().add(i) = best;
        score_vec[i] = best as f64;
        last_score = best;
        pointer_vec[i] = best_prev_index;
    }
}

/// The same recurrence as the AVX2 kernel, with two 16-lane predecessor
/// vectors for the default band. The low five bits of each candidate hold
/// its rank in the window, so one signed max selects the score and the
/// newest predecessor in a tie. The caller checks the score fits 27 bits.
#[cfg(all(target_arch = "x86_64", feature = "avx512-chaining"))]
#[target_feature(enable = "avx512f")]
unsafe fn dp_chunk_avx512(
    anchors: &[Anchor],
    scratch: &mut DpScratch,
    past_chain_length: u32,
    band: usize,
    reward: i32,
    gap_limit: i32,
    ref_limit: i32,
    pointers: &mut [usize],
    scores: &mut [f64],
) {
    use std::arch::x86_64::*;

    let max_distance = past_chain_length.min(ref_limit as u32);
    let query_limit = _mm512_set1_epi32(max_distance as i32);
    let ref_limit_vec = _mm512_set1_epi32(ref_limit);
    let gap_limit_vec = _mm512_set1_epi32(gap_limit);
    let reward_vec = _mm512_set1_epi32(reward);
    let minimum = _mm512_set1_epi32(i32::MIN);
    let zero = _mm512_setzero_si512();
    let ranks = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut earlier_peak = 0;
    let mut last_score = 0;

    for i in 0..anchors.len() {
        let mut predecessor = i;
        let score;
        let gap = if i > 0 && last_score >= earlier_peak {
            adjacent_gap(&anchors[i - 1], &anchors[i], max_distance, ref_limit,
                         gap_limit.min(last_score - earlier_peak))
        } else {
            None
        };
        if let Some(gap) = gap {
            predecessor = i - 1;
            score = last_score + reward - gap;
        } else {
            let start = i.saturating_sub(band);
            let width = i - start;
            let blocks = width.div_ceil(16);
            let query = _mm512_set1_epi32(scratch.q[i]);
            let reference = _mm512_set1_epi32(scratch.r[i]);
            let contig = _mm512_set1_epi32(scratch.rc[i] as i32);
            let tag = _mm512_set1_epi32(scratch.tag[i] as i32);
            let mut best = minimum;

            for block in 0..blocks {
                let offset = start + block * 16;
                let lanes = ((1u32 << (i - offset).min(16)) - 1) as u16;
                let q = _mm512_maskz_loadu_epi32(lanes, scratch.q.as_ptr().add(offset).cast());
                let r = _mm512_maskz_loadu_epi32(lanes, scratch.r.as_ptr().add(offset).cast());
                let rc = _mm512_maskz_loadu_epi32(lanes, scratch.rc.as_ptr().add(offset).cast());
                let tags = _mm512_maskz_loadu_epi32(lanes, scratch.tag.as_ptr().add(offset).cast());
                let previous = _mm512_maskz_loadu_epi32(lanes, scratch.sc.as_ptr().add(offset).cast());
                let dq = _mm512_sub_epi32(query, q);
                let dr = _mm512_sub_epi32(reference, r);
                let gap = _mm512_abs_epi32(_mm512_sub_epi32(dr, dq));
                let valid = lanes
                    & _mm512_cmpeq_epi32_mask(rc, contig)
                    & _mm512_cmpeq_epi32_mask(tags, tag)
                    & _mm512_cmpgt_epi32_mask(dq, zero)
                    & _mm512_cmpgt_epi32_mask(dr, zero)
                    & _mm512_cmple_epi32_mask(dq, query_limit)
                    & _mm512_cmple_epi32_mask(dr, ref_limit_vec)
                    & _mm512_cmple_epi32_mask(gap, gap_limit_vec);
                let candidate = _mm512_add_epi32(_mm512_sub_epi32(reward_vec, gap), previous);
                let rank = _mm512_add_epi32(ranks, _mm512_set1_epi32((block * 16) as i32));
                let packed = _mm512_or_si512(_mm512_slli_epi32(candidate, 5), rank);
                best = _mm512_mask_max_epi32(best, valid, best, packed);
            }

            let packed = _mm512_reduce_max_epi32(best);
            score = (packed >> 5).max(0);
            if score > 0 {
                predecessor = start + (packed & 31) as usize;
            }
        }
        scratch.sc[i] = score;
        scores[i] = f64::from(score);
        pointers[i] = predecessor;
        earlier_peak = earlier_peak.max(last_score);
        last_score = score;
    }
}

/// Integer form of the chaining DP. Returns false
/// without touching anything when the chunk does not meet the conditions under which it is provably
/// identical, and the caller then runs the original loop.
///
/// Why it is the same computation:
/// - Candidates. The original scans j = i-1, i-2, ... skipping other-ref-contig anchors without
///   testing its break, and breaks at the first same-ref-contig j with
///   (q_i - q_j > past_chain_length || i - j > band). With one query contig and query_pos
///   non-decreasing in the chunk (checked), that predicate is monotone in j, so the anchors it
///   evaluates are exactly the same-ref-contig ones in [lo, i).
/// - Scores. score_anchors converts u32 positions to f64 and only adds, subtracts, takes abs and
///   compares, so with an integral anchor_score / max_gap_length (checked) every new_score is an
///   integer below 2^53 and i32 arithmetic gives the same numbers (positions < 2^31 and
///   anchor_score * chunk length < 2^30 are checked, so nothing that can be selected overflows).
/// - Selection. `new_score > best_score` scanning j downwards from best_score = 0 keeps the
///   maximum valid score if it is > 0, ties going to the first one seen, i.e. the largest j.
/// The selected predecessor and score are recorded for each anchor.
fn chain_dp_int(
    anchor_chunk: &[Anchor],
    map_params: &MapParams,
    past_chain_length: u32,
    pointer_vec: &mut [usize],
    score_vec: &mut [f64],
    s: &mut DpScratch,
) -> bool {
    let n = anchor_chunk.len();
    let a_f = map_params.anchor_score;
    let g_f = map_params.max_gap_length;
    let lin_f = D_MAX_LIN_LENGTH;
    if !(a_f.fract() == 0.0 && g_f.fract() == 0.0 && lin_f.fract() == 0.0
        && a_f.abs() < 1e6 && g_f >= 0.0 && g_f < 1e9 && lin_f >= 0.0 && lin_f < 1e9) {
        return false;
    }
    let score_bound = a_f.abs() as u64 * (n as u64 + 1);
    if score_bound >= (1u64 << 30) || past_chain_length >= (1u32 << 31) {
        return false;
    }
    if n == 0 {
        return true;
    }
    let qc0 = anchor_chunk[0].query_contig;
    let mut prev_q = 0u32;
    for a in anchor_chunk.iter() {
        if a.query_contig != qc0 || a.query_pos < prev_q || a.query_pos >= (1u32 << 31) || a.ref_pos >= (1u32 << 31) {
            return false;
        }
        prev_q = a.query_pos;
    }
    let a_int = a_f as i32;
    let g_int = g_f as i32;
    let lin_int = lin_f as i32;
    let band = map_params.index_chain_band;

    s.q.clear(); s.r.clear(); s.rc.clear(); s.tag.clear(); s.sc.clear();
    for a in anchor_chunk.iter() {
        s.q.push(a.query_pos as i32);
        // Orient reference positions once. Every valid predecessor has the
        // same strand, so each distance is now one subtraction.
        let ref_pos = a.ref_pos as i32;
        s.r.push(if a.reverse_match { -ref_pos } else { ref_pos });
        s.rc.push(a.ref_contig);
        s.tag.push(((a.ref_phase as u32) << 16) | ((a.query_phase as u32) << 8) | (a.reverse_match as u32));
    }
    s.sc.resize(n, 0);
    // 8 padding entries so an 8-wide load starting anywhere in [0, n) stays in bounds; their
    // values never matter, lanes at or past i are masked out by index.
    for _ in 0..8 {
        s.q.push(0); s.r.push(0); s.rc.push(u32::MAX); s.tag.push(u32::MAX); s.sc.push(0);
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512-chaining"))]
    if (16..=32).contains(&band)
        && a_int > 0
        && score_bound < (1 << 26)
        && g_int < (1 << 26)
        && std::is_x86_feature_detected!("avx512f")
    {
        // SAFETY: AVX-512F is available, the band fits two masked vectors,
        // and valid scores fit in a signed 27-bit field.
        unsafe {
            dp_chunk_avx512(anchor_chunk, s, past_chain_length, band, a_int, g_int, lin_int,
                            pointer_vec, score_vec);
        }
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if band <= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; scratch arrays padded by 8 past n.
            unsafe {
                dp_chunk_avx2(anchor_chunk, s, past_chain_length, band, a_int, g_int, lin_int,
                              pointer_vec, score_vec);
            }
            return true;
        }
    }

    s.ns.resize(n.min(band), i32::MIN);
    let mut lo_q = 0usize;
    let max_distance = past_chain_length.min(lin_int as u32);
    let mut earlier_peak = 0;
    let mut last_score = 0;
    for i in 0..n {
        if i > 0 && band > 0 && a_int > 0 && last_score >= earlier_peak {
            let gap_limit = g_int.min(last_score - earlier_peak);
            if let Some(gap) = adjacent_gap(&anchor_chunk[i - 1], &anchor_chunk[i], max_distance,
                                            lin_int, gap_limit) {
                earlier_peak = last_score;
                last_score += a_int - gap;
                s.sc[i] = last_score;
                score_vec[i] = last_score as f64;
                pointer_vec[i] = i - 1;
                continue;
            }
        }
        earlier_peak = earlier_peak.max(last_score);
        let cq = anchor_chunk[i].query_pos;
        while lo_q < i && cq - anchor_chunk[lo_q].query_pos > max_distance {
            lo_q += 1;
        }
        let lo = usize::max(lo_q, i.saturating_sub(band));
        let w = i - lo;
        let (cqi, cri, crc, ctag) = (s.q[i], s.r[i], s.rc[i], s.tag[i]);
        let qs = &s.q[lo..i];
        let rs = &s.r[lo..i];
        let rcs = &s.rc[lo..i];
        let tags = &s.tag[lo..i];
        let scs = &s.sc[lo..i];
        let ns = &mut s.ns[..w];
        for k in 0..w {
            let dq = cqi.wrapping_sub(qs[k]);
            let dr = cri.wrapping_sub(rs[k]);
            let gap = dr.wrapping_sub(dq).wrapping_abs();
            let valid = (rcs[k] == crc) & (tags[k] == ctag) & (qs[k] != cqi)
                & (dr <= lin_int) & (dr > 0) & (gap <= g_int);
            let v = a_int.wrapping_sub(gap).wrapping_add(scs[k]);
            ns[k] = if valid { v } else { i32::MIN };
        }
        // The original keeps the first strictly-better score scanning j downwards from 0, i.e. the
        // maximum if it is > 0, ties to the largest j: take the max, then the last index holding it.
        let m = ns.iter().copied().fold(i32::MIN, i32::max);
        let mut best = 0i32;
        let mut best_k = usize::MAX;
        if m > 0 {
            best = m;
            best_k = ns.iter().rposition(|&v| v == m).unwrap();
        }
        let best_prev_index = if best_k == usize::MAX { i } else { lo + best_k };
        s.sc[i] = best;
        score_vec[i] = best as f64;
        last_score = best;
        pointer_vec[i] = best_prev_index;
    }
    true
}

/// Recognize runs where every adjacent extension wins the full DP. In one
/// increasing-score run the runner-up is at most the previous score minus
/// its last increment. If the new gap penalty fits that increment, even a
/// zero-penalty jump from the runner-up cannot beat the adjacent link.
fn linear_intervals(
    anchors: &[Anchor], params: &MapParams, past: u32, chunk: usize,
    intervals: &mut Vec<ChainInterval>,
) -> bool {
    let reward = params.anchor_score;
    if anchors.is_empty() || params.index_chain_band == 0 || reward != 20.0 {
        return false;
    }
    let same_group = |a: &Anchor, b: &Anchor| {
        a.ref_contig == b.ref_contig && a.reverse_match == b.reverse_match
            && a.ref_phase == b.ref_phase && a.query_phase == b.query_phase
    };
    let mut start = 0;
    let mut score = 0.0;
    let mut increment = reward;
    for i in 1..=anchors.len() {
        if i < anchors.len() {
            let (prev, curr) = (&anchors[i - 1], &anchors[i]);
            let dq = curr.query_pos - prev.query_pos;
            if dq <= past {
                if same_group(curr, prev) {
                    let dr = if curr.reverse_match {
                        i64::from(prev.ref_pos) - i64::from(curr.ref_pos)
                    } else {
                        i64::from(curr.ref_pos) - i64::from(prev.ref_pos)
                    };
                    let gap = (dr - i64::from(dq)).abs() as f64;
                    if dq == 0 || f64::from(dq) > D_MAX_LIN_LENGTH || dr <= 0
                        || dr as f64 > D_MAX_LIN_LENGTH || gap > params.max_gap_length
                        || gap >= reward || gap > increment {
                        return false;
                    }
                    increment = reward - gap;
                    score += increment;
                    continue;
                }
                // A group can restart only after its earlier anchors leave
                // the candidate window. Otherwise use the full recurrence.
                let lo = i.saturating_sub(params.index_chain_band);
                if anchors[lo..i].iter().any(|a| same_group(curr, a)) {
                    return false;
                }
            }
        }
        if i - start >= params.min_anchors && score >= params.min_score {
            let (a, b) = (&anchors[start], &anchors[i - 1]);
            intervals.push(ChainInterval {
                interval_on_query: (a.query_pos, b.query_pos),
                interval_on_ref: (a.ref_pos.min(b.ref_pos), a.ref_pos.max(b.ref_pos)),
                ref_contig: a.ref_contig as usize, query_contig: a.query_contig as usize,
                score, num_anchors: i - start, chunk_id: chunk,
                reverse_chain: a.reverse_match, overlap: 0,
            });
        }
        start = i;
        score = 0.0;
        increment = reward;
    }
    true
}

fn chain_intervals<'a>(chunks: impl Iterator<Item = &'a [Anchor]>, map_params: &MapParams) -> Vec<ChainInterval> {
    let mut intervals = Vec::new();
    let past_chain_length = usize::min(map_params.fragment_length / 2, map_params.bp_chain_band) as u32;
    let mut dp_scratch = DpScratch::default();
    let mut pointers = Vec::new();
    let mut scores = Vec::new();
    let mut roots = Vec::new();
    let mut best_ends = Vec::new();

    for (chunk_id, anchors) in chunks.enumerate() {
        if anchors.len() < map_params.min_anchors {
            continue;
        }
        let before = intervals.len();
        if linear_intervals(anchors, map_params, past_chain_length, chunk_id, &mut intervals) {
            continue;
        }
        intervals.truncate(before);
        pointers.resize(anchors.len(), 0);
        scores.resize(anchors.len(), 0.0);
        if !chain_dp_int(anchors, map_params, past_chain_length, &mut pointers, &mut scores,
                         &mut dp_scratch) {
            chain_dp_float(anchors, map_params, past_chain_length, &mut pointers, &mut scores);
        }
        // Every predecessor has already been processed. Attaching a new anchor
        // to that tree never merges two existing trees.
        roots.clear();
        best_ends.clear();
        for (i, &prev) in pointers.iter().enumerate() {
            let root = if prev == i { i } else { roots[prev] };
            roots.push(root);
            best_ends.push(i);
            // The partition iterator visited the root first, then its members
            // newest first. Linked anchors have positive scores, roots score 0.
            if scores[i] >= scores[best_ends[root]] {
                best_ends[root] = i;
            }
        }
        for (root, &best) in best_ends.iter().enumerate() {
            if pointers[root] != root || scores[best] < map_params.min_score {
                continue;
            }
            let mut num_anchors = 1;
            let mut index = best;
            while index != root {
                index = pointers[index];
                num_anchors += 1;
            }
            if num_anchors >= map_params.min_anchors {
                let first = &anchors[root];
                let last = &anchors[best];
                intervals.push(ChainInterval {
                    interval_on_query: (first.query_pos, last.query_pos),
                    interval_on_ref: (first.ref_pos.min(last.ref_pos), first.ref_pos.max(last.ref_pos)),
                    ref_contig: first.ref_contig as usize,
                    query_contig: first.query_contig as usize,
                    score: scores[best],
                    num_anchors,
                    chunk_id,
                    reverse_chain: first.reverse_match,
                    overlap: 0,
                });
            }
        }
    }
    intervals
}

fn chain_dp_float(
    anchor_chunk: &[Anchor],
    map_params: &MapParams,
    past_chain_length: u32,
    pointer_vec: &mut [usize],
    score_vec: &mut [f64],
) {
    for i in 0..anchor_chunk.len() {
        let anchor_curr = &anchor_chunk[i];
        let mut best_score = 0.;
        let mut best_prev_index = i;
        for j in (0..i).rev() {
            let anchor_past = &anchor_chunk[j];
            if anchor_curr.ref_contig != anchor_past.ref_contig {
                continue;
            }
            if anchor_curr.query_pos - anchor_past.query_pos > past_chain_length
                || i - j > map_params.index_chain_band
            {
                break;
            }

            let anchor_score = score_anchors(anchor_curr, anchor_past, map_params);
            if anchor_score == f64::MIN {
                continue;
            }
            let new_score = anchor_score + score_vec[j];
            if new_score > best_score {
                best_score = new_score;
                best_prev_index = j;
            }
        }
        score_vec[i] = best_score;
        pointer_vec[i] = best_prev_index;
    }
}

#[cfg(test)]
mod chain_tests {
    use super::*;

    #[test]
    fn fragment_ranges_keep_long_gaps_and_contig_transitions() {
        let anchors = [(0, 10), (0, 20), (0, 100), (0, 100), (0, 101), (1, 4)]
            .iter().map(|&(ctg, pos)| Anchor::new(&(pos, ctg), &(pos, ctg), 0, 0, false)).collect();
        let coordinates = vec![Cow::Owned(vec![2, 10, 20, 100, 100, 101]), Cow::Owned(vec![1, 4, 25])];
        let fragments = Fragments::new(anchors, coordinates, 10);
        let spans: Vec<_> = fragments.chunks.iter().map(|f| f.anchors.clone()).collect();
        assert_eq!(spans, [0..2, 2..3, 3..4, 4..5, 5..6]);
        assert_eq!(fragments.seeds(0), [2, 10, 20]);
        assert!(fragments.seeds(1).is_empty());
        assert!(fragments.seeds(2).is_empty());
        assert!(fragments.seeds(3).is_empty());
        assert_eq!(fragments.seeds(4), [1, 4]);
    }

    #[test]
    fn counts_closed_ranges_and_duplicate_seeds_once() {
        let seeds = [0, 2, 2, 3, 5, 7, 8, 9, 11, u32::MAX];
        let mut ranges = [(7, 8), (2, 3), (3, 5), (3, 3), (u32::MAX, u32::MAX)];
        assert_eq!(covered_seed_count(&seeds, &mut ranges), 7);
        assert_eq!(covered_seed_count(&seeds, &mut []), 0);
    }

    #[test]
    fn exact_extension_matches_full_window_scores_and_predecessors() {
        let mut anchors = Vec::new();
        for i in 0..80 {
            let q = i * 100;
            let reverse = i >= 40;
            let r = if reverse { 12000 - q } else { q + 500 };
            anchors.push(Anchor::new(&(r, 0), &(q, 0), 0, 0, reverse));
            if i % 13 == 6 {
                // A repeat at the same query position introduces competing paths.
                anchors.push(Anchor::new(&(r + 7, 0), &(q, 0), 0, 0, reverse));
            }
        }
        for band in [0, 1, 15, 16, 17, 20, 31, 32, 64] {
            let params = MapParams {
                index_chain_band: band, anchor_score: 20.0, max_gap_length: 300.0,
                ..Default::default()
            };
            for past in [2500, 8000] {
                let mut expected = (vec![0; anchors.len()], vec![0.; anchors.len()]);
                let mut actual = expected.clone();
                chain_dp_float(&anchors, &params, past, &mut expected.0, &mut expected.1);
                assert!(chain_dp_int(&anchors, &params, past, &mut actual.0, &mut actual.1,
                                     &mut DpScratch::default()));
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn predecessor_ties_across_vector_blocks_select_the_latest_anchor() {
        let mut anchors = vec![Anchor::new(&(0, 0), &(0, 0), 0, 0, false); 20];
        anchors.push(Anchor::new(&(101, 0), &(100, 0), 0, 0, false));
        let params = MapParams {
            index_chain_band: 20,
            anchor_score: 20.0,
            max_gap_length: 300.0,
            ..Default::default()
        };
        let mut pointers = vec![0; anchors.len()];
        let mut scores = vec![0.0; anchors.len()];
        assert!(chain_dp_int(&anchors, &params, 2500, &mut pointers, &mut scores,
                             &mut DpScratch::default()));
        assert_eq!(pointers[20], 19);
        assert_eq!(scores[20], 19.0);
    }

    #[test]
    fn gapped_adjacent_extension_keeps_the_newest_tied_predecessor() {
        let anchors: Vec<_> = [0, 100, 210, 300].into_iter().enumerate()
            .map(|(i, r)| Anchor::new(&(r, 0), &((i as u32) * 100, 0), 0, 0, false))
            .collect();
        let params = MapParams {
            index_chain_band: 20,
            anchor_score: 20.0,
            max_gap_length: 300.0,
            ..Default::default()
        };
        let mut pointers = [0; 4];
        let mut scores = [0.0; 4];
        assert!(chain_dp_int(&anchors, &params, 2500, &mut pointers, &mut scores,
                             &mut DpScratch::default()));
        assert_eq!(pointers, [0, 0, 1, 2]);
        assert_eq!(scores, [0.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn preserves_chain_order_and_selects_newest_tied_endpoint() {
        // Interleave forward and reverse chains. Both forward endpoints
        // extend the same predecessor with a one-base gap penalty.
        let anchors: Vec<_> = [
            (0, 100, 0), (0, 900, 1), (100, 200, 0), (100, 800, 1),
            (200, 299, 0), (200, 301, 0), (200, 700, 1),
        ].iter().map(|&(q, r, contig)| {
            Anchor::new(&(r, contig), &(q, 0), 0, 0, contig == 1)
        }).collect();
        let chunks = AnchorChunks { chunks: vec![vec![], anchors], ..Default::default() };
        for (band, reward) in [(20, 20.0), (64, 20.0), (20, 20.5)] {
            let params = MapParams {
                index_chain_band: band, anchor_score: reward, min_anchors: 3,
                fragment_length: 20000, bp_chain_band: 2500, max_gap_length: 300.0,
                ..Default::default()
            };
            let chains = chain_intervals(chunks.chunks.iter().map(Vec::as_slice), &params);
            assert_eq!(chains.len(), 2);
            assert_eq!(chains[0].interval_on_ref, (100, 301));
            assert_eq!(chains[0].score, 2.0 * reward - 1.0);
            assert_eq!(chains[1].interval_on_ref, (700, 900));
            assert_eq!(chains[1].score, 2.0 * reward);
            for chain in chains {
                assert_eq!(chain.chunk_id, 1);
                assert_eq!(chain.num_anchors, 3);
            }
        }
    }

    #[test]
    fn accepts_disjoint_reverse_chains_and_checks_overlapping_ones_by_score() {
        let first = ChainInterval {
            interval_on_query: (0, 100),
            interval_on_ref: (100, 200),
            score: 20.0,
            reverse_chain: true,
            ..Default::default()
        };
        let mut second = ChainInterval {
            interval_on_query: (200, 300),
            interval_on_ref: (0, 100),
            score: 40.0,
            chunk_id: 1,
            reverse_chain: true,
            ..Default::default()
        };
        let accepted = get_nonoverlapping_chains(&mut [first.clone(), second.clone()], 2);
        assert_eq!(accepted[0].as_slice(), std::slice::from_ref(&first));
        assert_eq!(accepted[1].as_slice(), std::slice::from_ref(&second));

        second.interval_on_ref = (80, 180);
        let accepted = get_nonoverlapping_chains(&mut [first, second.clone()], 2);
        assert!(accepted[0].is_empty());
        assert_eq!(accepted[1].as_slice(), std::slice::from_ref(&second));
    }
}

fn get_nonoverlapping_chains(
    intervals: &mut [ChainInterval],
    num_chunks: usize,
) -> Vec<SmallVec<[ChainInterval; 1]>> {
    let mut accepted = vec![SmallVec::<[ChainInterval; 1]>::new(); num_chunks];
    // The intervals arrive in chunk order. With one per chunk and disjoint,
    // monotone ranges on a single reference contig, every interval is accepted
    // regardless of score. Chunks already partition the query coordinates.
    if let Some(first) = intervals.first() {
        let reverse = first.reverse_chain;
        let disjoint = intervals.windows(2).all(|pair| {
            let (a, b) = (&pair[0], &pair[1]);
            a.chunk_id < b.chunk_id
                && a.ref_contig == b.ref_contig
                && if reverse {
                    b.interval_on_ref.1 <= a.interval_on_ref.0
                } else {
                    a.interval_on_ref.1 <= b.interval_on_ref.0
                }
        });
        if disjoint {
            for interval in intervals {
                accepted[interval.chunk_id].push(interval.clone());
            }
            trace!("Bases rescued by small overlapping orthologous threshold: 0");
            return accepted;
        }
    }

    intervals.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let mut reference_trees = FxHashMap::default();
    let mut bases_added = 0u64;
    for interval in intervals.iter() {
        let (qs, qe) = interval.interval_on_query;
        let (rs, re) = interval.interval_on_ref;
        let tree = reference_trees.entry(interval.ref_contig).or_insert_with(IntervalTree::new);
        let ref_overlap: u32 = tree.find(rs..re).map(|entry| {
            let &(start, end): &(u32, u32) = entry.data();
            (re - start).min(end - rs)
        }).sum();
        // Chunks partition sorted anchors. The largest query coordinate in an
        // earlier chunk on this contig is at most this chunk's smallest. Only
        // intervals accepted in this chunk can overlap a half-open query range.
        let group = &mut accepted[interval.chunk_id];
        let query_overlap: u32 = group.iter().map(|prior| {
            let (start, end) = prior.interval_on_query;
            if qs < qe && start < end && qs < end && start < qe {
                (qe - start).min(end - qs)
            } else {
                0
            }
        }).sum();
        let fits = |overlap: u32, length: u32| {
            overlap == 0 || (overlap as f32) < length as f32 * OVERLAP_ORTHOLOGOUS_FRACTION
        };
        let ref_ok = fits(ref_overlap, re - rs);
        let query_ok = fits(query_overlap, qe - qs);
        if ref_ok && ref_overlap > 0 { bases_added += u64::from(qe - qs); }
        if query_ok && query_overlap > 0 { bases_added += u64::from(qe - qs); }
        if ref_ok && query_ok {
            tree.insert(rs..re, (rs, re));
            group.push(interval.clone());
        }
    }
    trace!("Bases rescued by small overlapping orthologous threshold: {}", bases_added);
    accepted
}
