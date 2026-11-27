use crate::params::*;
use gbdt::gradient_boost::GBDT;
use crate::types::*;
use bio::data_structures::interval_tree::IntervalTree;
use crate::regression;

use fxhash::FxHashMap;
use log::*;

extern crate interval;
use gcollections::ops::set::*;
use interval::interval_set::*;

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
        return 0.;
    }
    let count = estimates.len() as f64;
    let mean = estimates.iter().map(|estimate| estimate.0).sum::<f64>() / count;
    let variance = estimates.iter().map(|estimate| {
        let diff = mean - estimate.0;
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
        let sum = (0..num_samp).map(|_| {
            mult_ani_ests[fastrand::usize(..mult_ani_ests.len())]
        }).sum::<f64>();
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
    chain_seeds_impl(ref_sketch, query_sketch, None, map_params, true)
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
    chain_seeds_impl(ref_sketch, query_sketch, Some((ref_flat, query_flat)), map_params, true)
}

pub(crate) fn chain_seeds_impl(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: Option<(&FlatSeeds, &FlatSeeds)>,
    map_params: MapParams,
    include_names: bool,
) -> AniEstResult {
    let (anchors, query_positions, switched) = get_anchors(ref_sketch, query_sketch, flats, &map_params);
    let anchor_chunks = chunk_anchors(&anchors, &query_positions, map_params.fragment_length);
    let good_intervals = chain_anchors_ani(&anchor_chunks, &map_params);
    let good_interval_chunks =
        get_nonoverlapping_chains(good_intervals, anchor_chunks.len());
    let mut ani = calculate_ani(
        &good_interval_chunks,
        ref_sketch,
        query_sketch,
        &anchor_chunks,
        &map_params,
        switched,
        include_names,
    );
    if let Some(model) = map_params.model{
        regression::predict_from_ani_res(&mut ani, model);
    }
    ani
}

fn calculate_ani(
    int_chunks: &Vec<Vec<ChainInterval>>,
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    anchor_chunks: &[AnchorChunk],
    map_params: &MapParams,
    switched: bool,
    include_names: bool,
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
    let mut avg_chain_int_len = 0;
    let mut num_chains = 0;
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
            }
            if int.interval_on_query.1 > total_range_query.1 {
                total_range_query.1 = int.interval_on_query.1;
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

        let seeds = anchor_chunks[i].seeds;
        let mut anchors_in_chunk_considered = seeds.len();
        if !map_params.amino_acid
            && total_bases_contained_query > c * 4
            && total_range_query.1 - total_range_query.0 < (CHUNK_SIZE_DNA * 9 / 10) as GnPosition
        {
            // Both chunk builders emit sorted seed positions. Count both endpoints,
            // including repeated positions at a boundary.
            let count_in_range = |start, stop| {
                seeds.partition_point(|&p| p <= stop) - seeds.partition_point(|&p| p < start)
            };
            let upper_lower_seeds = count_in_range(total_range_query.0, total_range_query.1);
            if seeds.len() as f64 > 1.05 * upper_lower_seeds as f64 {
                let padded_range = |int: &ChainInterval| {
                    (
                        (int.interval_on_query.0 as i32 - c as i32).max(0) as u32,
                        int.interval_on_query.1 + c,
                    )
                };
                let num_seeds_in_intervals = if intervals.len() == 1 {
                    let (start, stop) = padded_range(&intervals[0]);
                    count_in_range(start, stop)
                } else {
                    let mut all_intervals = vec![].to_interval_set();
                    for int in intervals {
                        all_intervals = all_intervals.union(&vec![padded_range(int)].to_interval_set());
                    }
                    seeds.iter().filter(|p| all_intervals.contains(*p)).count()
                };
                let putative_ani =
                    f64::powf(total_anchors as f64 / num_seeds_in_intervals as f64, 1. / k as f64);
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

    let mut sorted_contigs_q = query_sketch.contig_lengths.clone();
    let mut sorted_contigs_r = ref_sketch.contig_lengths.clone();
    sorted_contigs_q.sort();
    sorted_contigs_r.sort();
    let qs_lens = sorted_contigs_q.len();
    let rs_lens = sorted_contigs_r.len();
    let contig_quants_q = [sorted_contigs_q[qs_lens * 10 / 100 ], sorted_contigs_q[qs_lens* 50 / 100], sorted_contigs_q[qs_lens * 90 / 100]];
    let contig_quants_r = [sorted_contigs_r[rs_lens * 10 / 100 ], sorted_contigs_r[rs_lens* 50 / 100], sorted_contigs_r[rs_lens * 90 / 100]];
//    let mean_contig_len_q = query_sketch.contig_lengths.iter().map(|x| *x as f64).sum::<f64>()
//        /(query_sketch.contig_lengths.len() as f64);
//    let mean_contig_len_r = ref_sketch.contig_lengths.iter().map(|x| *x as f64).sum::<f64>()
//        /(ref_sketch.contig_lengths.len() as f64);

    let name = |value: &String| if include_names { value.clone() } else { String::new() };
    AniEstResult {
        ani: final_ani as f32,
        align_fraction_query: covered_query as f32,
        align_fraction_ref: covered_ref as f32,
        ref_file: name(&ref_sketch.file_name),
        query_file: name(&query_sketch.file_name),
        query_contig: name(&query_sketch.contigs[0]),
        ref_contig: name(&ref_sketch.contigs[0]),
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
        kmers.sort_unstable();
        let mut offsets = Vec::with_capacity(kmers.len() + 1);
        let mut positions = Vec::with_capacity(map.values().map(|v| v.len()).sum());
        offsets.push(0u32);
        for kmer in kmers.iter() {
            positions.extend(map[kmer].iter().cloned());
            offsets.push(positions.len() as u32);
        }
        let mut pos_order: Vec<u32> = (0..positions.len() as u32).collect();
        pos_order.sort_unstable_by_key(|&e| (positions[e as usize].contig_index, positions[e as usize].pos, e));
        let po_positions: Vec<SeedPosition> = pos_order.iter().map(|&e| positions[e as usize].clone()).collect();
        let mut rank_of_entry = vec![0u32; positions.len()];
        for (t, &e) in pos_order.iter().enumerate() {
            rank_of_entry[e as usize] = t as u32;
        }
        FlatSeeds { kmers, offsets, positions, po_positions, rank_of_entry }
    }

    pub(crate) fn take_from_sketch(sketch: &mut Sketch) -> Self {
        let flat = Self::from_sketch(sketch);
        sketch.kmer_seeds_k = None;
        flat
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


struct AnchorChunk<'a> {
    anchors: &'a [Anchor],
    seeds: &'a [GnPosition],
}

fn chunk_anchors<'a>(
    anchors: &'a [Anchor],
    query_positions: &'a [Vec<GnPosition>],
    fragment_length: usize,
) -> Vec<AnchorChunk<'a>> {
    let mut chunks = Vec::new();
    let Some(first) = anchors.first() else { return chunks };
    let fragment_length = fragment_length as u32;
    let mut contig = first.query_contig;
    let mut end = first.query_pos + fragment_length;
    let mut anchor_start = 0;
    let mut remaining = query_positions[contig as usize].as_slice();
    for (index, anchor) in anchors.iter().enumerate() {
        if anchor.query_contig != contig || anchor.query_pos > end {
            let count = remaining.partition_point(|&pos| pos <= end);
            chunks.push(AnchorChunk {
                anchors: &anchors[anchor_start..index],
                seeds: &remaining[..count],
            });
            anchor_start = index;
            if anchor.query_contig != contig {
                contig = anchor.query_contig;
                remaining = &query_positions[contig as usize];
                end = anchor.query_pos + fragment_length;
            } else {
                remaining = &remaining[count..];
                // Advance once per boundary, even when the gap spans several fragments.
                end += fragment_length;
            }
        }
    }
    let last_pos = anchors.last().unwrap().query_pos;
    let count = remaining.partition_point(|&pos| pos <= last_pos);
    chunks.push(AnchorChunk {
        anchors: &anchors[anchor_start..],
        seeds: &remaining[..count],
    });
    chunks
}

fn get_anchors(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: Option<(&FlatSeeds, &FlatSeeds)>,
    map_params: &MapParams,
) -> (Vec<Anchor>, Vec<Vec<GnPosition>>, bool) {
    let k = map_params.k;
    let mut query_positions_all;
    let switched;
    if ref_sketch.contig_lengths.is_empty() || query_sketch.contig_lengths.is_empty(){
        return (Vec::new(), Vec::new(), true);
    }
    let mean_ctg_len_q = query_sketch.contig_lengths.iter().map(|&len| len as f64).sum::<f64>()
        / query_sketch.contig_lengths.len() as f64;
    let mean_ctg_len_r = ref_sketch.contig_lengths.iter().map(|&len| len as f64).sum::<f64>()
        / ref_sketch.contig_lengths.len() as f64;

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
        query_positions_all = vec![vec![]; ref_sketch.contigs.len()];
    } else {
        switched = false;
        query_positions_all = vec![vec![]; query_sketch.contigs.len()];
    }
    let mut anchors = vec![];
    let mut query_kmers_with_hits = 0;
    let mut presorted = false;
    let n_kmers_ref;
    let n_kmers_query;
    if let Some((ref_flat, query_flat)) = flats {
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
        const PF: usize = 16;
        let mut contig_start = 0;
        while contig_start < fq.po_positions.len() {
            let contig = fq.po_positions[contig_start].contig_index;
            let remaining = &fq.po_positions[contig_start..];
            let count = remaining.partition_point(|p| p.contig_index == contig);
            let positions = &mut query_positions_all[contig as usize];
            positions.reserve(count);
            for (offset, qpos) in remaining[..count].iter().enumerate() {
                let t = contig_start + offset;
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
                positions.push(qpos.pos);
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
            contig_start += count;
        }
        if anchors.len() - group_start > 1 {
            anchors[group_start..].sort_unstable();
        }
        presorted = true;
    } else {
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
        return (Vec::new(), Vec::new(), true);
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
    (anchors, query_positions_all, switched)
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

/// Integer, branch-free form of the chaining DP of chain_anchors_ani (MetaRef patch). Returns false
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
/// The union-find calls are made in the same order with the same arguments.

/// AVX2 form of the candidate loop in chain_dp_int: the same wrapping i32 arithmetic and the same
/// validity conditions, eight candidates per instruction, then the same selection (maximum if > 0,
/// ties to the largest index). Returns (best, k of the chosen candidate or usize::MAX).
/// Slices start at `lo` and must hold at least w + 8 entries (padding). (MetaRef patch.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dp_window_avx2(cqi: i32, cri: i32, crc: u32, ctag: u32, sign: i32, qs: &[i32], rs: &[i32], rcs: &[u32],
                         tags: &[u32], scs: &[i32], w: usize, a_int: i32, g_int: i32, lin_int: i32) -> (i32, usize) {
    use std::arch::x86_64::*;
    let v_cq = _mm256_set1_epi32(cqi);
    let v_cr = _mm256_set1_epi32(cri);
    let v_crc = _mm256_set1_epi32(crc as i32);
    let v_ctag = _mm256_set1_epi32(ctag as i32);
    let v_sign = _mm256_set1_epi32(sign);
    let v_a = _mm256_set1_epi32(a_int);
    let v_g = _mm256_set1_epi32(g_int);
    let v_lin = _mm256_set1_epi32(lin_int);
    let v_zero = _mm256_setzero_si256();
    let v_ones = _mm256_set1_epi32(-1);
    let v_min = _mm256_set1_epi32(i32::MIN);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let v_w = _mm256_set1_epi32(w as i32);
    let mut out = [i32::MIN; 32];
    let blocks = (w + 7) / 8;
    let mut v_max = v_min;
    for b in 0..blocks {
        let o = b * 8;
        let q = _mm256_loadu_si256(qs.as_ptr().add(o) as *const __m256i);
        let r = _mm256_loadu_si256(rs.as_ptr().add(o) as *const __m256i);
        let rc = _mm256_loadu_si256(rcs.as_ptr().add(o) as *const __m256i);
        let tg = _mm256_loadu_si256(tags.as_ptr().add(o) as *const __m256i);
        let sc = _mm256_loadu_si256(scs.as_ptr().add(o) as *const __m256i);
        let dq = _mm256_sub_epi32(v_cq, q);
        let dr = _mm256_mullo_epi32(v_sign, _mm256_sub_epi32(v_cr, r));
        let gap = _mm256_abs_epi32(_mm256_sub_epi32(dr, dq));
        let mut valid = _mm256_and_si256(_mm256_cmpeq_epi32(rc, v_crc), _mm256_cmpeq_epi32(tg, v_ctag));
        valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(r, v_cr), valid);
        valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(q, v_cq), valid);
        valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dq, v_lin), valid);
        valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dr, v_lin), valid);
        valid = _mm256_and_si256(_mm256_cmpgt_epi32(dr, v_zero), valid);
        valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(gap, v_g), valid);
        // only k < w are candidates
        let idx = _mm256_add_epi32(lane, _mm256_set1_epi32(o as i32));
        valid = _mm256_and_si256(_mm256_cmpgt_epi32(v_w, idx), valid);
        let v = _mm256_add_epi32(_mm256_sub_epi32(v_a, gap), sc);
        let ns = _mm256_blendv_epi8(v_min, v, valid);
        let _ = v_ones;
        v_max = _mm256_max_epi32(v_max, ns);
        _mm256_storeu_si256(out.as_mut_ptr().add(o) as *mut __m256i, ns);
    }
    // horizontal max
    let hi = _mm256_extracti128_si256(v_max, 1);
    let lo4 = _mm256_castsi256_si128(v_max);
    let m4 = _mm_max_epi32(hi, lo4);
    let m2 = _mm_max_epi32(m4, _mm_shuffle_epi32(m4, 0b01_00_11_10));
    let m1 = _mm_max_epi32(m2, _mm_shuffle_epi32(m2, 0b10_11_00_01));
    let m = _mm_cvtsi128_si32(m1);
    if m > 0 {
        let mut k = w;
        while k > 0 {
            k -= 1;
            if out[k] == m {
                return (m, k);
            }
        }
    }
    (0, usize::MAX)
}


/// The per-anchor loop of chain_dp_int for a whole chunk, compiled with AVX2 so the 8-wide
/// candidate window is inlined. Same arithmetic and selection as the scalar loop (see there and
/// dp_window_avx2); the winning index is found with a compare/movemask on the stored score vectors
/// (highest lane holding the maximum = largest j). (MetaRef patch.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dp_chunk_avx2(anchor_chunk: &[Anchor], s: &mut DpScratch, past_chain_length: u32, band: usize, a_int: i32,
                        g_int: i32, lin_int: i32, pointer_vec: &mut Vec<usize>, score_vec: &mut Vec<f64>) {
    use std::arch::x86_64::*;
    let n = anchor_chunk.len();
    let v_a = _mm256_set1_epi32(a_int);
    let v_g = _mm256_set1_epi32(g_int);
    let v_lin = _mm256_set1_epi32(lin_int);
    let v_zero = _mm256_setzero_si256();
    let v_min = _mm256_set1_epi32(i32::MIN);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let q_ptr = s.q.as_ptr();
    let r_ptr = s.r.as_ptr();
    let rc_ptr = s.rc.as_ptr();
    let tag_ptr = s.tag.as_ptr();
    // past_chain_length as a lane condition: with one query contig sorted by query_pos, the original
    // window [lo, i) is exactly the j in [i - band, i) with q_i - q_j <= past_chain_length (monotone).
    let v_pcl = _mm256_set1_epi32(past_chain_length as i32);
    let mut nsv: [__m256i; 4] = [v_min; 4];
    let mut max_score_so_far = 0;
    let max_step = past_chain_length.min(lin_int as u32);
    for i in 0..n {
        // A valid zero-gap step earns the maximum possible increment. If the
        // immediately preceding anchor also has the maximum prior score, it
        // wins every tie because the original scan visits it first.
        if i > 0 && band > 0 && a_int > 0 && s.sc[i - 1] == max_score_so_far {
            let dq = s.q[i] - s.q[i - 1];
            let dr = s.r[i] - s.r[i - 1];
            let directed_dr = if anchor_chunk[i].reverse_match { -dr } else { dr };
            if dq > 0 && dq as u32 <= max_step && dq == directed_dr
                && s.rc[i] == s.rc[i - 1] && s.tag[i] == s.tag[i - 1]
            {
                max_score_so_far += a_int;
                s.sc[i] = max_score_so_far;
                score_vec[i] = max_score_so_far as f64;
                pointer_vec[i] = i - 1;
                continue;
            }
        }
        let lo = i.saturating_sub(band);
        let w = i - lo;
        let v_cq = _mm256_set1_epi32(*q_ptr.add(i));
        let v_cr = _mm256_set1_epi32(*r_ptr.add(i));
        let v_crc = _mm256_set1_epi32(*rc_ptr.add(i) as i32);
        let v_ctag = _mm256_set1_epi32(*tag_ptr.add(i) as i32);
        let v_sign = _mm256_set1_epi32(if anchor_chunk[i].reverse_match { -1 } else { 1 });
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
            let dr = _mm256_mullo_epi32(v_sign, _mm256_sub_epi32(v_cr, r));
            let gap = _mm256_abs_epi32(_mm256_sub_epi32(dr, dq));
            let mut valid = _mm256_and_si256(_mm256_cmpeq_epi32(rc, v_crc), _mm256_cmpeq_epi32(tg, v_ctag));
            valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(r, v_cr), valid);
            valid = _mm256_andnot_si256(_mm256_cmpeq_epi32(q, v_cq), valid);
            valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dq, v_lin), valid);
            valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(dq, v_pcl), valid);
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
        max_score_so_far = max_score_so_far.max(best);
        *s.sc.as_mut_ptr().add(i) = best;
        score_vec[i] = best as f64;
        pointer_vec[i] = best_prev_index;
    }
}

fn chain_dp_int(
    anchor_chunk: &[Anchor],
    map_params: &MapParams,
    past_chain_length: u32,
    pointer_vec: &mut Vec<usize>,
    score_vec: &mut Vec<f64>,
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
    if (a_f.abs() as u64) * (n as u64 + 1) >= (1u64 << 30) || past_chain_length >= (1u32 << 31) {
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
        s.r.push(a.ref_pos as i32);
        s.rc.push(a.ref_contig);
        s.tag.push(((a.ref_phase as u32) << 16) | ((a.query_phase as u32) << 8) | (a.reverse_match as u32));
    }
    s.sc.resize(n, 0);
    // 8 padding entries so an 8-wide load starting anywhere in [0, n) stays in bounds; their
    // values never matter, lanes at or past i are masked out by index.
    for _ in 0..8 {
        s.q.push(0); s.r.push(0); s.rc.push(u32::MAX); s.tag.push(u32::MAX); s.sc.push(0);
    }
    if s.ns.len() < band + 1 {
        s.ns.resize(band + 1, i32::MIN);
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
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = false;

    let mut lo_q = 0usize;
    for i in 0..n {
        let cq = anchor_chunk[i].query_pos;
        while lo_q < i && cq - anchor_chunk[lo_q].query_pos > past_chain_length {
            lo_q += 1;
        }
        let lo = usize::max(lo_q, i.saturating_sub(band));
        let w = i - lo;
        let (cqi, cri, crc, ctag) = (s.q[i], s.r[i], s.rc[i], s.tag[i]);
        let sign: i32 = if anchor_chunk[i].reverse_match { -1 } else { 1 };
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx2 {
                // SAFETY: AVX2 availability checked at runtime; the arrays carry 8 padding entries
                // past n, so the 8-wide loads from lo never read out of bounds.
                let (best, best_k) = unsafe {
                    dp_window_avx2(cqi, cri, crc, ctag, sign, &s.q[lo..], &s.r[lo..], &s.rc[lo..], &s.tag[lo..],
                                   &s.sc[lo..], w, a_int, g_int, lin_int)
                };
                let best_prev_index = if best_k == usize::MAX { i } else { lo + best_k };
                s.sc[i] = best;
                score_vec[i] = best as f64;
                pointer_vec[i] = best_prev_index;
                continue;
            }
        }
        let qs = &s.q[lo..i];
        let rs = &s.r[lo..i];
        let rcs = &s.rc[lo..i];
        let tags = &s.tag[lo..i];
        let scs = &s.sc[lo..i];
        let ns = &mut s.ns[..w];
        for k in 0..w {
            let dq = cqi.wrapping_sub(qs[k]);
            let dr = sign.wrapping_mul(cri.wrapping_sub(rs[k]));
            let gap = dr.wrapping_sub(dq).wrapping_abs();
            let valid = (rcs[k] == crc) & (tags[k] == ctag) & (rs[k] != cri) & (qs[k] != cqi)
                & (dq <= lin_int) & (dr <= lin_int) & (dr > 0) & (gap <= g_int);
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
        pointer_vec[i] = best_prev_index;
    }
    true
}

#[cfg(test)]
#[test]
fn integer_chaining_matches_scalar_predecessors() {
    // Duplicate positions permit tied predecessors. The long jump, phase and
    // contig changes interrupt runs of exact steps in both orientations.
    let positions = [
        (0, 3), (10, 13), (10, 13), (20, 23), (25, 27), (35, 37),
        (45, 47), (55, 57), (65, 67), (75, 77), (85, 87), (195, 197),
        (205, 207), (215, 217), (225, 227), (235, 237), (245, 247),
    ];
    for reverse_match in [false, true] {
        let anchors: Vec<_> = positions.iter().enumerate().map(|(i, &(q, r))| Anchor {
            query_pos: q,
            ref_pos: if reverse_match { 300 - r } else { r },
            reverse_match,
            ref_contig: u32::from(i == 6),
            query_phase: u8::from(i == 14),
            ..Anchor::default()
        }).collect();
        for band in [0, 1, 8, 16, 32] {
            let params = MapParams {
                index_chain_band: band,
                anchor_score: 10.,
                max_gap_length: 5.,
                ..MapParams::default()
            };
            let make_result = || ChainScores {
                pointer_vec: vec![0; anchors.len()],
                score_vec: vec![0.; anchors.len()],

            };
            let mut expected = make_result();
            chain_dp_scalar(&anchors, &params, 100, &mut expected);

            let mut actual = make_result();
            assert!(chain_dp_int(
                &anchors, &params, 100, &mut actual.pointer_vec, &mut actual.score_vec,
                &mut DpScratch::default(),
            ));
            assert_eq!(actual.pointer_vec, expected.pointer_vec);
            assert_eq!(actual.score_vec, expected.score_vec);
        }
    }
}

#[derive(Default)]
struct ChainScores {
    pointer_vec: Vec<usize>,
    score_vec: Vec<f64>,
}

fn chain_anchors_ani(anchor_chunks: &[AnchorChunk], map_params: &MapParams) -> Vec<ChainInterval> {
    let mut intervals = Vec::new();
    let past_chain_length = usize::min(map_params.fragment_length / 2, map_params.bp_chain_band) as u32;
    let mut dp_scratch = DpScratch::default();
    let mut result = ChainScores::default();
    let mut best_descendant = Vec::new();
    for (chunk_id, chunk) in anchor_chunks.iter().enumerate() {
        let anchors = chunk.anchors;
        // Both DP implementations write every score and predecessor in index order.
        result.pointer_vec.resize(anchors.len(), 0);
        result.score_vec.resize(anchors.len(), 0.);
        if !chain_dp_int(
            anchors,
            map_params,
            past_chain_length,
            &mut result.pointer_vec,
            &mut result.score_vec,
            &mut dp_scratch,
        ) {
            chain_dp_scalar(anchors, map_params, past_chain_length, &mut result);
        }
        get_chain_intervals(&mut intervals, &result, anchors, map_params, chunk_id, &mut best_descendant);
    }
    intervals
}

fn chain_dp_scalar(
    anchor_chunk: &[Anchor],
    map_params: &MapParams,
    past_chain_length: u32,
    result: &mut ChainScores,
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
            let new_score = anchor_score + result.score_vec[j];
            if new_score > best_score {
                best_score = new_score;
                best_prev_index = j;
            }
        }
        result.score_vec[i] = best_score;
        result.pointer_vec[i] = best_prev_index;
    }
}

//fn chain_anchors_global(anchors: &Vec<Anchor>) -> ChainingResult {
//    let mut pointer_vec = vec![0; anchors.len()];
//    let mut score_vec = vec![0.; anchors.len()];
//    let mut chain_part = partition_vec![];
//    for i in 0..anchors.len() {
//        chain_part.push(i);
//        let anchor_curr = &anchors[i];
//        let mut best_score = 0.;
//        let mut best_prev_index = i;
//        for j in (0..i).rev() {
//            let anchor_past = &anchors[j];
//            if anchor_curr.query_contig != anchor_past.query_contig {
//                break;
//            }
//            if anchor_curr.query_pos - anchor_past.query_pos > u32::min(FRAGMENT_LENGTH as u32, 2000) {
//                break;
//            }
//            let new_score = score_anchors(anchor_curr, anchor_past) + score_vec[j];
//            if new_score == f64::MIN {
//                continue;
//            }
//            if new_score > best_score {
//                best_score = new_score;
//                best_prev_index = j;
//            }
//        }
//        score_vec[i] = best_score;
//        pointer_vec[i] = best_prev_index;
//        if best_prev_index != i {
//            chain_part.union(i, best_prev_index);
//        }
//    }
//
//    return ChainingResult {
//        pointer_vec,
//        chain_part,
//        score_vec,
//        num_chunks: usize::MAX,
//    };
//}

fn get_chain_intervals(
    good_intervals: &mut Vec<ChainInterval>,
    cr: &ChainScores,
    anchors: &[Anchor],
    map_params: &MapParams,
    chunk_id: usize,
    best_descendant: &mut Vec<usize>,
) {
    // Every non-root points to an earlier anchor. Visiting children first
    // propagates the winning endpoint to the root of each component in one pass.
    best_descendant.clear();
    best_descendant.extend(0..anchors.len());
    for (i, &parent) in cr.pointer_vec.iter().enumerate().rev() {
        if i == parent {
            continue;
        }
        let best = best_descendant[i];
        let other = best_descendant[parent];
        // The former circular set visited the root, then non-roots newest first.
        // Roots score zero and every non-root has a strictly positive score.
        if cr.score_vec[best] > cr.score_vec[other]
            || (cr.score_vec[best] == cr.score_vec[other] && best > other)
        {
            best_descendant[parent] = best;
        }
    }
    for (root, &parent) in cr.pointer_vec.iter().enumerate() {
        if root != parent {
            continue;
        }
        let best_index = best_descendant[root];
        let max_score = cr.score_vec[best_index];
        let mut num_anchors = 1;
        if max_score < map_params.min_score {
            continue;
        }

        let mut index = best_index;
        while cr.pointer_vec[index] != index {
            index = cr.pointer_vec[index];
            num_anchors += 1;
        }
        if num_anchors < map_params.min_anchors {
            continue;
        }
        let smallest_id = index;
        let largest_id = best_index;
        let interval_on_query = (
            anchors[smallest_id].query_pos,
            anchors[largest_id].query_pos,
        );
        let endpoint1 = anchors[smallest_id].ref_pos;
        let endpoint2 = anchors[largest_id].ref_pos;
        assert!(anchors[smallest_id].reverse_match == anchors[largest_id].reverse_match);
        assert!(anchors[smallest_id].ref_contig == anchors[largest_id].ref_contig);
        let interval_on_ref = (
            GnPosition::min(endpoint1, endpoint2),
            GnPosition::max(endpoint1, endpoint2),
        );
        let ref_contig = anchors[smallest_id].ref_contig as usize;
        let query_contig = anchors[smallest_id].query_contig as usize;
        let chain_interval = ChainInterval {
            interval_on_query,
            interval_on_ref,
            ref_contig,
            query_contig,
            score: max_score,
            num_anchors,
            chunk_id,
            reverse_chain: anchors[smallest_id].reverse_match,
            overlap : 0
        };
        good_intervals.push(chain_interval);
    }
}
fn get_nonoverlapping_chains(
    mut intervals: Vec<ChainInterval>,
    num_chunks: usize,
) -> Vec<Vec<ChainInterval>> {
    intervals.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
    let mut ref_trees = FxHashMap::default();
    let mut accepted: Vec<Vec<ChainInterval>> = vec![Vec::new(); num_chunks];
    let mut bases_added = 0;
    for interval in intervals {
        let (r_start, r_end) = interval.interval_on_ref;
        let ref_tree = ref_trees.entry(interval.ref_contig).or_insert_with(IntervalTree::new);
        let ref_overlap: u32 = ref_tree.find(r_start..r_end).map(|entry| {
            let other = entry.interval();
            (r_end - other.start).min(other.end - r_start)
        }).sum();

        // Chunk boundaries separate sorted query positions. Half-open intervals
        // from different chunks can touch, but cannot overlap on the same contig.
        let (q_start, q_end) = interval.interval_on_query;
        let chunk = &mut accepted[interval.chunk_id];
        let query_overlap: u32 = chunk.iter().map(|other| {
            let (start, end) = other.interval_on_query;
            if q_start < q_end && start < end && q_start < end && start < q_end {
                (q_end - start).min(end - q_start)
            } else {
                0
            }
        }).sum();
        let ref_ok = ref_overlap == 0
            || (ref_overlap as f32) < interval.ref_range_len() as f32 * OVERLAP_ORTHOLOGOUS_FRACTION;
        let query_ok = query_overlap == 0
            || (query_overlap as f32) < interval.query_range_len() as f32 * OVERLAP_ORTHOLOGOUS_FRACTION;
        if ref_overlap != 0 && ref_ok {
            bases_added += interval.query_range_len();
        }
        if query_overlap != 0 && query_ok {
            bases_added += interval.query_range_len();
        }
        if ref_ok && query_ok {
            ref_tree.insert(r_start..r_end, ());
            chunk.push(interval);
        }
    }
    trace!("Bases rescued by small overlapping orthologous threshold: {}", bases_added);
    accepted
}
