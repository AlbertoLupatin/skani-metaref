use crate::params::*;
use gbdt::gradient_boost::GBDT;
use crate::types::*;
use bio::data_structures::interval_tree::IntervalTree;
use crate::regression;

use fxhash::FxHashMap;
use log::*;
use partitions::*;
use std::mem;

#[cfg(feature = "cuda")]
#[path = "tiled.rs"]
mod tiled;
#[cfg(feature = "cuda")]
pub(crate) use tiled::{for_each_candidate_window, TiledPair, TiledPairs, QUERY_WINDOW_SIZE};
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

fn mean(data: &[f64]) -> Option<f64> {
    let sum = data.iter().sum::<f64>() as f64;
    let count = data.len() as f64;
    if data.len() > 0{
        return Some(sum/count);
    }
    else{
        return None;
    }
}

fn std_deviation(data: &[f64]) -> f64 {
    let count = data.len();
    let data_mean = mean(&data);
    if data_mean.is_none(){
        return 0.
    }
    else{
        let data_mean = data_mean.unwrap();
        let variance = data.iter().map(|value| {
            let diff = data_mean - (*value);

            diff * diff
        }).sum::<f64>() / count as f64;

        variance.sqrt()
    }
}

fn bootstrap_interval(ani_ests: &Vec<(f64,usize)>) -> (f64,f64,f64){
    let ani_est_no_mult = ani_ests.iter().map(|x| x.0).collect::<Vec<f64>>();
    let std = std_deviation(&ani_est_no_mult);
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

#[cfg(any(feature = "cli", feature = "cuda"))]
pub fn cuda_requested() -> bool {
    std::env::var_os("SKANI_GPU").as_deref() == Some(std::ffi::OsStr::new("1"))
}

#[cfg(any(feature = "cli", feature = "cuda"))]
#[derive(Clone, Copy)]
enum CudaStage {
    Chain,
    Lookup,
    Both,
    Tiled,
    Fused,
}

#[cfg(any(feature = "cli", feature = "cuda"))]
fn cuda_stage() -> Result<Option<CudaStage>, String> {
    static STAGE: std::sync::OnceLock<Result<Option<CudaStage>, String>> = std::sync::OnceLock::new();
    STAGE.get_or_init(|| {
        if !cuda_requested() {
            return Ok(None);
        }
        let stage = match std::env::var("SKANI_GPU_STAGE").as_deref() {
            Ok("chain") | Err(std::env::VarError::NotPresent) => CudaStage::Chain,
            Ok("lookup") => CudaStage::Lookup,
            Ok("both") => CudaStage::Both,
            Ok("tiled") => CudaStage::Tiled,
            Ok("fused") => CudaStage::Fused,
            _ => return Err("SKANI_GPU_STAGE must be chain, lookup, both, tiled, or fused".into()),
        };
        Ok(Some(stage))
    })
    .clone()
}

#[cfg(feature = "cli")]
pub fn check_cuda() -> Result<(), String> {
    cuda_stage()?;
    #[cfg(feature = "cuda")]
    {
        crate::cuda::probe()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Err("SKANI_GPU=1 requires a build with --features cuda".into())
    }
}

#[cfg(feature = "cuda")]
static CUDA_LOOKUPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "cuda")]
static CUDA_CHAINS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(all(feature = "cli", feature = "cuda"))]
pub fn cuda_counts() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (CUDA_LOOKUPS.load(Relaxed), CUDA_CHAINS.load(Relaxed))
}

#[cfg(feature = "cuda")]
pub(crate) fn tiled_cuda_enabled() -> bool {
    matches!(
        cuda_stage().unwrap_or_else(|err| panic!("{}", err)),
        Some(CudaStage::Tiled | CudaStage::Fused)
    )
}

#[cfg(feature = "cuda")]
fn fused_cuda_enabled() -> bool {
    matches!(
        cuda_stage().unwrap_or_else(|err| panic!("{}", err)),
        Some(CudaStage::Fused)
    )
}

#[cfg(all(feature = "cli", feature = "cuda"))]
pub fn print_cuda_tiled_counts() {
    if fused_cuda_enabled() {
        tiled::print_fused_counts();
    } else if tiled_cuda_enabled() {
        tiled::print_counts();
    }
}

pub fn chain_seeds(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    map_params: MapParams,
) -> AniEstResult {
    chain_seeds_impl(ref_sketch, query_sketch, None, map_params, None)
}

/// Same result as `chain_seeds`, with the k-mer tables of both sketches given as pre-flattened,
/// k-mer-sorted arrays built once per sketch with [FlatSeeds::from_sketch].
/// The CUDA feature and `SKANI_GPU=1` allow exact lookup and integer chaining
/// to run on CUDA according to `SKANI_GPU_STAGE`.
pub fn chain_seeds_flat(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    ref_flat: &FlatSeeds,
    query_flat: &FlatSeeds,
    map_params: MapParams,
) -> AniEstResult {
    chain_seeds_flat_profiled(ref_sketch, query_sketch, ref_flat, query_flat, map_params, None)
}

pub(crate) fn chain_seeds_flat_profiled(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    ref_flat: &FlatSeeds,
    query_flat: &FlatSeeds,
    map_params: MapParams,
    profile: Option<&crate::profile::Profile>,
) -> AniEstResult {
    chain_seeds_impl(
        ref_sketch,
        query_sketch,
        Some((ref_flat, query_flat)),
        map_params,
        profile.and_then(crate::profile::Profile::pair),
    )
}

fn chain_seeds_impl(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: Option<(&FlatSeeds, &FlatSeeds)>,
    map_params: MapParams,
    mut timer: Option<crate::profile::PairTimer<'_>>,
) -> AniEstResult {
    let (anchor_chunks, switched) =
        get_anchors(ref_sketch, query_sketch, flats, &map_params, timer.as_mut(), None);
    if let Some(timer) = &mut timer {
        timer.anchors_finished(anchor_chunks.chunks.iter().map(Vec::len));
    }
    let chain_results = chain_anchors_ani(&anchor_chunks, &map_params, flats.is_some());
    finish_ani(ref_sketch, query_sketch, &anchor_chunks, switched, map_params, chain_results, timer)
}

fn finish_ani(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    anchor_chunks: &AnchorChunks,
    switched: bool,
    map_params: MapParams,
    chain_results: Vec<ChainingResult>,
    mut timer: Option<crate::profile::PairTimer<'_>>,
) -> AniEstResult {
    if let Some(timer) = &mut timer {
        timer.dp_finished();
    }
    let mut good_intervals = vec![];
    for i in 0..anchor_chunks.chunks.len() {
        let chain_result = &chain_results[i];
        let anchors = &anchor_chunks.chunks[i];
        get_chain_intervals(&mut good_intervals, chain_result, anchors, &map_params, i);
    }
    let good_interval_chunks =
        get_nonoverlapping_chains(&mut good_intervals, anchor_chunks.chunks.len());
    if let Some(timer) = &mut timer {
        timer.chaining_finished();
    }
    let mut ani = calculate_ani(
        &good_interval_chunks,
        ref_sketch,
        query_sketch,
        anchor_chunks,
        &map_params,
        switched,
    );
    if let Some(timer) = timer {
        timer.ani_finished();
    }
    if let Some(model) = map_params.model{
        regression::predict_from_ani_res(&mut ani, model);
    }
    ani
}

fn calculate_ani(
    int_chunks: &Vec<Vec<ChainInterval>>,
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    anchor_chunks: &AnchorChunks,
    map_params: &MapParams,
    switched: bool,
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
    for (i, intervals) in int_chunks.iter().enumerate() {
        let mut all_intervals = vec![].to_interval_set();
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

            let start =
                (i32::max(int.interval_on_query.0 as i32 - c as i32, 0)) as u32;
            let stop = int.interval_on_query.1 + c;
            all_intervals = all_intervals.union(&vec![(start, stop)].to_interval_set());
            //interval_vec.insert(int_insert, i);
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

        let mut num_seeds_in_intervals = 0;
        let mut upper_lower_seeds = 0;
        for pos in anchor_chunks.seeds_in_chunk[i].iter() {
            if all_intervals.contains(pos) {
                num_seeds_in_intervals += 1;
            }
        }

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
        
        //        let spacing_est = (total_range_query.1 - total_range_query.0
        //            + 2 * ref_sketch.c as GnPosition)
        //            / num_seeds_in_intervals as GnPosition;
        for pos in anchor_chunks.seeds_in_chunk[i].iter() {
            if *pos + left_spacing_est >= total_range_query.0
                && *pos <= total_range_query.1 + right_spacing_est
            {
                upper_lower_seeds += 1;
            }
        }

        let mut anchors_in_chunk_considered = anchor_chunks.seeds_in_chunk[i].len();
        let putative_ani = f64::powf(
//                        total_anchors as f64 / (upper_lower_seeds) as f64,
            total_anchors as f64 / (num_seeds_in_intervals) as f64,
            1. / k as f64,
        );
        if putative_ani > 0.950
//            && total_bases_contained_query > ref_sketch.c as GnPosition * 20
            //&& total_bases_contained_query > c  * 3 * (upper_lower_seeds / total_anchors) as GnPosition
            && total_bases_contained_query > c * 4
            && !map_params.amino_acid
            && total_range_query.1 - total_range_query.0 < (CHUNK_SIZE_DNA * 9 / 10) as GnPosition 
            && anchors_in_chunk_considered as f64 > 1.05 * upper_lower_seeds as f64 
        {
            //                        anchors_in_chunk_considered = num_seeds_in_intervals;
            trace!("putative ani filter {} -> {}", anchors_in_chunk_considered, upper_lower_seeds);
            anchors_in_chunk_considered = upper_lower_seeds;
        }

        let test = false;
        if test{
            if right_spacing_est != 0 || left_spacing_est != 0{
                anchors_in_chunk_considered = upper_lower_seeds;
            }
            else{
                anchors_in_chunk_considered = anchor_chunks.seeds_in_chunk[i].len();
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
//            ani_ests.push((ani_est, anchor_chunks.seeds_in_chunk[i].len() / 6));
            ani_ests.push((ani_est, anchor_chunks.seeds_in_chunk[i].len() / 6));
//            ani_ests.push((ani_est, 1));
        } else {
            //ani_ests.push((ani_est, anchor_chunks.seeds_in_chunk[i].len()));
            ani_ests.push((ani_est, anchors_in_chunk_considered));
        }
        //                        ani_ests.push((ani_est, upper_lower_seeds));
        trace!(
            "Ani est fragment {}, total range {:?}, total anchors {}, seeds in fragment {:?},",
            ani_est,
            total_range_query,
            total_anchors,
            anchor_chunks.seeds_in_chunk[i].len(),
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
        (0., 1., std_deviation(&ani_ests.iter().map(|x| x.0).collect::<Vec<f64>>()))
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
    #[cfg(not(feature = "cuda"))]
    pub kmers: Vec<SeedBits>,
    // Keep the keys immutable so their identity remains valid while cached on the GPU.
    #[cfg(feature = "cuda")]
    kmers: Vec<SeedBits>,
    #[cfg(feature = "cuda")]
    cuda_id: u64,
    #[cfg(feature = "cuda")]
    repeat_square_sum: u64,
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
            None => return FlatSeeds { offsets: vec![0], ..FlatSeeds::default() },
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
        #[cfg(feature = "cuda")]
        static NEXT_CUDA_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        #[cfg(feature = "cuda")]
        let repeat_square_sum = if tiled_cuda_enabled() {
            offsets.windows(2).fold(0u64, |sum, bounds| {
                let count = u64::from(bounds[1] - bounds[0]);
                sum.saturating_add(count * count)
            })
        } else {
            0
        };
        FlatSeeds {
            kmers,
            #[cfg(feature = "cuda")]
            cuda_id: NEXT_CUDA_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            #[cfg(feature = "cuda")]
            repeat_square_sum,
            offsets,
            positions,
            po_positions,
            rank_of_entry,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn repeat_square_sum(&self) -> u64 {
        self.repeat_square_sum
    }

    pub fn kmers(&self) -> &[SeedBits] {
        &self.kmers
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


/// The chunking loop of get_anchors with each chunk copied out of the sorted anchors as one slice
/// instead of one push per anchor (MetaRef patch). Same boundaries (including the empty chunks the
/// loop emits when an anchor lies more than one fragment past the current end point), same
/// lengths and same seeds-in-block. The original loop drops anchors (and can spin in its final
/// block) only when the contig being closed has no recorded query positions; every anchor's contig
/// always has some, but if not, None is returned and the caller runs the original loop.
fn chunk_anchors_fast(anchors: &[Anchor], qpa: &[Vec<GnPosition>], fragment_length: usize)
    -> Option<(Vec<Vec<Anchor>>, Vec<u32>, Vec<Vec<GnPosition>>)> {
    if anchors.is_empty() {
        return None;
    }
    for a in anchors.iter() {
        if qpa[a.query_contig as usize].is_empty() {
            return None;
        }
    }
    let fl = fragment_length as u32;
    let mut lengths = vec![];
    let mut chunks: Vec<Vec<Anchor>> = vec![];
    let mut block_seeds: Vec<Vec<GnPosition>> = vec![];
    let mut last_query_contig = anchors[0].query_contig;
    let mut curr_end_point = anchors[0].query_pos + fl;
    let mut running_counter = 0usize;
    let mut chunk_start = 0usize;
    for (idx, anchor) in anchors.iter().enumerate() {
        if last_query_contig != anchor.query_contig || anchor.query_pos > curr_end_point {
            let qp_list = &qpa[last_query_contig as usize];
            let mut seed_pos_in_block = Vec::with_capacity(block_seeds.last().map_or(0, |v: &Vec<GnPosition>| v.len()));
            while running_counter < qp_list.len() && qp_list[running_counter] <= curr_end_point {
                seed_pos_in_block.push(qp_list[running_counter]);
                running_counter += 1;
            }
            block_seeds.push(seed_pos_in_block);
            curr_end_point += fl;
            chunks.push(anchors[chunk_start..idx].to_vec());
            chunk_start = idx;
            lengths.push(fl);
            if last_query_contig != anchor.query_contig {
                curr_end_point = anchor.query_pos + fl;
                running_counter = 0;
            }
        }
        last_query_contig = anchor.query_contig;
    }
    if chunk_start < anchors.len() {
        let curr = &anchors[chunk_start..];
        let last = &curr[curr.len() - 1];
        let qp_list = &qpa[last_query_contig as usize];
        let mut seed_pos_in_block = vec![];
        while running_counter < qp_list.len()
            && (qp_list[running_counter] <= last.query_pos || last_query_contig != last.query_contig) {
            seed_pos_in_block.push(qp_list[running_counter]);
            running_counter += 1;
        }
        lengths.push(last.query_pos - curr[0].query_pos);
        chunks.push(curr.to_vec());
        block_seeds.push(seed_pos_in_block);
    }
    Some((chunks, lengths, block_seeds))
}

struct PreparedLookup<'a> {
    switched: bool,
    hits: &'a mut dyn Iterator<Item = (usize, usize)>,
}

fn anchor_orientation(reference: &Sketch, query: &Sketch) -> bool {
    let mean_q = query.contig_lengths.iter().map(|&len| len as f64).sum::<f64>()
        / query.contig_lengths.len() as f64;
    let mean_r = reference.contig_lengths.iter().map(|&len| len as f64).sum::<f64>()
        / reference.contig_lengths.len() as f64;
    let (query_len, reference_len) =
        if query.total_sequence_length > 100_000 && reference.total_sequence_length > 100_000 {
            (
                query.marker_seeds.len() as f64 * query.c as f64,
                reference.marker_seeds.len() as f64 * reference.c as f64,
            )
        } else {
            (query.total_sequence_length as f64, reference.total_sequence_length as f64)
        };
    switch_qr(mean_r, mean_q, query_len, reference_len, &query.file_name, &reference.file_name)
}

fn get_anchors(
    ref_sketch: &Sketch,
    query_sketch: &Sketch,
    flats: Option<(&FlatSeeds, &FlatSeeds)>,
    map_params: &MapParams,
    timer: Option<&mut crate::profile::PairTimer<'_>>,
    prepared_lookup: Option<PreparedLookup<'_>>,
) -> (AnchorChunks, bool) {
    let k = map_params.k;
    if ref_sketch.contig_lengths.is_empty() || query_sketch.contig_lengths.is_empty() {
        return (AnchorChunks::default(), true);
    }
    let switched = prepared_lookup.as_ref().map_or_else(
        || anchor_orientation(ref_sketch, query_sketch),
        |lookup| lookup.switched,
    );
    let query_contigs = if switched { ref_sketch.contigs.len() } else { query_sketch.contigs.len() };
    let mut query_positions_all = vec![vec![]; query_contigs];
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
        // else positions + anchors), decided once per k-mer after the exact reference lookup.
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
        let band_u = map_params.index_chain_band;
        let mut record_match = |qi: usize, ref_index: Option<usize>| {
            let (e0, e1) = (fq.offsets[qi] as usize, fq.offsets[qi + 1] as usize);
            let m = if e1 - e0 > band_u {
                SKIP
            } else if let Some(j) = ref_index {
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
        };

        let lookup_start = timer.as_ref().map(|_| std::time::Instant::now());
        #[cfg(feature = "cuda")]
        let use_cuda = matches!(
            cuda_stage().unwrap_or_else(|err| panic!("{}", err)),
            Some(CudaStage::Lookup | CudaStage::Both)
        );
        #[cfg(not(feature = "cuda"))]
        let use_cuda = false;
        if let Some(lookup) = prepared_lookup {
            let mut hits = lookup.hits.peekable();
            for query_index in 0..fq.kmers.len() {
                let reference_index = match hits.peek() {
                    Some(&(index, _)) if index == query_index => hits.next().map(|(_, index)| index),
                    _ => None,
                };
                record_match(query_index, reference_index);
            }
            debug_assert!(hits.next().is_none());
        } else if use_cuda {
            #[cfg(feature = "cuda")]
            {
                let indices = crate::cuda::match_keys(fr.cuda_id, fr.kmers(), fq.cuda_id, fq.kmers())
                    .unwrap_or_else(|err| panic!("CUDA k-mer lookup failed: {}", err));
                if !fr.kmers().is_empty() && !fq.kmers().is_empty() {
                    CUDA_LOOKUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                for (qi, ref_index) in indices.into_iter().enumerate() {
                    let hit = (ref_index != crate::cuda::NO_MATCH).then_some(ref_index as usize);
                    record_match(qi, hit);
                }
            }
        } else {
            // Two-pointer merge of the sorted k-mer lists.
            let (qk, rk) = (fq.kmers(), fr.kmers());
            let (nq, nr) = (qk.len(), rk.len());
            let (mut qi, mut j) = (0usize, 0usize);
            while qi < nq {
                let a = qk[qi];
                let b = if j < nr { rk[j] } else { SeedBits::MAX };
                let j_valid = j < nr;
                let adv_q = !j_valid || a <= b;
                let adv_r = j_valid && a >= b;
                if adv_q {
                    record_match(qi, (j_valid && a == b).then_some(j));
                }
                qi += adv_q as usize;
                j += adv_r as usize;
            }
        }
        if let (Some(timer), Some(start)) = (timer, lookup_start) {
            timer.lookup_finished(start);
        }
        anchors.reserve(fq.positions.len());
        let mut group_start = 0usize;
        let mut needs_group_sort = false;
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
                        needs_group_sort = true;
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
            needs_group_sort = true;
        }
        if needs_group_sort {
            let mut a = 0;
            while a < anchors.len() {
                let mut b = a + 1;
                while b < anchors.len() && anchors[b].query_contig == anchors[a].query_contig
                    && anchors[b].query_pos == anchors[a].query_pos {
                    b += 1;
                }
                if b - a > 1 {
                    anchors[a..b].sort_unstable();
                }
                a = b;
            }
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
        return (AnchorChunks::default(), true);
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
    if let Some((chunks, lengths, block_seeds)) =
        chunk_anchors_fast(&anchors, &query_positions_all, map_params.fragment_length) {
        return (
            AnchorChunks {
                chunks,
                lengths,
                seeds_in_chunk: block_seeds,
            },
            switched,
        );
    }
    let mut lengths = vec![];
    let mut chunks = vec![];
    let mut curr_anchor_chunk = vec![];
    let mut block_seeds = vec![];
    let smallest_anchor_query_pos = anchors[0].query_pos;
    let mut last_query_contig = anchors[0].query_contig;
    let mut curr_end_point = smallest_anchor_query_pos + map_params.fragment_length as u32;
    let mut running_counter = 0;
    for anchor in anchors {
        if last_query_contig != anchor.query_contig || anchor.query_pos > curr_end_point {
            if query_positions_all[last_query_contig as usize].is_empty() {
                warn!("{}", &query_sketch.contigs[last_query_contig as usize]);
                continue;
            }
            let mut _num_seeds_in_block = 0;
            let mut seed_pos_in_block = Vec::with_capacity(block_seeds.last().map_or(0, |v: &Vec<GnPosition>| v.len()));
            let mut first_iter = true;
            loop {
                if running_counter >= query_positions_all[last_query_contig as usize].len() {
                    break;
                }
                if query_positions_all[last_query_contig as usize][running_counter]
                    <= curr_end_point
                {
                    if first_iter {
                        first_iter = false;
                        trace!(
                            "start {}",
                            query_positions_all[last_query_contig as usize][running_counter]
                        );
                    }
                    seed_pos_in_block
                        .push(query_positions_all[last_query_contig as usize][running_counter]);
                    running_counter += 1;
                    _num_seeds_in_block += 1;
                } else {
                    trace!(
                        "end {}",
                        query_positions_all[last_query_contig as usize][running_counter - 1]
                    );
                    break;
                }
            }
            block_seeds.push(seed_pos_in_block);
            curr_end_point += map_params.fragment_length as u32;
            let prev_len = curr_anchor_chunk.len();
            chunks.push(mem::take(&mut curr_anchor_chunk));
            curr_anchor_chunk = Vec::with_capacity(prev_len);
            lengths.push(map_params.fragment_length as u32);
            if last_query_contig != anchor.query_contig {
                curr_end_point = anchor.query_pos + map_params.fragment_length as u32;
                running_counter = 0;
            }
        }
        last_query_contig = anchor.query_contig;
        curr_anchor_chunk.push(anchor);
    }
    if !curr_anchor_chunk.is_empty() {
        let mut _num_seeds_in_block = 0;
        let mut seed_pos_in_block = vec![];
        loop {
            if query_positions_all[last_query_contig as usize].is_empty() {
                warn!("{}", &query_sketch.contigs[last_query_contig as usize]);
                continue;
            }
            if running_counter >= query_positions_all[last_query_contig as usize].len() {
                break;
            }
            if (query_positions_all[last_query_contig as usize][running_counter]
                <= curr_anchor_chunk[curr_anchor_chunk.len() - 1].query_pos)
                || (last_query_contig
                    != curr_anchor_chunk[curr_anchor_chunk.len() - 1].query_contig)
            {
                seed_pos_in_block
                    .push(query_positions_all[last_query_contig as usize][running_counter]);
                running_counter += 1;
                _num_seeds_in_block += 1;
            } else {
                break;
            }
        }
        lengths.push(
            curr_anchor_chunk[curr_anchor_chunk.len() - 1].query_pos
                - curr_anchor_chunk[0].query_pos,
        );
        chunks.push(mem::take(&mut curr_anchor_chunk));
        block_seeds.push(seed_pos_in_block);
    }

    assert!(block_seeds.len() == chunks.len());

    (
        AnchorChunks {
            chunks,
            lengths,
            seeds_in_chunk: block_seeds,
        },
        switched,
    )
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
                        g_int: i32, lin_int: i32, pointer_vec: &mut Vec<usize>, score_vec: &mut Vec<f64>,
                        chain_part: &mut ChainPart) {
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
    for i in 0..n {
        chain_part.push(i);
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
        *s.sc.as_mut_ptr().add(i) = best;
        score_vec[i] = best as f64;
        pointer_vec[i] = best_prev_index;
        if best_prev_index != i {
            chain_part.union(i, best_prev_index);
        }
    }
}

fn integer_chain_params(map_params: &MapParams, past_chain_length: u32) -> Option<(i32, i32, i32)> {
    let a_f = map_params.anchor_score;
    let g_f = map_params.max_gap_length;
    let lin_f = D_MAX_LIN_LENGTH;
    if !(a_f.fract() == 0.0 && g_f.fract() == 0.0 && lin_f.fract() == 0.0
        && a_f.abs() < 1e6 && g_f >= 0.0 && g_f < 1e9 && lin_f >= 0.0 && lin_f < 1e9)
        || past_chain_length >= (1u32 << 31)
    {
        return None;
    }
    Some((a_f as i32, g_f as i32, lin_f as i32))
}

fn integer_chain_chunk_supported(anchor_chunk: &[Anchor], anchor_score: i32) -> bool {
    if (anchor_score.unsigned_abs() as u64) * (anchor_chunk.len() as u64 + 1) >= (1u64 << 30) {
        return false;
    }
    let Some(first) = anchor_chunk.first() else {
        return true;
    };
    let mut prev_q = 0;
    for anchor in anchor_chunk {
        if anchor.query_contig != first.query_contig
            || anchor.query_pos < prev_q
            || anchor.query_pos >= (1u32 << 31)
            || anchor.ref_pos >= (1u32 << 31)
        {
            return false;
        }
        prev_q = anchor.query_pos;
    }
    true
}

fn chain_tag(anchor: &Anchor) -> u32 {
    ((anchor.ref_phase as u32) << 16)
        | ((anchor.query_phase as u32) << 8)
        | (anchor.reverse_match as u32)
}

fn chain_dp_int(
    anchor_chunk: &[Anchor],
    map_params: &MapParams,
    past_chain_length: u32,
    pointer_vec: &mut Vec<usize>,
    score_vec: &mut Vec<f64>,
    chain_part: &mut ChainPart,
    s: &mut DpScratch,
) -> bool {
    let Some((a_int, g_int, lin_int)) = integer_chain_params(map_params, past_chain_length) else {
        return false;
    };
    if !integer_chain_chunk_supported(anchor_chunk, a_int) {
        return false;
    }
    let n = anchor_chunk.len();
    if n == 0 {
        return true;
    }
    let band = map_params.index_chain_band;

    s.q.clear(); s.r.clear(); s.rc.clear(); s.tag.clear(); s.sc.clear();
    for a in anchor_chunk.iter() {
        s.q.push(a.query_pos as i32);
        s.r.push(a.ref_pos as i32);
        s.rc.push(a.ref_contig);
        s.tag.push(chain_tag(a));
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
                              pointer_vec, score_vec, chain_part);
            }
            return true;
        }
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = false;

    let mut lo_q = 0usize;
    for i in 0..n {
        chain_part.push(i);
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
                if best_prev_index != i {
                    chain_part.union(i, best_prev_index);
                }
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
        if best_prev_index != i {
            chain_part.union(i, best_prev_index);
        }
    }
    true
}

fn past_chain_length(map_params: &MapParams) -> u32 {
    usize::min(map_params.fragment_length / 2, map_params.bp_chain_band) as u32
}

#[cfg(feature = "cuda")]
fn cuda_chain_config(
    map_params: &MapParams,
    past_chain_length: u32,
) -> Option<crate::cuda::ChainConfig> {
    let (anchor_score, max_gap, max_linear_distance) =
        integer_chain_params(map_params, past_chain_length)?;
    if map_params.index_chain_band > crate::cuda::MAX_CHAIN_BAND {
        return None;
    }
    Some(crate::cuda::ChainConfig {
        past_chain_length: past_chain_length as i32,
        band: map_params.index_chain_band as u32,
        anchor_score,
        max_gap,
        max_linear_distance,
    })
}

#[cfg(feature = "cuda")]
struct CudaChunkOrigin {
    pair: usize,
    chunk: usize,
    num_chunks: usize,
}

#[cfg(feature = "cuda")]
struct CudaChainBatch {
    config: crate::cuda::ChainConfig,
    anchors: Vec<crate::cuda::ChainAnchor>,
    offsets: Vec<u32>,
    origins: Vec<CudaChunkOrigin>,
}

#[cfg(feature = "cuda")]
impl CudaChainBatch {
    fn new(config: crate::cuda::ChainConfig) -> Self {
        Self {
            config,
            anchors: Vec::new(),
            offsets: vec![0],
            origins: Vec::new(),
        }
    }

    fn push_pair(&mut self, pair: usize, anchor_chunks: &AnchorChunks) {
        let num_chunks = anchor_chunks.chunks.len();
        for (index, chunk) in anchor_chunks.chunks.iter().enumerate() {
            if chunk.is_empty() || !integer_chain_chunk_supported(chunk, self.config.anchor_score) {
                continue;
            }
            let Some(end) = self.anchors.len().checked_add(chunk.len()).and_then(|n| u32::try_from(n).ok())
            else {
                continue;
            };
            self.origins.push(CudaChunkOrigin { pair, chunk: index, num_chunks });
            self.offsets.push(end);
            self.anchors.extend(chunk.iter().map(|anchor| crate::cuda::ChainAnchor {
                query_pos: anchor.query_pos as i32,
                ref_pos: anchor.ref_pos as i32,
                ref_contig: anchor.ref_contig,
                tag: chain_tag(anchor),
            }));
        }
    }

    fn solve(self) -> Vec<(usize, usize, ChainingResult)> {
        if self.origins.is_empty() {
            return Vec::new();
        }
        let steps = crate::cuda::chain_chunks(self.config, &self.anchors, &self.offsets)
            .unwrap_or_else(|err| panic!("CUDA chaining failed: {}", err));
        CUDA_CHAINS.fetch_add(self.origins.len(), std::sync::atomic::Ordering::Relaxed);

        self.origins.into_iter().zip(self.offsets.windows(2)).map(|(origin, bounds)| {
            let chunk_steps = &steps[bounds[0] as usize..bounds[1] as usize];
            let result = replay_cuda_steps(chunk_steps.iter().copied(), origin.num_chunks);
            (origin.pair, origin.chunk, result)
        }).collect()
    }
}

#[cfg(feature = "cuda")]
fn replay_cuda_steps(
    steps: impl ExactSizeIterator<Item = crate::cuda::ChainStep>,
    num_chunks: usize,
) -> ChainingResult {
    let len = steps.len();
    let mut pointer_vec = Vec::with_capacity(len);
    let mut score_vec = Vec::with_capacity(len);
    let mut chain_part = ChainPart::with_capacity(len);
    // Replay the integer CPU DP's pushes and unions in the same order.
    for (index, step) in steps.enumerate() {
        let previous = step.previous as usize;
        chain_part.push(index);
        if previous != index {
            chain_part.union(index, previous);
        }
        pointer_vec.push(previous);
        score_vec.push(step.score as f64);
    }
    ChainingResult { pointer_vec, chain_part, score_vec, num_chunks }
}

fn chain_anchors_ani(
    anchor_chunks: &AnchorChunks,
    map_params: &MapParams,
    _allow_cuda: bool,
) -> Vec<ChainingResult> {
    #[cfg(feature = "cuda")]
    if _allow_cuda
        && matches!(
            cuda_stage().unwrap_or_else(|err| panic!("{}", err)),
            Some(CudaStage::Chain | CudaStage::Both)
        )
    {
        if let Some(config) = cuda_chain_config(map_params, past_chain_length(map_params)) {
            let mut batch = CudaChainBatch::new(config);
            batch.push_pair(0, anchor_chunks);
            let gpu_results = batch.solve().into_iter().map(|(_, chunk, result)| (chunk, result)).collect();
            return chain_anchors_with_results(anchor_chunks, map_params, gpu_results);
        }
    }
    chain_anchors_with_results(anchor_chunks, map_params, Vec::new())
}

fn chain_anchors_with_results(
    anchor_chunks: &AnchorChunks,
    map_params: &MapParams,
    gpu_results: Vec<(usize, ChainingResult)>,
) -> Vec<ChainingResult> {
    let num_chunks = anchor_chunks.chunks.len();
    let past_chain_length = past_chain_length(map_params);
    let mut dp_scratch = DpScratch::default();
    let mut chaining_results = Vec::with_capacity(num_chunks);
    let mut gpu_results = gpu_results.into_iter().peekable();

    for (index, anchor_chunk) in anchor_chunks.chunks.iter().enumerate() {
        if let Some((_, result)) = gpu_results.next_if(|(chunk, _)| *chunk == index) {
            chaining_results.push(result);
            continue;
        }

        let mut pointer_vec = vec![0; anchor_chunk.len()];
        let mut score_vec = vec![0.; anchor_chunk.len()];
        let mut chain_part = ChainPart::with_capacity(anchor_chunk.len());

        if chain_dp_int(anchor_chunk, map_params, past_chain_length, &mut pointer_vec, &mut score_vec,
                        &mut chain_part, &mut dp_scratch) {
            chaining_results.push(ChainingResult {
                pointer_vec,
                chain_part,
                score_vec,
                num_chunks,
            });
            continue;
        }

        for i in 0..anchor_chunk.len() {
            chain_part.push(i);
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
//                if anchor_curr.query_contig != anchor_past.query_contig {
//                    continue;
//                }
                if anchor_curr.ref_contig != anchor_past.ref_contig {
                    continue;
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
            if best_prev_index != i {
                chain_part.union(i, best_prev_index);
            }
        }

        chaining_results.push(ChainingResult {
            pointer_vec,
            chain_part,
            score_vec,
            num_chunks,
        });
    }
    chaining_results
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
    cr: &ChainingResult,
    anchors: &Vec<Anchor>,
    map_params: &MapParams,
    chunk_id: usize,
) {
    for set in cr.chain_part.all_sets() {
        let mut small_chain = false;
        let mut first_iter = true;
        let mut max_score = f64::MIN;
        let mut best_index = usize::MAX;
        let mut num_anchors = 1;
        for (index, _value) in set {
            if first_iter {
                if cr.chain_part.len_of_set(index) < map_params.min_anchors {
                    small_chain = true;
                    break;
                }
                first_iter = false;
            }
            if cr.score_vec[index] > max_score {
                max_score = cr.score_vec[index];
                best_index = index;
            }
        }
        if small_chain {
            continue;
        }

        let mut index = best_index;
        while cr.pointer_vec[index] != index {
            index = cr.pointer_vec[index];
            num_anchors += 1;
        }
        small_chain = num_anchors < map_params.min_anchors;
        if small_chain || max_score < map_params.min_score {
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
    intervals: &mut Vec<ChainInterval>,
    num_chunks: usize,
) -> Vec<Vec<ChainInterval>> {
    intervals.sort_by(|x, y| y.partial_cmp(x).unwrap());
    let mut interval_trees = FxHashMap::default();
    let mut interval_trees_ref = FxHashMap::default();
    let mut good_non_overlap_intervals = vec![vec![]; num_chunks];
    let mut bases_added = 0;
    for (i, int) in intervals.iter().enumerate() {
        let q_interval = (int.interval_on_query.0)..(int.interval_on_query.1);
        let r_interval = (int.interval_on_ref.0)..(int.interval_on_ref.1);
        let interval_tree_r = interval_trees_ref
            .entry(int.ref_contig)
            .or_insert(IntervalTree::new());
        let interval_tree_q = interval_trees
            .entry(int.query_contig)
            .or_insert(IntervalTree::new());

        let mut sum_overlaps_ref = 0;
        let mut sum_overlaps_query = 0;
        let no_overlap_ref;
        if interval_tree_r.find(&r_interval).count() == 0 {
            no_overlap_ref = true
        } else {
//            let mut TODO_intervals= vec![];
            let overlaps = interval_tree_r.find(&r_interval);
            let mut small_ol = false;
            for ol in overlaps {
                let ol_interval: &ChainInterval = &intervals[*ol.data()];
                let overlap = GnPosition::min(
                    int.interval_on_ref.1 - ol_interval.interval_on_ref.0,
                    ol_interval.interval_on_ref.1 - int.interval_on_ref.0,
                );
                sum_overlaps_ref += overlap;
//                TODO_intervals.push(ol_interval.clone());
                
            }
            if (sum_overlaps_ref as f32) < int.ref_range_len() as f32 * OVERLAP_ORTHOLOGOUS_FRACTION {
                bases_added += int.query_range_len();
                small_ol = true;
//                dbg!("ref", TODO_intervals, int);
            }
            if small_ol {
                no_overlap_ref = true;
            } else {
                no_overlap_ref = false;
            }
        }

        let no_overlap_query;
        if interval_tree_q.find(&q_interval).count() == 0 {
            no_overlap_query = true;
        } else {
            let overlaps = interval_tree_q.find(&q_interval);
            let mut small_ol = false;
//            let mut TODO_intervals= vec![];
            for ol in overlaps {
                let ol_interval: &ChainInterval = &intervals[*ol.data()];
                let overlap = GnPosition::min(
                    int.interval_on_query.1 - ol_interval.interval_on_query.0,
                    ol_interval.interval_on_query.1 - int.interval_on_query.0,
                );
                sum_overlaps_query += overlap;
//                TODO_intervals.push(ol_interval.clone());
            }

            if (sum_overlaps_query as f32) < int.query_range_len() as f32 * OVERLAP_ORTHOLOGOUS_FRACTION {
                bases_added += int.query_range_len();
                small_ol = true;
//                dbg!("query", TODO_intervals, int);
            }
            if small_ol {
                no_overlap_query = true;
            } else {
                no_overlap_query = false;
            }
        }
        if no_overlap_ref && no_overlap_query {
            //

            interval_tree_q.insert(q_interval, i);
            interval_tree_r.insert(r_interval, i);
            let mut cloned_int = int.clone();
            cloned_int.overlap = sum_overlaps_query;
            good_non_overlap_intervals[int.chunk_id].push(int.clone());
        }
    }
    trace!("Bases rescued by small overlapping orthologous threshold: {}", bases_added);
    //good_non_overlap_intervals.sort_by(|x, y| y.partial_cmp(&x).unwrap());
    good_non_overlap_intervals
}







































