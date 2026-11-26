use crate::chain;
use crate::indexed_seeds::{Core, IndexedSeeds};
use crate::regression;
use crate::file_io;
use crate::params::*;
use crate::screen;
use crate::types::*;
use log::*;
use rayon::prelude::*;
use std::time::Instant;

const QUERIES_PER_TILE: usize = 4;

pub fn dist(command_params: CommandParams, sketch_params: SketchParams) {
    dist_with_reference_tiling(command_params, sketch_params, false);
}

pub fn dist_with_reference_tiling(
    command_params: CommandParams,
    mut sketch_params: SketchParams,
    reference_tiling: bool,
) {
    let ref_sketches;
    let query_params;
    let query_sketches;
    let mut ref_flat = Vec::new();
    let mut query_flat = Vec::new();
    let now = Instant::now();
    if command_params.refs_are_sketch {
        let new_sketch_params;
        info!("Sketches detected.");
        (new_sketch_params, ref_sketches, ref_flat) = file_io::indexed_sketches_from_sketch(
            &command_params.ref_files,
        );
        if new_sketch_params != sketch_params {
            warn!("Parameters from .sketch files not equal to the input parameters. Using parameters from .sketch files.")
        }
        sketch_params = new_sketch_params;
    } else if command_params.individual_contig_r {
        ref_sketches = file_io::fastx_to_multiple_sketch_rewrite(
            &command_params.ref_files,
            &sketch_params,
            true,
        );
    } else {
        ref_sketches =
            file_io::fastx_to_sketches(&command_params.ref_files, &sketch_params, true);
    }
    if command_params.queries_are_sketch {
        (query_params, query_sketches, query_flat) =
            file_io::indexed_sketches_from_sketch(&command_params.query_files);
        if sketch_params != query_params && command_params.refs_are_sketch {
            panic!(
                "Query sketch parameters were not equal to reference sketch parameters. Exiting."
            );
        } else if sketch_params != query_params {
            warn!("Parameters from .sketch files not equal to the input parameters. Using parameters from .sketch files.")
        }
    } else if command_params.individual_contig_q {
        query_sketches = file_io::fastx_to_multiple_sketch_rewrite(
            &command_params.query_files,
            &sketch_params,
            true,
        );
    } else {
        query_sketches =
            file_io::fastx_to_sketches(&command_params.query_files, &sketch_params, true);
    }
    if query_sketches.is_empty() || ref_sketches.is_empty() {
        error!("No reference sketches/genomes or query sketches/genomes found.");
        std::process::exit(1)
    }


    let model_opt = regression::get_model(sketch_params.c, command_params.learned_ani);
    if model_opt.is_some() {
        info!("{}", LEARNED_INFO_HELP);
    }

    let screen_val;
    if command_params.screen_val == 0. {
        if sketch_params.use_aa {
            screen_val = SEARCH_AAI_CUTOFF_DEFAULT;
        } else {
            screen_val = SEARCH_ANI_CUTOFF_DEFAULT;
        }
    } else {
        screen_val = command_params.screen_val;
    }

    let kmer_to_sketch;

    if command_params.screen {
        let now = Instant::now();
        info!("Full index option detected; generating marker hash table");
        kmer_to_sketch = screen::kmer_to_sketch_from_refs(&ref_sketches);
        info!("Full indexing time: {}", now.elapsed().as_secs_f32());
    } else {
        kmer_to_sketch = KmerToSketch::default();
    }

    let core = Core::new(&ref_sketches, &ref_flat);
    let mut ref_sketches = ref_sketches;
    let mut query_sketches = query_sketches;
    let ref_indexes = IndexedSeeds::from_block(&mut ref_sketches, &core, ref_flat);
    let query_indexes = IndexedSeeds::from_block(&mut query_sketches, &core, query_flat);
    let ref_sketches = ref_sketches;
    let query_sketches = query_sketches;
    let threads = rayon::current_num_threads();
    info!("Generating sketch time: {}", now.elapsed().as_secs_f32());
    let now = Instant::now();
    let compare_pair = |j: usize, i: usize| {
        let query = &query_sketches[j];
        let reference = &ref_sketches[i];
        let params = chain::map_params_from_sketch(reference, sketch_params.use_aa, &command_params, &model_opt);
        let hit = chain::chain_seeds_indexed(reference, query, &ref_indexes[i], &query_indexes[j], params);
        (hit.ani > 0.1).then_some(hit)
    };
    let passes_screen = |j: usize, i: usize| {
        screen::check_markers_quickly(&query_sketches[j], &ref_sketches[i], screen_val, command_params.rescue_small)
    };
    let indexed_candidates = |j: usize| {
        screen::screen_refs_for_block(screen_val, &kmer_to_sketch, &query_sketches[j], &sketch_params,
                            &ref_sketches, command_params.rescue_small)
    };
    let compare_query = |&j: &usize| {
        let compare = |i| compare_pair(j, i);
        if command_params.screen {
            indexed_candidates(j).into_par_iter().filter_map(compare).collect::<Vec<_>>()
        } else {
            (0..ref_sketches.len()).into_par_iter().filter(|&i| passes_screen(j, i))
                .filter_map(compare).collect()
        }
    };
    let compare_in_tiles = |queries: &[usize]| {
        let mut hits = Vec::new();
        let mut jobs = Vec::new();
        let mut ranked_hits = Vec::new();
        for queries in queries.chunks(QUERIES_PER_TILE) {
            jobs.clear();
            for &j in queries {
                let mut add = |i| jobs.push((i, j, jobs.len()));
                if command_params.screen {
                    indexed_candidates(j).into_iter().for_each(add);
                } else {
                    for i in (0..ref_sketches.len()).filter(|&i| passes_screen(j, i)) {
                        add(i);
                    }
                }
            }
            // Reuse a reference's cache lines across queries. Restore the
            // original candidate order for ties before ranking the output.
            jobs.sort_unstable_by_key(|&(reference, _, _)| reference);
            ranked_hits.resize_with(jobs.len(), || None);
            if threads == 1 {
                for &(i, j, rank) in &jobs {
                    ranked_hits[rank] = compare_pair(j, i);
                }
            } else {
                let min_jobs = (jobs.len() / threads.saturating_mul(2)).clamp(1, QUERIES_PER_TILE * 4);
                let results: Vec<_> = jobs.par_iter().with_min_len(min_jobs)
                    .filter_map(|&(i, j, rank)| compare_pair(j, i).map(|hit| (rank, hit)))
                    .collect();
                for (rank, hit) in results {
                    ranked_hits[rank] = Some(hit);
                }
            }
            hits.extend(ranked_hits.drain(..).flatten());
        }
        hits
    };

    // The writer ranks hits by query-contig name within each original flush
    // interval. Visit those names in order so ranked groups can be released
    // early, keeping equal names together even when they come from different files.
    let mut append = false;
    let queries: Vec<_> = (0..query_sketches.len()).collect();
    let use_query_batch = (threads <= 2 || reference_tiling)
        && ref_sketches.len() >= 32
        && query_sketches.len() > 1;
    let window = if use_query_batch { threads.max(QUERIES_PER_TILE) } else { threads };
    let mut processed = 0;
    for block in queries.chunks(INTERMEDIATE_WRITE_COUNT) {
        let mut order = block.to_vec();
        order.sort_by(|&a, &b| query_sketches[a].contigs.first().cmp(&query_sketches[b].contigs.first()));
        let mut remaining = order.as_slice();
        while !remaining.is_empty() {
            let mut end = window.min(remaining.len());
            while end < remaining.len() && query_sketches[remaining[end]].contigs.first()
                == query_sketches[remaining[end - 1]].contigs.first() {
                end += 1;
            }
            let hits: Vec<_> = if use_query_batch {
                compare_in_tiles(&remaining[..end])
            } else {
                remaining[..end].par_iter().map(compare_query).flatten_iter().collect()
            };
            file_io::write_query_ref_list(&hits, &command_params.out_file_name, command_params.max_results,
                sketch_params.use_aa, command_params.est_ci, command_params.detailed_out, append);
            append = true;
            remaining = &remaining[end..];
            if processed / 100 != (processed + end) / 100 {
                info!("{} query sequences processed.", processed + end);
            }
            processed += end;
        }
    }
    info!("ANI calculation time: {}", now.elapsed().as_secs_f32());
}
