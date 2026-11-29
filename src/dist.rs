use crate::chain;
use crate::regression;
use crate::file_io;
use crate::params::*;
use crate::profile::Profile;
use crate::screen;
use crate::types::*;
use log::*;
use rayon::prelude::*;
use std::sync::Mutex;
use std::time::Instant;

pub fn dist(command_params: CommandParams, mut sketch_params: SketchParams) {
    let ref_sketches;
    let query_params;
    let query_sketches;
    let now = Instant::now();
    if command_params.refs_are_sketch {
        let new_sketch_params;
        info!("Sketches detected.");
        (new_sketch_params, ref_sketches) = file_io::sketches_from_sketch(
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
        (query_params, query_sketches) =
            file_io::sketches_from_sketch(&command_params.query_files);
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

    // MetaRef patch: flatten every sketch's k-mer table once (k-mer-sorted arrays) so each pair
    // merges two sorted lists instead of probing a hash map per k-mer. The maps are dropped
    // afterwards; nothing in this command reads them again.
    let mut ref_sketches = ref_sketches;
    let mut query_sketches = query_sketches;
    let ref_flats: Vec<chain::FlatSeeds> = ref_sketches.par_iter().map(chain::FlatSeeds::from_sketch).collect();
    let query_flats: Vec<chain::FlatSeeds> = query_sketches.par_iter().map(chain::FlatSeeds::from_sketch).collect();
    for s in ref_sketches.iter_mut() { s.kmer_seeds_k = None; }
    for s in query_sketches.iter_mut() { s.kmer_seeds_k = None; }
    let ref_sketches = ref_sketches;
    let query_sketches = query_sketches;
    info!("Generating sketch time: {}", now.elapsed().as_secs_f32());
    let now = Instant::now();
    let js = (0..query_sketches.len())
        .into_iter()
        .collect::<Vec<usize>>();
    let anis: Mutex<Vec<AniEstResult>> = Mutex::new(vec![]);
    let counter: Mutex<usize> = Mutex::new(0);
    let first_write: Mutex<bool> = Mutex::new(true);
    #[cfg(feature = "cuda")]
    let tiled = chain::tiled_cuda_enabled();
    #[cfg(not(feature = "cuda"))]
    let tiled = false;
    let profile = Profile::new(command_params.screen);
    let profile = if tiled && profile.is_some() {
        warn!("SKANI_PROFILE per-pair timings are unavailable in batched CUDA modes");
        None
    } else {
        profile
    };
    let record_result = |(): (), result: AniEstResult| {
        if result.ani > 0.1 {
            anis.lock().unwrap().push(result);
        }
    };
    let screening_pair = |i: usize, j: usize| {
        Profile::screen(profile.as_ref(), || {
            screen::check_markers_quickly(
                &query_sketches[j],
                &ref_sketches[i],
                screen_val,
                command_params.rescue_small,
            )
        })
    };
    let screening_refs = |j: usize| {
        Profile::screen(profile.as_ref(), || {
            screen::screen_refs(
                screen_val,
                &kmer_to_sketch,
                &query_sketches[j],
                &sketch_params,
                &ref_sketches,
                command_params.rescue_small,
            )
        })
    };
    let pair_params = |i: usize| {
        chain::map_params_from_sketch(
            &ref_sketches[i],
            sketch_params.use_aa,
            &command_params,
            &model_opt,
        )
    };
    let finish_query = || {
        let c;
        {
            let mut locked = counter.lock().unwrap();
            *locked += 1;
            c = *locked;
        }
        if c % 100 == 0 && c != 0{
            info!("{} query sequences processed.", c);
            if c % INTERMEDIATE_WRITE_COUNT == 0 && c != 0{
                info!("Writing results for {} query sequences.", INTERMEDIATE_WRITE_COUNT);
                let moved_anis: Vec<AniEstResult>;
                {
                let mut locked = anis.lock().unwrap();
                moved_anis = std::mem::take(&mut locked);
                }
                let mut fw = first_write.lock().unwrap();
                file_io::write_query_ref_list(
                    &moved_anis,
                    &command_params.out_file_name,
                    command_params.max_results,
                    sketch_params.use_aa,
                    command_params.est_ci,
                    command_params.detailed_out,
                    !*fw
                );
                if *fw == true{
                    *fw = false;
                }
            }
        }
    };
    let compare_untiled = || {
        js.par_iter().copied().for_each(|j| {
            let compare = |i| {
                let result = chain::chain_seeds_flat_profiled(
                    &ref_sketches[i],
                    &query_sketches[j],
                    &ref_flats[i],
                    &query_flats[j],
                    pair_params(i),
                    profile.as_ref(),
                );
                record_result((), result);
            };
            if command_params.screen {
                screening_refs(j).into_par_iter().for_each(compare);
            } else {
                (0..ref_sketches.len()).into_par_iter().for_each(|i| {
                    if screening_pair(i, j) {
                        compare(i);
                    }
                });
            }
            finish_query();
        });
    };

    if tiled {
        #[cfg(feature = "cuda")]
        {
            let mut batch = chain::TiledPairs::new();
            let mut emit = record_result;
            let width = if command_params.screen {
                batch.screening_lookahead(ref_sketches.len())
            } else {
                chain::QUERY_WINDOW_SIZE
            };
            for lookahead in js.chunks(width) {
                let candidates = lookahead.par_iter().map(|&j| {
                    let references = if command_params.screen {
                        screening_refs(j).into_iter().collect()
                    } else {
                        (0..ref_sketches.len()).into_par_iter()
                            .filter(|&i| screening_pair(i, j))
                            .collect()
                    };
                    (j, references)
                }).collect::<Vec<_>>();
                let mut candidates = candidates.into_iter();
                for queries in lookahead.chunks(chain::QUERY_WINDOW_SIZE) {
                    let window = candidates.by_ref().take(queries.len());
                    chain::for_each_candidate_window(window, |j, i| {
                        batch.push((), chain::TiledPair {
                            reference: &ref_sketches[i],
                            query: &query_sketches[j],
                            reference_flat: &ref_flats[i],
                            query_flat: &query_flats[j],
                            map_params: pair_params(i),
                        }, &mut emit);
                    });
                    for &j in queries {
                        // Commit this block before progress reporting can write it.
                        if (j + 1) % 100 == 0 {
                            batch.flush(&mut emit);
                        }
                        finish_query();
                    }
                }
            }
            batch.flush(&mut emit);
        }
    } else {
        compare_untiled();
    }
    if let Some(profile) = profile {
        profile.report("dist", ref_sketches.len() as u128 * query_sketches.len() as u128);
    }
    let anis = anis.into_inner().unwrap();
    
    file_io::write_query_ref_list(
        &anis,
        &command_params.out_file_name,
        command_params.max_results,
        sketch_params.use_aa,
        command_params.est_ci,
        command_params.detailed_out,
        !*first_write.lock().unwrap()
    );
    info!("ANI calculation time: {}", now.elapsed().as_secs_f32());
}
