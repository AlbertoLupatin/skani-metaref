use crate::chain;
use crate::file_io;
use crate::params::*;
use crate::profile::Profile;
use crate::regression;
use crate::screen;
use crate::types::*;
use fxhash::FxHashMap;
use log::*;
use rayon::prelude::*;
use std::sync::Mutex;
use std::time::Instant;

pub fn triangle(command_params: CommandParams, mut sketch_params: SketchParams) {
    let ref_sketches;
    let now = Instant::now();
    if command_params.refs_are_sketch {
        info!("Sketches detected.");
        let param_and_sketches = file_io::sketches_from_sketch(&command_params.ref_files);
        if param_and_sketches.0.c != sketch_params.c || param_and_sketches.0.marker_c != sketch_params.marker_c {
            warn!("Input parameter c = {}, m = {} is not equal to the sketch parameter c = {},m = {}. Using sketch parameters.", sketch_params.c, sketch_params.marker_c, param_and_sketches.0.c, param_and_sketches.0.marker_c);
        }
        ref_sketches = param_and_sketches.1;
        sketch_params = param_and_sketches.0;
    } else if command_params.individual_contig_r {
        ref_sketches = file_io::fastx_to_multiple_sketch_rewrite(
            &command_params.ref_files,
            &sketch_params,
            true,
        );
    } else {
        ref_sketches = file_io::fastx_to_sketches(&command_params.ref_files, &sketch_params, true);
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
    let anis: Mutex<FxHashMap<usize, FxHashMap<usize, AniEstResult>>> =
        Mutex::new(FxHashMap::default());

    if ref_sketches.is_empty() {
        error!("No genomes/sketches found.");
        std::process::exit(1)
    }
    let kmer_to_sketch = screen::kmer_to_sketch_from_refs(&ref_sketches);
    // MetaRef patch: see dist.rs -- k-mer tables flattened once per sketch, maps dropped.
    let mut ref_sketches = ref_sketches;
    let flats: Vec<chain::FlatSeeds> = ref_sketches.par_iter().map(chain::FlatSeeds::from_sketch).collect();
    for s in ref_sketches.iter_mut() { s.kmer_seeds_k = None; }
    let ref_sketches = ref_sketches;
    let counter: Mutex<usize> = Mutex::new(0);
    let first: Mutex<bool> = Mutex::new(true);

    let model_opt = regression::get_model(sketch_params.c, command_params.learned_ani);
    if model_opt.is_some() {
        info!("{}", LEARNED_INFO_HELP);
    }

    let num_rescue = ref_sketches.iter().filter(|x| x.marker_seeds.len() < 20).count();
    if num_rescue > 1000 {
        if command_params.rescue_small && ref_sketches.len() > 2000 {
            warn!("> 1000 genomes with < 20 markers are detected. Consider decreasing -m value and/or using --faster-small for faster calculations.");
        }
    }

    #[cfg(feature = "cuda")]
    let tiled = chain::tiled_cuda_enabled();
    #[cfg(not(feature = "cuda"))]
    let tiled = false;
    let profile = Profile::new(true);
    let profile = if tiled && profile.is_some() {
        warn!("SKANI_PROFILE per-pair timings are unavailable in batched CUDA modes");
        None
    } else {
        profile
    };
    let record_result = |(i, j), result: AniEstResult| {
        if result.ani > 0.1 {
            let mut locked = anis.lock().unwrap();
            locked.entry(i).or_insert_with(FxHashMap::default).insert(j, result);
        }
    };
    let screening_refs = |i: usize| {
        let screened = Profile::screen(profile.as_ref(), || {
            screen::screen_refs(
                screen_val,
                &kmer_to_sketch,
                &ref_sketches[i],
                &sketch_params,
                &ref_sketches,
                command_params.rescue_small,
            )
        });
        debug!("{} has {} refs passing screening.", ref_sketches[i].file_name, screened.len());
        screened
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
        if c % 100 == 0 && c != 0 {
            info!("{} query sequences processed.", c);
            if c % INTERMEDIATE_WRITE_COUNT == 0 && c != 0 && command_params.sparse{
                let moved_anis: FxHashMap<_,_>;
                {
                    let mut locked = anis.lock().unwrap();
                    moved_anis = std::mem::take(&mut locked);
                    let mut locked = first.lock().unwrap();
                    info!("Writing results for {} query sequences.", INTERMEDIATE_WRITE_COUNT);
                    file_io::write_sparse_matrix(
                        &moved_anis,
                        &ref_sketches,
                        &command_params.out_file_name,
                        sketch_params.use_aa,
                        command_params.est_ci,
                        command_params.detailed_out,
                        command_params.diagonal,
                        !*locked,
                    );
                    if *locked == true {
                        *locked = false;
                    }
                }
            }
        }

    };
    let compare_untiled = || {
        (0..ref_sketches.len() - 1).into_par_iter().for_each(|i| {
            screening_refs(i).into_par_iter().filter(|&j| j > i).for_each(|j| {
                let result = chain::chain_seeds_flat_profiled(
                    &ref_sketches[i],
                    &ref_sketches[j],
                    &flats[i],
                    &flats[j],
                    pair_params(i),
                    profile.as_ref(),
                );
                record_result((i, j), result);
            });
            finish_query();
        });
    };

    if tiled {
        #[cfg(feature = "cuda")]
        {
            let mut batch = chain::TiledPairs::new();
            let mut emit = record_result;
            let indices: Vec<_> = (0..ref_sketches.len() - 1).collect();
            let width = batch.screening_lookahead(ref_sketches.len());
            for lookahead in indices.chunks(width) {
                let candidates = lookahead.par_iter().map(|&i| {
                    let refs = screening_refs(i).into_iter().filter(|&j| j > i).collect();
                    (i, refs)
                }).collect::<Vec<_>>();
                let mut candidates = candidates.into_iter();
                for queries in lookahead.chunks(chain::QUERY_WINDOW_SIZE) {
                    let window = candidates.by_ref().take(queries.len());
                    chain::for_each_candidate_window(window, |i, j| {
                        batch.push((i, j), chain::TiledPair {
                            reference: &ref_sketches[i],
                            query: &ref_sketches[j],
                            reference_flat: &flats[i],
                            query_flat: &flats[j],
                            map_params: pair_params(i),
                        }, &mut emit);
                    });
                    for &i in queries {
                        if (i + 1) % 100 == 0 {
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
        let n = ref_sketches.len() as u128;
        profile.report("triangle", n * (n - 1) / 2);
    }
    let anis = anis.into_inner().unwrap();

    if command_params.sparse {
        file_io::write_sparse_matrix(
            &anis,
            &ref_sketches,
            &command_params.out_file_name,
            sketch_params.use_aa,
            command_params.est_ci,
            command_params.detailed_out,
            command_params.diagonal,
            !*first.lock().unwrap(),
        );
    } else {
        file_io::write_phyllip_matrix(
            &anis,
            &ref_sketches,
            &command_params.out_file_name,
            command_params.individual_contig_r,
            command_params.full_matrix,
            command_params.diagonal,
            sketch_params.use_aa,
            command_params.distance,
        );
    }
    info!("ANI triangle time: {}", now.elapsed().as_secs_f32());
}
