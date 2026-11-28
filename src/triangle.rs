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

    let profile = Profile::new(true);
    (0..ref_sketches.len() - 1)
        .collect::<Vec<usize>>()
        .into_par_iter()
        .for_each(|i| {
            let ref_sketch_i = &ref_sketches[i];
            let screened_refs = Profile::screen(profile.as_ref(), || {
                screen::screen_refs(
                    screen_val,
                    &kmer_to_sketch,
                    ref_sketch_i,
                    &sketch_params,
                    &ref_sketches,
                    command_params.rescue_small,
                )
            });
            debug!(
                "{} has {} refs passing screening.",
                ref_sketch_i.file_name,
                screened_refs.len()
            );
            screened_refs.into_par_iter().for_each(|j| {
                if j > i {
                    let map_params = chain::map_params_from_sketch(
                        ref_sketch_i,
                        sketch_params.use_aa,
                        &command_params,
                        &model_opt 
                    );
                    let ref_sketch_j = &ref_sketches[j];
                    let ani_res = chain::chain_seeds_flat_profiled(
                        ref_sketch_i,
                        ref_sketch_j,
                        &flats[i],
                        &flats[j],
                        map_params,
                        profile.as_ref(),
                    );
                    if ani_res.ani > 0.1 {
                        let mut locked = anis.lock().unwrap();
                        let mapi = locked.entry(i).or_insert(FxHashMap::default());
                        mapi.insert(j, ani_res);
                    }
                }
            });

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

            //
        });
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
