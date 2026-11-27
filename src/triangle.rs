use crate::chain;
use crate::file_io;
use crate::params::*;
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
    let flats: Vec<chain::FlatSeeds> = ref_sketches.par_iter_mut().map(chain::FlatSeeds::take_from_sketch).collect();
    let ref_sketches = ref_sketches;
    let matrix_rows = Mutex::new(vec![FxHashMap::default(); if command_params.sparse { 0 } else { ref_sketches.len() }]);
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

    (0..ref_sketches.len() - 1)
        .into_par_iter()
        .for_each(|i| {
            let ref_sketch_i = &ref_sketches[i];
            let screened_refs = if command_params.sparse {
                // Preserve the existing sparse row emission order.
                screen::screen_refs(
                    screen_val, &kmer_to_sketch, ref_sketch_i, &sketch_params,
                    &ref_sketches, command_params.rescue_small,
                ).into_iter().filter(|&j| j > i).collect()
            } else {
                screen::screen_triangle_row(
                    screen_val, &kmer_to_sketch, &ref_sketches, i,
                    sketch_params.use_aa, command_params.rescue_small,
                )
            };
            debug!(
                "{} has {} refs passing screening.",
                ref_sketch_i.file_name,
                screened_refs.len()
            );
            let map_params = chain::map_params_from_sketch(
                ref_sketch_i, sketch_params.use_aa, &command_params, &None,
            );
            let mut row: Vec<_> = screened_refs.into_par_iter().filter_map(|j| {
                let result = chain::chain_seeds_impl(
                    ref_sketch_i, &ref_sketches[j], Some((&flats[i], &flats[j])), map_params, command_params.sparse,
                );
                (result.ani > 0.1).then_some((j, result))
            }).collect();
            if let Some(model) = &model_opt {
                regression::predict_row(row.iter_mut().map(|(_, result)| result), model);
                row.retain(|(_, result)| result.ani > 0.1);
            }
            if !command_params.sparse {
                let cells = row.into_iter().map(|(col, hit)| (col, MatrixCell::from(&hit))).collect();
                matrix_rows.lock().unwrap()[i] = cells;
            } else if !row.is_empty() {
                let mut entries = FxHashMap::default();
                for (j, result) in row {
                    entries.insert(j, result);
                }
                anis.lock().unwrap().insert(i, entries);
            }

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
        let rows = matrix_rows.into_inner().unwrap();
        file_io::write_matrix(
            &ref_sketches,
            &command_params.out_file_name,
            command_params.individual_contig_r,
            command_params.full_matrix,
            command_params.diagonal,
            command_params.distance,
            |i, j| rows[i].get(&j).copied(),
        );
    }
    info!("ANI triangle time: {}", now.elapsed().as_secs_f32());
}
