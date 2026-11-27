use crate::types::*;
use crate::model;
use crate::params::*;
use gbdt::decision_tree::Data;
use gbdt::gradient_boost::GBDT;
use log::*;

pub fn use_learned_ani(c: usize, individual_contig_q: bool, individual_contig_r: bool, median: bool) -> bool {
    c >= 70 && !individual_contig_q && !individual_contig_r && !median 
}

pub fn get_model(c: usize, learned_ani: bool) -> Option<GBDT>{
    let model: Option<GBDT>;
    if learned_ani {
        if (c as i32 - 125 as i32).abs() < (c as i32 - 200 as i32).abs(){
            debug!("Using C125 regression model.");
            model = Some(serde_json::from_str(model::MODEL).unwrap());
        }
        else{
            debug!("Using C200 regression model.");
            model = Some(serde_json::from_str(model::MODEL_C200).unwrap());
        }
    }
    else{
        model = None;
    }
    model
}

fn prediction_data(result: &AniEstResult) -> Option<Data> {
    if !(result.ani > 0.9 && result.total_bases_covered > TOTAL_BASES_REGRESS_CUTOFF as GnPosition) {
        return None;
    }
    let (first, second) = if result.quant_50_contig_len_r > result.quant_50_contig_len_q {
        (result.quant_90_contig_len_r, result.quant_90_contig_len_q)
    } else {
        (result.quant_90_contig_len_q, result.quant_90_contig_len_r)
    };
    Some(Data::new_test_data(
        vec![result.ani * 100., result.std, first, second, result.avg_chain_int_len as f32],
        None,
    ))
}

fn apply_prediction(result: &mut AniEstResult, prediction: f32) {
    if prediction < 100. {
        let ani = prediction / 100.;
        result.ci_upper = (result.ci_upper - result.ani) + ani;
        result.ci_lower = (result.ci_lower - result.ani) + ani;
        result.ani = ani;
    }
}

pub fn predict_from_ani_res(result: &mut AniEstResult, model: &GBDT) {
    if let Some(data) = prediction_data(result) {
        apply_prediction(result, model.predict(&vec![data])[0]);
    }
}

pub(crate) fn predict_row<'a>(results: impl Iterator<Item = &'a mut AniEstResult>, model: &GBDT) {
    let (targets, data): (Vec<_>, Vec<_>) = results.filter_map(|result| {
        prediction_data(result).map(|features| (result, features))
    }).unzip();
    if !data.is_empty() {
        for (result, prediction) in targets.into_iter().zip(model.predict(&data)) {
            apply_prediction(result, prediction);
        }
    }
}
