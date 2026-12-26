use pyo3::prelude::*;

mod ai_distill;
mod cadence;
mod classical;
mod demographics;
mod features_v2;
mod ngrams;
mod prosody;
mod reddit;
mod reddit_en;
mod retrieval;
mod skeleton;
mod skeleton_en;
mod spectrogram;
mod tfidf;
mod vert;

#[pymodule]
fn stylo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<skeleton::RustSkeletonTokenizer>()?;
    m.add_class::<skeleton_en::RustEnglishSkeletonTokenizer>()?;
    m.add_function(wrap_pyfunction!(vert::parse_vert_to_text, m)?)?;
    m.add_function(wrap_pyfunction!(vert::parse_vert_batch, m)?)?;
    m.add_function(wrap_pyfunction!(cadence::compute_mattr, m)?)?;
    m.add_function(wrap_pyfunction!(cadence::compute_cadence_stats, m)?)?;
    m.add_function(wrap_pyfunction!(ngrams::extract_fixed_vocab_counts, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::extract_ai_distill_batch, m)?)?;
    m.add_function(wrap_pyfunction!(ai_distill::extract_shuffle_excess_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::extract_prosodic_features, m)?)?;
    m.add_function(wrap_pyfunction!(prosody::extract_prosodic_batch, m)?)?;
    m.add_function(wrap_pyfunction!(reddit::clean_reddit_comment_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit::clean_reddit_comments_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit_en::clean_reddit_en_comment_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reddit_en::clean_reddit_en_comments_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::symz_topk, m)?)?;
    m.add_function(wrap_pyfunction!(retrieval::csls_topk, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_gender_v2_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_gender_v2_batch, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_region_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_region_batch, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_age_streams, m)?)?;
    m.add_function(wrap_pyfunction!(demographics::extract_age_batch, m)?)?;
    m.add_function(wrap_pyfunction!(classical::zscore_by_corpus, m)?)?;
    m.add_function(wrap_pyfunction!(classical::rank_probit_transform, m)?)?;
    m.add_function(wrap_pyfunction!(classical::classical_similarity_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(classical::general_impostors_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(classical::symz_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(features_v2::extract_features_v2_batch, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::extract_spectrogram_soft_batch, m)?)?;
    m.add_function(wrap_pyfunction!(spectrogram::extract_spectrogram_3scale_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::fit_tfidf_vocab_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::transform_tfidf_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::fit_standard_scaler_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tfidf::standardize_clip_l2_rs, m)?)?;
    Ok(())
}
