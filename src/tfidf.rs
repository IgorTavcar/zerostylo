use ahash::AHashMap;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

fn extract_doc_terms(
    text: &str,
    analyzer: &str,
    ngram_min: usize,
    ngram_max: usize,
) -> Vec<String> {
    let mut terms = Vec::new();
    if analyzer == "word" {
        let words: Vec<&str> = text.split_whitespace().collect();
        let nw = words.len();
        for i in 0..nw {
            let max_n = ngram_max.min(nw - i);
            if ngram_min > max_n {
                continue;
            }
            let mut buf = String::new();
            for l in 1..=max_n {
                if l > 1 {
                    buf.push(' ');
                }
                buf.push_str(words[i + l - 1]);
                if l >= ngram_min {
                    terms.push(buf.clone());
                }
            }
        }
    } else if analyzer == "char_wb" {
        for word in text.split_whitespace() {
            let mut chars: Vec<char> = Vec::with_capacity(word.len() + 2);
            chars.push(' ');
            chars.extend(word.chars());
            chars.push(' ');
            let nc = chars.len();
            for l in ngram_min..=ngram_max {
                if l > nc {
                    continue;
                }
                for i in 0..=(nc - l) {
                    let s: String = chars[i..i + l].iter().collect();
                    terms.push(s);
                }
            }
        }
    }
    terms
}

/// Fit a TF-IDF vocabulary and IDF vector (`analyzer="word"` or `"char_wb"`).
///
/// Returns `(vocab: list[str], idf: float32[V])`.
#[pyfunction]
#[pyo3(signature = (texts, analyzer="word", ngram_min=1, ngram_max=2, max_features=2500))]
pub fn fit_tfidf_vocab_rs<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    analyzer: &str,
    ngram_min: usize,
    ngram_max: usize,
    max_features: usize,
) -> PyResult<(Vec<String>, Bound<'py, PyArray1<f32>>)> {
    if !matches!(analyzer, "word" | "char_wb") {
        return Err(PyValueError::new_err(format!("Unsupported analyzer '{analyzer}'")));
    }
    let n_docs = texts.len();
    let analyzer_s = analyzer.to_string();

    let per_doc_counts: Vec<AHashMap<String, u32>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let mut m: AHashMap<String, u32> = AHashMap::new();
                for term in extract_doc_terms(t, &analyzer_s, ngram_min, ngram_max) {
                    *m.entry(term).or_insert(0) += 1;
                }
                m
            })
            .collect()
    });

    let mut total_tf: AHashMap<String, u64> = AHashMap::new();
    let mut doc_df: AHashMap<String, u32> = AHashMap::new();
    for m in &per_doc_counts {
        for (term, &cnt) in m {
            *total_tf.entry(term.clone()).or_insert(0) += cnt as u64;
            *doc_df.entry(term.clone()).or_insert(0) += 1;
        }
    }

    let mut ranked: Vec<(u64, String)> = total_tf
        .into_iter()
        .map(|(term, tf)| (tf, term))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if ranked.len() > max_features {
        ranked.truncate(max_features);
    }
    let mut vocab: Vec<String> = ranked.into_iter().map(|(_, t)| t).collect();
    vocab.sort_unstable();

    let idf_vec: Vec<f32> = vocab
        .iter()
        .map(|t| {
            let df = *doc_df.get(t).unwrap_or(&0) as f64;
            (((1.0 + n_docs as f64) / (1.0 + df)).ln() + 1.0) as f32
        })
        .collect();

    Ok((vocab, PyArray1::from_vec(py, idf_vec)))
}

/// Transform documents into a dense TF-IDF matrix (`float32[N, V]`) using a fitted vocab and IDF.
#[pyfunction]
#[pyo3(signature = (texts, vocab, idf, analyzer="word", ngram_min=1, ngram_max=2, sublinear_tf=true))]
pub fn transform_tfidf_batch_rs<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    vocab: Vec<String>,
    idf: PyReadonlyArray1<'py, f32>,
    analyzer: &str,
    ngram_min: usize,
    ngram_max: usize,
    sublinear_tf: bool,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !matches!(analyzer, "word" | "char_wb") {
        return Err(PyValueError::new_err(format!("Unsupported analyzer '{analyzer}'")));
    }
    let idf_slice = idf.as_slice()?;
    let n_feats = vocab.len();
    if idf_slice.len() != n_feats {
        return Err(PyValueError::new_err("vocab and idf lengths must match"));
    }
    let mut vmap: AHashMap<String, usize> = AHashMap::with_capacity(n_feats);
    for (idx, term) in vocab.into_iter().enumerate() {
        vmap.insert(term, idx);
    }
    let analyzer_s = analyzer.to_string();

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let mut counts: AHashMap<usize, u32> = AHashMap::new();
                for term in extract_doc_terms(t, &analyzer_s, ngram_min, ngram_max) {
                    if let Some(&col) = vmap.get(term.as_str()) {
                        *counts.entry(col).or_insert(0) += 1;
                    }
                }
                let mut row = vec![0.0f32; n_feats];
                let mut norm_sq = 0.0f64;
                for (col, cnt) in counts {
                    let tf = if sublinear_tf {
                        1.0 + (cnt as f64).ln()
                    } else {
                        cnt as f64
                    };
                    let val = tf * (idf_slice[col] as f64);
                    row[col] = val as f32;
                    norm_sq += val * val;
                }
                if norm_sq > 0.0 {
                    let inv = (1.0 / norm_sq.sqrt()) as f32;
                    for v in &mut row {
                        *v *= inv;
                    }
                }
                row
            })
            .collect()
    });

    let arr = PyArray2::zeros(py, [rows.len(), n_feats], false);
    unsafe {
        let sl = arr.as_slice_mut()?;
        for (i, r) in rows.iter().enumerate() {
            sl[i * n_feats..(i + 1) * n_feats].copy_from_slice(r);
        }
    }
    Ok(arr)
}

/// Fit column-wise `(mean, std)` on a C-contiguous `float32[N, D]` matrix.
#[pyfunction]
pub fn fit_standard_scaler_rs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
    let x_view = x.as_array();
    let (n, d) = (x_view.nrows(), x_view.ncols());
    let x_slice = x_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Input array must be C-contiguous"))?;

    let (mu, sd) = py.allow_threads(|| {
        let nf = n.max(1) as f64;
        let mut mu_out = vec![0.0f32; d];
        let mut sd_out = vec![1.0f32; d];
        for j in 0..d {
            let mut sum = 0.0f64;
            for i in 0..n {
                sum += x_slice[i * d + j] as f64;
            }
            let m = sum / nf;
            let mut var_sum = 0.0f64;
            for i in 0..n {
                let diff = (x_slice[i * d + j] as f64) - m;
                var_sum += diff * diff;
            }
            let s = (var_sum / nf).sqrt();
            mu_out[j] = m as f32;
            sd_out[j] = if s > 0.0 { s as f32 } else { 1.0f32 };
        }
        (mu_out, sd_out)
    });

    Ok((PyArray1::from_vec(py, mu), PyArray1::from_vec(py, sd)))
}

/// Z-score, clip to `[-clip_val, clip_val]`, and L2-normalize each row (`float32[N, D]`, C-contiguous input).
#[pyfunction]
#[pyo3(signature = (x, mu, sd, clip_val=5.0))]
pub fn standardize_clip_l2_rs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    mu: PyReadonlyArray1<'py, f32>,
    sd: PyReadonlyArray1<'py, f32>,
    clip_val: f32,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let x_view = x.as_array();
    let (n, d) = (x_view.nrows(), x_view.ncols());
    let x_slice = x_view
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("Input array must be C-contiguous"))?;
    let mu_sl = mu.as_slice()?;
    let sd_sl = sd.as_slice()?;
    if mu_sl.len() != d || sd_sl.len() != d {
        return Err(PyValueError::new_err("mu/sd dimensions must match X ncols"));
    }

    let out_rows: Vec<Vec<f32>> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let row_in = &x_slice[i * d..(i + 1) * d];
                let mut row = Vec::with_capacity(d);
                let mut norm_sq = 0.0f64;
                for j in 0..d {
                    let s = if sd_sl[j] > 0.0 { sd_sl[j] } else { 1.0 };
                    let z = ((row_in[j] - mu_sl[j]) / s).clamp(-clip_val, clip_val);
                    row.push(z);
                    norm_sq += (z as f64) * (z as f64);
                }
                let inv = (1.0 / norm_sq.sqrt().max(1e-12)) as f32;
                for v in &mut row {
                    *v *= inv;
                }
                row
            })
            .collect()
    });

    let out_arr = PyArray2::zeros(py, [n, d], false);
    unsafe {
        let sl = out_arr.as_slice_mut()?;
        for (i, r) in out_rows.iter().enumerate() {
            sl[i * d..(i + 1) * d].copy_from_slice(r);
        }
    }
    Ok(out_arr)
}
