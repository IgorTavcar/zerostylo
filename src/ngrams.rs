use ahash::AHashMap;
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Count fixed-vocabulary character or word n-grams in parallel (`mode`: `"char"` or `"word"`).
///
/// Returns `float32[N, V]` where `V = max(vocab.values()) + 1`.
#[pyfunction]
#[pyo3(signature = (texts, vocab, ngram_min=3, ngram_max=5, mode="char"))]
pub fn extract_fixed_vocab_counts<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    vocab: std::collections::HashMap<String, usize>,
    ngram_min: usize,
    ngram_max: usize,
    mode: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let v_dim = vocab.values().copied().max().map(|m| m + 1).unwrap_or(0);
    let vmap: AHashMap<String, usize> = vocab.into_iter().collect();
    let is_char = match mode {
        "char" => true,
        "word" => false,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mode must be 'char' or 'word'",
            ))
        }
    };
    let n_docs = texts.len();

    let flat: Vec<f32> = py.allow_threads(|| {
        let rows: Vec<Vec<f32>> = texts
            .par_iter()
            .map(|text| {
                let mut row = vec![0.0f32; v_dim];
                if v_dim == 0 || text.is_empty() {
                    return row;
                }
                if is_char {
                    let lower = text.to_lowercase();
                    let char_bytes: Vec<usize> = lower
                        .char_indices()
                        .map(|(idx, _)| idx)
                        .chain(std::iter::once(lower.len()))
                        .collect();
                    let n_ch = char_bytes.len().saturating_sub(1);
                    for n in ngram_min..=ngram_max {
                        if n == 0 || n_ch < n {
                            continue;
                        }
                        for i in 0..=(n_ch - n) {
                            let gram = &lower[char_bytes[i]..char_bytes[i + n]];
                            if let Some(&col) = vmap.get(gram) {
                                row[col] += 1.0;
                            }
                        }
                    }
                } else {
                    let lower = text.to_lowercase();
                    let tokens: Vec<&str> = lower.split_whitespace().collect();
                    let n_tok = tokens.len();
                    let mut buf = String::with_capacity(64);
                    for n in ngram_min..=ngram_max {
                        if n == 0 || n_tok < n {
                            continue;
                        }
                        for i in 0..=(n_tok - n) {
                            if n == 1 {
                                if let Some(&col) = vmap.get(tokens[i]) {
                                    row[col] += 1.0;
                                }
                            } else {
                                buf.clear();
                                for j in 0..n {
                                    if j > 0 {
                                        buf.push(' ');
                                    }
                                    buf.push_str(tokens[i + j]);
                                }
                                if let Some(&col) = vmap.get(buf.as_str()) {
                                    row[col] += 1.0;
                                }
                            }
                        }
                    }
                }
                row
            })
            .collect();

        let mut out = Vec::with_capacity(n_docs * v_dim);
        for r in rows {
            out.extend(r);
        }
        out
    });

    Ok(PyArray1::from_vec(py, flat)
        .reshape([n_docs, v_dim])
        .unwrap())
}
