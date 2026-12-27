use ahash::AHashMap;
use numpy::{PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const FINE_BINS: usize = 16;

// Indices into STRUCTURAL_FEATURES (0..23)
const I_PUNCT_DOT: usize = 0;
const I_PUNCT_ELLIPSIS: usize = 1;
const I_PUNCT_COMMA: usize = 2;
const I_PUNCT_EXCL: usize = 3;
const I_PUNCT_EXCL_MULTI: usize = 4;
const I_PUNCT_QUEST: usize = 5;
const I_PUNCT_QUEST_MULTI: usize = 6;
const I_PUNCT_INTERROBANG: usize = 7;
const I_PUNCT_COLON: usize = 8;
const I_PUNCT_SEMICOLON: usize = 9;
const I_PUNCT_DASH: usize = 10;
const I_PUNCT_LPAREN: usize = 11;
const I_PUNCT_RPAREN: usize = 12;
const I_PUNCT_QUOTE: usize = 13;
const I_TWEET_NL: usize = 14;
const I_TWEET_NL_MULTI: usize = 15;
const I_TOK_ALLCAPS: usize = 16;
const I_TOK_INITCAP: usize = 17;
const I_TOK_DIGIT: usize = 18;
const I_TOK_EMOJI: usize = 19;
const I_WLEN_SHORT: usize = 20;
const I_WLEN_MED: usize = 21;
const I_WLEN_LONG: usize = 22;
const N_STRUCT: usize = 23;
const N_PUNCT: usize = 20;

pub const STRUCTURAL_FEATURE_NAMES: [&str; N_STRUCT] = [
    "PUNCT_DOT",
    "PUNCT_ELLIPSIS",
    "PUNCT_COMMA",
    "PUNCT_EXCL",
    "PUNCT_EXCL_MULTI",
    "PUNCT_QUEST",
    "PUNCT_QUEST_MULTI",
    "PUNCT_INTERROBANG",
    "PUNCT_COLON",
    "PUNCT_SEMICOLON",
    "PUNCT_DASH",
    "PUNCT_LPAREN",
    "PUNCT_RPAREN",
    "PUNCT_QUOTE",
    "TWEET_NL",
    "TWEET_NL_MULTI",
    "TOK_ALLCAPS",
    "TOK_INITCAP",
    "TOK_DIGIT",
    "TOK_EMOJI",
    "WLEN_SHORT",
    "WLEN_MED",
    "WLEN_LONG",
];

/// Return the 23 ordered structural feature names leading every spectrogram matrix.
#[pyfunction]
pub fn spectrogram_structural_names() -> Vec<String> {
    STRUCTURAL_FEATURE_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn is_sl_en_alpha(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(c, 'Č' | 'č' | 'Š' | 'š' | 'Ž' | 'ž' | 'Ć' | 'ć' | 'Đ' | 'đ')
}

fn is_emoji_char(c: char) -> bool {
    let u = c as u32;
    (0x1F300..=0x1FAFF).contains(&u) || (0x2600..=0x27BF).contains(&u)
}

fn is_sent_next_char(c: char) -> bool {
    c.is_ascii_uppercase()
        || c.is_ascii_digit()
        || matches!(c, 'Č' | 'Š' | 'Ž' | 'Ć' | 'Đ' | '"' | '„' | '«' | '(')
}

fn split_sentences(chunk: &str, min_chars: usize) -> Vec<String> {
    let chars: Vec<char> = chunk.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], '.' | '!' | '?' | '…') && i + 1 < n && chars[i + 1].is_whitespace() {
            let mut j = i + 1;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            if j < n && is_sent_next_char(chars[j]) {
                let s: String = chars[start..=i].iter().collect();
                let trimmed = s.trim();
                if trimmed.chars().count() >= min_chars {
                    out.push(trimmed.to_string());
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    if start < n {
        let s: String = chars[start..].iter().collect();
        let trimmed = s.trim();
        if trimmed.chars().count() >= min_chars {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn split_clauses(sent: &str, min_chars: usize) -> Vec<String> {
    let chars: Vec<char> = sent.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if matches!(chars[i], ',' | ';' | ':') && i + 1 < n && chars[i + 1].is_whitespace() {
            let mut j = i + 1;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            let s: String = chars[start..=i].iter().collect();
            let trimmed = s.trim();
            if trimmed.chars().count() >= min_chars {
                out.push(trimmed.to_string());
            }
            start = j;
            i = j;
            continue;
        }
        if chars[i].is_whitespace() {
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            if j < n && matches!(chars[j], '–' | '—') && j + 1 < n && chars[j + 1].is_whitespace() {
                let mut k = j + 1;
                while k < n && chars[k].is_whitespace() {
                    k += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let trimmed = s.trim();
                if trimmed.chars().count() >= min_chars {
                    out.push(trimmed.to_string());
                }
                start = k;
                i = k;
                continue;
            }
        }
        i += 1;
    }
    if start < n {
        let s: String = chars[start..].iter().collect();
        let trimmed = s.trim();
        if trimmed.chars().count() >= min_chars {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn iter_text_units(text: &str, unit: &str, min_chars: usize) -> Vec<String> {
    if unit == "tweet" {
        return text
            .lines()
            .map(|l| l.trim())
            .filter(|l| l.chars().count() >= min_chars)
            .map(|l| l.to_string())
            .collect();
    }
    let mut out = Vec::new();
    for line in text.lines() {
        let ln = line.trim();
        if ln.is_empty() {
            continue;
        }
        for chunk in ln.split('¤') {
            let c = chunk.trim();
            if c.chars().count() < min_chars {
                continue;
            }
            for sent in split_sentences(c, min_chars) {
                if unit == "sentence" {
                    out.push(sent);
                } else {
                    out.extend(split_clauses(&sent, min_chars));
                }
            }
        }
    }
    out
}

struct SpecTables {
    n_features: usize,
    word_map: AHashMap<String, usize>,
    suf_map: AHashMap<String, usize>,
    pre_map: AHashMap<String, usize>,
    has_morph: bool,
    p_soft: Vec<f32>, // FINE_BINS * n_bins
    n_bins: usize,
}

impl SpecTables {
    fn new(
        words: Vec<String>,
        morph_suffixes: Vec<String>,
        morph_prefixes: Vec<String>,
        n_bins: usize,
    ) -> Self {
        let mut word_map = AHashMap::with_capacity(words.len());
        let mut idx = N_STRUCT;
        for w in words {
            word_map.insert(w, idx);
            idx += 1;
        }
        let has_morph = !morph_suffixes.is_empty() || !morph_prefixes.is_empty();
        let mut suf_map = AHashMap::with_capacity(morph_suffixes.len());
        for s in morph_suffixes {
            suf_map.insert(s, idx);
            idx += 1;
        }
        let mut pre_map = AHashMap::with_capacity(morph_prefixes.len());
        for p in morph_prefixes {
            pre_map.insert(p, idx);
            idx += 1;
        }
        let mut p_soft = vec![0.0f32; FINE_BINS * n_bins];
        if n_bins == 1 {
            for j in 0..FINE_BINS {
                p_soft[j] = 1.0;
            }
        } else {
            for j in 0..FINE_BINS {
                let p_c = (j as f64 + 0.5) / (FINE_BINS as f64);
                let scaled = p_c * ((n_bins - 1) as f64);
                let b0 = (scaled.floor() as usize).min(n_bins - 1);
                let frac = scaled - (b0 as f64);
                if b0 >= n_bins - 1 {
                    p_soft[j * n_bins + (n_bins - 1)] = 1.0;
                } else {
                    p_soft[j * n_bins + b0] = (1.0 - frac) as f32;
                    p_soft[j * n_bins + b0 + 1] = frac as f32;
                }
            }
        }
        Self {
            n_features: idx,
            word_map,
            suf_map,
            pre_map,
            has_morph,
            p_soft,
            n_bins,
        }
    }
}

fn scan_unit_into_hist(seg: &str, tables: &SpecTables, hist: &mut [u32]) {
    let chars: Vec<char> = seg.chars().collect();
    let len = chars.len();
    if len == 0 {
        return;
    }
    let inv_2l = 0.5 / (len as f64);
    let fine_scale = (FINE_BINS as f64) - 1e-6;
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];
        let start = i;

        // 1: ellipsis ..+
        if ch == '.' && i + 1 < len && chars[i + 1] == '.' {
            while i < len && chars[i] == '.' {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_PUNCT_ELLIPSIS * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 2/3: !+ or !?+
        if ch == '!' {
            if i + 1 < len && chars[i + 1] == '?' {
                i += 1;
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_INTERROBANG * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '!' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_EXCL_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_EXCL * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 2/4: ?+ or ?!
        if ch == '?' {
            if i + 1 < len && chars[i + 1] == '!' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                if i < len && chars[i] == '!' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_INTERROBANG * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else if i + 1 < len && chars[i + 1] == '?' {
                while i < len && chars[i] == '?' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_QUEST_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_PUNCT_QUEST * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 5: ¤+
        if ch == '¤' {
            if i + 1 < len && chars[i + 1] == '¤' {
                while i < len && chars[i] == '¤' {
                    i += 1;
                }
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_TWEET_NL_MULTI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            } else {
                i += 1;
                let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
                hist[I_TWEET_NL * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            }
            continue;
        }
        // 6: single punct
        let single_idx = match ch {
            '.' => Some(I_PUNCT_DOT),
            ',' => Some(I_PUNCT_COMMA),
            ':' => Some(I_PUNCT_COLON),
            ';' => Some(I_PUNCT_SEMICOLON),
            '-' | '–' | '—' => Some(I_PUNCT_DASH),
            '(' => Some(I_PUNCT_LPAREN),
            ')' => Some(I_PUNCT_RPAREN),
            '"' => Some(I_PUNCT_QUOTE),
            _ => None,
        };
        if let Some(p_idx) = single_idx {
            i += 1;
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[p_idx * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 7: word
        if is_sl_en_alpha(ch) {
            while i < len && is_sl_en_alpha(chars[i]) {
                i += 1;
            }
            let b = ((((start + i) as f64) * inv_2l * fine_scale) as usize).min(FINE_BINS - 1);
            let wlen = i - start;
            if wlen <= 3 {
                hist[I_WLEN_SHORT * FINE_BINS + b] += 1;
            } else if wlen <= 6 {
                hist[I_WLEN_MED * FINE_BINS + b] += 1;
            } else {
                hist[I_WLEN_LONG * FINE_BINS + b] += 1;
            }
            let slice = &chars[start..i];
            if wlen >= 2 && slice.iter().all(|c| !c.is_lowercase() && c.is_alphabetic()) {
                hist[I_TOK_ALLCAPS * FINE_BINS + b] += 1;
            } else if slice[0].is_uppercase()
                && (wlen == 1 || slice[1..].iter().all(|c| !c.is_uppercase()))
            {
                hist[I_TOK_INITCAP * FINE_BINS + b] += 1;
            }

            let tok_str: String = slice.iter().collect();
            let low = tok_str.to_lowercase();
            if let Some(&w_idx) = tables.word_map.get(low.as_str()) {
                hist[w_idx * FINE_BINS + b] += 1;
            } else if tables.has_morph && wlen >= 4 {
                let low_chars: Vec<char> = low.chars().collect();
                let lc_len = low_chars.len();
                let mut m_idx: Option<usize> = None;
                if lc_len >= 6 {
                    let s4: String = low_chars[lc_len - 4..].iter().collect();
                    m_idx = tables.suf_map.get(s4.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 5 {
                    let s3: String = low_chars[lc_len - 3..].iter().collect();
                    m_idx = tables.suf_map.get(s3.as_str()).copied();
                }
                if m_idx.is_none() && lc_len >= 2 {
                    let s2: String = low_chars[lc_len - 2..].iter().collect();
                    m_idx = tables.suf_map.get(s2.as_str()).copied();
                }
                if let Some(mi) = m_idx {
                    hist[mi * FINE_BINS + b] += 1;
                }
                if lc_len >= 5 {
                    let p3: String = low_chars[..3].iter().collect();
                    let p_idx = tables.pre_map.get(p3.as_str()).copied().or_else(|| {
                        let p2: String = low_chars[..2].iter().collect();
                        tables.pre_map.get(p2.as_str()).copied()
                    });
                    if let Some(pi) = p_idx {
                        hist[pi * FINE_BINS + b] += 1;
                    }
                }
            }
            continue;
        }
        // 8: digits
        if ch.is_ascii_digit() {
            while i < len && chars[i].is_ascii_digit() {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_TOK_DIGIT * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        // 9: emoji
        if is_emoji_char(ch) {
            while i < len && is_emoji_char(chars[i]) {
                i += 1;
            }
            let b = (((start + i) as f64) * inv_2l * fine_scale) as usize;
            hist[I_TOK_EMOJI * FINE_BINS + b.min(FINE_BINS - 1)] += 1;
            continue;
        }
        i += 1;
    }
}

fn doc_soft_rate(text: &str, unit: &str, min_chars: usize, tables: &SpecTables) -> Vec<f32> {
    let units = iter_text_units(text, unit, min_chars);
    let n_units = units.len().max(1) as f32;
    let mut hist = vec![0u32; tables.n_features * FINE_BINS];
    for seg in &units {
        scan_unit_into_hist(seg, tables, &mut hist);
    }
    let scale = 100.0f32 / n_units;
    let mut out = vec![0.0f32; tables.n_features * tables.n_bins];
    for f in 0..tables.n_features {
        let h_off = f * FINE_BINS;
        let o_off = f * tables.n_bins;
        for b in 0..tables.n_bins {
            let mut acc = 0.0f32;
            for k in 0..FINE_BINS {
                let hv = hist[h_off + k] as f32;
                if hv > 0.0 {
                    acc += hv * tables.p_soft[k * tables.n_bins + b];
                }
            }
            out[o_off + b] = (acc * scale).ln_1p();
        }
    }
    out
}

/// Extract a single-scale positional soft-rate spectrogram (`float32[N, n_features * n_bins]`).
///
/// Leading 23 feature rows are returned by `spectrogram_structural_names()`, followed by
/// `words`, `morph_suffixes`, and `morph_prefixes`. `unit` must be `"sentence"`, `"clause"`, or `"tweet"`.
#[pyfunction]
#[pyo3(signature = (texts, words, morph_suffixes, morph_prefixes, unit="sentence", min_tweet_chars=12, n_bins=8))]
pub fn extract_spectrogram_soft_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    words: Vec<String>,
    morph_suffixes: Vec<String>,
    morph_prefixes: Vec<String>,
    unit: &str,
    min_tweet_chars: usize,
    n_bins: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    if !matches!(unit, "tweet" | "sentence" | "clause") {
        return Err(PyValueError::new_err(format!("Unknown unit '{unit}'")));
    }
    let tables = SpecTables::new(words, morph_suffixes, morph_prefixes, n_bins);
    let dim = tables.n_features * n_bins;
    let unit_str = unit.to_string();

    let rows: Vec<Vec<f32>> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| doc_soft_rate(t, &unit_str, min_tweet_chars, &tables))
            .collect()
    });

    let arr = PyArray2::zeros(py, [rows.len(), dim], false);
    unsafe {
        let slice = arr.as_slice_mut()?;
        for (i, r) in rows.iter().enumerate() {
            slice[i * dim..(i + 1) * dim].copy_from_slice(r);
        }
    }
    Ok(arr)
}

/// Extract 3-scale (`sentence + clause + tweet`) positional spectrograms.
///
/// Returns `(punct_3scale: float32[N, 3 * 20 * n_bins], lex_morph_3scale: float32[N, 3 * (n_features - 20) * n_bins])`.
#[pyfunction]
#[pyo3(signature = (texts, words, morph_suffixes, morph_prefixes, min_tweet_chars=12, n_bins=8))]
pub fn extract_spectrogram_3scale_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    words: Vec<String>,
    morph_suffixes: Vec<String>,
    morph_prefixes: Vec<String>,
    min_tweet_chars: usize,
    n_bins: usize,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>)> {
    let tables = SpecTables::new(words, morph_suffixes, morph_prefixes, n_bins);
    let pu_per_scale = N_PUNCT * n_bins;
    let lm_per_scale = (tables.n_features - N_PUNCT) * n_bins;
    let pu_dim = 3 * pu_per_scale;
    let lm_dim = 3 * lm_per_scale;

    let rows: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| {
                let mut pu = Vec::with_capacity(pu_dim);
                let mut lm = Vec::with_capacity(lm_dim);
                for u in ["sentence", "clause", "tweet"] {
                    let soft = doc_soft_rate(t, u, min_tweet_chars, &tables);
                    pu.extend_from_slice(&soft[..pu_per_scale]);
                    lm.extend_from_slice(&soft[pu_per_scale..]);
                }
                (pu, lm)
            })
            .collect()
    });

    let n = rows.len();
    let pu_arr = PyArray2::zeros(py, [n, pu_dim], false);
    let lm_arr = PyArray2::zeros(py, [n, lm_dim], false);
    unsafe {
        let pu_sl = pu_arr.as_slice_mut()?;
        let lm_sl = lm_arr.as_slice_mut()?;
        for (i, (pu, lm)) in rows.iter().enumerate() {
            pu_sl[i * pu_dim..(i + 1) * pu_dim].copy_from_slice(pu);
            lm_sl[i * lm_dim..(i + 1) * lm_dim].copy_from_slice(lm);
        }
    }
    Ok((pu_arr, lm_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectrogram_structural_names_len() {
        assert_eq!(spectrogram_structural_names().len(), N_STRUCT);
    }
}
