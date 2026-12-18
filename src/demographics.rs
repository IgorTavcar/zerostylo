use ahash::{AHashMap, AHashSet};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::skeleton::{is_sl_alpha, sl_to_lower};

#[inline]
fn is_std_punct_char(c: char) -> bool {
    matches!(
        c,
        '.' | ','
            | '?'
            | '!'
            | ';'
            | ':'
            | '-'
            | '–'
            | '—'
            | '\''
            | '"'
            | '('
            | ')'
            | '['
            | ']'
            | '/'
            | '%'
            | '¤'
    )
}

#[inline]
fn is_sig_punct_char(c: char) -> bool {
    matches!(c, ',' | '.' | '?' | '!' | ';' | ':')
}

#[inline]
fn is_py_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn is_region_punct(c: char) -> bool {
    matches!(c, ',' | '!' | '?' | ';' | ':' | '.')
}

#[inline]
fn is_age_punct(c: char) -> bool {
    matches!(c, ',' | '!' | '?' | ';' | ':' | '.' | '(' | ')')
}

#[inline]
fn safe_ratio(num: f64, den: f64, prior: f64) -> f64 {
    if den <= 0.0 {
        prior
    } else {
        (num + prior) / (den + 1.0)
    }
}

fn mean_std_f64(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (mean, var.sqrt())
}

fn percentile_linear(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (p / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Tokenize with Python's `\w+|[^\w\s]` pattern on `text`.
fn py_token_spans(text: &str) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::with_capacity(text.len() / 4 + 4);
    let mut it = text.char_indices().peekable();
    while let Some(&(start, c)) = it.peek() {
        if is_py_word_char(c) {
            it.next();
            let mut end = start + c.len_utf8();
            while let Some(&(i2, c2)) = it.peek() {
                if is_py_word_char(c2) {
                    end = i2 + c2.len_utf8();
                    it.next();
                } else {
                    break;
                }
            }
            out.push((start, end, true));
        } else if c.is_whitespace() {
            it.next();
        } else {
            it.next();
            out.push((start, start + c.len_utf8(), false));
        }
    }
    out
}

fn get_punctuation_distances_vec(text: &str, max_dist: usize) -> Vec<usize> {
    let mut dists = Vec::new();
    let mut count = 0usize;
    let mut it = text.char_indices().peekable();
    while let Some(&(_, c)) = it.peek() {
        if is_py_word_char(c) {
            it.next();
            while let Some(&(_, c2)) = it.peek() {
                if is_py_word_char(c2) {
                    it.next();
                } else {
                    break;
                }
            }
            count += 1;
        } else if is_sig_punct_char(c) {
            it.next();
            dists.push(count.min(max_dist));
            count = 0;
        } else {
            it.next();
        }
    }
    dists
}

fn format_piat(dists: &[usize], max_dist: usize) -> String {
    if dists.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(dists.len() * 8);
    for (idx, &d) in dists.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        use std::fmt::Write;
        if d < max_dist {
            let _ = write!(out, "dist_{}", d);
        } else {
            let _ = write!(out, "dist_{}+", max_dist);
        }
    }
    out
}

fn count_runs_and_ellipses(text: &str) -> (usize, usize, usize) {
    let mut excl_runs = 0usize;
    let mut quest_runs = 0usize;
    let mut ellipses = 0usize;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '!' {
            let mut run = 1usize;
            while chars.peek() == Some(&'!') {
                chars.next();
                run += 1;
            }
            if run >= 2 {
                excl_runs += 1;
            }
        } else if c == '?' {
            let mut run = 1usize;
            while chars.peek() == Some(&'?') {
                chars.next();
                run += 1;
            }
            if run >= 2 {
                quest_runs += 1;
            }
        } else if c == '.' {
            let mut run = 1usize;
            while chars.peek() == Some(&'.') {
                chars.next();
                run += 1;
            }
            if run >= 2 {
                ellipses += 1;
            }
        } else if c == '…' {
            ellipses += 1;
        }
    }
    (excl_runs, quest_runs, ellipses)
}

fn mattr_100(words: &[&str]) -> f64 {
    let window = 100usize;
    let n = words.len();
    if n == 0 {
        return 0.0;
    }
    if n <= window {
        let mut set = AHashSet::with_capacity(n);
        for &w in words {
            set.insert(w);
        }
        return (set.len() as f64) / (n as f64);
    }
    let mut counts: AHashMap<&str, usize> = AHashMap::with_capacity(window);
    for &w in &words[..window] {
        *counts.entry(w).or_insert(0) += 1;
    }
    let mut unique = counts.len();
    let mut total_ttr = (unique as f64) / (window as f64);
    for i in window..n {
        let out_w = words[i - window];
        let in_w = words[i];
        if let Some(c) = counts.get_mut(out_w) {
            *c -= 1;
            if *c == 0 {
                counts.remove(out_w);
                unique -= 1;
            }
        }
        let ent = counts.entry(in_w).or_insert(0);
        if *ent == 0 {
            unique += 1;
        }
        *ent += 1;
        total_ttr += (unique as f64) / (window as f64);
    }
    total_ttr / ((n - window + 1) as f64)
}

fn yules_k_and_hapax(words: &[&str]) -> (f64, f64) {
    let n = words.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut freqs: AHashMap<&str, usize> = AHashMap::with_capacity(n / 2 + 8);
    for &w in words {
        *freqs.entry(w).or_insert(0) += 1;
    }
    let mut spectrum: AHashMap<usize, usize> = AHashMap::new();
    for &f in freqs.values() {
        *spectrum.entry(f).or_insert(0) += 1;
    }
    let m2: f64 = spectrum
        .iter()
        .map(|(&r, &vr)| (r as f64) * (r as f64) * (vr as f64))
        .sum();
    let nf = n as f64;
    let yules_k = 1e4 * (m2 - nf) / (nf * nf).max(1.0);
    let hapax = (*spectrum.get(&1).unwrap_or(&0) as f64) / (freqs.len().max(1) as f64);
    (yules_k, hapax)
}

#[inline]
fn is_colloquial_word(w: &str) -> bool {
    matches!(
        w,
        "zdej" | "zdejle" | "tko" | "tut" | "tud" | "js" | "jst" | "sm" | "nebi" | "kwa" | "kajne"
    )
}

#[inline]
fn is_standard_word(w: &str) -> bool {
    matches!(w, "zdaj" | "sedaj" | "tako" | "tudi" | "jaz" | "sem")
}

pub struct GenderV2Out {
    pub inv_only: String,
    pub inv_masked: String,
    pub punct: String,
    pub piat: String,
    pub boundary: String,
    pub rhythm: [f64; 18],
    pub dense_v2: [f64; 27],
}

pub fn extract_gender_v2_one(text: &str, inv_words: &AHashSet<String>) -> GenderV2Out {
    let low = text.to_lowercase();
    let spans = py_token_spans(&low);

    let mut inv_only_parts: Vec<&str> = Vec::with_capacity(spans.len() / 2 + 4);
    let mut inv_masked_parts: Vec<&str> = Vec::with_capacity(spans.len() + 4);
    let mut punct = String::with_capacity(spans.len() / 4 + 4);

    // Also build boundary & words_lower in the same pass
    // Boundary needs token classification: is_inv, is_punct, or other
    let mut tok_strs: Vec<&str> = Vec::with_capacity(spans.len());
    let mut tok_is_inv: Vec<bool> = Vec::with_capacity(spans.len());
    let mut tok_is_punct: Vec<bool> = Vec::with_capacity(spans.len());
    let mut words_lower: Vec<&str> = Vec::with_capacity(spans.len() / 2 + 4);

    for (s, e, is_w) in spans {
        let tok = &low[s..e];
        tok_strs.push(tok);
        let first = tok.chars().next().unwrap();
        if is_w && first.is_alphanumeric() {
            if tok.chars().all(|c| c.is_alphabetic()) {
                words_lower.push(tok);
            }
            let is_inv = inv_words.contains(tok);
            tok_is_inv.push(is_inv);
            tok_is_punct.push(false);
            if is_inv {
                inv_only_parts.push(tok);
                inv_masked_parts.push(tok);
            } else {
                inv_masked_parts.push("x");
            }
        } else if !is_w && tok.chars().count() == 1 && is_std_punct_char(first) {
            tok_is_inv.push(false);
            tok_is_punct.push(tok != "¤");
            inv_masked_parts.push(tok);
            punct.push(first);
        } else {
            tok_is_inv.push(false);
            tok_is_punct.push(false);
        }
    }

    // Boundary stream
    let n_toks = tok_strs.len();
    let mut bnd_parts: Vec<String> = Vec::with_capacity(n_toks / 2 + 4);
    let mut at_start = true;
    for i in 0..n_toks {
        let tok = tok_strs[i];
        if tok == "¤" {
            at_start = true;
            continue;
        }
        if at_start {
            if tok_is_inv[i] {
                bnd_parts.push(format!("bos_{}", tok));
                if i + 1 < n_toks && (tok_is_inv[i + 1] || tok_is_punct[i + 1]) {
                    bnd_parts.push(format!("bos_{}_{}", tok, tok_strs[i + 1]));
                }
            }
            at_start = false;
        }
        if tok_is_punct[i] {
            if i > 0 && tok_is_inv[i - 1] {
                bnd_parts.push(format!("pre_{}_{}", tok, tok_strs[i - 1]));
            }
            if i + 1 < n_toks && tok_is_inv[i + 1] {
                bnd_parts.push(format!("post_{}_{}", tok, tok_strs[i + 1]));
                if i + 2 < n_toks && tok_is_inv[i + 2] {
                    bnd_parts.push(format!("post_{}_{}_{}", tok, tok_strs[i + 1], tok_strs[i + 2]));
                }
            }
            if matches!(tok, "." | "!" | "?") {
                at_start = true;
            }
        }
    }

    // Rhythm + dense punctuation counts on original `text`
    let n_chars = text.chars().count().max(1);
    let scale = 1000.0 / (n_chars as f64);
    let mut cnt_comma = 0usize;
    let mut cnt_period = 0usize;
    let mut cnt_excl = 0usize;
    let mut cnt_quest = 0usize;
    let mut cnt_semi = 0usize;
    let mut cnt_colon = 0usize;
    let mut cnt_quote = 0usize;
    let mut cnt_paren = 0usize;
    let mut cnt_dash = 0usize;
    let mut alpha_chars = 0usize;
    let mut upper_chars = 0usize;

    for c in text.chars() {
        match c {
            ',' => cnt_comma += 1,
            '.' => cnt_period += 1,
            '!' => cnt_excl += 1,
            '?' => cnt_quest += 1,
            ';' => cnt_semi += 1,
            ':' => cnt_colon += 1,
            '"' | '\'' => cnt_quote += 1,
            '(' | ')' => cnt_paren += 1,
            '-' => cnt_dash += 1,
            _ => {}
        }
        if c.is_alphabetic() {
            alpha_chars += 1;
            if c.is_uppercase() {
                upper_chars += 1;
            }
        }
    }
    let (excl_runs, quest_runs, ellipses) = count_runs_and_ellipses(text);

    // Words on original `text` for allcaps_word
    let orig_spans = py_token_spans(text);
    let mut orig_words = 0usize;
    let mut allcaps_words = 0usize;
    for (s, e, is_w) in &orig_spans {
        if *is_w {
            orig_words += 1;
            let w = &text[*s..*e];
            // Python w.isupper(): at least one cased char and all cased chars uppercase, and len >= 2
            if w.chars().count() >= 2 {
                let mut has_cased = false;
                let mut all_upper = true;
                for c in w.chars() {
                    if c.is_lowercase() {
                        all_upper = false;
                        break;
                    }
                    if c.is_uppercase() {
                        has_cased = true;
                    }
                }
                if has_cased && all_upper {
                    allcaps_words += 1;
                }
            }
        }
    }

    // PIAT (max_dist=30 for rhythm/piat, max_dist=100 for dense_v2)
    let piat_30_dists = get_punctuation_distances_vec(text, 30);
    let piat = format_piat(&piat_30_dists, 30);
    let piat_30_f64: Vec<f64> = if piat_30_dists.is_empty() {
        vec![0.0]
    } else {
        piat_30_dists.iter().map(|&d| d as f64).collect()
    };
    let (mean_piat, std_piat) = mean_std_f64(&piat_30_f64);

    // Line lengths split by [\n¤]+
    let mut line_lens: Vec<f64> = Vec::new();
    for seg in text.split(|c| c == '\n' || c == '¤') {
        if !seg.trim().is_empty() {
            let wc = py_token_spans(seg).into_iter().filter(|x| x.2).count();
            line_lens.push(wc as f64);
        }
    }
    if line_lens.is_empty() {
        line_lens.push(0.0);
    }
    let (mean_line, std_line) = mean_std_f64(&line_lens);

    let rhythm = [
        (cnt_comma as f64) * scale,
        (cnt_period as f64) * scale,
        (cnt_excl as f64) * scale,
        (cnt_quest as f64) * scale,
        (cnt_semi as f64) * scale,
        (cnt_colon as f64) * scale,
        (cnt_quote as f64) * scale,
        (cnt_paren as f64) * scale,
        (cnt_dash as f64) * scale,
        (excl_runs as f64) * scale,
        (quest_runs as f64) * scale,
        (ellipses as f64) * scale,
        (upper_chars as f64) / (alpha_chars.max(1) as f64),
        (allcaps_words as f64) / (orig_words.max(1) as f64),
        mean_piat,
        std_piat,
        mean_line,
        std_line,
    ];

    // dense_v2 (27 stats)
    let n_wl = words_lower.len().max(1) as f64;
    let mattr = mattr_100(&words_lower);
    let (yules_k, hapax) = yules_k_and_hapax(&words_lower);

    let mut inv_cnt = 0usize;
    let mut wlen_bins = [0.0f64; 8];
    let mut wlen_vals: Vec<f64> = Vec::with_capacity(words_lower.len());
    let mut colloq_cnt = 0usize;
    let mut std_cnt = 0usize;
    for &w in &words_lower {
        if inv_words.contains(w) {
            inv_cnt += 1;
        }
        let wl = w.chars().count();
        wlen_vals.push(wl as f64);
        wlen_bins[wl.min(8).saturating_sub(1)] += 1.0;
        if is_colloquial_word(w) {
            colloq_cnt += 1;
        }
        if is_standard_word(w) {
            std_cnt += 1;
        }
    }
    for b in &mut wlen_bins {
        *b /= n_wl;
    }
    let inv_density = (inv_cnt as f64) / n_wl;
    let (mean_wlen, std_wlen) = mean_std_f64(&wlen_vals);

    let piat_100_dists = get_punctuation_distances_vec(text, 100);
    let mut dists_100: Vec<f64> = if piat_100_dists.is_empty() {
        vec![0.0]
    } else {
        piat_100_dists.iter().map(|&d| d as f64).collect()
    };
    dists_100.sort_by(|a, b| a.total_cmp(b));
    let clause_mean = dists_100.iter().sum::<f64>() / (dists_100.len() as f64);
    let clause_median = percentile_linear(&dists_100, 50.0);
    let q75 = percentile_linear(&dists_100, 75.0);
    let q25 = percentile_linear(&dists_100, 25.0);
    let clause_iqr = q75 - q25;

    let mut c_cnt = 0usize;
    let mut ch_cnt = 0usize;
    let mut s_cnt = 0usize;
    let mut sh_cnt = 0usize;
    let mut z_cnt = 0usize;
    let mut zh_cnt = 0usize;
    for c in low.chars() {
        match c {
            'c' => c_cnt += 1,
            'č' => ch_cnt += 1,
            's' => s_cnt += 1,
            'š' => sh_cnt += 1,
            'z' => z_cnt += 1,
            'ž' => zh_cnt += 1,
            _ => {}
        }
    }
    let diac_c = (ch_cnt as f64) / ((c_cnt + ch_cnt).max(1) as f64);
    let diac_s = (sh_cnt as f64) / ((s_cnt + sh_cnt).max(1) as f64);
    let diac_z = (zh_cnt as f64) / ((z_cnt + zh_cnt).max(1) as f64);
    let colloq_ratio = (colloq_cnt as f64) / ((colloq_cnt + std_cnt).max(1) as f64);

    let dense_v2 = [
        mattr,
        yules_k,
        hapax,
        inv_density,
        inv_density,
        wlen_bins[0],
        wlen_bins[1],
        wlen_bins[2],
        wlen_bins[3],
        wlen_bins[4],
        wlen_bins[5],
        wlen_bins[6],
        wlen_bins[7],
        mean_wlen,
        std_wlen,
        clause_mean,
        clause_median,
        clause_iqr,
        (cnt_comma as f64) * scale,
        (cnt_period as f64) * scale,
        (cnt_excl as f64) * scale,
        (cnt_quest as f64) * scale,
        (ellipses as f64) * scale,
        diac_c,
        diac_s,
        diac_z,
        colloq_ratio,
    ];

    GenderV2Out {
        inv_only: inv_only_parts.join(" "),
        inv_masked: inv_masked_parts.join(" "),
        punct,
        piat,
        boundary: bnd_parts.join(" "),
        rhythm,
        dense_v2,
    }
}

#[pyfunction]
pub fn extract_gender_v2_streams<'py>(
    py: Python<'py>,
    text: &str,
    invariable_words: Vec<String>,
) -> PyResult<(
    String,
    String,
    String,
    String,
    String,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let inv_set: AHashSet<String> = invariable_words.into_iter().collect();
    let res = py.allow_threads(|| extract_gender_v2_one(text, &inv_set));
    Ok((
        res.inv_only,
        res.inv_masked,
        res.punct,
        res.piat,
        res.boundary,
        res.rhythm.to_vec().into_pyarray(py),
        res.dense_v2.to_vec().into_pyarray(py),
    ))
}

#[pyfunction]
pub fn extract_gender_v2_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    invariable_words: Vec<String>,
) -> PyResult<(
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let inv_set: AHashSet<String> = invariable_words.into_iter().collect();
    let results: Vec<GenderV2Out> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_gender_v2_one(t, &inv_set))
            .collect()
    });
    let n = results.len();
    let mut inv_only = Vec::with_capacity(n);
    let mut inv_masked = Vec::with_capacity(n);
    let mut punct = Vec::with_capacity(n);
    let mut piat = Vec::with_capacity(n);
    let mut boundary = Vec::with_capacity(n);
    let mut rhythm_flat = Vec::with_capacity(n * 18);
    let mut dense_flat = Vec::with_capacity(n * 27);
    for r in results {
        inv_only.push(r.inv_only);
        inv_masked.push(r.inv_masked);
        punct.push(r.punct);
        piat.push(r.piat);
        boundary.push(r.boundary);
        rhythm_flat.extend_from_slice(&r.rhythm);
        dense_flat.extend_from_slice(&r.dense_v2);
    }
    let r_arr = PyArray2::from_vec2(
        py,
        &rhythm_flat
            .chunks_exact(18)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    let d_arr = PyArray2::from_vec2(
        py,
        &dense_flat
            .chunks_exact(27)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok((inv_only, inv_masked, punct, piat, boundary, r_arr, d_arr))
}

// ---------------------------------------------------------------------------
// 2. REGION DIALECT STREAMS
// ---------------------------------------------------------------------------

pub struct RegionOut {
    pub dialect_stream: String,
    pub ratios: [f32; 20],
    pub total_words: usize,
}

pub fn extract_region_one(text: &str, closed_vocab: &AHashSet<String>) -> RegionOut {
    let mut counts: AHashMap<String, usize> = AHashMap::with_capacity(128);
    let mut stream_tokens: Vec<String> = Vec::with_capacity(text.len() / 8 + 8);
    let mut total_words = 0usize;
    let mut ma_bos_count = 0usize;
    let mut a_ne_count = 0usize;
    let mut ellipsis_count = 0usize;
    let mut comma_count = 0usize;
    let mut word_buf = String::with_capacity(32);

    for raw_line in text.split('\n') {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut first_word_seen = false;
        let mut prev_tok = String::new();
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            let ch = line[i..].chars().next().unwrap();
            if ch == '.' {
                let start = i;
                while i < len && bytes[i] == b'.' {
                    i += 1;
                }
                if i - start >= 2 {
                    ellipsis_count += 1;
                    stream_tokens.push("...".to_string());
                    prev_tok.clear();
                    prev_tok.push_str("...");
                } else {
                    stream_tokens.push(".".to_string());
                    prev_tok.clear();
                    prev_tok.push('.');
                }
            } else if ch == '…' {
                i += ch.len_utf8();
                ellipsis_count += 1;
                stream_tokens.push("...".to_string());
                prev_tok.clear();
                prev_tok.push_str("...");
            } else if is_sl_alpha(ch) {
                word_buf.clear();
                while i < len {
                    let c2 = line[i..].chars().next().unwrap();
                    if is_sl_alpha(c2) {
                        word_buf.push(sl_to_lower(c2));
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                total_words += 1;
                if prev_tok == "a" && word_buf == "ne" {
                    a_ne_count += 1;
                }
                if closed_vocab.contains(word_buf.as_str()) {
                    *counts.entry(word_buf.clone()).or_insert(0) += 1;
                    if !first_word_seen {
                        stream_tokens.push(format!("bos_{}", word_buf));
                        if word_buf == "ma" {
                            ma_bos_count += 1;
                        }
                    }
                    stream_tokens.push(word_buf.clone());
                }
                if !first_word_seen {
                    first_word_seen = true;
                }
                prev_tok.clear();
                prev_tok.push_str(&word_buf);
            } else if is_region_punct(ch) {
                i += 1;
                if ch == ',' {
                    comma_count += 1;
                }
                let s = match ch {
                    ',' => ",",
                    '!' => "!",
                    '?' => "?",
                    ';' => ";",
                    ':' => ":",
                    _ => ".",
                };
                stream_tokens.push(s.to_string());
                prev_tok.clear();
                prev_tok.push_str(s);
            } else {
                i += ch.len_utf8();
            }
        }
    }

    let c = |k: &str| -> f64 { *counts.get(k).unwrap_or(&0) as f64 };
    let denom = (total_words as f64).max(1.0);
    let per_1k = 1000.0 / denom;

    let zdaj = c("zdaj") + c("sedaj");
    let zdej = c("zdej");
    let zaj = c("zaj");
    let kak = c("kak") + c("kaka") + c("kaki");
    let kako_kok = c("kako") + c("kok");
    let tak = c("tak") + c("takšne") + c("takšen") + c("takšna") + c("takšno");
    let tko = c("tko");
    let potrebno = c("potrebno");
    let treba = c("treba");
    let js = c("js");
    let jst = c("jst");
    let jest = c("jest");
    let glih = c("glih");
    let lih = c("lih");
    let kajne = c("kajne");
    let a_ne = (a_ne_count as f64) + c("ane");
    let tole_tale = c("tole") + c("tale");
    let toti_cuj_vrei = c("toti")
        + c("tota")
        + c("toto")
        + c("tote")
        + c("čuj")
        + c("cuj")
        + c("čujte")
        + c("cujte")
        + c("vrei")
        + c("vreji")
        + c("sn")
        + c("sma");
    let ma_cnt = c("ma");
    let kva_kej = c("kva") + c("kwa") + c("kej");
    let ful_itak_valda = c("ful") + c("itak") + c("valda") + c("dons");
    let bil_red = c("bl") + c("bla") + c("blo") + c("bli");
    let bil_full = c("bil") + c("bila") + c("bilo") + c("bili");
    let vowel_drop = c("tud")
        + c("tut")
        + c("mal")
        + c("čist")
        + c("cist")
        + c("dobr")
        + c("zihr")
        + c("skor")
        + c("pol")
        + c("nikol")
        + c("vseen")
        + c("zmer")
        + c("zarad")
        + c("okol");
    let vowel_full = c("tudi")
        + c("malo")
        + c("čisto")
        + c("dobro")
        + c("ziher")
        + c("skoraj")
        + c("potem")
        + c("nikoli")
        + c("vseeno")
        + c("zmeraj")
        + c("zaradi")
        + c("okoli");
    let diac_drop = c("ce")
        + c("ze")
        + c("vec")
        + c("nic")
        + c("nc")
        + c("mogoce")
        + c("pac")
        + c("cist")
        + c("zal")
        + c("cez");
    let diac_full = c("če")
        + c("že")
        + c("več")
        + c("nič")
        + c("nč")
        + c("mogoče")
        + c("pač")
        + c("čist")
        + c("žal")
        + c("čez");

    let ratios = [
        safe_ratio(zdaj, zdaj + zdej, 0.5) as f32,
        safe_ratio(zaj, zaj + zdaj + zdej, 0.05) as f32,
        safe_ratio(kak, kak + kako_kok, 0.5) as f32,
        safe_ratio(tak, tak + tko, 0.5) as f32,
        safe_ratio(potrebno, potrebno + treba, 0.5) as f32,
        safe_ratio(js, js + jst + jest, 0.5) as f32,
        safe_ratio(jest, jest + jst, 0.5) as f32,
        safe_ratio(glih, glih + lih, 0.5) as f32,
        safe_ratio(a_ne, a_ne + kajne, 0.5) as f32,
        (tole_tale * per_1k) as f32,
        (toti_cuj_vrei * per_1k) as f32,
        (ma_cnt * per_1k) as f32,
        ((ma_bos_count as f64) * per_1k) as f32,
        (kva_kej * per_1k) as f32,
        (ful_itak_valda * per_1k) as f32,
        safe_ratio(bil_red, bil_red + bil_full, 0.5) as f32,
        safe_ratio(vowel_drop, vowel_drop + vowel_full, 0.5) as f32,
        safe_ratio(diac_drop, diac_drop + diac_full, 0.5) as f32,
        ((comma_count as f64) * per_1k) as f32,
        ((ellipsis_count as f64) * per_1k) as f32,
    ];

    RegionOut {
        dialect_stream: stream_tokens.join(" "),
        ratios,
        total_words,
    }
}

#[pyfunction]
pub fn extract_region_streams<'py>(
    py: Python<'py>,
    text: &str,
    closed_vocab: Vec<String>,
) -> PyResult<(String, Bound<'py, PyArray1<f32>>, usize)> {
    let vocab: AHashSet<String> = closed_vocab.into_iter().collect();
    let res = py.allow_threads(|| extract_region_one(text, &vocab));
    Ok((res.dialect_stream, res.ratios.to_vec().into_pyarray(py), res.total_words))
}

#[pyfunction]
pub fn extract_region_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    closed_vocab: Vec<String>,
) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f32>>, Vec<usize>)> {
    let vocab: AHashSet<String> = closed_vocab.into_iter().collect();
    let results: Vec<RegionOut> =
        py.allow_threads(|| texts.par_iter().map(|t| extract_region_one(t, &vocab)).collect());
    let n = results.len();
    let mut streams = Vec::with_capacity(n);
    let mut ratios_rows = Vec::with_capacity(n);
    let mut totals = Vec::with_capacity(n);
    for r in results {
        streams.push(r.dialect_stream);
        ratios_rows.push(r.ratios.to_vec());
        totals.push(r.total_words);
    }
    let arr = PyArray2::from_vec2(py, &ratios_rows)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok((streams, arr, totals))
}

// ---------------------------------------------------------------------------
// 3. AGE / GENERATION STREAMS
// ---------------------------------------------------------------------------

pub struct AgeOut {
    pub age_stream: String,
    pub ratios: [f32; 22],
    pub total_words: usize,
}

#[inline]
fn match_ascii_emoticon(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    if b[0] != b':' && b[0] != b';' {
        return None;
    }
    if b[1] == b'-' {
        if b.len() >= 3 && matches!(b[2], b')' | b'D' | b'(' | b'P') {
            return Some(3);
        }
    } else if matches!(b[1], b')' | b'D' | b'(' | b'P') {
        return Some(2);
    }
    None
}

pub fn extract_age_one(
    text: &str,
    closed_vocab: &AHashSet<String>,
    older_formal: &AHashSet<String>,
    younger_colloq: &AHashSet<String>,
    internet_slang: &AHashSet<String>,
) -> AgeOut {
    let mut stream_tokens: Vec<String> = Vec::with_capacity(text.len() / 8 + 8);
    let mut word_lens: Vec<f64> = Vec::with_capacity(256);
    let mut line_word_counts: Vec<f64> = Vec::with_capacity(64);

    let mut total_words = 0usize;
    let mut alpha_chars = 0usize;
    let mut upper_chars = 0usize;
    let mut allcaps_words = 0usize;
    let mut long_words = 0usize;
    let mut short_words = 0usize;

    let mut excl = 0usize;
    let mut excl_run = 0usize;
    let mut quest = 0usize;
    let mut quest_run = 0usize;
    let mut ellipsis = 0usize;
    let mut comma = 0usize;
    let mut period = 0usize;
    let mut semicolon = 0usize;
    let mut colon = 0usize;
    let mut paren = 0usize;
    let mut emoticon = 0usize;

    let mut formal_cnt = 0usize;
    let mut colloq_cnt = 0usize;
    let mut slang_cnt = 0usize;
    let mut sedaj_cnt = 0usize;
    let mut zdej_cnt = 0usize;
    let mut zopet_cnt = 0usize;
    let mut spet_cnt = 0usize;

    let mut word_buf = String::with_capacity(32);

    for raw_line in text.split('\n') {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut lw = 0usize;
        let mut first_word_seen = false;
        let bytes = line.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            if let Some(elen) = match_ascii_emoticon(&line[i..]) {
                i += elen;
                emoticon += 1;
                stream_tokens.push(":-)".to_string());
                continue;
            }
            let ch = line[i..].chars().next().unwrap();
            if ch == '…' {
                i += ch.len_utf8();
                ellipsis += 1;
                stream_tokens.push("...".to_string());
            } else if ch == '.' {
                let start = i;
                while i < len && bytes[i] == b'.' {
                    i += 1;
                }
                if i - start >= 2 {
                    ellipsis += 1;
                    stream_tokens.push("...".to_string());
                } else {
                    period += 1;
                    stream_tokens.push(".".to_string());
                }
            } else if ch == '!' {
                let start = i;
                while i < len && bytes[i] == b'!' {
                    i += 1;
                }
                if i - start >= 2 {
                    excl_run += 1;
                    excl += 1;
                    stream_tokens.push("!!".to_string());
                } else {
                    excl += 1;
                    stream_tokens.push("!".to_string());
                }
            } else if ch == '?' {
                let start = i;
                while i < len && bytes[i] == b'?' {
                    i += 1;
                }
                if i - start >= 2 {
                    quest_run += 1;
                    quest += 1;
                    stream_tokens.push("??".to_string());
                } else {
                    quest += 1;
                    stream_tokens.push("?".to_string());
                }
            } else if is_age_punct(ch) {
                i += 1;
                match ch {
                    ',' => {
                        comma += 1;
                        stream_tokens.push(",".to_string());
                    }
                    ';' => {
                        semicolon += 1;
                        stream_tokens.push(";".to_string());
                    }
                    ':' => {
                        colon += 1;
                        stream_tokens.push(":".to_string());
                    }
                    '(' => {
                        paren += 1;
                        stream_tokens.push("(".to_string());
                    }
                    ')' => {
                        paren += 1;
                        stream_tokens.push(")".to_string());
                    }
                    _ => {}
                }
            } else if is_sl_alpha(ch) {
                word_buf.clear();
                let mut wlen = 0usize;
                let mut up_in_w = 0usize;
                while i < len {
                    let c2 = line[i..].chars().next().unwrap();
                    if is_sl_alpha(c2) {
                        wlen += 1;
                        if c2.is_uppercase() {
                            up_in_w += 1;
                        }
                        word_buf.push(sl_to_lower(c2));
                        i += c2.len_utf8();
                    } else {
                        break;
                    }
                }
                total_words += 1;
                lw += 1;
                word_lens.push(wlen as f64);
                if wlen >= 7 {
                    long_words += 1;
                } else if wlen <= 2 {
                    short_words += 1;
                }
                alpha_chars += wlen;
                upper_chars += up_in_w;
                if wlen >= 2 && up_in_w == wlen {
                    allcaps_words += 1;
                }

                if older_formal.contains(word_buf.as_str()) {
                    formal_cnt += 1;
                }
                if younger_colloq.contains(word_buf.as_str()) {
                    colloq_cnt += 1;
                }
                if internet_slang.contains(word_buf.as_str()) {
                    slang_cnt += 1;
                }
                match word_buf.as_str() {
                    "sedaj" => sedaj_cnt += 1,
                    "zdej" => zdej_cnt += 1,
                    "zopet" => zopet_cnt += 1,
                    "spet" => spet_cnt += 1,
                    _ => {}
                }
                if closed_vocab.contains(word_buf.as_str()) {
                    if !first_word_seen {
                        stream_tokens.push(format!("bos_{}", word_buf));
                    }
                    stream_tokens.push(word_buf.clone());
                }
                if !first_word_seen {
                    first_word_seen = true;
                }
            } else {
                i += ch.len_utf8();
            }
        }
        if lw > 0 {
            line_word_counts.push(lw as f64);
        }
    }

    let denom = (total_words as f64).max(1.0);
    let per_1k = 1000.0 / denom;
    let (mean_wl, _) = mean_std_f64(&word_lens);
    let (mean_lw, std_lw) = mean_std_f64(&line_word_counts);

    let ratios = [
        (excl as f64 * per_1k) as f32,
        (excl_run as f64 * per_1k) as f32,
        (quest as f64 * per_1k) as f32,
        (quest_run as f64 * per_1k) as f32,
        (ellipsis as f64 * per_1k) as f32,
        (comma as f64 * per_1k) as f32,
        (period as f64 * per_1k) as f32,
        (semicolon as f64 * per_1k) as f32,
        (colon as f64 * per_1k) as f32,
        (paren as f64 * per_1k) as f32,
        (emoticon as f64 * per_1k) as f32,
        (upper_chars as f64 / (alpha_chars as f64).max(1.0)) as f32,
        (allcaps_words as f64 / denom) as f32,
        mean_wl as f32,
        (long_words as f64 / denom) as f32,
        (short_words as f64 / denom) as f32,
        mean_lw as f32,
        std_lw as f32,
        safe_ratio(formal_cnt as f64, (formal_cnt + colloq_cnt) as f64, 0.5) as f32,
        safe_ratio(sedaj_cnt as f64, (sedaj_cnt + zdej_cnt) as f64, 0.5) as f32,
        safe_ratio(zopet_cnt as f64, (zopet_cnt + spet_cnt) as f64, 0.5) as f32,
        (slang_cnt as f64 * per_1k) as f32,
    ];

    AgeOut {
        age_stream: stream_tokens.join(" "),
        ratios,
        total_words,
    }
}

#[pyfunction]
pub fn extract_age_streams<'py>(
    py: Python<'py>,
    text: &str,
    closed_vocab: Vec<String>,
    older_formal: Vec<String>,
    younger_colloq: Vec<String>,
    internet_slang: Vec<String>,
) -> PyResult<(String, Bound<'py, PyArray1<f32>>, usize)> {
    let cv: AHashSet<String> = closed_vocab.into_iter().collect();
    let of: AHashSet<String> = older_formal.into_iter().collect();
    let yc: AHashSet<String> = younger_colloq.into_iter().collect();
    let is: AHashSet<String> = internet_slang.into_iter().collect();
    let res = py.allow_threads(|| extract_age_one(text, &cv, &of, &yc, &is));
    Ok((res.age_stream, res.ratios.to_vec().into_pyarray(py), res.total_words))
}

#[pyfunction]
pub fn extract_age_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    closed_vocab: Vec<String>,
    older_formal: Vec<String>,
    younger_colloq: Vec<String>,
    internet_slang: Vec<String>,
) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f32>>, Vec<usize>)> {
    let cv: AHashSet<String> = closed_vocab.into_iter().collect();
    let of: AHashSet<String> = older_formal.into_iter().collect();
    let yc: AHashSet<String> = younger_colloq.into_iter().collect();
    let is: AHashSet<String> = internet_slang.into_iter().collect();
    let results: Vec<AgeOut> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_age_one(t, &cv, &of, &yc, &is))
            .collect()
    });
    let n = results.len();
    let mut streams = Vec::with_capacity(n);
    let mut ratios_rows = Vec::with_capacity(n);
    let mut totals = Vec::with_capacity(n);
    for r in results {
        streams.push(r.age_stream);
        ratios_rows.push(r.ratios.to_vec());
        totals.push(r.total_words);
    }
    let arr = PyArray2::from_vec2(py, &ratios_rows)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{e}")))?;
    Ok((streams, arr, totals))
}
