//! Zero-NLP per-sentence prosodic contour & dispersion extractor (`P96` / `P60` + `dyn96` / `dyn60`).
//!
//! Splits a document into sentences (matching `re.split(r"(?<=[.!?…])\s+|\n+", text)`),
//! extracts a 32-dimensional structural/prosodic frame for each sentence with `>= 3`
//! alphabetic words (up to `max_sents`, default `200`), and aggregates two
//! complementary zero-parameter representations in a single pass:
//!
//! - **Dispersion (`P96` / `P60` — order-blind, for authorship attribution):**
//!   `[mean, std, MAD]` across sentences.
//! - **Dynamics (`dyn96` / `dyn60` — 1D sequential, for AI / paraphrase detection):**
//!   `[lag1_autocorr, lag2_autocorr, norm_jump_mean]` clipped to `[-5.0, 5.0]`.
//!
//! Pass `lang_agnostic=true` to use only the 20 universal structural/prosodic
//! channels (`0..20`, returning 60d + 60d vectors with zero Slovenian vocabulary
//! or suffix assumptions).
//!
//! ### 32 Per-Sentence Frame Channels
//! - `0..6`  : `ln_1p(n_words)`, `n_clauses`, `mean_wlen`, `std_wlen`, `long_w_ratio (>=8)`, `short_w_ratio (<=3)`
//! - `6..14` : `comma_rate`, `semi_rate`, `colon_rate`, `dash_rate`, `paren_rate`, `excl_end`, `quest_end`, `ellip_flag`
//! - `14..20`: `cap_ratio`, `digit_ratio`, `quote_rate`, `conj_start`, `neg_start`, `short_sent_flag (<=6)`
//! - `20..26`: `fw_rate`, `clitic_rate`, `clitic_rel_pos (-0.1 if none)`, `clitic_pos2_hit`, `particle_rate`, `fw_rel_pos (0.5 if none)` *(Slovenian)*
//! - `26..32`: Slovenian suffix ratios (`len >= 4`): `-ti`, `-nje`, `-ost`, `-stvo`, `-cija`, `-ski` *(Slovenian)*
//!
//! When fewer than `min_sents` (default `5`) valid sentences are present, both
//! vectors are returned as all zeros with `has_prosody = false`.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

pub const N_FRAME: usize = 32;
pub const N_FRAME_AGNOSTIC: usize = 20;
pub const N_P96: usize = 96;
pub const N_DYN96: usize = 96;

pub const FRAME_NAMES: [&str; N_FRAME] = [
    "ln_n_words",
    "n_clauses",
    "mean_wlen",
    "std_wlen",
    "long_w_ratio",
    "short_w_ratio",
    "comma_rate",
    "semi_rate",
    "colon_rate",
    "dash_rate",
    "paren_rate",
    "excl_end",
    "quest_end",
    "ellip_flag",
    "cap_ratio",
    "digit_ratio",
    "quote_rate",
    "conj_start",
    "neg_start",
    "short_sent_flag",
    "sl_fw_rate",
    "sl_clitic_rate",
    "sl_clitic_rel_pos",
    "sl_clitic_pos2_hit",
    "sl_particle_rate",
    "sl_fw_rel_pos",
    "sl_suf_ti",
    "sl_suf_nje",
    "sl_suf_ost",
    "sl_suf_stvo",
    "sl_suf_cija",
    "sl_suf_ski",
];

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(
            c,
            'Č' | 'Š' | 'Ž' | 'č' | 'š' | 'ž' | 'Ć' | 'Đ' | 'ć' | 'đ'
        )
}

#[inline]
fn is_sentence_punct(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

#[inline]
fn is_clitic(w: &str) -> bool {
    matches!(
        w,
        "se" | "si"
            | "je"
            | "so"
            | "sem"
            | "smo"
            | "ste"
            | "ga"
            | "jo"
            | "mu"
            | "ji"
            | "jih"
            | "mi"
            | "ti"
            | "vi"
            | "bo"
            | "bi"
            | "bom"
            | "boš"
            | "bomo"
            | "boste"
            | "bodo"
            | "ne"
            | "ni"
    )
}

#[inline]
fn is_fw(w: &str) -> bool {
    is_clitic(w)
        || matches!(
            w,
            "in" | "ter"
                | "pa"
                | "ali"
                | "toda"
                | "vendar"
                | "ampak"
                | "da"
                | "ki"
                | "ko"
                | "če"
                | "ker"
                | "saj"
                | "kot"
                | "z"
                | "s"
                | "v"
                | "na"
                | "za"
                | "od"
                | "do"
                | "po"
                | "pri"
                | "iz"
                | "med"
                | "pod"
                | "nad"
                | "ob"
                | "k"
                | "h"
                | "o"
        )
}

#[inline]
fn is_particle(w: &str) -> bool {
    matches!(
        w,
        "pač" | "torej"
            | "pravzaprav"
            | "morda"
            | "seveda"
            | "sicer"
            | "namreč"
            | "vsekakor"
            | "sploh"
            | "že"
            | "še"
            | "tudi"
            | "le"
            | "samo"
            | "predvsem"
    )
}

#[inline]
fn is_conj_start(w: &str) -> bool {
    matches!(
        w,
        "in" | "pa"
            | "a"
            | "ampak"
            | "toda"
            | "vendar"
            | "saj"
            | "ker"
            | "če"
            | "ko"
            | "da"
            | "ali"
            | "torej"
            | "zato"
            | "potem"
            | "nato"
            | "sicer"
            | "prav"
            | "tudi"
            | "v"
    )
}

#[inline]
fn is_neg_start(w: &str) -> bool {
    matches!(
        w,
        "ne" | "ni" | "niti" | "nihče" | "nič" | "nikdar" | "nikoli"
    )
}

/// Split `text` identically to `re.split(r"(?<=[.!?…])\s+|\n+", text)`.
fn split_sentences_spans(text: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    let len = bytes.len();

    while i < len {
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch == '\n' {
            out.push((start, i, &text[start..i]));
            i += ch_len;
            while i < len {
                let nc = text[i..].chars().next().unwrap();
                if nc == '\n' {
                    i += nc.len_utf8();
                } else {
                    break;
                }
            }
            start = i;
            continue;
        }
        if is_sentence_punct(ch) {
            let after_punct = i + ch_len;
            if after_punct < len {
                let nc = text[after_punct..].chars().next().unwrap();
                if nc.is_whitespace() {
                    out.push((start, after_punct, &text[start..after_punct]));
                    let mut j = after_punct + nc.len_utf8();
                    while j < len {
                        let wc = text[j..].chars().next().unwrap();
                        if wc.is_whitespace() {
                            j += wc.len_utf8();
                        } else {
                            break;
                        }
                    }
                    start = j;
                    i = j;
                    continue;
                }
            }
        }
        i += ch_len;
    }
    if start <= len {
        out.push((start, len, &text[start..]));
    }
    out
}

fn split_sentences(text: &str) -> Vec<&str> {
    split_sentences_spans(text).into_iter().map(|(_, _, s)| s).collect()
}

fn extract_words_lower(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (idx, ch) in s.char_indices() {
        if is_word_char(ch) {
            if cur_start.is_none() {
                cur_start = Some(idx);
            }
        } else if let Some(st) = cur_start.take() {
            words.push(s[st..idx].to_lowercase());
        }
    }
    if let Some(st) = cur_start {
        words.push(s[st..].to_lowercase());
    }
    words
}

fn extract_frame(s_raw: &str) -> Option<[f32; N_FRAME]> {
    let s = s_raw.trim();
    if s.is_empty() {
        return None;
    }
    let words = extract_words_lower(s);
    let nw = words.len();
    if nw < 3 {
        return None;
    }

    let nw_f = nw as f64;
    let inv_nw = 1.0 / nw_f;

    let mut sum_wl = 0usize;
    let mut long_w = 0usize;
    let mut short_w = 0usize;
    for w in &words {
        let wl = w.chars().count();
        sum_wl += wl;
        if wl >= 8 {
            long_w += 1;
        }
        if wl <= 3 {
            short_w += 1;
        }
    }
    let mean_wl = (sum_wl as f64) * inv_nw;
    let mut var_wl = 0.0f64;
    for w in &words {
        let d = (w.chars().count() as f64) - mean_wl;
        var_wl += d * d;
    }
    var_wl *= inv_nw;

    let mut n_clauses = 1usize;
    let mut comma_c = 0usize;
    let mut semi_c = 0usize;
    let mut colon_c = 0usize;
    let mut dash_em_en = 0usize;
    let mut paren_c = 0usize;
    let mut quote_c = 0usize;
    let mut cap_c = 0usize;
    let mut dig_c = 0usize;
    let mut n_chars = 0usize;
    let mut has_ellip_char = false;

    for ch in s.chars() {
        n_chars += 1;
        if ch.is_uppercase() {
            cap_c += 1;
        }
        if ch.is_ascii_digit() {
            dig_c += 1;
        }
        match ch {
            ',' => {
                comma_c += 1;
                n_clauses += 1;
            }
            ';' => {
                semi_c += 1;
                n_clauses += 1;
            }
            ':' => {
                colon_c += 1;
                n_clauses += 1;
            }
            '—' | '–' => {
                dash_em_en += 1;
                n_clauses += 1;
            }
            '(' | ')' => paren_c += 1,
            '"' | '„' | '“' | '»' | '«' => quote_c += 1,
            '…' => has_ellip_char = true,
            _ => {}
        }
    }
    let dash_ascii = s.matches(" - ").count();
    let dash_total = dash_em_en + dash_ascii;
    let n_chars_f = n_chars.max(1) as f64;

    // Last 2 Unicode scalar chars check for '!' / '?'
    let mut tail_excl = false;
    let mut tail_quest = false;
    for ch in s.chars().rev().take(2) {
        if ch == '!' {
            tail_excl = true;
        } else if ch == '?' {
            tail_quest = true;
        }
    }
    let has_ellip = has_ellip_char || s.contains("...");

    let denom_pos = (nw - 1).max(1) as f64;
    let mut fw_cnt = 0usize;
    let mut fw_pos_sum = 0.0f64;
    let mut cl_cnt = 0usize;
    let mut cl_pos_sum = 0.0f64;
    let mut part_cnt = 0usize;
    let mut suf_ti = 0usize;
    let mut suf_nje = 0usize;
    let mut suf_ost = 0usize;
    let mut suf_stvo = 0usize;
    let mut suf_cija = 0usize;
    let mut suf_ski = 0usize;

    for (i, w) in words.iter().enumerate() {
        let rel = (i as f64) / denom_pos;
        if is_fw(w) {
            fw_cnt += 1;
            fw_pos_sum += rel;
        }
        if is_clitic(w) {
            cl_cnt += 1;
            cl_pos_sum += rel;
        }
        if is_particle(w) {
            part_cnt += 1;
        }
        if w.chars().count() >= 4 {
            if w.ends_with("ti") || w.ends_with('t') {
                suf_ti += 1;
            }
            if w.ends_with("nje")
                || w.ends_with("nja")
                || w.ends_with("nju")
                || w.ends_with("njem")
                || w.ends_with("nji")
            {
                suf_nje += 1;
            }
            if w.ends_with("ost") || w.ends_with("osti") || w.ends_with("ostjo") {
                suf_ost += 1;
            }
            if w.ends_with("stvo")
                || w.ends_with("stva")
                || w.ends_with("stvu")
                || w.ends_with("stvom")
            {
                suf_stvo += 1;
            }
            if w.ends_with("cija")
                || w.ends_with("cije")
                || w.ends_with("ciji")
                || w.ends_with("cijo")
            {
                suf_cija += 1;
            }
            if w.ends_with("ski")
                || w.ends_with("ska")
                || w.ends_with("sko")
                || w.ends_with("skega")
                || w.ends_with("skem")
                || w.ends_with("skih")
            {
                suf_ski += 1;
            }
        }
    }

    let cl_rel = if cl_cnt > 0 {
        cl_pos_sum / (cl_cnt as f64)
    } else {
        -0.1
    };
    let fw_rel = if fw_cnt > 0 {
        fw_pos_sum / (fw_cnt as f64)
    } else {
        0.5
    };
    let cl_pos2 = if nw >= 2 && is_clitic(&words[1]) {
        1.0
    } else {
        0.0
    };
    let conj_st = if is_conj_start(&words[0]) { 1.0 } else { 0.0 };
    let neg_st = if is_neg_start(&words[0]) { 1.0 } else { 0.0 };
    let short_flag = if nw <= 6 { 1.0 } else { 0.0 };

    Some([
        nw_f.ln_1p() as f32,
        n_clauses as f32,
        mean_wl as f32,
        var_wl.sqrt() as f32,
        ((long_w as f64) * inv_nw) as f32,
        ((short_w as f64) * inv_nw) as f32,
        ((comma_c as f64) * inv_nw) as f32,
        ((semi_c as f64) * inv_nw) as f32,
        ((colon_c as f64) * inv_nw) as f32,
        ((dash_total as f64) * inv_nw) as f32,
        ((paren_c as f64) * inv_nw) as f32,
        if tail_excl { 1.0 } else { 0.0 },
        if tail_quest { 1.0 } else { 0.0 },
        if has_ellip { 1.0 } else { 0.0 },
        ((cap_c as f64) / n_chars_f) as f32,
        ((dig_c as f64) / n_chars_f) as f32,
        ((quote_c as f64) * inv_nw) as f32,
        conj_st,
        neg_st,
        short_flag,
        ((fw_cnt as f64) * inv_nw) as f32,
        ((cl_cnt as f64) * inv_nw) as f32,
        cl_rel as f32,
        cl_pos2,
        ((part_cnt as f64) * inv_nw) as f32,
        fw_rel as f32,
        ((suf_ti as f64) * inv_nw) as f32,
        ((suf_nje as f64) * inv_nw) as f32,
        ((suf_ost as f64) * inv_nw) as f32,
        ((suf_stvo as f64) * inv_nw) as f32,
        ((suf_cija as f64) * inv_nw) as f32,
        ((suf_ski as f64) * inv_nw) as f32,
    ])
}

#[inline]
fn median_f32(buf: &mut [f32]) -> f32 {
    buf.sort_by(|a, b| a.total_cmp(b));
    let n = buf.len();
    if n % 2 == 1 {
        buf[n / 2]
    } else {
        0.5 * (buf[n / 2 - 1] + buf[n / 2])
    }
}

pub fn extract_prosodic_single(
    text: &str,
    max_sents: usize,
    min_sents: usize,
) -> ([f32; N_P96], [f32; N_DYN96], bool) {
    let mut frames: Vec<[f32; N_FRAME]> = Vec::with_capacity(max_sents.min(64));
    for s in split_sentences(text) {
        if let Some(fr) = extract_frame(s) {
            frames.push(fr);
            if frames.len() >= max_sents {
                break;
            }
        }
    }
    let n = frames.len();
    if n < min_sents || n == 0 {
        return ([0.0; N_P96], [0.0; N_DYN96], false);
    }

    let n_f = n as f64;
    let mut p96 = [0.0f32; N_P96];
    let mut dyn96 = [0.0f32; N_DYN96];
    let mut col = vec![0.0f32; n];

    for c in 0..N_FRAME {
        let mut sum = 0.0f64;
        for t in 0..n {
            let v = frames[t][c];
            col[t] = v;
            sum += v as f64;
        }
        let mu = sum / n_f;
        let mut var_sum = 0.0f64;
        for t in 0..n {
            let d = (col[t] as f64) - mu;
            var_sum += d * d;
        }
        let var = var_sum / n_f;
        let sd = var.sqrt();
        let sd_eps = sd + 1e-4;
        let sd_eps2 = sd_eps * sd_eps;

        // Lag-1, lag-2, norm_jump in original sentence order
        let mut l1_sum = 0.0f64;
        let mut jmp_sum = 0.0f64;
        if n > 1 {
            for t in 0..(n - 1) {
                let a = (col[t] as f64) - mu;
                let b = (col[t + 1] as f64) - mu;
                l1_sum += a * b;
                jmp_sum += ((col[t + 1] as f64) - (col[t] as f64)).abs();
            }
        }
        let l1 = if n > 1 {
            (l1_sum / ((n - 1) as f64)) / sd_eps2
        } else {
            0.0
        };
        let jmp = if n > 1 {
            (jmp_sum / ((n - 1) as f64)) / sd_eps
        } else {
            0.0
        };
        let l2 = if n >= 4 {
            let mut l2_sum = 0.0f64;
            for t in 0..(n - 2) {
                let a = (col[t] as f64) - mu;
                let b = (col[t + 2] as f64) - mu;
                l2_sum += a * b;
            }
            (l2_sum / ((n - 2) as f64)) / sd_eps2
        } else {
            0.0
        };

        // Median & MAD (sorts `col` in place after lag/jump are computed)
        let med = median_f32(&mut col) as f64;
        let mut mad_sum = 0.0f64;
        for t in 0..n {
            mad_sum += ((col[t] as f64) - med).abs();
        }
        let mad = mad_sum / n_f;

        p96[c] = mu as f32;
        p96[N_FRAME + c] = sd as f32;
        p96[2 * N_FRAME + c] = mad as f32;

        dyn96[c] = l1.clamp(-5.0, 5.0) as f32;
        dyn96[N_FRAME + c] = l2.clamp(-5.0, 5.0) as f32;
        dyn96[2 * N_FRAME + c] = jmp.clamp(-5.0, 5.0) as f32;
    }

    (p96, dyn96, true)
}

fn byte_to_char_offset(text: &str, byte_idx: usize) -> usize {
    text[..byte_idx].chars().count()
}

/// Extract per-sentence prosodic frames and their exact Unicode character spans
/// `(start_char, end_char)` in `text` (safe for direct Python `text[start:end]` slicing).
#[pyfunction]
#[pyo3(signature = (text, max_sents=200, lang_agnostic=false))]
pub fn extract_sentence_frames<'py>(
    py: Python<'py>,
    text: &str,
    max_sents: usize,
    lang_agnostic: bool,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Vec<(usize, usize)>)> {
    let dim = if lang_agnostic { N_FRAME_AGNOSTIC } else { N_FRAME };
    let mut flat = Vec::new();
    let mut spans = Vec::new();
    let mut count = 0usize;

    for (b_start, b_end, s_raw) in split_sentences_spans(text) {
        if let Some(fr) = extract_frame(s_raw) {
            // Trim leading/trailing whitespace so spans point precisely to the sentence text
            let lead_ws = s_raw.len() - s_raw.trim_start().len();
            let trail_ws = s_raw.len() - s_raw.trim_end().len();
            let cs = byte_to_char_offset(text, b_start + lead_ws);
            let ce = byte_to_char_offset(text, b_end - trail_ws);
            flat.extend_from_slice(&fr[..dim]);
            spans.push((cs, ce));
            count += 1;
            if count >= max_sents {
                break;
            }
        }
    }
    let arr = PyArray1::from_vec(py, flat).reshape([count, dim])?;
    Ok((arr, spans))
}

/// Return the ordered per-sentence prosodic frame channel names (`32` or `20`).
#[pyfunction]
#[pyo3(signature = (lang_agnostic=false))]
pub fn prosody_frame_names(lang_agnostic: bool) -> Vec<String> {
    let n = if lang_agnostic { N_FRAME_AGNOSTIC } else { N_FRAME };
    FRAME_NAMES[..n].iter().map(|s| (*s).to_string()).collect()
}

/// Return `(p_names, dyn_names)` for `extract_prosodic_features` / `extract_prosodic_batch`.
#[pyfunction]
#[pyo3(signature = (lang_agnostic=false))]
pub fn prosody_feature_names(lang_agnostic: bool) -> (Vec<String>, Vec<String>) {
    let n = if lang_agnostic { N_FRAME_AGNOSTIC } else { N_FRAME };
    let base = &FRAME_NAMES[..n];
    let mut p_names = Vec::with_capacity(n * 3);
    for &b in base {
        p_names.push(format!("{b}_mean"));
    }
    for &b in base {
        p_names.push(format!("{b}_std"));
    }
    for &b in base {
        p_names.push(format!("{b}_mad"));
    }
    let mut d_names = Vec::with_capacity(n * 3);
    for &b in base {
        d_names.push(format!("{b}_lag1"));
    }
    for &b in base {
        d_names.push(format!("{b}_lag2"));
    }
    for &b in base {
        d_names.push(format!("{b}_jump"));
    }
    (p_names, d_names)
}

fn slice_agnostic(p96: &[f32; N_P96], d96: &[f32; N_DYN96]) -> (Vec<f32>, Vec<f32>) {
    let mut p = Vec::with_capacity(N_FRAME_AGNOSTIC * 3);
    let mut d = Vec::with_capacity(N_FRAME_AGNOSTIC * 3);
    for blk in 0..3 {
        let s = blk * N_FRAME;
        p.extend_from_slice(&p96[s..s + N_FRAME_AGNOSTIC]);
        d.extend_from_slice(&d96[s..s + N_FRAME_AGNOSTIC]);
    }
    (p, d)
}

/// Extract zero-NLP prosodic dispersion (`P96` / `P60`: mean/std/MAD) and 1D dynamics
/// (`dyn96` / `dyn60`: lag-1/lag-2 autocorrelation + normalized jump) for a single text.
#[pyfunction]
#[pyo3(signature = (text, max_sents=200, min_sents=5, lang_agnostic=false))]
pub fn extract_prosodic_features<'py>(
    py: Python<'py>,
    text: &str,
    max_sents: usize,
    min_sents: usize,
    lang_agnostic: bool,
) -> (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>, bool) {
    let (p96, dyn96, has_p) = extract_prosodic_single(text, max_sents, min_sents);
    if lang_agnostic {
        let (p, d) = slice_agnostic(&p96, &dyn96);
        (PyArray1::from_vec(py, p), PyArray1::from_vec(py, d), has_p)
    } else {
        (
            PyArray1::from_vec(py, p96.to_vec()),
            PyArray1::from_vec(py, dyn96.to_vec()),
            has_p,
        )
    }
}

/// `rayon`-parallel batch extraction of prosodic dispersion, dynamics, and `has_prosody` mask.
///
/// Returns `(P[N, 96|60] float32, DYN[N, 96|60] float32, HAS_PROSODY[N] uint8)`.
#[pyfunction]
#[pyo3(signature = (texts, max_sents=200, min_sents=5, lang_agnostic=false))]
pub fn extract_prosodic_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    max_sents: usize,
    min_sents: usize,
    lang_agnostic: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<u8>>,
)> {
    let n = texts.len();
    let out_dim = if lang_agnostic { N_FRAME_AGNOSTIC * 3 } else { N_P96 };
    let results: Vec<([f32; N_P96], [f32; N_DYN96], bool)> = py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| extract_prosodic_single(t, max_sents, min_sents))
            .collect()
    });

    let mut p_flat = Vec::with_capacity(n * out_dim);
    let mut d_flat = Vec::with_capacity(n * out_dim);
    let mut h_flat = Vec::with_capacity(n);
    for (p, d, h) in results {
        if lang_agnostic {
            let (pa, da) = slice_agnostic(&p, &d);
            p_flat.extend_from_slice(&pa);
            d_flat.extend_from_slice(&da);
        } else {
            p_flat.extend_from_slice(&p);
            d_flat.extend_from_slice(&d);
        }
        h_flat.push(if h { 1u8 } else { 0u8 });
    }
    let p_arr = PyArray1::from_vec(py, p_flat).reshape([n, out_dim])?;
    let d_arr = PyArray1::from_vec(py, d_flat).reshape([n, out_dim])?;
    let h_arr = PyArray1::from_vec(py, h_flat);
    Ok((p_arr, d_arr, h_arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prosody_feature_name_lengths() {
        let (p96, d96) = prosody_feature_names(false);
        assert_eq!(p96.len(), N_P96);
        assert_eq!(d96.len(), N_DYN96);
        let (p60, d60) = prosody_feature_names(true);
        assert_eq!(p60.len(), N_FRAME_AGNOSTIC * 3);
        assert_eq!(d60.len(), N_FRAME_AGNOSTIC * 3);
    }

    #[test]
    fn test_unicode_char_spans() {
        let text = "Še en lep sončen dan je! Drugi stavek ima čudovit ritem… Tretji stavek zaključuje misel.";
        let spans = split_sentences_spans(text);
        assert_eq!(spans.len(), 3);
        for (bs, be, sub) in spans {
            let cs = byte_to_char_offset(text, bs);
            let ce = byte_to_char_offset(text, be);
            let sliced: String = text.chars().skip(cs).take(ce - cs).collect();
            assert_eq!(sliced, sub);
        }
    }
}
