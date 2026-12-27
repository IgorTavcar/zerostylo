use ahash::{AHashMap, AHashSet};
use numpy::PyArray2;
use pyo3::prelude::*;
use rayon::prelude::*;

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_sent_end(tok: &str) -> bool {
    matches!(tok, "." | "?" | "!" | "¤")
}

fn is_sig_punct(tok: &str) -> bool {
    matches!(tok, "," | "." | "?" | "!" | ";" | ":")
}

fn is_colloquial(w: &str) -> bool {
    matches!(
        w,
        "zdej" | "zdejle" | "tko" | "tut" | "tud" | "js" | "jst" | "sm" | "nebi" | "kwa" | "kajne"
    )
}

fn is_standard(w: &str) -> bool {
    matches!(w, "zdaj" | "sedaj" | "tako" | "tudi" | "jaz" | "sem")
}

fn tokenize_v2(raw_low: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = raw_low.chars().peekable();
    while let Some(&c) = chars.peek() {
        if is_word_char(c) {
            let mut w = String::new();
            while let Some(&ch) = chars.peek() {
                if is_word_char(ch) {
                    w.push(ch);
                    chars.next();
                } else {
                    break;
                }
            }
            tokens.push(w);
        } else if !c.is_whitespace() {
            let mut p = String::new();
            p.push(c);
            tokens.push(p);
            chars.next();
        } else {
            chars.next();
        }
    }
    tokens
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = (q / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn mattr(words: &[&str], window: usize) -> f64 {
    let n = words.len();
    if n == 0 {
        return 0.0;
    }
    if n <= window {
        let uniq: AHashSet<&str> = words.iter().copied().collect();
        return uniq.len() as f64 / n as f64;
    }
    let mut counts: AHashMap<&str, usize> = AHashMap::with_capacity(window);
    for &w in &words[..window] {
        *counts.entry(w).or_insert(0) += 1;
    }
    let mut unique = counts.len();
    let mut total_ttr = unique as f64 / window as f64;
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
        let entry = counts.entry(in_w).or_insert(0);
        if *entry == 0 {
            unique += 1;
        }
        *entry += 1;
        total_ttr += unique as f64 / window as f64;
    }
    total_ttr / (n - window + 1) as f64
}

fn yules_k_and_hapax(words: &[&str]) -> (f64, f64) {
    let n = words.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut freqs: AHashMap<&str, usize> = AHashMap::new();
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
    let n_f = n as f64;
    let yules_k = 1e4 * (m2 - n_f) / (n_f * n_f).max(1.0);
    let hapax = (*spectrum.get(&1).unwrap_or(&0) as f64) / (freqs.len().max(1) as f64);
    (yules_k, hapax)
}

fn count_ellipses(text: &str) -> usize {
    let mut count = 0usize;
    let mut dots = 0usize;
    for ch in text.chars() {
        if ch == '.' {
            dots += 1;
        } else {
            if dots >= 2 {
                count += 1;
            }
            dots = 0;
            if ch == '…' {
                count += 1;
            }
        }
    }
    if dots >= 2 {
        count += 1;
    }
    count
}

fn extract_one_v2(
    text: &str,
    allowed: &AHashSet<String>,
    invariable: &AHashSet<String>,
) -> ((String, String, String, String, String, String, String, String, String), [f64; 27]) {
    let raw_low = text.to_lowercase();
    let tokens = tokenize_v2(&raw_low);

    let mut clean_ci: Vec<String> = Vec::with_capacity(tokens.len());
    let mut morph_ci: Vec<String> = Vec::with_capacity(tokens.len());
    let mut morph_skel: Vec<String> = Vec::with_capacity(tokens.len());
    let mut fw_seq: Vec<String> = Vec::new();
    let mut raw_pref: Vec<String> = Vec::new();
    let mut raw_suf: Vec<String> = Vec::new();
    let mut barcode: Vec<&'static str> = Vec::new();
    let mut words_lower: Vec<String> = Vec::new();

    for tok in &tokens {
        let first = tok.chars().next().unwrap();
        if first.is_alphanumeric() {
            words_lower.push(tok.clone());
            if allowed.contains(tok.as_str()) {
                clean_ci.push(tok.clone());
                morph_ci.push(tok.clone());
                morph_skel.push(tok.clone());
                fw_seq.push(tok.clone());
                barcode.push("F");
            } else {
                clean_ci.push("x".to_string());
                let chars: Vec<char> = tok.chars().collect();
                let clen = chars.len();
                let suf3: String = if clen >= 3 {
                    chars[clen - 3..].iter().collect()
                } else {
                    tok.clone()
                };
                morph_ci.push(format!("m_{suf3}"));
                if clen >= 6 {
                    let pre2: String = chars[..2].iter().collect();
                    morph_skel.push(format!("s_{pre2}_{suf3}"));
                    barcode.push("L");
                } else {
                    morph_skel.push(format!("m_{suf3}"));
                    barcode.push("S");
                }
                if clen >= 3 {
                    let pre2: String = chars[..2].iter().collect();
                    let suf2: String = chars[clen - 2..].iter().collect();
                    raw_pref.push(pre2);
                    raw_suf.push(suf2);
                    raw_suf.push(suf3);
                }
            }
        } else {
            clean_ci.push(tok.clone());
            morph_ci.push(tok.clone());
            morph_skel.push(tok.clone());
            if is_sig_punct(tok) {
                barcode.push("P");
            }
        }
    }

    let mut boundary: Vec<String> = Vec::new();
    let n_tok = morph_ci.len();
    for i in 0..n_tok {
        let tok = &morph_ci[i];
        if i == 0 || is_sent_end(&morph_ci[i - 1]) {
            if !is_sent_end(tok) {
                boundary.push(format!("BOS_{tok}"));
                if i + 1 < n_tok && !is_sent_end(&morph_ci[i + 1]) {
                    boundary.push(format!("BOS_{tok}_{}", morph_ci[i + 1]));
                }
            }
        }
        if tok == "," {
            if i > 0 {
                boundary.push(format!("PRE_,_{}", morph_ci[i - 1]));
            }
            if i + 2 < n_tok {
                boundary.push(format!("POST_,_{}_{}", morph_ci[i + 1], morph_ci[i + 2]));
            }
        } else if tok == "." {
            if i > 0 {
                boundary.push(format!("PRE_._{}", morph_ci[i - 1]));
            }
            if i + 2 < n_tok {
                boundary.push(format!("POST_._{}_{}", morph_ci[i + 1], morph_ci[i + 2]));
            }
        }
    }

    // Dense stats (27 floats)
    let word_refs: Vec<&str> = words_lower.iter().map(|s| s.as_str()).collect();
    let n_words = word_refs.len().max(1) as f64;
    let n_chars = text.chars().count().max(1) as f64;
    let scale = 1000.0 / n_chars;

    let mattr_100 = mattr(&word_refs, 100);
    let (yules_k, hapax) = yules_k_and_hapax(&word_refs);

    let mut fw_cnt = 0usize;
    let mut inv_cnt = 0usize;
    let mut colloq_cnt = 0usize;
    let mut std_cnt = 0usize;
    let mut wlen_bins = [0.0f64; 8];
    let mut wlen_sum = 0.0f64;
    let mut wlen_sq_sum = 0.0f64;

    for &w in &word_refs {
        if allowed.contains(w) {
            fw_cnt += 1;
        }
        if invariable.contains(w) {
            inv_cnt += 1;
        }
        if is_colloquial(w) {
            colloq_cnt += 1;
        }
        if is_standard(w) {
            std_cnt += 1;
        }
        let wl = w.chars().count();
        let wl_f = wl as f64;
        wlen_bins[wl.min(8).saturating_sub(1)] += 1.0;
        wlen_sum += wl_f;
        wlen_sq_sum += wl_f * wl_f;
    }
    for b in &mut wlen_bins {
        *b /= n_words;
    }
    let (mean_wlen, std_wlen) = if !word_refs.is_empty() {
        let m = wlen_sum / (word_refs.len() as f64);
        let var = (wlen_sq_sum / (word_refs.len() as f64) - m * m).max(0.0);
        (m, var.sqrt())
    } else {
        (0.0, 0.0)
    };

    // Clause distances (word runs between significant punctuation, capped at 100)
    let mut dists: Vec<f64> = Vec::new();
    let mut run = 0usize;
    for tok in &tokens {
        if is_sig_punct(tok) {
            dists.push((run.min(100)) as f64);
            run = 0;
        } else if is_word_char(tok.chars().next().unwrap()) {
            run += 1;
        }
    }
    if dists.is_empty() {
        dists.push(0.0);
    }
    let clause_mean = dists.iter().sum::<f64>() / (dists.len() as f64);
    dists.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let clause_median = percentile_linear(&dists, 50.0);
    let q75 = percentile_linear(&dists, 75.0);
    let q25 = percentile_linear(&dists, 25.0);
    let clause_iqr = q75 - q25;

    let mut comma_cnt = 0usize;
    let mut period_cnt = 0usize;
    let mut excl_cnt = 0usize;
    let mut quest_cnt = 0usize;
    let mut c_cnt = 0usize;
    let mut ch_cnt = 0usize;
    let mut s_cnt = 0usize;
    let mut sh_cnt = 0usize;
    let mut z_cnt = 0usize;
    let mut zh_cnt = 0usize;

    for ch in raw_low.chars() {
        match ch {
            ',' => comma_cnt += 1,
            '.' => period_cnt += 1,
            '!' => excl_cnt += 1,
            '?' => quest_cnt += 1,
            'c' => c_cnt += 1,
            'č' => ch_cnt += 1,
            's' => s_cnt += 1,
            'š' => sh_cnt += 1,
            'z' => z_cnt += 1,
            'ž' => zh_cnt += 1,
            _ => {}
        }
    }
    let ell_cnt = count_ellipses(text);

    let dense = [
        mattr_100,
        yules_k,
        hapax,
        (fw_cnt as f64) / n_words,
        (inv_cnt as f64) / n_words,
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
        (comma_cnt as f64) * scale,
        (period_cnt as f64) * scale,
        (excl_cnt as f64) * scale,
        (quest_cnt as f64) * scale,
        (ell_cnt as f64) * scale,
        (ch_cnt as f64) / ((c_cnt + ch_cnt).max(1) as f64),
        (sh_cnt as f64) / ((s_cnt + sh_cnt).max(1) as f64),
        (zh_cnt as f64) / ((z_cnt + zh_cnt).max(1) as f64),
        (colloq_cnt as f64) / ((colloq_cnt + std_cnt).max(1) as f64),
    ];

    let streams = (
        clean_ci.join(" "),
        morph_ci.join(" "),
        morph_skel.join(" "),
        fw_seq.join(" "),
        boundary.join(" "),
        raw_pref.join(" "),
        raw_suf.join(" "),
        barcode.join(" "),
        raw_low,
    );
    (streams, dense)
}

/// Names of the 27 dense statistics returned by `extract_features_v2_batch`.
///
/// Note: `diacritic_c`, `diacritic_s`, `diacritic_z`, and `colloquial_ratio`
/// are Slovenian-specific orthographic/register signals (safe/neutral on other
/// languages, typically 0.0).
pub const DENSE_STAT_NAMES: [&str; 27] = [
    "mattr_100",
    "yules_k",
    "hapax_ratio",
    "fw_density",
    "inv_density",
    "wlen_1",
    "wlen_2",
    "wlen_3",
    "wlen_4",
    "wlen_5",
    "wlen_6",
    "wlen_7",
    "wlen_8plus",
    "mean_wlen",
    "std_wlen",
    "clause_mean",
    "clause_median",
    "clause_iqr",
    "rate_comma",
    "rate_period",
    "rate_excl",
    "rate_quest",
    "rate_ellipsis",
    "diacritic_c",
    "diacritic_s",
    "diacritic_z",
    "colloquial_ratio",
];

#[pyfunction]
pub fn dense_stat_names() -> Vec<String> {
    DENSE_STAT_NAMES.iter().map(|s| (*s).to_string()).collect()
}

/// Extract 9 normalized stylometric token streams and 27 dense statistics (`float64[N, 27]`).
///
/// Use `dense_stat_names()` for exact column names. Cast dense stats to `float32` before
/// passing to `fit_standard_scaler` / `symz_topk`.
#[pyfunction]
pub fn extract_features_v2_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
    allowed_words: Vec<String>,
    invariable_words: Vec<String>,
) -> PyResult<(
    Vec<(String, String, String, String, String, String, String, String, String)>,
    Bound<'py, PyArray2<f64>>,
)> {
    let allowed: AHashSet<String> = allowed_words.into_iter().collect();
    let invariable: AHashSet<String> = invariable_words.into_iter().collect();

    let results: Vec<((String, String, String, String, String, String, String, String, String), [f64; 27])> =
        py.allow_threads(|| {
            texts
                .par_iter()
                .map(|t| extract_one_v2(t, &allowed, &invariable))
                .collect()
        });

    let n = results.len();
    let mut streams = Vec::with_capacity(n);
    let mut dense_flat = Vec::with_capacity(n * 27);
    for (st, d) in results {
        streams.push(st);
        dense_flat.extend_from_slice(&d);
    }
    let arr = PyArray2::from_vec2(
        py,
        &dense_flat
            .chunks_exact(27)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>(),
    )?;
    Ok((streams, arr))
}
