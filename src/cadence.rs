use ahash::{AHashMap, AHashSet};
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::skeleton::{is_sl_alpha, sl_to_lower};

fn mattr_impl(words: &[String], window: usize) -> f64 {
    let n = words.len();
    if n == 0 {
        return 0.0;
    }
    if n < window || window == 0 {
        let uniq: AHashSet<&str> = words.iter().map(|s| s.as_str()).collect();
        return uniq.len() as f64 / (n.max(1) as f64);
    }
    let mut counts: AHashMap<&str, usize> = AHashMap::with_capacity(window);
    for w in &words[..window] {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }
    let wf = window as f64;
    let mut sum_ttr = counts.len() as f64 / wf;
    let steps = n - window;
    for i in window..n {
        let wo = words[i - window].as_str();
        if let Some(c) = counts.get_mut(wo) {
            *c -= 1;
            if *c == 0 {
                counts.remove(wo);
            }
        }
        let wi = words[i].as_str();
        *counts.entry(wi).or_insert(0) += 1;
        sum_ttr += counts.len() as f64 / wf;
    }
    sum_ttr / ((steps + 1) as f64)
}

/// Compute Moving-Average Type-Token Ratio (MATTR) over a sliding `window`.
#[pyfunction]
#[pyo3(signature = (words, window=100))]
pub fn compute_mattr(py: Python<'_>, words: Vec<String>, window: usize) -> f64 {
    py.allow_threads(|| mattr_impl(&words, window))
}

fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute sentence cadence and function-word statistics as a dictionary.
#[pyfunction]
pub fn compute_cadence_stats(
    py: Python<'_>,
    text: &str,
    allowed_fw: std::collections::HashSet<String>,
) -> HashMap<String, f64> {
    let fw_set: AHashSet<String> = allowed_fw.into_iter().collect();
    py.allow_threads(|| {
        let mut words: Vec<String> = Vec::with_capacity(text.len() / 6 + 8);
        let mut buf = String::with_capacity(32);
        for ch in text.chars() {
            if is_sl_alpha(ch) {
                buf.push(sl_to_lower(ch));
            } else if !buf.is_empty() {
                words.push(std::mem::take(&mut buf));
            }
        }
        if !buf.is_empty() {
            words.push(buf);
        }

        let n_w = words.len().max(1) as f64;
        let mattr_100 = mattr_impl(&words, 100);
        let fw_cnt = words.iter().filter(|w| fw_set.contains(w.as_str())).count();
        let fw_ratio = (fw_cnt as f64) / n_w;

        let mut slens: Vec<f64> = Vec::new();
        for seg in text.split(|c| c == '.' || c == '!' || c == '?') {
            let wc = seg.split_whitespace().count();
            if wc >= 3 {
                slens.push(wc as f64);
            }
        }
        let n_sents = slens.len().max(1) as f64;
        if slens.is_empty() {
            slens.push(12.0);
        }
        slens.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let sent_med = percentile_linear(&slens, 0.50);
        let sent_iqr = percentile_linear(&slens, 0.75) - percentile_linear(&slens, 0.25);
        let sent_mean = slens.iter().sum::<f64>() / (slens.len() as f64);
        let var = slens
            .iter()
            .map(|&v| {
                let d = v - sent_mean;
                d * d
            })
            .sum::<f64>()
            / (slens.len() as f64);
        let sent_cv = var.sqrt() / sent_mean.max(1.0);
        let commas = text.bytes().filter(|&b| b == b',').count() as f64;
        let comma_per_sent = commas / n_sents;

        let mut out = HashMap::with_capacity(6);
        out.insert("mattr_100".to_string(), mattr_100);
        out.insert("sent_med".to_string(), sent_med);
        out.insert("sent_iqr".to_string(), sent_iqr);
        out.insert("sent_cv".to_string(), sent_cv);
        out.insert("comma_per_sent".to_string(), comma_per_sent);
        out.insert("fw_ratio".to_string(), fw_ratio);
        out
    })
}
