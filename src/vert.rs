use pyo3::prelude::*;
use rayon::prelude::*;

pub fn parse_vert_impl(raw: &str) -> String {
    let mut paragraphs: Vec<String> = Vec::new();
    let mut cur_sent = String::with_capacity(256);
    let mut cur_para: Vec<String> = Vec::new();
    let mut no_space_next = true;

    let flush_sent = |cur_sent: &mut String, cur_para: &mut Vec<String>, no_space_next: &mut bool| {
        if !cur_sent.is_empty() {
            cur_para.push(std::mem::take(cur_sent));
        }
        *no_space_next = true;
    };

    let flush_para = |cur_sent: &mut String,
                      cur_para: &mut Vec<String>,
                      paragraphs: &mut Vec<String>,
                      no_space_next: &mut bool| {
        flush_sent(cur_sent, cur_para, no_space_next);
        if !cur_para.is_empty() {
            paragraphs.push(cur_para.join(" "));
            cur_para.clear();
        }
    };

    for line in raw.lines() {
        let s = line.trim_end_matches('\r');
        if s.is_empty() {
            continue;
        }
        if s == "<g/>" {
            no_space_next = true;
            continue;
        }
        if s.starts_with('<') {
            if s.starts_with("</s") {
                flush_sent(&mut cur_sent, &mut cur_para, &mut no_space_next);
            } else if s.starts_with("</p") {
                flush_para(&mut cur_sent, &mut cur_para, &mut paragraphs, &mut no_space_next);
            }
            continue;
        }
        let tok = match s.find('\t') {
            Some(pos) => &s[..pos],
            None => s,
        };
        if tok.is_empty() || (tok.starts_with('[') && tok.ends_with(']')) {
            continue;
        }
        if no_space_next || cur_sent.is_empty() {
            cur_sent.push_str(tok);
        } else {
            cur_sent.push(' ');
            cur_sent.push_str(tok);
        }
        no_space_next = false;
    }

    flush_para(&mut cur_sent, &mut cur_para, &mut paragraphs, &mut no_space_next);
    paragraphs.join("\n\n")
}

#[pyfunction]
pub fn parse_vert_to_text(py: Python<'_>, raw: &str) -> String {
    py.allow_threads(|| parse_vert_impl(raw))
}

#[pyfunction]
pub fn parse_vert_batch(py: Python<'_>, docs: Vec<String>) -> Vec<String> {
    py.allow_threads(|| docs.par_iter().map(|d| parse_vert_impl(d)).collect())
}
