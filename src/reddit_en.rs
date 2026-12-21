use ahash::AHashSet;
use pyo3::prelude::*;
use rayon::prelude::*;

pub const KEPT: u8 = 0;
pub const DROP_EMPTY_OR_QUOTE: u8 = 1;
pub const DROP_OVER_MAX_STRIPPED: u8 = 2;
pub const DROP_NON_EN: u8 = 3;
pub const DROP_TOO_SHORT: u8 = 4;

const STOP_SLUGS_EN: &[&str] = &[
    "http", "https", "www", "html", "htm", "php", "asp", "index", "article",
    "articles", "news", "story", "stories", "post", "posts", "comment",
    "comments", "reddit", "youtube", "youtu", "watch", "status", "video",
    "videos", "image", "images", "imgur", "wiki", "wikipedia", "twitter",
    "facebook", "tumblr", "github", "medium", "blog", "amp", "com", "org",
    "net", "gov", "edu",
];

struct EnCleanerConfig {
    fw_vocab: AHashSet<String>,
    stop_slugs: AHashSet<&'static str>,
}

impl EnCleanerConfig {
    fn new(fw_vocab_vec: Vec<String>) -> Self {
        let mut fw_vocab = AHashSet::with_capacity(fw_vocab_vec.len());
        for w in fw_vocab_vec {
            fw_vocab.insert(w.to_ascii_lowercase());
        }
        let mut stop_slugs = AHashSet::with_capacity(STOP_SLUGS_EN.len());
        for &s in STOP_SLUGS_EN {
            stop_slugs.insert(s);
        }
        Self {
            fw_vocab,
            stop_slugs,
        }
    }
}

fn unescape_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        if ch == '\u{200B}' || ch == '\u{FEFF}' {
            i += ch.len_utf8();
            continue;
        }
        if ch == '&' {
            let rest = &text[i..];
            if rest.starts_with("&gt;") {
                out.push('>');
                i += 4;
                continue;
            } else if rest.starts_with("&lt;") {
                out.push('<');
                i += 4;
                continue;
            } else if rest.starts_with("&amp;") {
                out.push('&');
                i += 5;
                continue;
            } else if rest.starts_with("&quot;") {
                out.push('"');
                i += 6;
                continue;
            } else if rest.starts_with("&#39;") {
                out.push('\'');
                i += 5;
                continue;
            } else if rest.starts_with("&nbsp;") {
                out.push(' ');
                i += 6;
                continue;
            }
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn count_alnum_words(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    count
}

fn strip_fenced_code_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 3..];
        if let Some(end) = after_start.find("```") {
            out.push('\n');
            rest = &after_start[end + 3..];
        } else {
            out.push_str(&rest[start..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn is_url_start(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() >= 7 && b[..7].eq_ignore_ascii_case(b"http://") {
        return true;
    }
    if b.len() >= 8 && b[..8].eq_ignore_ascii_case(b"https://") {
        return true;
    }
    if b.len() >= 4 && b[..4].eq_ignore_ascii_case(b"www.") {
        return true;
    }
    false
}

fn extract_ascii_tokens(text: &str) -> AHashSet<String> {
    let mut out = AHashSet::new();
    let mut cur = String::new();
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() {
            cur.push((b as char).to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 4 && !cur.bytes().all(|x| x.is_ascii_digit()) {
                out.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 4 && !cur.bytes().all(|x| x.is_ascii_digit()) {
        out.insert(cur);
    }
    out
}

fn extract_url_slug_tokens(url: &str, stop_slugs: &AHashSet<&'static str>) -> AHashSet<String> {
    let after_scheme = if let Some(pos) = url.find("://") {
        &url[pos + 3..]
    } else {
        url
    };
    let path_part = match after_scheme.find('/') {
        Some(idx) => &after_scheme[idx + 1..],
        None => return AHashSet::new(),
    };
    extract_ascii_tokens(path_part)
        .into_iter()
        .filter(|t| !stop_slugs.contains(t.as_str()))
        .collect()
}

fn line_matches_slug(line: &str, slugs: &AHashSet<String>) -> bool {
    if slugs.is_empty() {
        return false;
    }
    let toks = extract_ascii_tokens(line);
    if toks.is_empty() {
        return false;
    }
    let ov = toks.iter().filter(|t| slugs.contains(*t)).count();
    ov >= 2 && (ov as f64) / (toks.len() as f64) >= 0.4
}

fn strip_markdown_noise(raw: &str) -> String {
    // 1. Unescape WYSIWYG backslash escapes
    let mut s1 = String::with_capacity(raw.len());
    let b = raw.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        if b[i] == b'\\'
            && i + 1 < n
            && matches!(
                b[i + 1],
                b'_' | b'*' | b'~' | b'[' | b']' | b'(' | b')' | b'>' | b'#' | b'+' | b'-' | b'.' | b'!' | b'^' | b'`'
            )
        {
            s1.push(b[i + 1] as char);
            i += 2;
        } else {
            let ch = raw[i..].chars().next().unwrap();
            s1.push(ch);
            i += ch.len_utf8();
        }
    }

    // 2. Strip r/... and u/... mentions
    let mut s2 = String::with_capacity(s1.len());
    let b = s1.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        let prev_ok = i == 0
            || matches!(b[i - 1], b' ' | b'\t' | b'(' | b'[' | b'"' | b'\'' | b'\n' | b'\r');
        if prev_ok {
            let mut k = i;
            if b[k] == b'/' {
                k += 1;
            }
            if k + 2 < n && matches!(b[k], b'r' | b'R' | b'u' | b'U') && b[k + 1] == b'/' {
                let start_name = k + 2;
                let mut end = start_name;
                while end < n
                    && (b[end].is_ascii_alphanumeric() || b[end] == b'_' || b[end] == b'-')
                {
                    end += 1;
                }
                if end - start_name >= 2 {
                    s2.push(' ');
                    i = end;
                    continue;
                }
            }
        }
        let ch = s1[i..].chars().next().unwrap();
        s2.push(ch);
        i += ch.len_utf8();
    }

    // 3. Strip leading markdown headings (#..######) and bullets (-, *, •)
    let mut trimmed = s2.trim_start();
    let mut hash_cnt = 0;
    for ch in trimmed.chars() {
        if ch == '#' && hash_cnt < 6 {
            hash_cnt += 1;
        } else {
            break;
        }
    }
    if hash_cnt > 0 {
        let after = &trimmed[hash_cnt..];
        if after.starts_with(' ') || after.starts_with('\t') {
            trimmed = after.trim_start();
        }
    }
    let mut chars = trimmed.chars();
    if let Some(first) = chars.next() {
        if matches!(first, '-' | '*' | '•') {
            let rest = chars.as_str();
            if rest.starts_with(' ') || rest.starts_with('\t') {
                trimmed = rest.trim_start();
            }
        }
    }

    // 4. Strip ^ superscripts while preserving inner text
    let mut s3 = String::with_capacity(trimmed.len());
    let b = trimmed.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        if b[i] == b'^' {
            while i < n && b[i] == b'^' {
                i += 1;
            }
            if i < n && b[i] == b'(' {
                if let Some(rel) = trimmed[i + 1..].find(')') {
                    s3.push_str(&trimmed[i + 1..i + 1 + rel]);
                    i = i + 1 + rel + 1;
                    continue;
                }
            } else {
                let start = i;
                while i < n && b[i].is_ascii_alphanumeric() {
                    i += 1;
                }
                s3.push_str(&trimmed[start..i]);
                continue;
            }
        }
        let ch = trimmed[i..].chars().next().unwrap();
        s3.push(ch);
        i += ch.len_utf8();
    }

    // 5. Strip empty () / [] and collapse horizontal whitespace
    let mut s4 = String::with_capacity(s3.len());
    let b = s3.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        if b[i] == b'(' || b[i] == b'[' {
            let close = if b[i] == b'(' { b')' } else { b']' };
            let mut j = i + 1;
            while j < n && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < n && b[j] == close {
                s4.push(' ');
                i = j + 1;
                continue;
            }
        }
        let ch = s3[i..].chars().next().unwrap();
        s4.push(ch);
        i += ch.len_utf8();
    }

    let mut out = String::with_capacity(s4.len());
    let mut prev_ws = false;
    for ch in s4.trim().chars() {
        if ch == ' ' || ch == '\t' {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

fn clean_line_urls_en(line: &str, stop_slugs: &AHashSet<&'static str>) -> (String, AHashSet<String>) {
    let mut tmp = String::with_capacity(line.len());
    let mut slugs: AHashSet<String> = AHashSet::new();
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0;

    // Step A: Markdown links [anchor](url) and dangling [anchor](
    while i < n {
        if b[i] == b'[' {
            if let Some(cb_rel) = line[i + 1..].find(']') {
                let cb = i + 1 + cb_rel;
                if cb + 1 < n && b[cb + 1] == b'(' {
                    // Try proper [anchor](url) without whitespace inside url
                    if let Some(cp_rel) = line[cb + 2..].find(')') {
                        let cp = cb + 2 + cp_rel;
                        let url = &line[cb + 2..cp];
                        if !url.is_empty() && !url.chars().any(|c| c.is_whitespace()) {
                            let anchor = line[i + 1..cb].trim();
                            for s in extract_url_slug_tokens(url, stop_slugs) {
                                slugs.insert(s);
                            }
                            if anchor.is_empty()
                                || is_url_start(anchor)
                                || anchor.contains("http://")
                                || anchor.contains("https://")
                            {
                                tmp.push(' ');
                            } else {
                                tmp.push_str(anchor);
                            }
                            i = cp + 1;
                            continue;
                        }
                    }
                    // Dangling [anchor]( followed by end/space/punct
                    let mut j = cb + 2;
                    while j < n && matches!(b[j], b' ' | b'\t') {
                        j += 1;
                    }
                    if j == n
                        || matches!(
                            b[j],
                            b'.' | b',' | b'!' | b'?' | b';' | b':' | b'\n' | b'\r'
                        )
                    {
                        tmp.push_str(&line[i + 1..cb]);
                        i = cb + 2;
                        continue;
                    }
                    // Also handle [anchor](  where whitespace preceded more text
                    if j > cb + 2 {
                        tmp.push_str(&line[i + 1..cb]);
                        i = cb + 2;
                        continue;
                    }
                }
            }
        }
        let ch = line[i..].chars().next().unwrap();
        tmp.push(ch);
        i += ch.len_utf8();
    }

    // Step B: Bare URLs
    let mut out = String::with_capacity(tmp.len());
    let b = tmp.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        let prev_ok = i == 0
            || matches!(
                b[i - 1],
                b' ' | b'\t' | b'(' | b'<' | b'[' | b',' | b'"' | b'\'' | b'\n' | b'\r'
            );
        if prev_ok && is_url_start(&tmp[i..]) {
            let mut j = i;
            while j < n
                && !b[j].is_ascii_whitespace()
                && !matches!(b[j], b')' | b'>' | b']' | b'"')
            {
                j += 1;
            }
            for s in extract_url_slug_tokens(&tmp[i..j], stop_slugs) {
                slugs.insert(s);
            }
            out.push(' ');
            i = j;
            continue;
        }
        let ch = tmp[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    (strip_markdown_noise(&out), slugs)
}

fn is_english_comment(
    text: &str,
    fw_vocab: &AHashSet<String>,
    min_ascii_ratio: f64,
    min_fw_rate: f64,
    fw_check_min_words: usize,
) -> bool {
    let mut letters = 0usize;
    let mut ascii_letters = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            letters += 1;
            if ch.is_ascii() {
                ascii_letters += 1;
            }
        }
    }
    if letters == 0 {
        return false;
    }
    if (ascii_letters as f64) / (letters as f64) < min_ascii_ratio {
        return false;
    }

    let mut word_count = 0usize;
    let mut fw_hits = 0usize;
    let mut cur = String::new();
    let mut flush = |buf: &mut String| {
        let w = buf.trim_matches('\'');
        if !w.is_empty() {
            word_count += 1;
            let hit = fw_vocab.contains(w)
                || w.split_once('\'').is_some_and(|(h, _)| fw_vocab.contains(h));
            if hit {
                fw_hits += 1;
            }
        }
        buf.clear();
    };
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() || ch == '\'' {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            flush(&mut cur);
        }
    }
    if !cur.is_empty() {
        flush(&mut cur);
    }
    if word_count == 0 {
        return false;
    }
    if word_count >= fw_check_min_words && (fw_hits as f64) / (word_count as f64) < min_fw_rate {
        return false;
    }
    true
}

fn clean_single_en(
    text: &str,
    cfg: &EnCleanerConfig,
    max_stripped_frac: f64,
    min_words: usize,
    min_ascii_ratio: f64,
    min_fw_rate: f64,
    fw_check_min_words: usize,
) -> (String, u8) {
    if text.trim().is_empty() {
        return (String::new(), DROP_EMPTY_OR_QUOTE);
    }

    let unesc = unescape_html(text).replace("\r\n", "\n").replace('\r', "\n");
    let raw_words = count_alnum_words(&unesc);
    if raw_words == 0 {
        return (String::new(), DROP_EMPTY_OR_QUOTE);
    }

    let no_code = strip_fenced_code_blocks(&unesc);
    let mut keep_lines: Vec<(String, AHashSet<String>)> = Vec::new();
    for line in no_code.split('\n') {
        let s = line.trim();
        if s.is_empty() {
            keep_lines.push((String::new(), AHashSet::new()));
            continue;
        }
        if s.starts_with('>') {
            continue;
        }
        // 4-space or tab indented code lines (unless bullet)
        if (line.starts_with("    ") || line.starts_with('\t'))
            && !s.starts_with('-')
            && !s.starts_with('*')
            && !s.starts_with('•')
        {
            continue;
        }
        let (cleaned, slugs) = clean_line_urls_en(line, &cfg.stop_slugs);
        if cleaned.is_empty() {
            continue;
        }
        keep_lines.push((cleaned, slugs));
    }

    // Drop adjacent URL-slug-matching headline lines
    let n_lines = keep_lines.len();
    let mut drop_mask = vec![false; n_lines];
    for i in 0..n_lines {
        if keep_lines[i].1.is_empty() {
            continue;
        }
        if i > 0 && !keep_lines[i - 1].0.is_empty() && line_matches_slug(&keep_lines[i - 1].0, &keep_lines[i].1) {
            drop_mask[i - 1] = true;
        }
        if i + 1 < n_lines && !keep_lines[i + 1].0.is_empty() && line_matches_slug(&keep_lines[i + 1].0, &keep_lines[i].1) {
            drop_mask[i + 1] = true;
        }
    }

    let mut joined = String::new();
    let mut blank_run = 0usize;
    for (i, (ln, _)) in keep_lines.into_iter().enumerate() {
        if drop_mask[i] {
            continue;
        }
        if ln.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !joined.is_empty() {
                joined.push('\n');
            }
        } else {
            blank_run = 0;
            if !joined.is_empty() {
                joined.push('\n');
            }
            joined.push_str(&ln);
        }
    }
    let cleaned_text = joined.trim().to_string();
    if cleaned_text.is_empty() {
        return (String::new(), DROP_EMPTY_OR_QUOTE);
    }

    let kept_words = count_alnum_words(&cleaned_text);
    if kept_words == 0 {
        return (String::new(), DROP_EMPTY_OR_QUOTE);
    }

    let stripped_frac = (raw_words.saturating_sub(kept_words) as f64) / (raw_words as f64);
    if stripped_frac > max_stripped_frac {
        return (String::new(), DROP_OVER_MAX_STRIPPED);
    }

    if min_words > 0 && kept_words < min_words {
        return (String::new(), DROP_TOO_SHORT);
    }

    if !is_english_comment(
        &cleaned_text,
        &cfg.fw_vocab,
        min_ascii_ratio,
        min_fw_rate,
        fw_check_min_words,
    ) {
        return (String::new(), DROP_NON_EN);
    }

    (cleaned_text, KEPT)
}

#[pyfunction]
#[pyo3(signature = (text, fw_vocab, max_stripped_frac=0.50, min_words=0, min_ascii_ratio=0.85, min_fw_rate=0.15, fw_check_min_words=10))]
pub fn clean_reddit_en_comment_rs(
    text: &str,
    fw_vocab: Vec<String>,
    max_stripped_frac: f64,
    min_words: usize,
    min_ascii_ratio: f64,
    min_fw_rate: f64,
    fw_check_min_words: usize,
) -> (String, u8) {
    let cfg = EnCleanerConfig::new(fw_vocab);
    clean_single_en(
        text,
        &cfg,
        max_stripped_frac,
        min_words,
        min_ascii_ratio,
        min_fw_rate,
        fw_check_min_words,
    )
}

#[pyfunction]
#[pyo3(signature = (texts, fw_vocab, max_stripped_frac=0.50, min_words=0, min_ascii_ratio=0.85, min_fw_rate=0.15, fw_check_min_words=10))]
pub fn clean_reddit_en_comments_batch_rs(
    py: Python<'_>,
    texts: Vec<String>,
    fw_vocab: Vec<String>,
    max_stripped_frac: f64,
    min_words: usize,
    min_ascii_ratio: f64,
    min_fw_rate: f64,
    fw_check_min_words: usize,
) -> (Vec<String>, Vec<u8>) {
    let cfg = EnCleanerConfig::new(fw_vocab);
    py.allow_threads(|| {
        let res: Vec<(String, u8)> = texts
            .par_iter()
            .map(|t| {
                clean_single_en(
                    t,
                    &cfg,
                    max_stripped_frac,
                    min_words,
                    min_ascii_ratio,
                    min_fw_rate,
                    fw_check_min_words,
                )
            })
            .collect();
        let mut out_texts = Vec::with_capacity(res.len());
        let mut out_codes = Vec::with_capacity(res.len());
        for (s, c) in res {
            out_texts.push(s);
            out_codes.push(c);
        }
        (out_texts, out_codes)
    })
}
