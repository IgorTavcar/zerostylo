use ahash::AHashSet;
use pyo3::prelude::*;
use rayon::prelude::*;

const STOP_SLUGS: &[&str] = &[
    "http", "https", "www", "html", "index", "article", "novice", "clanek",
    "video", "slovenija", "svet", "sport", "komentar", "watch", "status",
    "comments", "reddit", "youtu", "rtvslo", "24ur", "delo", "dnevnik",
    "vecer", "siol", "n1info", "zurnal24", "finance", "necenzurirano",
    "nova24tv", "mladina", "reporter", "amp", "news", "post", "story",
];

const EN_STRONG: &[&str] = &[
    "the", "and", "is", "of", "for", "that", "with", "this", "are", "you", "be",
    "not", "have", "from", "by", "we", "or", "an", "my", "all", "your", "can",
    "will", "about", "more", "our", "one", "what", "they", "was", "has", "been",
    "would", "there", "their", "if", "out", "who", "just", "like", "when", "how",
    "now", "get", "make", "time", "very", "only", "also", "into", "than", "then",
    "its", "does", "did", "but", "he", "she", "his", "her", "them", "these",
    "those", "being", "which", "where", "why", "should", "could", "here", "great",
    "good", "today", "thanks", "thank", "please", "people", "world", "work", "year",
    "years", "don", "doesn", "didn", "won", "can't", "don't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "wouldn't", "couldn't", "shouldn't",
    "i'm", "you're", "we're", "they're", "it's", "that's", "there's", "let's",
    "what's", "who's", "because", "through", "between", "after", "before", "under",
    "over", "again", "still", "never", "always", "every", "much", "many", "some",
    "other", "really", "think", "know", "want", "need", "going", "right", "even",
    "well", "back", "down", "while", "against", "without", "within",
];

const DE_STRONG: &[&str] = &[
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "einen", "einem",
    "einer", "mit", "für", "auf", "den", "dem", "des", "von", "zu", "zum", "zur",
    "auch", "sich", "sind", "war", "werden", "wird", "haben", "hat", "kann", "aber",
    "oder", "wie", "wenn", "noch", "nur", "schon", "sehr", "mehr", "über", "unter",
    "nach", "bei", "aus", "durch", "gegen", "ohne", "wir", "ihr", "sie", "ich",
    "mein", "dein", "sein", "unser", "dieser", "diese", "dieses", "heute", "danke",
];

const BCS_EXCLUSIVE: &[&str] = &[
    "nije", "nisu", "nisam", "nismo", "niste", "što", "šta", "ovaj", "ovdje", "ovde",
    "također", "takođe", "uopće", "uopšte", "uvijek", "uvek", "vrijeme", "vreme",
    "čovjek", "čovek", "gdje", "gde", "zašto", "između", "može", "možeš", "možemo",
    "hoću", "neću", "htio", "hteo", "rekao", "vidio", "baš", "već", "još", "međutim",
    "jučer", "juče", "hrvatska", "hrvatske", "hrvatskoj", "srbija", "srbije", "beograd",
];

const IT_FR_STRONG: &[&str] = &[
    "che", "non", "per", "una", "sono", "della", "delle", "degli", "nella", "anche",
    "questo", "questa", "tutto", "tutti", "molto", "sempre", "grazie", "perché",
    "les", "des", "est", "une", "pour", "dans", "que", "qui", "pas", "plus", "avec",
    "sur", "mais", "nous", "vous", "sont", "cette", "tout", "tous", "très", "merci",
];

struct LangSets {
    sl_vocab: AHashSet<String>,
    foreign_strong: AHashSet<&'static str>,
    bcs_exclusive: AHashSet<&'static str>,
    stop_slugs: AHashSet<&'static str>,
}

impl LangSets {
    fn new(sl_vocab_vec: Vec<String>) -> Self {
        let mut sl_vocab = AHashSet::with_capacity(sl_vocab_vec.len());
        for w in sl_vocab_vec {
            sl_vocab.insert(w.to_lowercase());
        }
        let mut foreign_strong = AHashSet::with_capacity(
            EN_STRONG.len() + DE_STRONG.len() + BCS_EXCLUSIVE.len() + IT_FR_STRONG.len(),
        );
        for &w in EN_STRONG {
            foreign_strong.insert(w);
        }
        for &w in DE_STRONG {
            foreign_strong.insert(w);
        }
        for &w in BCS_EXCLUSIVE {
            foreign_strong.insert(w);
        }
        for &w in IT_FR_STRONG {
            foreign_strong.insert(w);
        }
        let mut bcs_exclusive = AHashSet::with_capacity(BCS_EXCLUSIVE.len());
        for &w in BCS_EXCLUSIVE {
            bcs_exclusive.insert(w);
        }
        let mut stop_slugs = AHashSet::with_capacity(STOP_SLUGS.len());
        for &s in STOP_SLUGS {
            stop_slugs.insert(s);
        }
        Self {
            sl_vocab,
            foreign_strong,
            bcs_exclusive,
            stop_slugs,
        }
    }
}

fn unescape_html(text: &str) -> String {
    // Strip zero-width chars and unescape common Reddit HTML entities.
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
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

fn fold_char(c: char) -> char {
    match c {
        'č' | 'Č' | 'ć' | 'Ć' => 'c',
        'š' | 'Š' => 's',
        'ž' | 'Ž' => 'z',
        'đ' | 'Đ' => 'd',
        _ => c,
    }
}

fn extract_folded_tokens(text: &str) -> AHashSet<String> {
    let mut tokens = AHashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        let fc = fold_char(ch);
        if fc.is_ascii_alphanumeric() {
            cur.push(fc.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 4 && !cur.bytes().all(|b| b.is_ascii_digit()) {
                tokens.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 4 && !cur.bytes().all(|b| b.is_ascii_digit()) {
        tokens.insert(cur);
    }
    tokens
}

fn extract_url_slug_tokens(url: &str, stop_slugs: &AHashSet<&'static str>) -> AHashSet<String> {
    // Only inspect path/query segment after host (after first '/' following scheme://).
    let after_scheme = if let Some(pos) = url.find("://") {
        &url[pos + 3..]
    } else {
        url
    };
    let path_part = match after_scheme.find('/') {
        Some(idx) => &after_scheme[idx + 1..],
        None => return AHashSet::new(),
    };
    let raw = extract_folded_tokens(path_part);
    raw.into_iter()
        .filter(|t| !stop_slugs.contains(t.as_str()))
        .collect()
}

fn looks_like_url(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    let tl = t.to_ascii_lowercase();
    if tl.starts_with("http://") || tl.starts_with("https://") || tl.starts_with("www.") {
        return true;
    }
    !t.chars().any(|c| c.is_whitespace()) && t.contains('.')
}

fn is_url_start(s: &str) -> bool {
    let lower_len = s.len().min(8);
    if !s.is_char_boundary(lower_len) {
        return false;
    }
    let prefix = s[..lower_len].to_ascii_lowercase();
    prefix.starts_with("http://") || prefix.starts_with("https://") || prefix.starts_with("www.")
}

fn clean_line_urls(
    line: &str,
    stop_slugs: &AHashSet<&'static str>,
) -> (String, AHashSet<String>) {
    let mut out = String::with_capacity(line.len());
    let mut line_slugs: AHashSet<String> = AHashSet::new();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;

    while i < n {
        // 1. Check Markdown link: [label](url)
        if bytes[i] == b'[' {
            if let Some(close_bracket_rel) = line[i + 1..].find(']') {
                let close_bracket = i + 1 + close_bracket_rel;
                if close_bracket + 1 < n && bytes[close_bracket + 1] == b'(' {
                    if let Some(close_paren_rel) = line[close_bracket + 2..].find(')') {
                        let close_paren = close_bracket + 2 + close_paren_rel;
                        let url = line[close_bracket + 2..close_paren].trim();
                        if is_url_start(url) && !url.chars().any(|c| c.is_whitespace()) {
                            let label = &line[i + 1..close_bracket];
                            let slugs = extract_url_slug_tokens(url, stop_slugs);
                            if slugs.len() >= 2 {
                                for s in &slugs {
                                    line_slugs.insert(s.clone());
                                }
                            }
                            let drop_label = if looks_like_url(label) {
                                true
                            } else {
                                let ltoks = extract_folded_tokens(label);
                                if ltoks.is_empty() || slugs.is_empty() {
                                    false
                                } else {
                                    let ov = ltoks.iter().filter(|t| slugs.contains(*t)).count();
                                    ov >= 2 || (ov >= 1 && 2 * ov >= ltoks.len())
                                }
                            };
                            if !drop_label {
                                out.push_str(label);
                            } else {
                                out.push(' ');
                            }
                            i = close_paren + 1;
                            continue;
                        }
                    }
                }
            }
        }

        // 2. Check bare URL starting at token boundary
        let prev_is_boundary = i == 0
            || matches!(
                bytes[i - 1],
                b' ' | b'\t' | b'(' | b'<' | b'[' | b'"' | b'\'' | b'\n' | b'\r'
            );
        if prev_is_boundary && is_url_start(&line[i..]) {
            let mut j = i;
            while j < n {
                let b = bytes[j];
                if b.is_ascii_whitespace() || matches!(b, b')' | b'>' | b']' | b'"') {
                    break;
                }
                j += 1;
            }
            let url = &line[i..j];
            let slugs = extract_url_slug_tokens(url, stop_slugs);
            if slugs.len() >= 2 {
                for s in slugs {
                    line_slugs.insert(s);
                }
            }
            out.push(' ');
            i = j;
            continue;
        }

        let ch = line[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    let cleaned = clean_line_markdown_and_meta(&out);
    (cleaned, line_slugs)
}

fn clean_line_markdown_and_meta(raw: &str) -> String {
    // 1. Strip Reddit r/... and u/... mentions at start or after boundary char
    let mut s1 = String::with_capacity(raw.len());
    let b = raw.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        let prev_ok = i == 0 || matches!(b[i - 1], b' ' | b'\t' | b'(' | b'[' | b'"' | b'\'' | b'\n' | b'\r');
        if prev_ok {
            let mut k = i;
            if b[k] == b'/' {
                k += 1;
            }
            if k + 2 < n && matches!(b[k], b'r' | b'R' | b'u' | b'U') && b[k + 1] == b'/' {
                let start_name = k + 2;
                let mut end = start_name;
                while end < n && (b[end].is_ascii_alphanumeric() || b[end] == b'_' || b[end] == b'-') {
                    end += 1;
                }
                if end - start_name >= 2 {
                    s1.push(' ');
                    i = end;
                    continue;
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        s1.push(ch);
        i += ch.len_utf8();
    }

    // 2. Unescape Reddit WYSIWYG backslashes: \X -> X for X in _*~[]()>#+-.!
    let mut s2 = String::with_capacity(s1.len());
    let mut chars = s1.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next_c) = chars.peek() {
                if matches!(
                    next_c,
                    '_' | '*' | '~' | '[' | ']' | '(' | ')' | '>' | '#' | '+' | '-' | '.' | '!'
                ) {
                    s2.push(chars.next().unwrap());
                    continue;
                }
            }
        }
        s2.push(c);
    }

    // 3. Remove **, __, ~~ formatting markers
    let s3 = s2.replace("**", "").replace("__", "").replace("~~", "");

    // 4. Strip leading heading prefix (^\s*#{1,6}\s+)
    let t4 = s3.trim_start();
    let s4 = {
        let mut h = 0usize;
        for byte in t4.bytes() {
            if byte == b'#' {
                h += 1;
            } else {
                break;
            }
        }
        if (1..=6).contains(&h) && t4.as_bytes().get(h).is_some_and(|c| c.is_ascii_whitespace()) {
            t4[h..].trim_start()
        } else {
            s3.as_str()
        }
    };

    // 5. Strip leading bullet prefix (^\s*[-*•]\s+)
    let t5 = s4.trim_start();
    let s5 = if let Some(first_ch) = t5.chars().next() {
        if matches!(first_ch, '-' | '*' | '•') {
            let rest = &t5[first_ch.len_utf8()..];
            if rest.chars().next().is_some_and(|c| c.is_whitespace()) {
                rest.trim_start()
            } else {
                s4
            }
        } else {
            s4
        }
    } else {
        s4
    };

    // 6. Strip orphaned empty () and []
    let mut s6 = String::with_capacity(s5.len());
    let b6 = s5.as_bytes();
    let n6 = b6.len();
    let mut j = 0;
    while j < n6 {
        if b6[j] == b'(' || b6[j] == b'[' {
            let close = if b6[j] == b'(' { b')' } else { b']' };
            let mut k = j + 1;
            while k < n6 && b6[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < n6 && b6[k] == close {
                s6.push(' ');
                j = k + 1;
                continue;
            }
        }
        let ch = s5[j..].chars().next().unwrap();
        s6.push(ch);
        j += ch.len_utf8();
    }

    // 7. Collapse horizontal whitespace and trim
    s6.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_sl_word_char(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(
            c,
            'Č' | 'č' | 'Š' | 'š' | 'Ž' | 'ž' | 'Ć' | 'ć' | 'Đ' | 'đ'
        )
}

fn is_slovenian_lexical(text: &str, sets: &LangSets) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut has_sl_diac = false;
    let mut has_bcs_diac = false;

    for ch in trimmed.chars() {
        if matches!(ch, 'č' | 'š' | 'ž' | 'Č' | 'Š' | 'Ž') {
            has_sl_diac = true;
        } else if matches!(ch, 'ć' | 'đ' | 'Ć' | 'Đ') {
            has_bcs_diac = true;
        }
        if is_sl_word_char(ch) {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }

    if words.len() < 3 {
        if words.is_empty() {
            return false;
        }
        if words.iter().any(|w| sets.foreign_strong.contains(w.as_str())) {
            return false;
        }
        return has_sl_diac || words.iter().any(|w| sets.sl_vocab.contains(w.as_str()));
    }

    let mut counts: ahash::AHashMap<&str, usize> = ahash::AHashMap::with_capacity(words.len());
    for w in &words {
        *counts.entry(w.as_str()).or_insert(0) += 1;
    }

    let mut foreign_uniq = 0usize;
    let mut sl_uniq = 0usize;
    let mut bcs_hits = 0usize;
    let mut sl_tok_support = 0usize;
    let mut for_tok_support = 0usize;

    for (&w, &c) in &counts {
        let capped = c.min(2);
        if sets.bcs_exclusive.contains(w) {
            bcs_hits += 1;
        }
        if sets.foreign_strong.contains(w) {
            foreign_uniq += 1;
            for_tok_support += capped;
        } else if sets.sl_vocab.contains(w) {
            sl_uniq += 1;
            sl_tok_support += capped;
        }
    }

    if has_bcs_diac && bcs_hits >= 1 {
        return false;
    }

    let sl_score = (sl_uniq as f64)
        + if has_sl_diac && !has_bcs_diac && bcs_hits == 0 {
            1.2
        } else {
            0.0
        };
    let foreign_score =
        (foreign_uniq as f64) + 0.5 * (for_tok_support.saturating_sub(foreign_uniq) as f64);
    let sl_total = sl_score + 0.5 * (sl_tok_support.saturating_sub(sl_uniq) as f64);

    if foreign_uniq >= 2 && foreign_score > sl_total {
        return false;
    }
    if foreign_uniq >= 1 && sl_total == 0.0 {
        return false;
    }
    if sl_total >= 1.5 && sl_total >= foreign_score {
        return true;
    }
    if sl_total > 0.0 && foreign_uniq == 0 {
        return true;
    }
    false
}

fn clean_single_comment(
    text: &str,
    sets: &LangSets,
    max_stripped_frac: f64,
    sl_only: bool,
    min_words: usize,
) -> (String, u8) {
    // Drop codes: 0=kept, 1=empty_or_quote_only, 2=over_max_stripped, 3=non_sl, 4=too_short
    let unescaped = unescape_html(text);
    let raw_words = unescaped.split_whitespace().count();
    if raw_words == 0 {
        return (String::new(), 1);
    }

    // Step 1: Drop Markdown blockquote lines (leading `>`).
    let mut non_quote_lines: Vec<&str> = Vec::new();
    for line in unescaped.split('\n') {
        let trimmed_start = line.trim_start();
        if trimmed_start.starts_with('>') {
            continue;
        }
        non_quote_lines.push(line);
    }

    // Step 2: Strip Markdown links and bare URLs; collect slug tokens per line.
    let mut cleaned_lines: Vec<String> = Vec::with_capacity(non_quote_lines.len());
    let mut line_slugs: Vec<AHashSet<String>> = Vec::with_capacity(non_quote_lines.len());
    for line in &non_quote_lines {
        let (cl, slugs) = clean_line_urls(line, &sets.stop_slugs);
        cleaned_lines.push(cl);
        line_slugs.push(slugs);
    }

    // Drop adjacent short headline lines matching a URL's slug tokens.
    let n = cleaned_lines.len();
    let mut drop_line = vec![false; n];
    for i in 0..n {
        if line_slugs[i].len() < 2 {
            continue;
        }
        let slugs = &line_slugs[i];
        let neighbors = [i.checked_sub(1), if i + 1 < n { Some(i + 1) } else { None }];
        for nbr_opt in neighbors.into_iter().flatten() {
            let nbr = &cleaned_lines[nbr_opt];
            if nbr.is_empty() {
                continue;
            }
            let wc = nbr.split_whitespace().count();
            if wc >= 30 {
                continue;
            }
            let ttoks = extract_folded_tokens(nbr);
            if ttoks.is_empty() {
                continue;
            }
            let ov = ttoks.iter().filter(|t| slugs.contains(*t)).count();
            if ov >= 2 || (ttoks.len() <= 3 && ov >= 1 && 2 * ov >= ttoks.len()) {
                drop_line[nbr_opt] = true;
            }
        }
    }

    // Rebuild text, preserving paragraph breaks (`\n\n`) across blank/dropped lines.
    let mut final_lines: Vec<String> = Vec::with_capacity(n);
    let mut pending_blank = false;
    for i in 0..n {
        if drop_line[i] || cleaned_lines[i].is_empty() {
            if !final_lines.is_empty() {
                pending_blank = true;
            }
            continue;
        }
        if pending_blank {
            final_lines.push(String::new());
            pending_blank = false;
        }
        final_lines.push(std::mem::take(&mut cleaned_lines[i]));
    }

    let cleaned = final_lines.join("\n");
    let clean_words = cleaned.split_whitespace().count();
    if clean_words == 0 {
        return (String::new(), 1);
    }

    let stripped_frac = (raw_words.saturating_sub(clean_words) as f64) / (raw_words as f64);
    if stripped_frac > max_stripped_frac {
        return (String::new(), 2);
    }

    // Step 4: Slovenian lexical language-purity filter.
    if sl_only && !is_slovenian_lexical(&cleaned, sets) {
        return (String::new(), 3);
    }

    if clean_words < min_words {
        return (String::new(), 4);
    }

    (cleaned, 0)
}

#[pyfunction]
pub fn clean_reddit_comment_rs(
    text: &str,
    sl_vocab: Vec<String>,
    max_stripped_frac: f64,
    sl_only: bool,
    min_words: usize,
) -> (String, u8) {
    let sets = LangSets::new(sl_vocab);
    clean_single_comment(text, &sets, max_stripped_frac, sl_only, min_words)
}

#[pyfunction]
pub fn clean_reddit_comments_batch_rs(
    py: Python<'_>,
    texts: Vec<String>,
    sl_vocab: Vec<String>,
    max_stripped_frac: f64,
    sl_only: bool,
    min_words: usize,
) -> (Vec<String>, Vec<u8>) {
    let sets = LangSets::new(sl_vocab);
    py.allow_threads(|| {
        let results: Vec<(String, u8)> = texts
            .par_iter()
            .map(|t| clean_single_comment(t, &sets, max_stripped_frac, sl_only, min_words))
            .collect();
        let mut out_texts = Vec::with_capacity(results.len());
        let mut out_codes = Vec::with_capacity(results.len());
        for (s, c) in results {
            out_texts.push(s);
            out_codes.push(c);
        }
        (out_texts, out_codes)
    })
}
