//! Shared zero-allocation-fast-path text normalization helpers.
//!
//! Provides:
//! - Zero-width character stripping (`is_zws`)
//! - Cyrillic/Greek -> Latin homoglyph confusable folding (`fold_confusable`)
//! - Pure-Rust Markdown / RST / bulleted structured-text normalization
//!   (`normalize_structured_text`, `normalize_structured_text_batch`)

use pyo3::prelude::*;
use rayon::prelude::*;
use std::borrow::Cow;

#[inline]
pub(crate) fn is_zws(c: char) -> bool {
    matches!(
        c,
        '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}' | '\u{2060}'
    )
}

#[inline]
pub(crate) fn fold_confusable(c: char) -> char {
    match c {
        'а' => 'a', 'е' => 'e', 'о' => 'o', 'р' => 'p', 'с' => 'c', 'х' => 'x', 'у' => 'y',
        'і' => 'i', 'ј' => 'j', 'ѕ' => 's', 'ԁ' => 'd', 'ɡ' => 'g', 'һ' => 'h', 'ӏ' => 'l',
        'А' => 'A', 'В' => 'B', 'Е' => 'E', 'К' => 'K', 'М' => 'M', 'Н' => 'H', 'О' => 'O',
        'Р' => 'P', 'С' => 'C', 'Т' => 'T', 'Х' => 'X', 'У' => 'Y', 'І' => 'I', 'Ј' => 'J',
        'α' => 'a', 'ε' => 'e', 'ο' => 'o', 'ρ' => 'p', 'ν' => 'v', 'τ' => 't', 'κ' => 'k',
        'Α' => 'A', 'Β' => 'B', 'Ε' => 'E', 'Η' => 'H', 'Ι' => 'I', 'Κ' => 'K', 'Μ' => 'M',
        'Ν' => 'N', 'Ο' => 'O', 'Ρ' => 'P', 'Τ' => 'T', 'Χ' => 'X',
        _ => c,
    }
}

/// Strip zero-width characters and fold Cyrillic/Greek lookalikes to Latin.
///
/// Returns `Cow::Borrowed` with zero allocation when no character needs modification.
#[inline]
pub(crate) fn normalize_confusables_str(text: &str) -> Cow<'_, str> {
    let needs_norm = text.chars().any(|c| is_zws(c) || fold_confusable(c) != c);
    if !needs_norm {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if !is_zws(c) {
            out.push(fold_confusable(c));
        }
    }
    Cow::Owned(out)
}

#[inline]
fn is_rst_directive(trimmed: &str) -> bool {
    if !trimmed.starts_with(".. ") {
        return false;
    }
    let rest = &trimmed[3..];
    if let Some(pos) = rest.find("::") {
        let name = &rest[..pos];
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'-'))
    } else {
        false
    }
}

#[inline]
fn is_rst_field_list(trimmed: &str) -> bool {
    if !trimmed.starts_with(':') {
        return false;
    }
    let rest = &trimmed[1..];
    if let Some(pos) = rest.find(':') {
        let name = &rest[..pos];
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'_' | b'-'))
    } else {
        false
    }
}

#[inline]
fn is_ascii_sep_line(ln: &str) -> bool {
    let mut count = 0usize;
    for c in ln.chars() {
        if matches!(c, '-' | '=' | '|' | ':' | '~' | '^' | '`') || c.is_whitespace() {
            count += 1;
        } else {
            return false;
        }
    }
    count >= 3
}

#[inline]
fn is_plus_table_border(trimmed: &str) -> bool {
    if trimmed.len() < 3 || !trimmed.starts_with('+') || !trimmed.ends_with('+') {
        return false;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    !inner.is_empty()
        && inner
            .bytes()
            .all(|b| matches!(b, b'-' | b'+' | b'='))
}

#[inline]
fn is_struct_prefix(trimmed: &str) -> bool {
    // Headings (#+), blockquotes (>+), bullets (-, *, +), ordered lists (1. / 1))
    let b = trimmed.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0] == b'#' {
        let mut i = 0;
        while i < b.len() && b[i] == b'#' {
            i += 1;
        }
        return i < b.len() && b[i].is_ascii_whitespace();
    }
    if b[0] == b'>' {
        let mut i = 0;
        while i < b.len() && b[i] == b'>' {
            i += 1;
        }
        return i < b.len() && b[i].is_ascii_whitespace();
    }
    if matches!(b[0], b'-' | b'*' | b'+') {
        return b.len() >= 2 && b[1].is_ascii_whitespace();
    }
    if b[0].is_ascii_digit() {
        let mut i = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        return i + 1 < b.len()
            && matches!(b[i], b'.' | b')')
            && b[i + 1].is_ascii_whitespace();
    }
    false
}

fn strip_struct_prefix(trimmed: &str) -> &str {
    let b = trimmed.as_bytes();
    if b.is_empty() {
        return trimmed;
    }
    if b[0] == b'>' || b[0] == b'#' {
        let mut i = 0;
        while i < b.len() && b[i] == b[0] {
            i += 1;
        }
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        return &trimmed[i..];
    }
    if matches!(b[0], b'-' | b'*' | b'+') && b.len() >= 2 && b[1].is_ascii_whitespace() {
        let mut i = 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        return &trimmed[i..];
    }
    if b[0].is_ascii_digit() {
        let mut i = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i + 1 < b.len() && matches!(b[i], b'.' | b')') && b[i + 1].is_ascii_whitespace() {
            i += 1;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            return &trimmed[i..];
        }
    }
    trimmed
}

fn strip_yaml_frontmatter(text: &str) -> &str {
    if !text.starts_with("---") {
        return text;
    }
    let after_dashes = &text[3..];
    let after_first_nl = match after_dashes.find('\n') {
        Some(pos) if after_dashes[..pos].trim().is_empty() => &after_dashes[pos + 1..],
        _ => return text,
    };
    let mut offset = 0usize;
    for line in after_first_nl.split_inclusive('\n') {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.starts_with("---") && trimmed[3..].trim().is_empty() {
            return &after_first_nl[offset + line.len()..];
        }
        offset += line.len();
    }
    text
}

fn strip_fenced_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut active_fence: Option<&str> = None;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if let Some(fence) = active_fence {
            if trimmed.starts_with(fence) {
                active_fence = None;
                out.push(' ');
            }
            continue;
        }
        if trimmed.starts_with("```") {
            active_fence = Some("```");
            out.push('\n');
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some("~~~");
            out.push('\n');
            continue;
        }
        out.push_str(line);
    }
    out
}

fn clean_inline_markdown(line: &str) -> String {
    let mut s = String::with_capacity(line.len());
    let b = line.as_bytes();
    let n = b.len();
    let mut i = 0usize;

    while i < n {
        // HTML comments <!-- ... -->
        if line[i..].starts_with("<!--") {
            if let Some(end) = line[i + 4..].find("-->") {
                s.push(' ');
                i = i + 4 + end + 3;
                continue;
            }
        }
        // HTML tags <...>
        if b[i] == b'<' {
            if let Some(end) = line[i + 1..].find('>') {
                if end > 0 && !line[i + 1..i + 1 + end].contains('<') {
                    s.push(' ');
                    i = i + 1 + end + 1;
                    continue;
                }
            }
        }
        // Markdown image ![alt](url) -> space
        if b[i] == b'!' && i + 1 < n && b[i + 1] == b'[' {
            if let Some(close_br) = line[i + 2..].find(']') {
                let after_br = i + 2 + close_br + 1;
                if after_br < n && b[after_br] == b'(' {
                    if let Some(close_p) = line[after_br + 1..].find(')') {
                        s.push(' ');
                        i = after_br + 1 + close_p + 1;
                        continue;
                    }
                }
            }
        }
        // Markdown link [text](url) -> text
        if b[i] == b'[' {
            if let Some(close_br) = line[i + 1..].find(']') {
                let text_end = i + 1 + close_br;
                let after_br = text_end + 1;
                if after_br < n && b[after_br] == b'(' {
                    if let Some(close_p) = line[after_br + 1..].find(')') {
                        s.push_str(&line[i + 1..text_end]);
                        i = after_br + 1 + close_p + 1;
                        continue;
                    }
                }
            }
        }
        // Bare URLs http://... or https://...
        if line[i..].starts_with("http://") || line[i..].starts_with("https://") {
            let mut j = i;
            while j < n {
                let ch = line[j..].chars().next().unwrap();
                if ch.is_whitespace() {
                    break;
                }
                j += ch.len_utf8();
            }
            s.push(' ');
            i = j;
            continue;
        }
        // Double backtick ``...`` -> space
        if line[i..].starts_with("``") {
            if let Some(end) = line[i + 2..].find("``") {
                s.push(' ');
                i = i + 2 + end + 2;
                continue;
            }
        }
        // Single backtick `...` -> space
        if b[i] == b'`' {
            if let Some(end) = line[i + 1..].find('`') {
                s.push(' ');
                i = i + 1 + end + 1;
                continue;
            }
        }
        // Emphasis markers **, *, __, ~~
        if line[i..].starts_with("**") || line[i..].starts_with("__") || line[i..].starts_with("~~")
        {
            i += 2;
            continue;
        }
        if b[i] == b'*' {
            i += 1;
            continue;
        }
        let ch = line[i..].chars().next().unwrap();
        s.push(ch);
        i += ch.len_utf8();
    }
    s
}

/// Pure-Rust implementation of structured Markdown/RST text normalization.
///
/// Strips YAML frontmatter, fenced code blocks, RST directives & field lists,
/// indented code blocks (`>= 4` spaces), tables, HTML tags/comments, URLs
/// (preserving link anchor text), inline code, and emphasis markers. Terminates
/// headings, blockquotes, and list items with `.` when lacking terminal
/// punctuation (`.`, `!`, `?`, `:`, `;`), then collapses all whitespace.
pub fn normalize_structured_text_impl(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let no_fm = strip_yaml_frontmatter(text);
    let no_fence = strip_fenced_blocks(no_fm);

    let mut out_parts: Vec<String> = Vec::new();
    let mut in_rst_block = false;

    for raw_ln in no_fence.lines() {
        let trimmed = raw_ln.trim();
        if in_rst_block {
            if trimmed.is_empty() || raw_ln.starts_with(' ') || raw_ln.starts_with('\t') {
                continue;
            }
            in_rst_block = false;
        }
        if is_rst_directive(trimmed) {
            in_rst_block = true;
            continue;
        }
        if is_rst_field_list(trimmed) {
            continue;
        }
        if (raw_ln.starts_with("    ") && !trimmed.is_empty())
            || trimmed.starts_with('|')
            || is_plus_table_border(trimmed)
            || is_ascii_sep_line(raw_ln)
        {
            continue;
        }

        let is_struct = is_struct_prefix(trimmed);
        let cleaned = clean_inline_markdown(raw_ln);
        let mut ln = strip_struct_prefix(cleaned.trim()).trim().to_string();
        if ln.is_empty() {
            continue;
        }
        if is_struct {
            if let Some(last) = ln.chars().last() {
                if !matches!(last, '.' | '!' | '?' | ':' | ';') {
                    ln.push('.');
                }
            }
        }
        out_parts.push(ln);
    }

    let mut result = String::with_capacity(no_fence.len().min(65536));
    let mut prev_space = true;
    for (pi, part) in out_parts.iter().enumerate() {
        if pi > 0 && !prev_space {
            result.push(' ');
            prev_space = true;
        }
        for c in part.chars() {
            if c.is_whitespace() {
                if !prev_space {
                    result.push(' ');
                    prev_space = true;
                }
            } else {
                result.push(c);
                prev_space = false;
            }
        }
    }
    while result.ends_with(' ') {
        result.pop();
    }
    result
}

/// Normalize Markdown, RST, or bulleted documents into clean, punctuated prose.
#[pyfunction]
pub fn normalize_structured_text(text: &str) -> String {
    normalize_structured_text_impl(text)
}

/// `rayon`-parallel batch normalization of Markdown, RST, or bulleted documents.
#[pyfunction]
pub fn normalize_structured_text_batch(py: Python<'_>, texts: Vec<String>) -> Vec<String> {
    py.allow_threads(|| {
        texts
            .par_iter()
            .map(|t| normalize_structured_text_impl(t))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_confusables_and_zws() {
        assert!(matches!(normalize_confusables_str("clean ascii"), Cow::Borrowed(_)));
        let attacked = "th\u{200b}е qu\u{feff}іck fоx";
        assert_eq!(normalize_confusables_str(attacked).as_ref(), "the quick fox");
    }

    #[test]
    fn test_normalize_structured_text_markdown() {
        let md = "---\ntitle: Test\n---\n# Heading\n\n- First item\n- Second item!\n\n```python\nx = 1\n```\n\nSee [docs](https://example.com) and `code` with **bold**.";
        let out = normalize_structured_text_impl(md);
        assert_eq!(
            out,
            "Heading. First item. Second item! See docs and with bold."
        );
    }

    #[test]
    fn test_normalize_structured_text_rst() {
        let rst = ":Author: Jane\n\n.. note::\n   Hidden block\n\nVisible paragraph.";
        let out = normalize_structured_text_impl(rst);
        assert_eq!(out, "Visible paragraph.");
    }
}
