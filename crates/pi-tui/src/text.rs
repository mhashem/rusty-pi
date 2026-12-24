//! Measuring, wrapping and cutting text that contains ANSI styles.

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

const RESET: &str = "\x1b[0m";

/// A piece of terminal text: an escape sequence, or one character as the user sees it.
enum Token<'a> {
    Escape(&'a str),
    Glyph(&'a str),
}

fn tokens(text: &str) -> impl Iterator<Item = Token<'_>> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let escape = escape_length(rest);
        let length = if escape > 0 { escape } else { rest.graphemes(true).next().map_or(1, str::len) };
        let (head, tail) = rest.split_at(length);
        rest = tail;
        Some(if escape > 0 { Token::Escape(head) } else { Token::Glyph(head) })
    })
}

/// Length of the escape sequence at the start of `text`, or 0.
fn escape_length(text: &str) -> usize {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&0x1b) {
        return 0;
    }
    match bytes.get(1) {
        // CSI: ends with a letter-like byte.
        Some(b'[') => {
            bytes[2..].iter().position(|byte| (0x40..=0x7e).contains(byte)).map_or(bytes.len(), |end| end + 3)
        }
        // OSC and friends: end with BEL or ESC \.
        Some(b']' | b'_' | b'P' | b'^') => {
            for (index, byte) in bytes.iter().enumerate().skip(2) {
                if *byte == 0x07 {
                    return index + 1;
                }
                if *byte == 0x1b && bytes.get(index + 1) == Some(&b'\\') {
                    return index + 2;
                }
            }
            bytes.len()
        }
        _ => 1,
    }
}

fn glyph_width(glyph: &str) -> usize {
    glyph.width().min(2)
}

/// Columns the text takes up. Escape sequences take none.
pub fn visible_width(text: &str) -> usize {
    tokens(text)
        .map(|token| match token {
            Token::Glyph(glyph) => glyph_width(glyph),
            Token::Escape(_) => 0,
        })
        .sum()
}

pub fn strip_ansi(text: &str) -> String {
    tokens(text)
        .filter_map(|token| match token {
            Token::Glyph(glyph) => Some(glyph),
            Token::Escape(_) => None,
        })
        .collect()
}

/// Makes program output safe to show: no escape sequences or control characters, tabs as spaces.
pub fn sanitize(text: &str) -> String {
    let mut clean = String::with_capacity(text.len());
    for c in strip_ansi(text).replace("\r\n", "\n").chars() {
        match c {
            '\n' => clean.push('\n'),
            '\t' => clean.push_str("   "),
            // A lone carriage return rewrites the line, as progress bars do.
            '\r' => clean.truncate(clean.rfind('\n').map_or(0, |index| index + 1)),
            c if c.is_control() => {}
            c => clean.push(c),
        }
    }
    clean
}

/// Wraps `text` in a style such as `"1;31"`. An empty style leaves it alone.
pub fn paint(style: &str, text: &str) -> String {
    if style.is_empty() || text.is_empty() { text.to_owned() } else { format!("\x1b[{style}m{text}{RESET}") }
}

/// Remembers the active styles so that they can be restored on the next line.
#[derive(Default)]
struct ActiveStyle(String);

impl ActiveStyle {
    fn see(&mut self, escape: &str) {
        if !escape.ends_with('m') || !escape.starts_with("\x1b[") {
            return;
        }
        if matches!(escape, "\x1b[0m" | "\x1b[m") {
            self.0.clear();
        } else {
            self.0.push_str(escape);
        }
    }
}

/// Breaks text into lines of at most `width` columns, at spaces where possible. Styles carry over
/// to the next line and never leak past the end of one.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(2);
    let mut lines = Vec::new();
    let mut style = ActiveStyle::default();
    for source in text.split('\n') {
        let mut line = style.0.clone();
        let mut line_width = 0;
        // Where the line could be broken: byte offset and width after the last space, and the
        // style that was active there.
        let mut break_at: Option<(usize, usize, String)> = None;
        for token in tokens(source) {
            let glyph = match token {
                Token::Escape(escape) => {
                    style.see(escape);
                    line.push_str(escape);
                    continue;
                }
                Token::Glyph(glyph) => glyph,
            };
            let glyph_width = glyph_width(glyph);
            if line_width + glyph_width > width {
                if glyph == " " {
                    // The break swallows the space.
                    finish(&mut lines, &line, &style.0);
                    line = style.0.clone();
                    line_width = 0;
                    break_at = None;
                    continue;
                }
                let rest = match break_at.take() {
                    Some((offset, before, style_there)) => {
                        let rest = line.split_off(offset);
                        finish(&mut lines, &line, &style_there);
                        line = style_there + &rest;
                        line_width - before
                    }
                    None => {
                        finish(&mut lines, &line, &style.0);
                        line = style.0.clone();
                        0
                    }
                };
                line_width = rest;
            }
            line.push_str(glyph);
            line_width += glyph_width;
            if glyph == " " {
                break_at = Some((line.len(), line_width, style.0.clone()));
            }
        }
        finish(&mut lines, &line, &style.0);
    }
    lines
}

fn finish(lines: &mut Vec<String>, line: &str, style: &str) {
    let line = line.trim_end_matches(' ');
    lines.push(if style.is_empty() { line.to_owned() } else { format!("{line}{RESET}") });
}

/// Cuts text to `width` columns and marks the cut with `…`.
pub fn truncate(text: &str, width: usize) -> String {
    if visible_width(text) <= width {
        return text.to_owned();
    }
    let mut cut = String::new();
    let mut used = 0;
    let mut styled = false;
    for token in tokens(text) {
        match token {
            Token::Escape(escape) => {
                styled = true;
                cut.push_str(escape);
            }
            Token::Glyph(glyph) => {
                used += glyph_width(glyph);
                if used >= width {
                    break;
                }
                cut.push_str(glyph);
            }
        }
    }
    if width > 0 {
        cut.push('…');
    }
    if styled {
        cut.push_str(RESET);
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_wide_and_styled_text() {
        assert_eq!(visible_width("\x1b[1mab\x1b[0m"), 2);
        assert_eq!(visible_width("日本"), 4);
        assert_eq!(visible_width("👩‍👩‍👧"), 2);
        assert_eq!(visible_width("\x1b]8;;http://x\x07link\x1b]8;;\x07"), 4);
    }

    #[test]
    fn wraps_at_spaces_and_splits_long_words() {
        assert_eq!(wrap("the quick brown fox", 10), ["the quick", "brown fox"]);
        assert_eq!(wrap("abcdefghij", 4), ["abcd", "efgh", "ij"]);
        assert_eq!(wrap("a abcdefgh", 4), ["a", "abcd", "efgh"]);
        assert_eq!(wrap("a\n\nb", 4), ["a", "", "b"]);
        assert_eq!(wrap("日本語", 4), ["日本", "語"]);
    }

    #[test]
    fn styles_continue_on_the_next_line_but_do_not_leak() {
        assert_eq!(wrap("\x1b[1mone two\x1b[0m x", 4), ["\x1b[1mone\x1b[0m", "\x1b[1mtwo\x1b[0m", "x"]);
    }

    #[test]
    fn never_exceeds_the_width() {
        let text = "Lorem \x1b[31mipsum dolor日本 sit\x1b[0m amet, 👩‍👩‍👧 consectetur\x1b[4madipiscing";
        for width in 2..40 {
            for line in wrap(text, width) {
                assert!(visible_width(&line) <= width, "{width}: {line:?}");
            }
            assert!(visible_width(&truncate(text, width)) <= width);
        }
    }

    #[test]
    fn sanitizes_program_output() {
        assert_eq!(sanitize("\x1b[31mred\x1b[0m\r\n10%\r100%\n\ta\x07"), "red\n100%\n   a");
    }
}
