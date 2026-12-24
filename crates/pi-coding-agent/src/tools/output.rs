//! Keeping tool output small enough for a model.

/// Whichever limit is reached first applies.
pub const MAX_LINES: usize = 2000;
pub const MAX_BYTES: usize = 50 * 1024;

pub(crate) fn size(bytes: usize) -> String {
    match bytes {
        0..1024 => format!("{bytes}B"),
        1024..1_048_576 => format!("{:.1}KB", bytes as f64 / 1024.0),
        _ => format!("{:.1}MB", bytes as f64 / 1_048_576.0),
    }
}

/// Largest index up to `index` that does not split a character.
pub(crate) fn floor_boundary(text: &str, index: usize) -> usize {
    (0..=index.min(text.len())).rev().find(|&index| text.is_char_boundary(index)).unwrap_or(0)
}

/// How many whole lines from the start fit the limits, and their size in bytes.
pub(crate) fn fit_head<'a>(lines: impl Iterator<Item = &'a str>) -> (usize, usize) {
    let (mut count, mut bytes) = (0, 0);
    for line in lines.take(MAX_LINES) {
        if bytes + line.len() + 1 > MAX_BYTES + 1 {
            break;
        }
        bytes += line.len() + 1;
        count += 1;
    }
    (count, bytes.saturating_sub(1))
}
/// Joins result lines of a search tool, cut to the byte limit. The flag says whether it was cut.
pub(crate) fn join_limited(lines: &[String]) -> (String, bool) {
    let mut joined = String::new();
    for line in lines {
        if joined.len() + line.len() + 1 > MAX_BYTES {
            return (joined, true);
        }
        if !joined.is_empty() {
            joined.push('\n');
        }
        joined.push_str(line);
    }
    (joined, false)
}
