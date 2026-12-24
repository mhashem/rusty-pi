//! Draws lines into the normal terminal screen, touching only what changed.

use std::io::{self, Write};

use crate::text::truncate;

/// What to show: lines, and where the cursor belongs as (line, column).
#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub lines: Vec<String>,
    pub cursor: Option<(usize, usize)>,
}

/// The terminal scrolls as lines are added, and lines that left the top can no longer be changed.
/// `top` is the first line that is still reachable.
#[derive(Default)]
pub struct Screen {
    shown: Vec<String>,
    size: (usize, usize),
    top: usize,
    /// Line the terminal cursor is on.
    row: usize,
}

impl Screen {
    /// Brings the terminal from the previous frame to this one.
    pub fn draw(
        &mut self,
        out: &mut impl Write,
        frame: &Frame,
        width: usize,
        height: usize,
    ) -> io::Result<()> {
        let lines = &frame.lines;
        let resized = self.size != (width, height) && self.size != (0, 0);
        self.size = (width, height);

        let same = lines.iter().zip(&self.shown).take_while(|(new, old)| new == old).count();
        let changed = same < lines.len() || same < self.shown.len();
        // Synchronized output: the terminal shows the update in one go.
        let mut buffer = String::from("\x1b[?2026h\x1b[?25l");
        if resized || (changed && (same < self.top || lines.len() <= self.top)) {
            buffer.push_str("\x1b[2J\x1b[H\x1b[3J");
            self.row = 0;
            self.top = 0;
            self.write_from(&mut buffer, lines, width, 0, height);
        } else if changed {
            // When only lines at the end went away there is nothing to write, just to clear.
            let start = same.min(lines.len().saturating_sub(1));
            if start >= self.shown.len() && !self.shown.is_empty() {
                // Appending: start on the last shown line and open a new one below it.
                self.move_to(&mut buffer, self.shown.len() - 1);
                buffer.push_str("\r\n");
                self.row = self.shown.len();
                self.top = self.top.max((self.row + 1).saturating_sub(height));
            } else {
                self.move_to(&mut buffer, start);
            }
            buffer.push('\r');
            self.write_from(&mut buffer, lines, width, start, height);
        }
        if let Some((row, column)) = frame.cursor {
            self.move_to(&mut buffer, row.clamp(self.top, lines.len().saturating_sub(1).max(self.top)));
            buffer.push_str(&format!("\x1b[{}G\x1b[?25h", column + 1));
        }
        buffer.push_str("\x1b[?2026l");
        self.shown.clone_from(lines);
        out.write_all(buffer.as_bytes())?;
        out.flush()
    }

    fn move_to(&mut self, buffer: &mut String, row: usize) {
        match row.cmp(&self.row) {
            std::cmp::Ordering::Less => buffer.push_str(&format!("\x1b[{}A", self.row - row)),
            std::cmp::Ordering::Greater => buffer.push_str(&format!("\x1b[{}B", row - self.row)),
            std::cmp::Ordering::Equal => {}
        }
        self.row = row;
    }

    /// Writes all lines from `start` on, beginning at the cursor, and clears everything below.
    fn write_from(
        &mut self,
        buffer: &mut String,
        lines: &[String],
        width: usize,
        start: usize,
        height: usize,
    ) {
        for (offset, line) in lines[start..].iter().enumerate() {
            if offset > 0 {
                buffer.push_str("\r\n");
            }
            buffer.push_str("\x1b[2K");
            // Terminals wrap lines that are too long, which would break all row counting.
            buffer.push_str(&truncate(line, width));
            self.row = start + offset;
        }
        self.top = self.top.max((self.row + 1).saturating_sub(height));
        // At the right margin the cursor still sits on the last character, and clearing would
        // erase it. Moving to a new line first avoids that, but only if there is one.
        if self.shown.len() > lines.len() && self.row + 1 < self.top + height {
            buffer.push_str("\r\n\x1b[J\x1b[1A");
        }
    }

    /// Leaves the last frame on screen and moves below it.
    pub fn finish(&mut self, out: &mut impl Write) -> io::Result<()> {
        let mut buffer = String::new();
        self.move_to(&mut buffer, self.shown.len().saturating_sub(1).max(self.top));
        buffer.push_str("\r\n\x1b[?25h");
        *self = Self::default();
        out.write_all(buffer.as_bytes())?;
        out.flush()
    }

    /// Redraws everything next time, after something else wrote to the terminal.
    pub fn invalidate(&mut self) {
        *self = Self { size: (usize::MAX, usize::MAX), ..Self::default() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 12;
    const HEIGHT: usize = 5;

    struct Harness {
        terminal: vt100::Parser,
        screen: Screen,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                terminal: vt100::Parser::new(HEIGHT as u16, WIDTH as u16, 1000),
                screen: Screen::default(),
            }
        }

        /// Draws and checks that the terminal shows the end of the content.
        fn draw(&mut self, lines: &[String]) -> usize {
            let mut bytes = Vec::new();
            let cursor = Some((lines.len().saturating_sub(1), 1));
            let frame = Frame { lines: lines.to_vec(), cursor };
            self.screen.draw(&mut bytes, &frame, WIDTH, HEIGHT).unwrap();
            self.terminal.process(&bytes);
            let mut expected: Vec<String> = lines[self.screen.top..].to_vec();
            expected.resize(HEIGHT, String::new());
            let shown: Vec<String> = self.terminal.screen().rows(0, WIDTH as u16).collect();
            assert_eq!(shown, expected);
            let row = lines.len().saturating_sub(1).max(self.screen.top) - self.screen.top;
            assert_eq!(self.terminal.screen().cursor_position(), (row as u16, 1));
            bytes.len()
        }
    }

    fn lines(texts: &[&str]) -> Vec<String> {
        texts.iter().map(|text| text.to_string()).collect()
    }

    #[test]
    fn grows_shrinks_and_edits() {
        let mut harness = Harness::new();
        for frame in [
            &["one"][..],
            &["one", "two", "three"],
            &["one", "TWO", "three"],
            &["one"],
            &["one", "123456789012", "x"],
            &["one", "123456789012"],
            &["1", "2", "3", "4", "5", "6", "7"],
            &["1", "2", "3", "4", "5", "six", "7", "8"],
            &["1", "2", "3", "4", "5"],
            &["1"],
            &["changed", "2", "3", "4", "5", "6", "7"],
            &["changed again", "2", "3", "4", "5", "6", "7"]
                .map(|text| if text.len() > 12 { "again" } else { text }),
        ] {
            harness.draw(&lines(frame));
        }
    }

    #[test]
    fn random_frames_always_match() {
        let mut harness = Harness::new();
        let mut seed = 7u64;
        let mut next = |limit: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % limit
        };
        let mut content = lines(&["start"]);
        for _ in 0..3000 {
            match next(5) {
                0 | 1 => content.push(format!("{}", next(1_000_000))),
                2 if content.len() > 1 => content.truncate(1 + next(content.len() as u64) as usize),
                _ => {
                    let index = next(content.len() as u64) as usize;
                    content[index] = "x".repeat(next(WIDTH as u64 + 1) as usize);
                }
            }
            harness.draw(&content);
        }
    }

    #[test]
    fn only_sends_what_changed() {
        let mut harness = Harness::new();
        let mut content: Vec<String> = (0..500).map(|index| format!("line {index}")).collect();
        let first = harness.draw(&content);
        *content.last_mut().unwrap() = "edited".into();
        let second = harness.draw(&content);
        assert!(first > 3000 && second < 100, "{first} {second}");
    }
}
