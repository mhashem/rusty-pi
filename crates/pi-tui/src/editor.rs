//! A multi-line text editor with history, undo, a kill buffer and completion.

use unicode_segmentation::UnicodeSegmentation;

use crate::key::{Input, Key};
use crate::keymap::Keymap;
use crate::select::{SelectItem, render_rows};
use crate::text::{paint, visible_width};

/// Pastes longer than this are shown as a placeholder until the text is submitted.
const PASTE_LINES: usize = 10;
const PASTE_CHARS: usize = 1000;
const UNDO_LIMIT: usize = 200;
const HISTORY_LIMIT: usize = 200;

/// Text to insert, and how it looks in the menu.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Completion {
    pub insert: String,
    pub label: String,
    pub description: String,
}

/// Completions replace the text from byte `start` up to the cursor.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Completions {
    pub start: usize,
    pub items: Vec<Completion>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EditorEvent {
    /// The key means nothing to the editor.
    Ignored,
    Handled,
    Submitted(String),
}

type Completer = Box<dyn Fn(&str) -> Option<Completions> + Send>;

struct Menu {
    completions: Completions,
    selected: usize,
}

#[derive(Clone, Default, PartialEq)]
struct Snapshot {
    text: String,
    /// Byte offset. Always on a character boundary.
    cursor: usize,
}

#[derive(Default)]
pub struct Editor {
    text: String,
    cursor: usize,
    undo: Vec<Snapshot>,
    /// Typing a word is one undo step.
    typing: bool,
    killed: String,
    history: Vec<String>,
    /// Position in the history and the draft that was there before.
    browsing: Option<(usize, String)>,
    pastes: Vec<(String, String)>,
    completer: Option<Completer>,
    menu: Option<Menu>,
    /// The last input asked for completions and there were none.
    unanswered: bool,
    width: usize,
}

impl Editor {
    /// The completer gets the text before the cursor.
    pub fn set_completer(&mut self, completer: impl Fn(&str) -> Option<Completions> + Send + 'static) {
        self.completer = Some(Box::new(completer));
    }

    /// The text with pasted placeholders filled in.
    pub fn text(&self) -> String {
        self.pastes.iter().fold(self.text.clone(), |text, (marker, content)| text.replace(marker, content))
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn set_text(&mut self, text: &str) {
        self.save_undo();
        self.replace_all(text);
    }

    pub fn clear(&mut self) {
        self.set_text("");
        self.pastes.clear();
        self.browsing = None;
    }

    fn replace_all(&mut self, text: &str) {
        self.unanswered = false;
        self.text = text.to_owned();
        self.cursor = text.len();
        self.menu = None;
    }

    /// Remembers a prompt for the up key.
    pub fn add_history(&mut self, text: &str) {
        if !text.trim().is_empty() && self.history.last().is_none_or(|last| last != text) {
            self.history.push(text.to_owned());
            if self.history.len() > HISTORY_LIMIT {
                self.history.remove(0);
            }
        }
    }

    pub fn has_menu(&self) -> bool {
        self.menu.is_some()
    }

    fn save_undo(&mut self) {
        let snapshot = Snapshot { text: self.text.clone(), cursor: self.cursor };
        if self.undo.last() != Some(&snapshot) {
            self.undo.push(snapshot);
            if self.undo.len() > UNDO_LIMIT {
                self.undo.remove(0);
            }
        }
        self.typing = false;
    }

    pub fn insert(&mut self, text: &str) {
        self.text.insert_str(self.cursor, text);
        self.cursor += text.len();
    }

    pub fn handle(&mut self, input: &Input, keymap: &Keymap) -> EditorEvent {
        self.unanswered = false;
        let key = match input {
            Input::Paste(text) => {
                self.paste(text);
                return EditorEvent::Handled;
            }
            Input::Key(key) => key,
        };
        if self.menu.is_some()
            && let Some(event) = self.handle_menu(key, keymap)
        {
            return event;
        }
        let is = |action: &str| keymap.matches(action, key);
        // The new-line keys come first so that a rebound Enter can do either.
        if is("tui.input.newLine") {
            self.save_undo();
            self.insert("\n");
        } else if is("tui.input.submit") {
            // A backslash at the end asks for a new line, for terminals without shift+enter.
            if self.text[..self.cursor].ends_with('\\') {
                self.save_undo();
                self.delete(self.cursor - 1, self.cursor);
                self.insert("\n");
            } else {
                let text = self.text();
                self.clear();
                self.undo.clear();
                return EditorEvent::Submitted(text);
            }
        } else if is("tui.input.tab") {
            self.complete(true);
            return EditorEvent::Handled;
        } else if is("tui.editor.undo") {
            if let Some(snapshot) = self.undo.pop() {
                self.text = snapshot.text;
                self.cursor = snapshot.cursor;
            }
            self.typing = false;
        } else if is("tui.editor.cursorUp") {
            self.up();
        } else if is("tui.editor.cursorDown") {
            self.down();
        } else if is("tui.editor.cursorLeft") {
            self.cursor = self.previous_character();
        } else if is("tui.editor.cursorRight") {
            self.cursor = self.next_character();
        } else if is("tui.editor.cursorWordLeft") {
            self.cursor = self.word_left();
        } else if is("tui.editor.cursorWordRight") {
            self.cursor = self.word_right();
        } else if is("tui.editor.cursorLineStart") {
            self.cursor = self.line_start(self.cursor);
        } else if is("tui.editor.cursorLineEnd") {
            self.cursor = self.line_end(self.cursor);
        } else if is("tui.editor.deleteCharBackward") {
            self.save_undo();
            self.delete(self.previous_character(), self.cursor);
        } else if is("tui.editor.deleteCharForward") {
            if self.text.is_empty() {
                return EditorEvent::Ignored;
            }
            self.save_undo();
            self.delete(self.cursor, self.next_character());
        } else if is("tui.editor.deleteWordBackward") {
            self.kill(self.word_left(), self.cursor);
        } else if is("tui.editor.deleteWordForward") {
            self.kill(self.cursor, self.word_right());
        } else if is("tui.editor.deleteToLineStart") {
            // At the start of a line this joins it with the one above.
            let start = self.line_start(self.cursor);
            self.kill(if start == self.cursor { start.saturating_sub(1) } else { start }, self.cursor);
        } else if is("tui.editor.deleteToLineEnd") {
            let end = self.line_end(self.cursor);
            self.kill(self.cursor, if end == self.cursor { (end + 1).min(self.text.len()) } else { end });
        } else if is("tui.editor.yank") {
            self.save_undo();
            self.insert(&self.killed.clone());
        } else if let Some(c) = key.typed() {
            if !self.typing || c.is_whitespace() {
                self.save_undo();
            }
            self.typing = !c.is_whitespace();
            self.insert(c.encode_utf8(&mut [0; 4]));
            self.browsing = None;
            self.complete(false);
            return EditorEvent::Handled;
        } else {
            return EditorEvent::Ignored;
        }
        self.typing = false;
        // Deleting narrows an open menu; anything else closes it.
        let edited = is("tui.editor.deleteCharBackward") || is("tui.editor.deleteWordBackward");
        if edited && !self.text.is_empty() {
            self.complete(false)
        } else {
            self.menu = None
        }
        EditorEvent::Handled
    }

    fn handle_menu(&mut self, key: &Key, keymap: &Keymap) -> Option<EditorEvent> {
        let menu = self.menu.as_mut()?;
        let last = menu.completions.items.len() - 1;
        if keymap.matches("tui.select.up", key) {
            menu.selected = menu.selected.checked_sub(1).unwrap_or(last);
        } else if keymap.matches("tui.select.down", key) {
            menu.selected = if menu.selected == last { 0 } else { menu.selected + 1 };
        } else if key.code == crate::KeyCode::Escape {
            self.menu = None;
        } else if keymap.matches("tui.input.tab", key) || keymap.matches("tui.input.submit", key) {
            let menu = self.menu.take()?;
            let item = &menu.completions.items[menu.selected];
            let start = menu.completions.start;
            let unchanged = self.text[start..self.cursor] == *item.insert.trim_end();
            self.save_undo();
            self.delete(start, self.cursor);
            self.insert(&item.insert);
            // Enter on something already typed in full submits it.
            if unchanged && keymap.matches("tui.input.submit", key) {
                return None;
            }
            // A directory leads straight to its contents.
            if item.insert.ends_with('/') {
                self.complete(false);
            }
        } else {
            return None;
        }
        Some(EditorEvent::Handled)
    }

    /// To be called when the completer knows more than before. Opens the menu if the user is still
    /// waiting for it, and otherwise leaves everything as it is.
    pub fn completions_changed(&mut self) {
        if self.unanswered {
            self.complete(false);
        }
    }

    /// Looks up completions. When asked for explicitly, a single one is applied at once.
    fn complete(&mut self, explicit: bool) {
        let before = &self.text[..self.cursor];
        let found = self.completer.as_ref().and_then(|completer| completer(before));
        self.menu = None;
        self.unanswered = found.as_ref().is_some_and(|found| found.items.is_empty());
        let Some(completions) = found.filter(|found| !found.items.is_empty()) else { return };
        if explicit && completions.items.len() == 1 {
            self.save_undo();
            self.delete(completions.start, self.cursor);
            self.insert(&completions.items[0].insert);
            return;
        }
        self.menu = Some(Menu { completions, selected: 0 });
    }

    fn paste(&mut self, text: &str) {
        self.save_undo();
        self.menu = None;
        let text: String =
            text.replace('\t', "    ").chars().filter(|c| *c == '\n' || !c.is_control()).collect();
        let lines = text.lines().count();
        if lines <= PASTE_LINES && text.len() <= PASTE_CHARS {
            self.insert(&text);
            return;
        }
        let number = self.pastes.len() + 1;
        let size =
            if lines > PASTE_LINES { format!("+{lines} lines") } else { format!("{} chars", text.len()) };
        let marker = format!("[paste #{number} {size}]");
        self.insert(&marker);
        self.pastes.push((marker, text));
    }

    fn delete(&mut self, start: usize, end: usize) {
        self.text.replace_range(start..end, "");
        self.cursor = start;
    }

    fn kill(&mut self, start: usize, end: usize) {
        if start < end {
            self.save_undo();
            self.killed = self.text[start..end].to_owned();
            self.delete(start, end);
        }
    }

    fn previous_character(&self) -> usize {
        self.text[..self.cursor].grapheme_indices(true).next_back().map_or(0, |(index, _)| index)
    }

    fn next_character(&self) -> usize {
        self.cursor + self.text[self.cursor..].graphemes(true).next().map_or(0, str::len)
    }

    fn word_left(&self) -> usize {
        let mut words = self.text[..self.cursor].split_word_bound_indices().rev();
        words.find(|(_, word)| !word.trim().is_empty()).map_or(0, |(index, _)| index)
    }

    fn word_right(&self) -> usize {
        let mut words = self.text[self.cursor..].split_word_bound_indices();
        words
            .find(|(_, word)| !word.trim().is_empty())
            .map_or(self.text.len(), |(index, word)| self.cursor + index + word.len())
    }

    fn line_start(&self, position: usize) -> usize {
        self.text[..position].rfind('\n').map_or(0, |index| index + 1)
    }

    fn line_end(&self, position: usize) -> usize {
        self.text[position..].find('\n').map_or(self.text.len(), |index| position + index)
    }

    /// Byte ranges of the lines as shown, after wrapping.
    fn rows(&self, width: usize) -> Vec<(usize, usize)> {
        let mut rows = Vec::new();
        let mut line_start = 0;
        for line in self.text.split('\n') {
            let mut start = line_start;
            let mut used = 0;
            let mut last_space = None;
            for (index, glyph) in line.grapheme_indices(true) {
                let index = line_start + index;
                let glyph_width = visible_width(glyph);
                if used + glyph_width > width {
                    let end = last_space.filter(|&space| space > start).unwrap_or(index);
                    rows.push((start, end));
                    start = end;
                    used = visible_width(&self.text[start..index]);
                    last_space = None;
                }
                used += glyph_width;
                if glyph == " " {
                    last_space = Some(index + 1);
                }
            }
            line_start += line.len();
            rows.push((start, line_start));
            line_start += 1;
        }
        rows
    }

    fn cursor_row(&self, rows: &[(usize, usize)]) -> usize {
        rows.iter().rposition(|(start, _)| *start <= self.cursor).unwrap_or(0)
    }

    /// Moves to another row, staying in the same column where possible.
    fn move_to_row(&mut self, rows: &[(usize, usize)], from: usize, to: usize) {
        let column = visible_width(&self.text[rows[from].0..self.cursor]);
        let (start, end) = rows[to];
        let mut position = start;
        let mut used = 0;
        for glyph in self.text[start..end].graphemes(true) {
            used += visible_width(glyph);
            if used > column {
                break;
            }
            position += glyph.len();
        }
        // The end of a wrapped row is the start of the next one.
        if position == end && rows.get(to + 1).is_some_and(|next| next.0 == end) && end > start {
            position = self.text[..end].grapheme_indices(true).next_back().map_or(start, |(index, _)| index);
        }
        self.cursor = position;
    }

    fn up(&mut self) {
        let rows = self.rows(self.width.max(1));
        match self.cursor_row(&rows) {
            0 if self.text.is_empty() || self.browsing.is_some() => self.browse(true),
            0 => self.cursor = 0,
            row => self.move_to_row(&rows, row, row - 1),
        }
    }

    fn down(&mut self) {
        let rows = self.rows(self.width.max(1));
        let row = self.cursor_row(&rows);
        if row + 1 < rows.len() {
            self.move_to_row(&rows, row, row + 1);
        } else if self.browsing.is_some() {
            self.browse(false);
        } else {
            self.cursor = self.text.len();
        }
    }

    fn browse(&mut self, older: bool) {
        let index = self.browsing.as_ref().map_or(self.history.len(), |(index, _)| *index);
        let draft = self.browsing.take().map_or_else(|| self.text.clone(), |(_, draft)| draft);
        let next = if older { index.checked_sub(1).unwrap_or(index) } else { index + 1 };
        match self.history.get(next).cloned() {
            Some(entry) => {
                self.replace_all(&entry);
                self.browsing = Some((next, draft));
            }
            None => self.replace_all(&draft),
        }
    }

    /// Lines, and the cursor as (row, column) within them. Shows at most `max_rows` rows of text.
    pub fn render(
        &mut self,
        width: usize,
        max_rows: usize,
        border: &str,
        accent: &str,
        dim: &str,
    ) -> (Vec<String>, (usize, usize)) {
        // One column stays free for the cursor at the end of a full line.
        self.width = width.saturating_sub(1).max(1);
        let rows = self.rows(self.width);
        let row = self.cursor_row(&rows);
        let top = (row + 1).saturating_sub(max_rows.max(1));
        let rule = paint(border, &"─".repeat(width));
        let mut lines = vec![rule.clone()];
        for (start, end) in rows.iter().skip(top).take(max_rows.max(1)) {
            lines.push(self.text[*start..*end].to_owned());
        }
        lines.push(rule);
        if let Some(menu) = &self.menu {
            let items: Vec<SelectItem> = menu
                .completions
                .items
                .iter()
                .map(|item| SelectItem::new("", item.label.clone(), item.description.clone()))
                .collect();
            let items: Vec<&SelectItem> = items.iter().collect();
            lines.extend(render_rows(&items, menu.selected, 6, width, accent, dim));
        }
        let column = visible_width(&self.text[rows[row].0..self.cursor]);
        (lines, (row - top + 1, column))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(editor: &mut Editor, keys: &str) -> EditorEvent {
        let keymap = Keymap::default();
        let mut event = EditorEvent::Ignored;
        for key in keys.split_whitespace() {
            event = editor.handle(&Input::Key(key.parse().unwrap()), &keymap);
        }
        event
    }

    fn typed(text: &str) -> Editor {
        let mut editor = Editor { width: 80, ..Default::default() };
        for c in text.chars() {
            let input = if c == '\n' { "ctrl+j".parse() } else { c.to_string().parse() };
            editor.handle(&Input::Key(input.unwrap()), &Keymap::default());
        }
        editor
    }

    #[test]
    fn edits_words_lines_and_unicode() {
        let mut editor = typed("hello brave wörld");
        press(&mut editor, "ctrl+w");
        assert_eq!(editor.text(), "hello brave ");
        press(&mut editor, "ctrl+left ctrl+k");
        assert_eq!(editor.text(), "hello ");
        press(&mut editor, "ctrl+y ctrl+a delete");
        assert_eq!(editor.text(), "ello brave ");
        let mut editor = typed("a👩‍👩‍👧b");
        press(&mut editor, "left backspace");
        assert_eq!(editor.text(), "ab");
    }

    #[test]
    fn undo_steps_back_word_by_word() {
        let mut editor = typed("one two");
        press(&mut editor, "ctrl+-");
        assert_eq!(editor.text(), "one ");
        press(&mut editor, "ctrl+- ctrl+- ctrl+- ctrl+-");
        assert_eq!(editor.text(), "");
    }

    #[test]
    fn submits_and_browses_history() {
        let mut editor = typed("first");
        assert_eq!(press(&mut editor, "enter"), EditorEvent::Submitted("first".into()));
        assert!(editor.is_empty());
        editor.add_history("first");
        editor.add_history("second");
        press(&mut editor, "up up up");
        assert_eq!(editor.text(), "first");
        press(&mut editor, "down");
        assert_eq!(editor.text(), "second");
        press(&mut editor, "down");
        assert_eq!(editor.text(), "");
    }

    #[test]
    fn backslash_enter_adds_a_line() {
        let mut editor = typed("a\\");
        assert_eq!(press(&mut editor, "enter"), EditorEvent::Handled);
        assert_eq!(editor.text(), "a\n");
    }

    #[test]
    fn moves_between_wrapped_rows() {
        let mut editor = typed("aaaa bbbb cccc\ndd");
        let (lines, cursor) = editor.render(11, 10, "", "", "");
        assert_eq!(lines[1..4], ["aaaa bbbb ", "cccc", "dd"]);
        assert_eq!(cursor, (3, 2));
        press(&mut editor, "up");
        assert_eq!(editor.render(11, 10, "", "", "").1, (2, 2));
        press(&mut editor, "up up");
        assert_eq!(editor.cursor, 0);
    }

    #[test]
    fn long_pastes_are_folded_until_submitted() {
        let mut editor = typed("see ");
        let log = "line\n".repeat(50);
        editor.handle(&Input::Paste(log.clone()), &Keymap::default());
        assert_eq!(editor.text, "see [paste #1 +50 lines]");
        assert_eq!(press(&mut editor, "enter"), EditorEvent::Submitted(format!("see {log}")));
    }

    #[test]
    fn late_completions_open_the_menu_only_while_wanted() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let ready = std::sync::Arc::new(AtomicBool::new(false));
        let editor = |keys: &str| {
            let known = ready.clone();
            known.store(false, Ordering::SeqCst);
            let mut editor = Editor::default();
            editor.set_completer(move |before| {
                let item =
                    Completion { insert: "@file ".into(), label: "file".into(), description: String::new() };
                let items = if known.load(Ordering::SeqCst) { vec![item] } else { Vec::new() };
                before.starts_with('@').then_some(Completions { start: 0, items })
            });
            press(&mut editor, keys);
            ready.store(true, Ordering::SeqCst);
            editor.completions_changed();
            editor
        };
        assert!(editor("@ f").has_menu());
        assert!(!editor("f").has_menu());
        assert!(!editor("@ f left").has_menu(), "the cursor went elsewhere");
    }

    #[test]
    fn completes_from_the_menu() {
        let mut editor = Editor { width: 80, ..Default::default() };
        editor.set_completer(|before| {
            let prefix = before.strip_prefix('/')?;
            let items = ["model ", "mode ", "new "]
                .iter()
                .filter(|name| name.starts_with(prefix))
                .map(|name| Completion {
                    insert: format!("/{name}"),
                    label: name.to_string(),
                    ..Default::default()
                })
                .collect();
            Some(Completions { start: 0, items })
        });
        press(&mut editor, "/ m");
        assert!(editor.has_menu());
        press(&mut editor, "down tab");
        assert_eq!(editor.text(), "/mode ");
        editor.clear();
        press(&mut editor, "/ n e w");
        assert_eq!(press(&mut editor, "enter"), EditorEvent::Submitted("/new ".into()));
    }
}
