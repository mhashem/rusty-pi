//! A list to pick from, filtered by typing.

use crate::fuzzy::fuzzy_filter;
use crate::key::{Input, KeyCode};
use crate::keymap::Keymap;
use crate::text::{paint, truncate, visible_width};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SelectItem {
    /// What [`SelectEvent::Picked`] returns.
    pub value: String,
    pub label: String,
    pub description: String,
}

impl SelectItem {
    pub fn new(value: impl Into<String>, label: impl Into<String>, description: impl Into<String>) -> Self {
        Self { value: value.into(), label: label.into(), description: description.into() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SelectEvent {
    None,
    Picked(String),
    Cancelled,
}

pub struct SelectList {
    title: String,
    items: Vec<SelectItem>,
    query: String,
    selected: usize,
    rows: usize,
}

impl SelectList {
    pub fn new(title: impl Into<String>, items: Vec<SelectItem>, rows: usize) -> Self {
        Self { title: title.into(), items, query: String::new(), selected: 0, rows: rows.max(1) }
    }

    /// Starts on the item with this value.
    pub fn select(mut self, value: &str) -> Self {
        self.selected = self.items.iter().position(|item| item.value == value).unwrap_or(0);
        self
    }

    pub fn with_query(mut self, query: &str) -> Self {
        self.query = query.to_owned();
        self
    }

    /// The value under the marker.
    pub fn current(&self) -> Option<String> {
        self.matches().get(self.selected).map(|item| item.value.clone())
    }

    fn matches(&self) -> Vec<&SelectItem> {
        fuzzy_filter(&self.query, &self.items, |item| format!("{} {}", item.label, item.description))
    }

    pub fn handle(&mut self, input: &Input, keymap: &Keymap) -> SelectEvent {
        let count = self.matches().len();
        let last = count.saturating_sub(1);
        match input {
            Input::Key(key) if keymap.matches("tui.select.cancel", key) => return SelectEvent::Cancelled,
            Input::Key(key) if keymap.matches("tui.select.confirm", key) => {
                if let Some(item) = self.matches().get(self.selected) {
                    return SelectEvent::Picked(item.value.clone());
                }
            }
            Input::Key(key) if keymap.matches("tui.select.up", key) => {
                self.selected = self.selected.checked_sub(1).unwrap_or(last);
            }
            Input::Key(key) if keymap.matches("tui.select.down", key) => {
                self.selected = if self.selected >= last { 0 } else { self.selected + 1 };
            }
            Input::Key(key) if keymap.matches("tui.select.pageUp", key) => {
                self.selected = self.selected.saturating_sub(self.rows);
            }
            Input::Key(key) if keymap.matches("tui.select.pageDown", key) => {
                self.selected = (self.selected + self.rows).min(last);
            }
            Input::Key(key) if key.code == KeyCode::Backspace => {
                self.query.pop();
                self.selected = 0;
            }
            Input::Key(key) => {
                if let Some(c) = key.typed() {
                    self.query.push(c);
                    self.selected = 0;
                }
            }
            Input::Paste(text) => {
                self.query.push_str(text.lines().next().unwrap_or(""));
                self.selected = 0;
            }
        }
        SelectEvent::None
    }

    pub fn render(&self, width: usize, accent: &str, dim: &str) -> Vec<String> {
        let matches = self.matches();
        let mut lines = vec![paint(accent, &self.title)];
        lines.push(if self.query.is_empty() {
            paint(dim, "Type to filter")
        } else {
            format!("{} {}", paint(dim, "Filter:"), self.query)
        });
        lines.push(String::new());
        lines.extend(render_rows(&matches, self.selected, self.rows, width, accent, dim));
        if matches.is_empty() {
            lines.push(paint(dim, "  No matches"));
        }
        lines
    }
}

/// Item rows with the selected one kept in view. Shared with the editor's completion menu.
pub(crate) fn render_rows(
    items: &[&SelectItem],
    selected: usize,
    rows: usize,
    width: usize,
    accent: &str,
    dim: &str,
) -> Vec<String> {
    let start = selected.saturating_sub(rows / 2).min(items.len().saturating_sub(rows));
    let visible = &items[start..items.len().min(start + rows)];
    let label_width = visible.iter().map(|item| visible_width(&item.label)).max().unwrap_or(0).min(width / 2);
    let mut lines = Vec::new();
    for (offset, item) in visible.iter().enumerate() {
        let active = start + offset == selected;
        let label = truncate(&item.label, if item.description.is_empty() { width } else { label_width });
        let padding = " ".repeat(label_width.saturating_sub(visible_width(&label)) + 2);
        let marker = if active { "→ " } else { "  " };
        let label = paint(if active { accent } else { "" }, &format!("{marker}{label}"));
        let line = if item.description.is_empty() {
            label
        } else {
            format!("{label}{padding}{}", paint(dim, &item.description.replace('\n', " ")))
        };
        lines.push(truncate(&line, width));
    }
    if items.len() > rows {
        lines.push(paint(dim, &format!("  ({}/{})", selected + 1, items.len())));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_moves_and_picks() {
        let items = ["alpha", "beta", "gamma"].map(|name| SelectItem::new(name, name, "")).to_vec();
        let mut list = SelectList::new("Pick", items, 2);
        let keymap = Keymap::default();
        let mut press = |name: &str| list.handle(&Input::Key(name.parse().unwrap()), &keymap);
        press("up");
        assert_eq!(press("enter"), SelectEvent::Picked("gamma".into()));
        press("b");
        press("e");
        assert_eq!(press("enter"), SelectEvent::Picked("beta".into()));
        press("z");
        assert_eq!(press("enter"), SelectEvent::None);
        assert_eq!(press("escape"), SelectEvent::Cancelled);
    }
}
