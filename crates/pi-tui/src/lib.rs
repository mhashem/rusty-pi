//! Small terminal UI toolkit.
//!
//! Widgets turn themselves into lines of text for a given width. [`Screen`] compares those lines
//! with the ones already shown and redraws from the first difference. Finished output stays in the
//! terminal's own scrollback, so scrolling, searching and copying work as usual.

mod editor;
mod fuzzy;
mod key;
mod keymap;
mod markdown;
mod screen;
mod select;
mod terminal;
mod text;

pub use editor::{Completion, Completions, Editor, EditorEvent};
pub use fuzzy::{fuzzy_filter, fuzzy_score};
pub use key::{Input, InputParser, Key, KeyCode};
pub use keymap::Keymap;
pub use markdown::{MarkdownStyle, render_markdown};
pub use screen::{Frame, Screen};
pub use select::{SelectEvent, SelectItem, SelectList};
pub use terminal::Terminal;
pub use text::{paint, sanitize, strip_ansi, truncate, visible_width, wrap};
