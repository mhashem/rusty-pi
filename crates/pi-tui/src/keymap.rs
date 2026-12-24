//! Which keys trigger which action. Actions have names, so users can rebind them.

use std::collections::HashMap;

use crate::key::Key;

/// Actions of the widgets in this crate.
const DEFAULTS: &[(&str, &[&str])] = &[
    ("tui.editor.cursorUp", &["up"]),
    ("tui.editor.cursorDown", &["down"]),
    ("tui.editor.cursorLeft", &["left", "ctrl+b"]),
    ("tui.editor.cursorRight", &["right", "ctrl+f"]),
    ("tui.editor.cursorWordLeft", &["alt+left", "ctrl+left", "alt+b"]),
    ("tui.editor.cursorWordRight", &["alt+right", "ctrl+right", "alt+f"]),
    ("tui.editor.cursorLineStart", &["home", "ctrl+a"]),
    ("tui.editor.cursorLineEnd", &["end", "ctrl+e"]),
    ("tui.editor.deleteCharBackward", &["backspace", "shift+backspace"]),
    ("tui.editor.deleteCharForward", &["delete", "shift+delete", "ctrl+d"]),
    ("tui.editor.deleteWordBackward", &["ctrl+w", "alt+backspace"]),
    ("tui.editor.deleteWordForward", &["alt+d", "alt+delete"]),
    ("tui.editor.deleteToLineStart", &["ctrl+u"]),
    ("tui.editor.deleteToLineEnd", &["ctrl+k"]),
    ("tui.editor.yank", &["ctrl+y"]),
    ("tui.editor.undo", &["ctrl+-"]),
    ("tui.input.newLine", &["shift+enter", "ctrl+j"]),
    ("tui.input.submit", &["enter"]),
    ("tui.input.tab", &["tab"]),
    ("tui.select.up", &["up"]),
    ("tui.select.down", &["down"]),
    ("tui.select.pageUp", &["pageup"]),
    ("tui.select.pageDown", &["pagedown"]),
    ("tui.select.confirm", &["enter"]),
    ("tui.select.cancel", &["escape", "ctrl+c"]),
];

#[derive(Clone)]
pub struct Keymap {
    bindings: HashMap<String, Vec<Key>>,
}

impl Default for Keymap {
    fn default() -> Self {
        Self::with_actions(&[])
    }
}

impl Keymap {
    /// The built-in bindings plus the application's own.
    pub fn with_actions(actions: &[(&str, &[&str])]) -> Self {
        let mut keymap = Self { bindings: HashMap::new() };
        for (action, keys) in DEFAULTS.iter().chain(actions) {
            let keys = keys.iter().map(|key| key.parse().expect("default keys are valid")).collect();
            keymap.bindings.insert((*action).to_owned(), keys);
        }
        keymap
    }

    /// Replaces the keys of an action. An empty list unbinds it.
    pub fn bind(&mut self, action: &str, keys: &[String]) -> Result<(), String> {
        let keys = keys.iter().map(|key| key.parse()).collect::<Result<_, _>>()?;
        match self.bindings.get_mut(action) {
            Some(bound) => *bound = keys,
            None => return Err(format!("\"{action}\" is not an action")),
        }
        Ok(())
    }

    pub fn matches(&self, action: &str, key: &Key) -> bool {
        self.bindings.get(action).is_some_and(|keys| keys.contains(key))
    }

    /// The first key bound to an action, for hints.
    pub fn label(&self, action: &str) -> String {
        self.bindings.get(action).and_then(|keys| keys.first()).map(Key::to_string).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn users_can_rebind() {
        let mut keymap = Keymap::with_actions(&[("app.exit", &["ctrl+d"])]);
        let key = |name: &str| name.parse::<Key>().unwrap();
        assert!(keymap.matches("app.exit", &key("ctrl+d")));
        keymap.bind("app.exit", &["ctrl+q".into()]).unwrap();
        assert!(!keymap.matches("app.exit", &key("ctrl+d")));
        assert_eq!(keymap.label("app.exit"), "ctrl+q");
        assert!(keymap.bind("app.nope", &[]).is_err());
        assert!(keymap.bind("app.exit", &["nope+q".into()]).is_err());
    }
}
