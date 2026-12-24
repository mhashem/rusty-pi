//! Completion for `/commands` and `@files`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pi_tui::{Completion, Completions, fuzzy_filter};

use crate::tools::walk;

/// Enough for a menu that scrolls.
const MAX_ITEMS: usize = 30;
/// Very large repositories are only listed up to here.
const MAX_FILES: usize = 50_000;
const MAX_AGE: Duration = Duration::from_secs(5);

/// The project's files, listed on a thread so that typing never waits for the disk.
#[derive(Clone)]
pub struct FileList {
    cwd: PathBuf,
    state: Arc<Mutex<State>>,
    /// Called from the thread when a listing is done.
    listed: Arc<dyn Fn() + Send + Sync>,
}

#[derive(Default)]
struct State {
    files: Arc<Vec<String>>,
    listing: bool,
    /// When the last listing was done.
    listed_at: Option<Instant>,
}

impl FileList {
    pub fn new(cwd: &Path, listed: impl Fn() + Send + Sync + 'static) -> Self {
        let list = Self { cwd: cwd.to_owned(), state: Arc::default(), listed: Arc::new(listed) };
        list.refresh();
        list
    }

    /// Lists the files again if the last listing is old.
    fn refresh(&self) {
        let mut state = self.state.lock().unwrap();
        if state.listing || state.listed_at.is_some_and(|time| time.elapsed() < MAX_AGE) {
            return;
        }
        state.listing = true;
        let list = self.clone();
        std::thread::spawn(move || {
            let mut files = Vec::new();
            for entry in walk(&list.cwd).flatten().take(MAX_FILES) {
                let Ok(path) = entry.path().strip_prefix(&list.cwd) else { continue };
                if !path.as_os_str().is_empty() {
                    let slash = if entry.path().is_dir() { "/" } else { "" };
                    files.push(format!("{}{slash}", path.display()));
                }
            }
            *list.state.lock().unwrap() =
                State { files: Arc::new(files), listing: false, listed_at: Some(Instant::now()) };
            (list.listed)();
        });
    }

    fn files(&self) -> Arc<Vec<String>> {
        self.refresh();
        self.state.lock().unwrap().files.clone()
    }
}

/// Completes the word before the cursor. `commands` are names without the slash, and descriptions.
pub fn complete(before: &str, commands: &[(String, String)], files: &FileList) -> Option<Completions> {
    if let Some(name) = before.strip_prefix('/')
        && !name.contains(char::is_whitespace)
    {
        let items = fuzzy_filter(name, commands, |(name, _)| name.clone());
        let item = |(name, description): &(String, String)| Completion {
            insert: format!("/{name} "),
            label: format!("/{name}"),
            description: description.clone(),
        };
        return Some(Completions { start: 0, items: items.into_iter().map(item).collect() });
    }
    let start = before.rfind(char::is_whitespace).map_or(0, |index| index + 1);
    // `rfind` gives the start of a space that may be longer than one byte.
    let start = (start..=before.len()).find(|&index| before.is_char_boundary(index))?;
    let query = before[start..].strip_prefix('@')?;
    let files = files.files();
    let found = fuzzy_filter(query, &files, |path| path.clone());
    let items = found.into_iter().take(MAX_ITEMS).map(|path| Completion {
        // After a folder the search goes on, after a file the sentence does.
        insert: if path.ends_with('/') { format!("@{path}") } else { format!("@{path} ") },
        label: path.clone(),
        description: String::new(),
    });
    Some(Completions { start, items: items.collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completes_commands_and_files() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("src")).unwrap();
        std::fs::write(temp.path().join("src/main.rs"), "").unwrap();
        let files = FileList::new(temp.path(), || {});
        while files.files().is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        }
        let commands = [("model".to_owned(), "Pick".to_owned()), ("new".to_owned(), String::new())];
        let inserts = |before: &str| -> Vec<String> {
            let found = complete(before, &commands, &files).unwrap_or_default();
            found.items.into_iter().map(|item| item.insert).collect()
        };
        assert_eq!(inserts("/mo"), ["/model "]);
        assert_eq!(inserts("see @main"), ["@src/main.rs "]);
        assert_eq!(inserts("see\u{a0}@src/")[0], "@src/");
        assert!(inserts("/model x").is_empty() && inserts("mail@x").is_empty());
        assert_eq!(complete("see @main", &commands, &files).unwrap().start, 4);
    }
}
