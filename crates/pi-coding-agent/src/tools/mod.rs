//! The built-in tools.

mod bash;
mod edit;
mod find;
mod grep;
mod image;
mod ls;
mod output;
mod read;
mod write;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, Weak};

use pi_agent::Tool;
use pi_ai::{JsonObject, ToolDef};
use serde_json::{Value, json};

pub use bash::{BashResult, Ending, Shell, run_command};
pub use output::{MAX_BYTES, MAX_LINES};

use crate::paths::expand_home;

/// Tools that are on unless the user says otherwise.
pub const DEFAULT_TOOLS: [&str; 4] = ["read", "bash", "edit", "write"];

/// One line per tool for the system prompt, and advice that only makes sense with the tool.
pub fn prompt_notes(name: &str) -> Option<(&'static str, &'static [&'static str])> {
    Some(match name {
        "read" => ("Read text files and images", &["Look at files with read, not with cat or sed"]),
        "bash" => ("Run shell commands", &[]),
        "edit" => (
            "Replace exact pieces of text in a file",
            &[
                "Change existing files with edit, and put all changes to one file into one call",
                "Keep oldText as short as possible while still unique in the file",
            ],
        ),
        "write" => ("Create or overwrite a file", &["Use write only for new files and full rewrites"]),
        "grep" => ("Search file contents", &["Search with grep and find rather than through bash"]),
        "find" => ("Find files by name", &["Search with grep and find rather than through bash"]),
        "ls" => ("List a folder", &[]),
        _ => return None,
    })
}

/// All built-in tools for a working directory.
pub fn all(cwd: &Path, shell: Shell) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(read::Read::new(cwd)),
        Arc::new(bash::Bash::new(cwd, shell)),
        Arc::new(edit::Edit::new(cwd)),
        Arc::new(write::Write::new(cwd)),
        Arc::new(grep::Grep::new(cwd)),
        Arc::new(find::Find::new(cwd)),
        Arc::new(ls::Ls::new(cwd)),
    ]
}

pub fn names() -> Vec<String> {
    all(Path::new("/"), Shell::default()).iter().map(|tool| tool.definition().name.clone()).collect()
}

/// An image file as a content block with its label, or `None` for other files.
pub fn load_image(name: &str, bytes: &[u8]) -> Option<Result<Vec<pi_ai::Content>, String>> {
    let mime_type = image::detect(bytes)?;
    Some(image::prepare(bytes, mime_type).map(|(block, note)| {
        // With several images in one turn the model could not tell which is which.
        let note = note.map(|note| format!("\n{note}")).unwrap_or_default();
        vec![pi_ai::Content::text(format!("Image {name}{note}")), block]
    }))
}

/// Builds a definition from `(name, type, description)` rows. Names ending in `?` are optional.
fn define(name: &str, description: &str, parameters: &[(&str, &str, &str)]) -> ToolDef {
    let mut properties = JsonObject::new();
    let mut required = Vec::new();
    for (name, kind, description) in parameters {
        let plain = name.trim_end_matches('?');
        if plain == *name {
            required.push(plain);
        }
        properties.insert(plain.to_owned(), json!({"type": kind, "description": description}));
    }
    ToolDef {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters: json!({"type": "object", "properties": properties, "required": required}),
    }
}

fn text<'a>(arguments: &'a JsonObject, name: &str) -> &'a str {
    arguments.get(name).and_then(Value::as_str).unwrap_or("")
}

/// A count such as a line number. Fractions are cut off and negative numbers count as unset.
fn count(arguments: &JsonObject, name: &str) -> Option<usize> {
    let number = arguments.get(name)?.as_f64()?;
    (number >= 0.0).then_some(number as usize)
}

/// Resolves a path from the model. Some models put an `@` in front, as users do.
fn resolve(cwd: &Path, path: &str) -> PathBuf {
    let direct = cwd.join(expand_home(path));
    match path.strip_prefix('@') {
        Some(rest) if !direct.exists() => cwd.join(expand_home(rest)),
        _ => direct,
    }
}

/// Walks files the way git sees them: hidden files are included, ignored ones and `.git` are not.
pub(crate) fn walk(root: &Path) -> ignore::Walk {
    ignore::WalkBuilder::new(root)
        .hidden(false)
        // `.gitignore` files also count outside of a repository.
        .require_git(false)
        .filter_entry(|entry| entry.file_name() != ".git")
        .sort_by_file_path(Path::cmp)
        .build()
}

/// A glob relative to the searched folder. Without a slash it matches names at any depth.
fn glob(pattern: &str) -> Result<globset::GlobMatcher, String> {
    let pattern = pattern.trim_start_matches("./");
    let pattern = if pattern.contains('/') { pattern.to_owned() } else { format!("**/{pattern}") };
    let glob = globset::GlobBuilder::new(&pattern).literal_separator(true).build();
    Ok(glob.map_err(|error| error.to_string())?.compile_matcher())
}

/// Runs a search on a thread where blocking is fine, and gives up when the user aborts.
async fn search<T: Send + 'static>(
    signal: &pi_ai::CancellationToken,
    work: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::select! {
        result = tokio::task::spawn_blocking(work) => result.map_err(|error| error.to_string())?,
        () = signal.cancelled() => Err("Operation aborted".into()),
    }
}

/// Adds a note in brackets for each limit that was hit.
fn with_notes(mut text: String, notes: &[String]) -> String {
    if !notes.is_empty() {
        text.push_str(&format!("\n\n[{}]", notes.join(". ")));
    }
    text
}

fn io_error(action: &str, path: &str, error: &std::io::Error) -> String {
    match error.kind() {
        std::io::ErrorKind::NotFound => format!("File not found: {path}"),
        _ => format!("Could not {action} {path}: {error}"),
    }
}

/// Waits until no other tool is changing the same file. Calls from one response run in parallel,
/// and two edits of one file would otherwise lose one of them.
async fn lock_file(path: &Path) -> tokio::sync::OwnedMutexGuard<()> {
    type Locks = HashMap<PathBuf, Weak<tokio::sync::Mutex<()>>>;
    static LOCKS: LazyLock<Mutex<Locks>> = LazyLock::new(Mutex::default);
    let path = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    let lock = {
        let mut locks = LOCKS.lock().unwrap();
        locks.retain(|_, lock| lock.strong_count() > 0);
        let known = locks.get(&path).and_then(Weak::upgrade);
        known.unwrap_or_else(|| {
            let lock = Arc::default();
            locks.insert(path, Arc::downgrade(&lock));
            lock
        })
    };
    lock.lock_owned().await
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use pi_agent::{ToolContext, ToolOutput};
    use pi_ai::{CancellationToken, content_text};

    pub async fn call(tool: &dyn Tool, arguments: Value) -> Result<ToolOutput, String> {
        call_with(tool, arguments, CancellationToken::new()).await
    }

    pub async fn call_with(
        tool: &dyn Tool,
        arguments: Value,
        signal: CancellationToken,
    ) -> Result<ToolOutput, String> {
        let arguments = tool.prepare(arguments.as_object().unwrap().clone());
        tool.execute(arguments, ToolContext { call_id: "1", signal, update: &|_| {} }).await
    }

    pub fn shown(output: &ToolOutput) -> String {
        content_text(&output.content)
    }
}
