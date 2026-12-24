//! Small JSON files that several running agents may change.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{Map, Value};

/// The file's object, or an empty one when there is no file.
pub(crate) fn read_object(path: &Path) -> Result<Map<String, Value>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
        Err(error) => return Err(error).with_context(|| format!("Could not read {}", path.display())),
    };
    let text = text.trim_start_matches('\u{feff}');
    if text.trim().is_empty() {
        return Ok(Map::new());
    }
    serde_json::from_str(text).with_context(|| format!("{} is not a valid JSON object", path.display()))
}

/// Changes a file while holding a lock, so two agents cannot undo each other's change. The new
/// content replaces the file in one step and is readable by its owner only.
pub(crate) fn update_object(path: &Path, change: impl FnOnce(&mut Map<String, Value>)) -> Result<()> {
    let failed = || format!("Could not write {}", path.display());
    let folder = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(folder).with_context(failed)?;
    let lock = std::fs::File::create(folder.join(".lock")).with_context(failed)?;
    lock.lock().with_context(failed)?;
    let mut object = read_object(path)?;
    change(&mut object);
    // Temporary files are created with owner-only permissions.
    let mut file = tempfile::NamedTempFile::new_in(folder).with_context(failed)?;
    writeln!(file, "{}", serde_json::to_string_pretty(&object)?).with_context(failed)?;
    // Write through a symlink instead of replacing it, for people who keep their config in a
    // repository.
    let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned());
    if path.is_symlink() {
        std::fs::copy(file.path(), &target).with_context(failed)?;
    } else {
        file.persist(&target).with_context(failed)?;
    }
    Ok(())
}
