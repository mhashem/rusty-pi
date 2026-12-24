use std::path::{Path, PathBuf};

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{JsonObject, ToolDef};

use super::output::{MAX_BYTES, join_limited, size};
use super::{count, define, io_error, resolve, text, with_notes};

const DEFAULT_LIMIT: usize = 500;

pub(super) struct Ls {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Ls {
    pub fn new(cwd: &Path) -> Self {
        let definition = define(
            "ls",
            "List a folder in alphabetical order, hidden files included. Folders end with a slash.",
            &[
                ("path?", "string", "Folder to list. Default: the working directory"),
                ("limit?", "number", "Most entries to return. Default: 500"),
            ],
        );
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Ls {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, _: ToolContext<'_>) -> Result<ToolOutput, String> {
        let folder = match text(&arguments, "path") {
            "" => ".",
            folder => folder,
        };
        let entries = std::fs::read_dir(resolve(&self.cwd, folder))
            .map_err(|error| io_error("list", folder, &error))?;
        let mut names: Vec<String> = entries
            .flatten()
            .map(|entry| {
                let slash = if entry.path().is_dir() { "/" } else { "" };
                format!("{}{slash}", entry.file_name().to_string_lossy())
            })
            .collect();
        if names.is_empty() {
            return Ok(ToolOutput::text("(empty folder)"));
        }
        names.sort_by_key(|name| name.to_lowercase());
        let mut notes = Vec::new();
        let (total, limit) = (names.len(), count(&arguments, "limit").unwrap_or(DEFAULT_LIMIT).max(1));
        if total > limit {
            names.truncate(limit);
            notes.push(format!("Showing {limit} of {total} entries"));
        }
        let (text, cut) = join_limited(&names);
        if cut {
            notes.push(format!("Cut at {}", size(MAX_BYTES)));
        }
        Ok(ToolOutput::text(with_notes(text, &notes)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{call, shown};
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn lists_in_order_with_a_limit() {
        let temp = tempfile::tempdir().unwrap();
        let tool = Ls::new(temp.path());
        assert_eq!(shown(&call(&tool, json!({})).await.unwrap()), "(empty folder)");
        std::fs::create_dir(temp.path().join("B")).unwrap();
        for name in ["c", "a", ".x"] {
            std::fs::write(temp.path().join(name), "").unwrap();
        }
        assert_eq!(shown(&call(&tool, json!({})).await.unwrap()), ".x\na\nB/\nc");
        assert_eq!(shown(&call(&tool, json!({"limit": 1})).await.unwrap()), ".x\n\n[Showing 1 of 4 entries]");
        assert_eq!(call(&tool, json!({"path": "zz"})).await.unwrap_err(), "File not found: zz");
    }
}
