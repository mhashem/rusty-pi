use std::path::{Path, PathBuf};

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{JsonObject, ToolDef};

use super::output::{MAX_BYTES, join_limited, size};
use super::{count, define, glob, resolve, search, text, walk, with_notes};

const DEFAULT_LIMIT: usize = 1000;

pub(super) struct Find {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Find {
    pub fn new(cwd: &Path) -> Self {
        let definition = define(
            "find",
            "Find files and folders by name. Paths are relative to the searched folder. Skips files in .gitignore.",
            &[
                ("pattern", "string", "Glob such as *.ts, which matches at any depth, or src/**/*.rs"),
                ("path?", "string", "Folder to search. Default: the working directory"),
                ("limit?", "number", "Most results to return. Default: 1000"),
            ],
        );
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Find {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let folder = text(&arguments, "path");
        let root = resolve(&self.cwd, if folder.is_empty() { "." } else { folder });
        if !root.is_dir() {
            return Err(format!("Folder not found: {folder}"));
        }
        let pattern = glob(text(&arguments, "pattern"))?;
        let limit = count(&arguments, "limit").unwrap_or(DEFAULT_LIMIT).max(1);
        let signal = context.signal.clone();
        let mut found = search(&context.signal, move || {
            let mut found = Vec::new();
            for entry in walk(&root).flatten() {
                // One more than asked for, to know whether there is more.
                if found.len() > limit || signal.is_cancelled() {
                    break;
                }
                let Ok(relative) = entry.path().strip_prefix(&root) else { continue };
                if !relative.as_os_str().is_empty() && pattern.is_match(relative) {
                    let slash = if entry.path().is_dir() { "/" } else { "" };
                    found.push(format!("{}{slash}", relative.display()));
                }
            }
            Ok(found)
        })
        .await?;
        if found.is_empty() {
            return Ok(ToolOutput::text("No files found"));
        }
        let mut notes = Vec::new();
        if found.len() > limit {
            found.truncate(limit);
            notes.push(format!("Stopped after {limit} results. Raise limit or narrow the pattern for more"));
        }
        let (text, cut) = join_limited(&found);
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
    async fn matches_names_and_paths() {
        let temp = tempfile::tempdir().unwrap();
        for name in ["a.rs", "src/b.rs", "src/deep/c.rs", "target/d.rs"] {
            let path = temp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        std::fs::write(temp.path().join(".gitignore"), "target\n").unwrap();
        let tool = Find::new(temp.path());
        let find = async |arguments| shown(&call(&tool, arguments).await.unwrap());
        assert_eq!(find(json!({"pattern": "*.rs"})).await, "a.rs\nsrc/b.rs\nsrc/deep/c.rs");
        assert_eq!(find(json!({"pattern": "src/*.rs"})).await, "src/b.rs");
        assert_eq!(find(json!({"pattern": "src/**/*.rs"})).await, "src/b.rs\nsrc/deep/c.rs");
        assert_eq!(find(json!({"pattern": "deep", "path": "src"})).await, "deep/");
        assert!(find(json!({"pattern": "*.rs", "limit": 1})).await.starts_with("a.rs\n\n[Stopped after 1"));
        assert_eq!(find(json!({"pattern": "*.py"})).await, "No files found");
    }
}
