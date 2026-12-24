use std::path::{Path, PathBuf};

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{JsonObject, ToolDef};

use super::{define, io_error, lock_file, resolve, text};

pub(super) struct Write {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Write {
    pub fn new(cwd: &Path) -> Self {
        let definition = define(
            "write",
            "Write a whole file. Creates it and its folders if needed, and replaces what was there.",
            &[
                ("path", "string", "File to write, relative or absolute"),
                ("content", "string", "The complete new content"),
            ],
        );
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Write {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let (name, content) = (text(&arguments, "path"), text(&arguments, "content"));
        let path = resolve(&self.cwd, name);
        let failed = |error: std::io::Error| io_error("write", name, &error);
        if let Some(folder) = path.parent() {
            tokio::fs::create_dir_all(folder).await.map_err(failed)?;
        }
        let _lock = lock_file(&path).await;
        if context.signal.is_cancelled() {
            return Err("Operation aborted".into());
        }
        tokio::fs::write(&path, content).await.map_err(failed)?;
        Ok(ToolOutput::text(format!("Wrote {} bytes to {name}", content.len())))
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::call;
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn creates_folders() {
        let temp = tempfile::tempdir().unwrap();
        call(&Write::new(temp.path()), json!({"path": "a/b/c.txt", "content": "é"})).await.unwrap();
        assert_eq!(std::fs::read_to_string(temp.path().join("a/b/c.txt")).unwrap(), "é");
    }
}
