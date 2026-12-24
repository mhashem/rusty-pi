use std::path::{Path, PathBuf};

use async_trait::async_trait;
use grep_regex::RegexMatcherBuilder;
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkContext, SinkMatch};
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{CancellationToken, JsonObject, ToolDef};
use serde_json::Value;

use super::output::{MAX_BYTES, floor_boundary, join_limited, size};
use super::{count, define, glob, resolve, search, text, walk, with_notes};

const DEFAULT_LIMIT: usize = 100;
const MAX_LINE: usize = 500;

pub(super) struct Grep {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Grep {
    pub fn new(cwd: &Path) -> Self {
        let description = format!(
            "Search file contents. Returns matching lines as path:line: text. Skips files in .gitignore. Stops after {DEFAULT_LIMIT} matches or {}.",
            size(MAX_BYTES)
        );
        let definition = define(
            "grep",
            &description,
            &[
                ("pattern", "string", "Regular expression, or plain text with literal"),
                ("path?", "string", "File or folder to search. Default: the working directory"),
                ("glob?", "string", "Only search files matching this, for example *.ts or src/**/*.rs"),
                ("ignoreCase?", "boolean", "Ignore upper and lower case"),
                ("literal?", "boolean", "Treat the pattern as plain text"),
                ("context?", "number", "Lines to show before and after each match"),
                ("limit?", "number", "Most matches to return. Default: 100"),
            ],
        );
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Grep {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let folder = text(&arguments, "path");
        let root = resolve(&self.cwd, if folder.is_empty() { "." } else { folder });
        if !root.exists() {
            return Err(format!("Path not found: {folder}"));
        }
        let flag = |name: &str| arguments.get(name).and_then(Value::as_bool).unwrap_or(false);
        let matcher = RegexMatcherBuilder::new()
            .case_insensitive(flag("ignoreCase"))
            .fixed_strings(flag("literal"))
            .line_terminator(Some(b'\n'))
            .build(text(&arguments, "pattern"))
            .map_err(|error| {
                format!("The pattern is not valid: {error}. Set literal to search for plain text.")
            })?;
        let filter = match text(&arguments, "glob") {
            "" => None,
            pattern => Some(glob(pattern)?),
        };
        let around = count(&arguments, "context").unwrap_or(0);
        let limit = count(&arguments, "limit").unwrap_or(DEFAULT_LIMIT).max(1);
        let signal = context.signal.clone();
        let (lines, hit_limit) = search(&context.signal, move || {
            let mut searcher = SearcherBuilder::new()
                .line_number(true)
                .before_context(around)
                .after_context(around)
                .binary_detection(BinaryDetection::quit(0))
                .build();
            let mut found = Found { limit, signal, ..Default::default() };
            for entry in walk(&root).flatten() {
                if found.done() {
                    break;
                }
                let path = entry.path();
                let relative = path.strip_prefix(&root).unwrap_or(path);
                if !entry.file_type().is_some_and(|kind| kind.is_file())
                    || filter.as_ref().is_some_and(|filter| !filter.is_match(relative))
                {
                    continue;
                }
                // When a single file was searched, only its name is left to show.
                let shown = if relative.as_os_str().is_empty() {
                    path.file_name().unwrap_or_default().as_ref()
                } else {
                    relative
                };
                found.path = shown.display().to_string();
                // An unreadable file should not end the search.
                let _ = searcher.search_path(&matcher, path, &mut found);
            }
            Ok((found.lines, found.more))
        })
        .await?;
        if lines.is_empty() {
            return Ok(ToolOutput::text("No matches found"));
        }
        let (text, cut) = join_limited(&lines);
        let mut notes = Vec::new();
        if hit_limit {
            notes.push(format!("Stopped after {limit} matches. Raise limit or narrow the pattern for more"));
        }
        if cut {
            notes.push(format!("Cut at {}", size(MAX_BYTES)));
        }
        Ok(ToolOutput::text(with_notes(text, &notes)))
    }
}

#[derive(Default)]
struct Found {
    lines: Vec<String>,
    path: String,
    matches: usize,
    limit: usize,
    /// There was at least one match beyond the limit.
    more: bool,
    signal: CancellationToken,
}

impl Found {
    fn done(&self) -> bool {
        self.more || self.signal.is_cancelled()
    }

    fn add(&mut self, mark: char, number: Option<u64>, line: &[u8]) {
        let line = String::from_utf8_lossy(line);
        let line = line.trim_end_matches(['\n', '\r']);
        let cut = if line.len() > MAX_LINE { "... [cut]" } else { "" };
        let line = &line[..floor_boundary(line, MAX_LINE)];
        self.lines.push(format!("{}{mark}{}{mark} {line}{cut}", self.path, number.unwrap_or(0)));
    }
}

impl Sink for &mut Found {
    type Error = std::io::Error;

    fn matched(&mut self, _: &Searcher, found: &SinkMatch<'_>) -> Result<bool, Self::Error> {
        if self.matches == self.limit {
            self.more = true;
            return Ok(false);
        }
        self.matches += 1;
        self.add(':', found.line_number(), found.bytes());
        Ok(!self.signal.is_cancelled())
    }

    fn context(&mut self, _: &Searcher, line: &SinkContext<'_>) -> Result<bool, Self::Error> {
        self.add('-', line.line_number(), line.bytes());
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{call, shown};
    use super::*;
    use serde_json::json;

    async fn grep(arguments: Value) -> String {
        let temp = tempfile::tempdir().unwrap();
        for (name, content) in [
            ("src/main.rs", "fn main() {\n    run(1);\n}\n"),
            ("src/lib/run.rs", "pub fn run(x: u8) {}\r\n"),
            ("notes.md", "Run it\n"),
            ("build/out.rs", "run()\n"),
            (".gitignore", "build/\n"),
            (".hidden", "run\n"),
            (".git/HEAD", "run\n"),
            ("data.bin", "run\0run\n"),
        ] {
            let path = temp.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        match call(&Grep::new(temp.path()), arguments).await {
            Ok(output) => shown(&output),
            Err(error) => format!("error: {error}"),
        }
    }

    #[tokio::test]
    async fn respects_gitignore_and_skips_binary_files() {
        assert_eq!(
            grep(json!({"pattern": "run"})).await,
            ".hidden:1: run\nsrc/lib/run.rs:1: pub fn run(x: u8) {}\nsrc/main.rs:2:     run(1);"
        );
    }

    #[tokio::test]
    async fn filters_by_glob_case_and_literal_text() {
        assert_eq!(
            grep(json!({"pattern": "run", "glob": "*.md", "ignoreCase": true})).await,
            "notes.md:1: Run it"
        );
        assert_eq!(grep(json!({"pattern": "run", "glob": "src/*.rs"})).await, "src/main.rs:2:     run(1);");
        assert_eq!(grep(json!({"pattern": "run(1", "literal": true})).await, "src/main.rs:2:     run(1);");
        assert!(grep(json!({"pattern": "run(1"})).await.contains("Set literal"));
        assert_eq!(grep(json!({"pattern": "zzz"})).await, "No matches found");
    }

    #[tokio::test]
    async fn shows_context_and_limits() {
        assert_eq!(
            grep(json!({"pattern": "run", "path": "src/main.rs", "context": 1})).await,
            "main.rs-1- fn main() {\nmain.rs:2:     run(1);\nmain.rs-3- }"
        );
        assert!(grep(json!({"pattern": "run", "limit": 1})).await.contains("[Stopped after 1 matches"));
        assert!(!grep(json!({"pattern": "run", "limit": 3})).await.contains("Stopped"));
    }
}
