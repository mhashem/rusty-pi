use std::path::{Path, PathBuf};

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{Content, JsonObject, ToolDef};

use super::output::{MAX_BYTES, MAX_LINES, fit_head, size};
use super::{count, define, image, io_error, resolve, text};

pub(super) struct Read {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Read {
    pub fn new(cwd: &Path) -> Self {
        let description = format!(
            "Read a file. Images (png, jpg, gif, webp, bmp) are attached. Text is cut after {MAX_LINES} lines or {}; use offset and limit to read the rest.",
            size(MAX_BYTES)
        );
        let definition = define(
            "read",
            &description,
            &[
                ("path", "string", "File to read, relative or absolute"),
                ("offset?", "number", "First line to read, starting at 1"),
                ("limit?", "number", "How many lines to read"),
            ],
        );
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Read {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, _: ToolContext<'_>) -> Result<ToolOutput, String> {
        let name = text(&arguments, "path");
        let path = resolve(&self.cwd, name);
        if path.is_dir() {
            return Err(format!("{name} is a folder, not a file"));
        }
        let bytes = tokio::fs::read(&path).await.map_err(|error| io_error("read", name, &error))?;
        if let Some(mime_type) = image::detect(&bytes) {
            let prepared = tokio::task::spawn_blocking(move || image::prepare(&bytes, mime_type)).await;
            let (block, note) = prepared.map_err(|error| error.to_string())??;
            // With several images in one turn the model could not tell which is which.
            let mut label = format!("Image {name}");
            if let Some(note) = note {
                label.push_str(&format!("\n{note}"));
            }
            return Ok(ToolOutput { content: vec![Content::text(label), block], ..Default::default() });
        }
        let content = String::from_utf8_lossy(&bytes);
        select_lines(&content, name, count(&arguments, "offset"), count(&arguments, "limit"))
            .map(ToolOutput::text)
    }
}

fn select_lines(
    content: &str,
    name: &str,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<String, String> {
    let total = content.lines().count();
    let first = offset.unwrap_or(1).max(1);
    if first > total.max(1) {
        return Err(format!("Line {first} is past the end: {name} has {total} lines"));
    }
    let wanted = limit.unwrap_or(usize::MAX);
    let selected = || content.split('\n').take(total).skip(first - 1).take(wanted);
    let (shown, _) = fit_head(selected());
    if shown == 0 && total > 0 && wanted > 0 {
        let length = selected().next().map_or(0, str::len);
        return Ok(format!(
            "[Line {first} alone is {}, over the {} limit. Use bash to look at parts of it, for example: sed -n '{first}p' {name} | head -c {MAX_BYTES}]",
            size(length),
            size(MAX_BYTES),
        ));
    }
    let mut result = selected().take(shown).collect::<Vec<_>>().join("\n");
    let last = first + shown - 1;
    if last < total && (shown > 0 || wanted == 0) {
        result
            .push_str(&format!("\n\n[Lines {first}-{last} of {total}. Continue with offset={}.]", last + 1));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::super::testing::{call, shown};
    use super::*;
    use serde_json::json;

    #[test]
    fn selects_and_explains_what_is_missing() {
        let file: String = (1..=5000).map(|line| format!("line {line}\n")).collect();
        let head = select_lines(&file, "f", None, None).unwrap();
        assert!(head.ends_with("line 2000\n\n[Lines 1-2000 of 5000. Continue with offset=2001.]"));
        let part = select_lines(&file, "f", Some(4999), Some(10)).unwrap();
        assert_eq!(part, "line 4999\nline 5000");
        assert!(select_lines(&file, "f", Some(5001), None).unwrap_err().contains("has 5000 lines"));
        assert_eq!(select_lines("", "f", None, None).unwrap(), "");
        assert!(
            select_lines(&"x".repeat(60_000), "f", None, None).unwrap().contains("Line 1 alone is 58.6KB")
        );
    }

    #[tokio::test]
    async fn attaches_images_and_shrinks_big_ones() {
        let temp = tempfile::tempdir().unwrap();
        let picture = ::image::DynamicImage::new_rgb8(3000, 100);
        picture.save(temp.path().join("wide.png")).unwrap();
        std::fs::copy(temp.path().join("wide.png"), temp.path().join("wide.txt")).unwrap();
        let output = call(&Read::new(temp.path()), json!({"path": "wide.txt"})).await.unwrap();
        assert!(shown(&output).contains("3000x100 to 2000x67"), "{}", shown(&output));
        assert!(matches!(output.content[1], Content::Image { .. }));
    }

    #[tokio::test]
    async fn explains_bad_paths() {
        let temp = tempfile::tempdir().unwrap();
        let tool = Read::new(temp.path());
        assert_eq!(call(&tool, json!({"path": "no.txt"})).await.unwrap_err(), "File not found: no.txt");
        assert!(call(&tool, json!({"path": "."})).await.unwrap_err().contains("is a folder"));
        std::fs::write(temp.path().join("a.txt"), "hi").unwrap();
        assert_eq!(shown(&call(&tool, json!({"path": "@a.txt"})).await.unwrap()), "hi");
    }
}
