use std::path::{Path, PathBuf};

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{JsonObject, ToolDef};
use serde_json::{Value, json};
use similar::{ChangeTag, TextDiff};

use super::{io_error, lock_file, resolve, text};

/// Unchanged lines shown around a change.
const CONTEXT: usize = 4;

pub(super) struct Edit {
    cwd: PathBuf,
    definition: ToolDef,
}

impl Edit {
    pub fn new(cwd: &Path) -> Self {
        let definition = ToolDef {
            name: "edit".into(),
            description: "Change a file by replacing pieces of its text. Every oldText must occur exactly once in the file as it is now; edits do not see each other's results. Make several changes to one file in one call.".into(),
            parameters: json!({
                "type": "object",
                "required": ["path", "edits"],
                "properties": {
                    "path": {"type": "string", "description": "File to change, relative or absolute"},
                    "edits": {
                        "type": "array",
                        "description": "Replacements that do not overlap",
                        "items": {
                            "type": "object",
                            "required": ["oldText", "newText"],
                            "properties": {
                                "oldText": {"type": "string", "description": "Text to replace, exactly as in the file and unique there"},
                                "newText": {"type": "string", "description": "What to put in its place"}
                            }
                        }
                    }
                }
            }),
        };
        Self { cwd: cwd.to_owned(), definition }
    }
}

#[async_trait]
impl Tool for Edit {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    /// Accepts the shapes models use by mistake: edits as a JSON string, a single edit instead of
    /// a list, or oldText and newText next to the path.
    fn prepare(&self, mut arguments: JsonObject) -> JsonObject {
        if let Some(Value::String(json)) = arguments.get("edits")
            && let Ok(edits) = serde_json::from_str::<Value>(json)
        {
            arguments.insert("edits".into(), edits);
        }
        if arguments.get("edits").is_some_and(Value::is_object) {
            let edit = arguments["edits"].take();
            arguments.insert("edits".into(), json!([edit]));
        }
        if arguments.contains_key("oldText") && arguments.contains_key("newText") {
            let edit =
                json!({"oldText": arguments.remove("oldText"), "newText": arguments.remove("newText")});
            match arguments.get_mut("edits").and_then(Value::as_array_mut) {
                Some(edits) => edits.push(edit),
                None => {
                    arguments.insert("edits".into(), json!([edit]));
                }
            }
        }
        arguments
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let name = text(&arguments, "path");
        let path = resolve(&self.cwd, name);
        let edits: Vec<(&str, &str)> = arguments["edits"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|edit| (edit["oldText"].as_str().unwrap_or(""), edit["newText"].as_str().unwrap_or("")))
            .collect();
        let _lock = lock_file(&path).await;
        let bytes = tokio::fs::read(&path).await.map_err(|error| io_error("read", name, &error))?;
        let before = String::from_utf8(bytes).map_err(|_| format!("{name} is not a UTF-8 text file"))?;
        let after = apply(&before, &edits).map_err(|problem| format!("{name} was not changed: {problem}"))?;
        let details = describe(name, &before, &after);
        if context.signal.is_cancelled() {
            return Err("Operation aborted".into());
        }
        tokio::fs::write(&path, after).await.map_err(|error| io_error("write", name, &error))?;
        let count = edits.len();
        let text = format!("Made {count} replacement{} in {name}", if count == 1 { "" } else { "s" });
        Ok(ToolOutput { details: Some(details), ..ToolOutput::text(text) })
    }
}

/// How forgiving a search is.
#[derive(Clone, Copy, PartialEq)]
enum Fold {
    /// Only line endings may differ.
    LineEndings,
    /// Typographic quotes, dashes and spaces count as their plain forms, and spaces at the end of
    /// a line are ignored. Models often "correct" these when they repeat a text.
    Typography,
}

/// Simplified text that remembers where each byte came from.
struct Folded {
    text: String,
    /// Start and end in the original of the character that each byte belongs to.
    origin: Vec<(usize, usize)>,
}

impl Folded {
    fn new(original: &str, fold: Fold) -> Self {
        let mut folded = Self { text: String::with_capacity(original.len()), origin: Vec::new() };
        let mut chars = original.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            let mut end = start + c.len_utf8();
            let mut c = c;
            if c == '\r' && chars.peek().is_some_and(|(_, next)| *next == '\n') {
                chars.next();
                end += 1;
                c = '\n';
            }
            if fold == Fold::Typography {
                c = plain(c);
                if c == '\n' {
                    folded.trim_line();
                }
            }
            folded.text.push(c);
            folded.origin.resize(folded.text.len(), (start, end));
        }
        if fold == Fold::Typography {
            folded.trim_line();
        }
        folded
    }

    fn trim_line(&mut self) {
        let length = self.text.trim_end_matches([' ', '\t']).len();
        self.text.truncate(length);
        self.origin.truncate(length);
    }

    /// Ranges in the original where `needle` occurs.
    fn find(&self, needle: &str) -> Vec<(usize, usize)> {
        let found = self.text.match_indices(needle);
        found.map(|(start, _)| (self.origin[start].0, self.origin[start + needle.len() - 1].1)).collect()
    }
}

fn plain(c: char) -> char {
    match c {
        '\u{2018}'..='\u{201b}' => '\'',
        '\u{201c}'..='\u{201f}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{a0}' | '\u{2002}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => ' ',
        other => other,
    }
}

/// Everything outside the replaced ranges keeps its exact bytes, line endings included.
fn apply(original: &str, edits: &[(&str, &str)]) -> Result<String, String> {
    if edits.is_empty() {
        return Err("edits is empty".into());
    }
    let label =
        |index: usize| if edits.len() == 1 { "oldText".into() } else { format!("edits[{index}].oldText") };
    let exact = Folded::new(original, Fold::LineEndings);
    let mut forgiving = None;
    let mut replacements = Vec::new();
    for (index, (old, new)) in edits.iter().enumerate() {
        let needle = Folded::new(old, Fold::LineEndings).text;
        if needle.is_empty() {
            return Err(format!("{} is empty", label(index)));
        }
        let mut found = exact.find(&needle);
        if found.is_empty() {
            let needle = Folded::new(old, Fold::Typography).text;
            if !needle.trim().is_empty() {
                let folded = forgiving.get_or_insert_with(|| Folded::new(original, Fold::Typography));
                found = folded.find(&needle);
            }
        }
        match found.as_slice() {
            [(start, end)] => replacements.push((*start, *end, *new, index)),
            [] => {
                return Err(format!(
                    "{} was not found. It has to match the file exactly, including spaces and line breaks. Read the file again if it may have changed.",
                    label(index)
                ));
            }
            many => {
                return Err(format!(
                    "{} occurs {} times. Add surrounding lines to make it unique.",
                    label(index),
                    many.len()
                ));
            }
        }
    }
    replacements.sort_by_key(|(start, ..)| *start);
    if let Some(pair) = replacements.windows(2).find(|pair| pair[0].1 > pair[1].0) {
        return Err(format!("edits[{}] and edits[{}] overlap. Merge them into one.", pair[0].3, pair[1].3));
    }
    let mut result = String::with_capacity(original.len());
    let mut position = 0;
    for (start, end, new, _) in replacements {
        result.push_str(&original[position..start]);
        let new = new.replace("\r\n", "\n");
        result.push_str(&if uses_crlf(original, start) { new.replace('\n', "\r\n") } else { new });
        position = end;
    }
    result.push_str(&original[position..]);
    if result == original {
        return Err("the new text is the same as the old text".into());
    }
    Ok(result)
}

/// Line ending of the line at `position`, or of the line before it for the last one.
fn uses_crlf(text: &str, position: usize) -> bool {
    let line_end = text[position..].find('\n').map(|index| position + index).or_else(|| text.rfind('\n'));
    line_end.is_some_and(|index| text[..index].ends_with('\r'))
}

/// Diff data for the UI, in the shape pi stores in its sessions.
fn describe(name: &str, before: &str, after: &str) -> Value {
    let (before, after) = (before.replace("\r\n", "\n"), after.replace("\r\n", "\n"));
    let diff = TextDiff::from_lines(&before, &after);
    let patch = diff.unified_diff().context_radius(CONTEXT).header(name, name).to_string();
    let width = before.lines().count().max(after.lines().count()).to_string().len();
    let mut lines = Vec::new();
    let mut first_changed = None;
    for (index, group) in diff.grouped_ops(CONTEXT).iter().enumerate() {
        if index > 0 {
            lines.push(format!(" {:width$} ...", ""));
        }
        for change in group.iter().flat_map(|operation| diff.iter_changes(operation)) {
            let (sign, number) = match change.tag() {
                ChangeTag::Equal => (' ', change.old_index()),
                ChangeTag::Delete => ('-', change.old_index()),
                ChangeTag::Insert => ('+', change.new_index()),
            };
            if change.tag() != ChangeTag::Equal {
                first_changed.get_or_insert(change.new_index().or(change.old_index()).unwrap_or(0) + 1);
            }
            let number = number.map_or(0, |number| number + 1);
            lines.push(format!("{sign}{number:width$} {}", change.value().trim_end_matches('\n')));
        }
    }
    json!({"diff": lines.join("\n"), "patch": patch, "firstChangedLine": first_changed})
}

#[cfg(test)]
mod tests {
    use super::super::testing::call;
    use super::*;

    #[test]
    fn replaces_several_places_at_once() {
        assert_eq!(apply("one two three", &[("three", "3"), ("one", "1")]).unwrap(), "1 two 3");
    }

    #[test]
    fn keeps_line_endings() {
        let file = "a\r\nb\r\nc\r\n";
        assert_eq!(apply(file, &[("a\nb", "x\ny\nz")]).unwrap(), "x\r\ny\r\nz\r\nc\r\n");
        let mixed = "a\nb\r\nc\n";
        assert_eq!(apply(mixed, &[("a", "x\ny")]).unwrap(), "x\ny\nb\r\nc\n");
        assert_eq!(apply(mixed, &[("b", "x\ny")]).unwrap(), "a\nx\r\ny\r\nc\n");
    }

    #[test]
    fn forgives_typography_but_leaves_the_rest_alone() {
        let file = "say “hi”  \nkeep – this  \n";
        assert_eq!(apply(file, &[("say \"hi\"\n", "bye\n")]).unwrap(), "bye\nkeep – this  \n");
        assert_eq!(apply("a – b", &[("a - b", "c")]).unwrap(), "c");
    }

    #[test]
    fn refuses_unclear_edits() {
        let problem = |edits: &[(&str, &str)]| apply("x y x z", edits).unwrap_err();
        assert!(problem(&[("x", "1")]).contains("occurs 2 times"));
        assert!(problem(&[("nope", "1")]).contains("not found"));
        assert!(problem(&[("y", "1"), ("", "2")]).contains("edits[1].oldText is empty"));
        assert!(problem(&[("x y", "1"), ("y x", "2")]).contains("overlap"));
        assert!(problem(&[("y", "y")]).contains("same as the old"));
    }

    #[test]
    fn describes_the_change() {
        let before: String = (1..=30).map(|line| format!("{line}\n")).collect();
        let after = before.replace("\n10\n", "\nten\n").replace("\n25\n", "\n");
        let details = describe("f", &before, &after);
        let diff = details["diff"].as_str().unwrap();
        assert!(diff.contains("-10 10\n+10 ten\n 11 11"), "{diff}");
        assert!(diff.contains("\n    ...\n"), "{diff}");
        assert_eq!(details["firstChangedLine"], 10);
        assert!(details["patch"].as_str().unwrap().starts_with("--- f\n+++ f\n@@"));
    }

    #[tokio::test]
    async fn accepts_the_shapes_models_get_wrong() {
        let temp = tempfile::tempdir().unwrap();
        let tool = Edit::new(temp.path());
        let file = temp.path().join("f");
        for arguments in [
            json!({"path": "f", "edits": "[{\"oldText\": \"a\", \"newText\": \"b\"}]"}),
            json!({"path": "f", "edits": {"oldText": "a", "newText": "b"}}),
            json!({"path": "f", "oldText": "a", "newText": "b"}),
        ] {
            std::fs::write(&file, "a").unwrap();
            call(&tool, arguments).await.unwrap();
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "b");
        }
    }

    #[tokio::test]
    async fn parallel_edits_of_one_file_all_survive() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("f");
        let names: Vec<String> = (10..40).map(|number| format!("<{number}>")).collect();
        std::fs::write(&file, names.join("\n")).unwrap();
        let tool = Edit::new(temp.path());
        let edit = |name: &String| json!({"path": "f", "edits": [{"oldText": name, "newText": "done"}]});
        futures::future::join_all(names.iter().map(|name| call(&tool, edit(name)))).await;
        assert_eq!(std::fs::read_to_string(&file).unwrap().matches("done").count(), 30);
    }
}
