//! The conversation as shown on screen.

use std::path::Path;

use pi_agent::{AgentMessage, BashExecution, ToolOutput};
use pi_ai::{
    AssistantEvent, AssistantMessage, Content, JsonObject, StopReason, ToolCall, content_text, json,
};
use pi_tui::{paint, render_markdown, sanitize, truncate, visible_width, wrap};
use serde_json::Value;

use super::theme::Theme;

/// Output lines shown while tool output is folded.
const FOLDED_LINES: usize = 8;

/// What decides how blocks look, besides their content.
#[derive(Clone)]
pub struct Look {
    pub theme: Theme,
    pub show_thinking: bool,
    pub unfold_tools: bool,
    /// Key that unfolds tools, for the hint.
    pub unfold_key: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    User(String),
    Text(String),
    Thinking(String),
    Tool(ToolBlock),
    Shell {
        command: String,
        output: String,
        status: Status,
        hidden: bool,
        note: Option<String>,
    },
    /// Something the program says.
    Note {
        text: String,
        level: Level,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Level {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Status {
    Running,
    Done,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolBlock {
    pub id: String,
    pub name: String,
    pub arguments: JsonObject,
    /// Argument text while the model is still writing it.
    partial: String,
    pub output: Option<ToolOutput>,
    pub status: Status,
}

struct Entry {
    block: Block,
    /// Rendered lines and the width they were made for.
    cache: Option<(usize, Vec<String>)>,
}

#[derive(Default)]
pub struct Transcript {
    entries: Vec<Entry>,
    /// Where the current response's content blocks are, by content index.
    current: Vec<usize>,
}

impl Transcript {
    pub fn push(&mut self, block: Block) -> usize {
        self.entries.push(Entry { block, cache: None });
        self.entries.len() - 1
    }

    pub fn note(&mut self, level: Level, text: impl Into<String>) {
        self.push(Block::Note { text: text.into(), level });
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.current.clear();
    }

    /// Rendered lines have to be made again, for example after a theme change.
    pub fn redraw(&mut self) {
        self.entries.iter_mut().for_each(|entry| entry.cache = None);
    }

    pub fn change(&mut self, index: usize, change: impl FnOnce(&mut Block)) {
        if let Some(entry) = self.entries.get_mut(index) {
            change(&mut entry.block);
            entry.cache = None;
        }
    }

    pub fn change_tool(&mut self, id: &str, change: impl FnOnce(&mut ToolBlock)) {
        let found =
            self.entries.iter().rposition(|entry| matches!(&entry.block, Block::Tool(tool) if tool.id == id));
        if let Some(index) = found {
            self.change(index, |block| {
                if let Block::Tool(tool) = block {
                    change(tool);
                }
            });
        }
    }

    /// Adds messages of a saved conversation.
    pub fn load(&mut self, messages: &[AgentMessage]) {
        for message in messages {
            match message {
                AgentMessage::Assistant(message) => {
                    self.start_response();
                    self.finish_response(message);
                }
                AgentMessage::ToolResult(result) => self.change_tool(&result.tool_call_id, |tool| {
                    tool.status = if result.is_error { Status::Failed } else { Status::Done };
                    tool.output = Some(ToolOutput {
                        content: result.content.clone(),
                        details: result.details.clone(),
                        is_error: result.is_error,
                    });
                }),
                other => self.add_message(other),
            }
        }
    }

    pub fn add_message(&mut self, message: &AgentMessage) {
        match message {
            AgentMessage::User(message) => {
                let images =
                    message.content.iter().filter(|block| matches!(block, Content::Image { .. })).count();
                let mut text = content_text(&message.content);
                if images > 0 {
                    text.push_str(&format!("\n[{images} image{}]", if images == 1 { "" } else { "s" }));
                }
                self.push(Block::User(text));
            }
            AgentMessage::BashExecution(run) => {
                self.push(shell_block(run));
            }
            AgentMessage::CompactionSummary(summary) => {
                let text = format!("Earlier conversation, summarized:\n\n{}", summary.summary);
                self.note(Level::Info, text);
            }
            AgentMessage::BranchSummary(summary) => {
                self.note(Level::Info, format!("Summary of another branch:\n\n{}", summary.summary));
            }
            AgentMessage::Custom(custom) if custom.display => {
                self.note(Level::Info, content_text(&custom.blocks()));
            }
            _ => {}
        }
    }

    pub fn start_response(&mut self) {
        self.current.clear();
    }

    fn open(&mut self, block: Block) {
        let index = self.push(block);
        self.current.push(index);
    }

    pub fn stream(&mut self, event: &AssistantEvent) {
        match event {
            AssistantEvent::TextStart { .. } => self.open(Block::Text(String::new())),
            AssistantEvent::ThinkingStart { .. } => self.open(Block::Thinking(String::new())),
            AssistantEvent::ToolCallStart { id, tool_name, .. } => {
                let call = ToolCall { id: id.clone(), name: tool_name.clone(), ..Default::default() };
                self.open(tool_block(&call));
            }
            AssistantEvent::TextDelta { content_index, delta }
            | AssistantEvent::ThinkingDelta { content_index, delta }
            | AssistantEvent::ToolCallDelta { content_index, delta } => {
                let Some(&index) = self.current.get(*content_index) else { return };
                self.change(index, |block| match block {
                    Block::Text(text) | Block::Thinking(text) => text.push_str(delta),
                    Block::Tool(tool) => tool.partial.push_str(delta),
                    _ => {}
                });
            }
            AssistantEvent::ToolCallEnd { content_index, tool_call } => {
                let Some(&index) = self.current.get(*content_index) else { return };
                self.change(index, |block| *block = tool_block(tool_call));
            }
            _ => {}
        }
    }

    /// Replaces what was streamed with the final message.
    pub fn finish_response(&mut self, message: &AssistantMessage) {
        for (index, content) in message.content.iter().enumerate() {
            let block = match content {
                Content::Text { text, .. } => Block::Text(text.clone()),
                Content::Thinking { redacted: true, .. } => {
                    Block::Thinking("(hidden by the provider)".into())
                }
                Content::Thinking { thinking, .. } => Block::Thinking(thinking.clone()),
                Content::ToolCall(call) => tool_block(call),
                Content::Image { .. } => continue,
            };
            match self.current.get(index) {
                Some(&position) => self.change(position, |shown| *shown = block),
                None => self.open(block),
            }
        }
        if message.failed() {
            // Calls in a failed response are never run.
            for index in self.current.clone() {
                self.change(index, |block| {
                    if let Block::Tool(tool) = block {
                        tool.status = Status::Failed;
                    }
                });
            }
        }
        match message.stop_reason {
            StopReason::Aborted => self.note(Level::Warning, "Stopped"),
            StopReason::Error => {
                self.note(
                    Level::Error,
                    message.error_message.clone().unwrap_or_else(|| "The request failed".into()),
                );
            }
            StopReason::Length => self.note(Level::Warning, "The model reached its output limit"),
            _ => {}
        }
    }

    pub fn render(&mut self, width: usize, look: &Look, cwd: &Path, lines: &mut Vec<String>) {
        for entry in &mut self.entries {
            if entry.cache.as_ref().is_none_or(|(cached, _)| *cached != width) {
                entry.cache = Some((width, render(&entry.block, width, look, cwd)));
            }
            if let Some((_, rendered)) = &entry.cache
                && !rendered.is_empty()
            {
                lines.extend(rendered.iter().cloned());
                lines.push(String::new());
            }
        }
    }
}

fn tool_block(call: &ToolCall) -> Block {
    Block::Tool(ToolBlock {
        id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.arguments.clone(),
        partial: String::new(),
        output: None,
        status: Status::Running,
    })
}

pub fn shell_block(run: &BashExecution) -> Block {
    let failed = run.cancelled || run.exit_code.is_some_and(|code| code != 0);
    let mut notes = Vec::new();
    if run.cancelled {
        notes.push("stopped".to_owned());
    } else if let Some(code) = run.exit_code.filter(|code| *code != 0) {
        notes.push(format!("exit code {code}"));
    }
    notes.extend(run.full_output_path.as_ref().map(|path| format!("full output: {path}")));
    Block::Shell {
        command: run.command.clone(),
        output: run.output.clone(),
        status: if failed { Status::Failed } else { Status::Done },
        hidden: run.exclude_from_context,
        note: (!notes.is_empty()).then(|| notes.join(", ")),
    }
}

fn render(block: &Block, width: usize, look: &Look, cwd: &Path) -> Vec<String> {
    let theme = &look.theme;
    match block {
        Block::User(text) => {
            let inner = width.saturating_sub(2);
            let row = |line: &str| {
                let padding = " ".repeat(inner.saturating_sub(visible_width(line)));
                paint(theme.user, &format!(" {line}{padding} "))
            };
            wrap(&sanitize(text), inner).iter().map(|line| row(line)).collect()
        }
        Block::Text(text) => {
            if text.trim().is_empty() {
                Vec::new()
            } else {
                render_markdown(&sanitize(text), width, &theme.markdown)
            }
        }
        Block::Thinking(text) => {
            if text.trim().is_empty() {
                Vec::new()
            } else if look.show_thinking {
                wrap(&paint(theme.thinking, sanitize(text).trim()), width)
            } else {
                vec![paint(theme.thinking, "Thinking...")]
            }
        }
        Block::Tool(tool) => render_tool(tool, width, look, cwd),
        Block::Shell { command, output, status, hidden, note } => {
            let marker = if *hidden { "!!" } else { "!" };
            let mut lines = wrap(
                &format!(
                    "{} {}",
                    mark(*status, theme),
                    paint("1", &format!("{marker} {}", sanitize(command)))
                ),
                width,
            );
            lines.extend(fold(&sanitize(output), width, look, true));
            lines.extend(note.as_ref().map(|note| paint(theme.dim, &format!("  ({note})"))));
            lines
        }
        Block::Note { text, level } => {
            let style = match level {
                Level::Info => theme.dim,
                Level::Warning => theme.warning,
                Level::Error => theme.error,
            };
            wrap(&paint(style, sanitize(text).trim()), width)
        }
    }
}

fn mark(status: Status, theme: &Theme) -> String {
    match status {
        Status::Running => paint(theme.dim, "○"),
        Status::Done => paint(theme.success, "●"),
        Status::Failed => paint(theme.error, "●"),
    }
}

/// Paths inside the project are shorter without its folder.
fn short_path(path: &str, cwd: &Path) -> String {
    Path::new(path)
        .strip_prefix(cwd)
        .ok()
        .map(|path| path.display().to_string())
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| path.to_owned())
}

fn render_tool(tool: &ToolBlock, width: usize, look: &Look, cwd: &Path) -> Vec<String> {
    let theme = &look.theme;
    let partial;
    let arguments = if tool.arguments.is_empty() && !tool.partial.is_empty() {
        partial = json::parse_partial(&tool.partial);
        &partial
    } else {
        &tool.arguments
    };
    let text = |name: &str| arguments.get(name).and_then(Value::as_str).unwrap_or("");
    let path = short_path(text("path"), cwd);
    let detail = match tool.name.as_str() {
        "bash" => format!("$ {}", text("command")),
        "read" => {
            let from = arguments.get("offset").and_then(Value::as_u64);
            let count = arguments.get("limit").and_then(Value::as_u64);
            match (from, count) {
                (None, None) => path,
                (from, Some(count)) => {
                    format!("{path}:{}-{}", from.unwrap_or(1), from.unwrap_or(1) + count.max(1) - 1)
                }
                (Some(from), None) => format!("{path}:{from}-"),
            }
        }
        "edit" | "write" => path,
        "grep" | "find" => {
            format!("{}{}", text("pattern"), if path.is_empty() { path } else { format!(" in {path}") })
        }
        "ls" => {
            if path.is_empty() {
                ".".into()
            } else {
                path
            }
        }
        _ => Value::Object(arguments.clone()).to_string(),
    };
    let name = if tool.name == "bash" { String::new() } else { format!("{} ", paint("1", &tool.name)) };
    let title = format!("{} {name}{}", mark(tool.status, theme), sanitize(&detail));
    let mut lines = wrap(&title, width);
    // Long scripts would push everything else off the screen.
    if !look.unfold_tools && lines.len() > FOLDED_LINES {
        lines.truncate(FOLDED_LINES);
        lines.push(paint(theme.dim, "  ..."));
    }

    let failed = tool.status == Status::Failed;
    let output =
        tool.output.as_ref().map(|output| sanitize(&content_text(&output.content))).unwrap_or_default();
    match tool.name.as_str() {
        "edit" if !failed => {
            let details = tool.output.as_ref().and_then(|output| output.details.as_ref());
            if let Some(diff) = details.and_then(|details| details["diff"].as_str()) {
                lines.extend(render_diff(diff, width, look));
            }
        }
        "write" if !failed => lines.extend(fold(&sanitize(text("content")), width, look, false)),
        // The content is for the model. How much it was is enough to know.
        "read" if !failed && !look.unfold_tools => {
            if tool.output.is_some() {
                let count = output.lines().count();
                lines.push(paint(theme.dim, &format!("  {count} line{}", if count == 1 { "" } else { "s" })));
            }
        }
        _ => lines.extend(fold(&output, width, look, tool.name == "bash")),
    }
    lines
}

/// Indented output, cut to a few lines unless unfolded. Commands show their end, where the result
/// is.
fn fold(text: &str, width: usize, look: &Look, keep_end: bool) -> Vec<String> {
    let dim = look.theme.dim;
    let text = text.trim_end();
    if text.is_empty() {
        return Vec::new();
    }
    let source: Vec<&str> = text.split('\n').collect();
    let show = |line: &&str| {
        let line = paint(dim, line);
        if look.unfold_tools {
            wrap(&line, width.saturating_sub(2)).into_iter().map(|part| format!("  {part}")).collect()
        } else {
            vec![format!("  {}", truncate(&line, width.saturating_sub(2)))]
        }
    };
    if look.unfold_tools || source.len() <= FOLDED_LINES + 1 {
        return source.iter().flat_map(show).collect();
    }
    let hidden = source.len() - FOLDED_LINES;
    let hint = paint(dim, &format!("  ... {hidden} more lines ({} to show)", look.unfold_key));
    let mut lines = Vec::new();
    if keep_end {
        lines.push(hint);
        lines.extend(source[hidden..].iter().flat_map(show));
    } else {
        lines.extend(source[..FOLDED_LINES].iter().flat_map(show));
        lines.push(hint);
    }
    lines
}

fn render_diff(diff: &str, width: usize, look: &Look) -> Vec<String> {
    let lines: Vec<&str> = diff.lines().collect();
    let limit = if look.unfold_tools { usize::MAX } else { 40 };
    let mut rendered: Vec<String> = lines
        .iter()
        .take(limit)
        .map(|line| {
            let style = match line.chars().next() {
                Some('+') => look.theme.added,
                Some('-') => look.theme.removed,
                _ => look.theme.dim,
            };
            truncate(&format!("  {}", paint(style, &sanitize(line))), width)
        })
        .collect();
    if lines.len() > limit {
        let hidden = lines.len() - limit;
        rendered
            .push(paint(look.theme.dim, &format!("  ... {hidden} more lines ({} to show)", look.unfold_key)));
    }
    rendered
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{ToolResultMessage, UserMessage};
    use pi_tui::strip_ansi;
    use serde_json::json;

    fn show(transcript: &mut Transcript, unfold_tools: bool) -> Vec<String> {
        let look = Look {
            theme: Theme::named(None),
            show_thinking: false,
            unfold_tools,
            unfold_key: "ctrl+o".into(),
        };
        transcript.redraw();
        let mut lines = Vec::new();
        transcript.render(40, &look, Path::new("/w"), &mut lines);
        assert!(lines.iter().all(|line| visible_width(line) <= 40), "{lines:#?}");
        lines.iter().map(|line| strip_ansi(line).trim_end().to_owned()).collect()
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            id: "1".into(),
            name: name.into(),
            arguments: arguments.as_object().unwrap().clone(),
            ..Default::default()
        }
    }

    #[test]
    fn streaming_ends_up_like_loading() {
        let message = AssistantMessage {
            content: vec![
                Content::Thinking { thinking: "hm".into(), thinking_signature: None, redacted: false },
                Content::text("Let me **look**."),
                Content::ToolCall(call("bash", json!({"command": "ls"}))),
            ],
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        };
        let mut streamed = Transcript::default();
        streamed.start_response();
        for event in [
            AssistantEvent::ThinkingStart { content_index: 0 },
            AssistantEvent::ThinkingDelta { content_index: 0, delta: "hm".into() },
            AssistantEvent::TextStart { content_index: 1 },
            AssistantEvent::TextDelta { content_index: 1, delta: "Let me **lo".into() },
            AssistantEvent::ToolCallStart { content_index: 2, id: "1".into(), tool_name: "bash".into() },
            AssistantEvent::ToolCallDelta { content_index: 2, delta: "{\"command\": \"l".into() },
        ] {
            streamed.stream(&event);
        }
        assert_eq!(show(&mut streamed, false), ["Thinking...", "", "Let me **lo", "", "○ $ l", ""]);
        streamed.finish_response(&message);
        let mut loaded = Transcript::default();
        loaded.load(&[AgentMessage::Assistant(message)]);
        assert_eq!(show(&mut streamed, false), show(&mut loaded, false));
        assert_eq!(show(&mut loaded, false)[2], "Let me look.");
    }

    #[test]
    fn long_output_is_folded_at_the_useful_end() {
        let result = |name: &str, arguments| {
            let output: String = (1..=30).map(|line| format!("line {line}\n")).collect();
            let mut transcript = Transcript::default();
            transcript.load(&[
                AgentMessage::User(UserMessage::text("hi")),
                AgentMessage::Assistant(AssistantMessage {
                    content: vec![Content::ToolCall(call(name, arguments))],
                    ..Default::default()
                }),
                AgentMessage::ToolResult(ToolResultMessage {
                    tool_call_id: "1".into(),
                    content: vec![Content::text(output)],
                    ..Default::default()
                }),
            ]);
            transcript
        };
        let mut bash = result("bash", json!({"command": "seq"}));
        let folded = show(&mut bash, false);
        assert_eq!(folded[2..5], ["● $ seq", "  ... 22 more lines (ctrl+o to show)", "  line 23"]);
        assert_eq!(show(&mut bash, true).len(), 2 + 1 + 30 + 1);
        let mut grep = result("grep", json!({"pattern": "x", "path": "/w/src"}));
        assert_eq!(show(&mut grep, false)[2..4], ["● grep x in src", "  line 1"]);
        let mut read = result("read", json!({"path": "/w/a.rs", "offset": 5, "limit": 10}));
        assert_eq!(show(&mut read, false)[2..4], ["● read a.rs:5-14", "  30 lines"]);
    }

    #[test]
    fn output_cannot_control_the_terminal() {
        let mut transcript = Transcript::default();
        transcript.push(Block::Text("a\x1b[2Jb\x1b]0;title\x07".into()));
        let mut lines = Vec::new();
        let look = Look {
            theme: Theme::named(None),
            show_thinking: true,
            unfold_tools: false,
            unfold_key: String::new(),
        };
        transcript.render(40, &look, Path::new("/"), &mut lines);
        assert_eq!(lines[0], "ab");
    }
}
