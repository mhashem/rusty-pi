//! Making room in a long conversation by replacing its older part with a summary.

use std::collections::BTreeSet;

use anyhow::{Result, bail};
use pi_agent::{AgentMessage, to_llm};
use pi_ai::{
    CacheRetention, CancellationToken, Content, Context, Message, Model, Provider, StopReason, StreamOptions,
    ThinkingLevel, Usage, UserMessage, content_text, estimate,
};
use serde::Serialize;
use serde_json::{Value, json};

use crate::session::{Kind, Session};
use crate::settings::CompactionSettings;

const INSTRUCTIONS: &str = "You write handover notes for a coding agent. You get the transcript of a session between a user and the agent. The agent will lose this transcript and continue with only your notes, so they must hold everything it needs. Do not answer the user, do not continue the work, and do not use tools. Write only the notes.";

const FORMAT: &str = "Write the notes with these headings. Leave out a heading that has nothing under it.

## Task
What the user wants, in their own terms.

## Requirements
Limits, preferences and decisions the user stated.

## Done
What was finished, and in which files.

## Open
What was in progress, what failed and why, and what should happen next, in order.

## Facts
Exact paths, names, commands, error messages and findings that would be costly to look up again.

Be brief, but copy names, paths and error messages exactly.";

const UPDATE: &str = "The transcript continues from earlier notes, given in <earlier_notes>. Merge them: keep what still holds, move finished work to Done, and drop what no longer matters.";

/// Longest part of a tool result that goes into the transcript for the summary.
const RESULT_CHARS: usize = 2000;

/// Tokens in use, by the last reported count plus an estimate for what came after.
pub fn context_tokens(messages: &[AgentMessage], system_prompt: &str) -> u64 {
    let context =
        Context { system_prompt: system_prompt.to_owned(), messages: to_llm(messages), tools: Vec::new() };
    estimate::context_tokens(&context)
}

/// Limits that also work for small models: at most a quarter of the window is held in reserve, and
/// what is kept fits well into the rest.
fn limits(settings: &CompactionSettings, window: u64) -> (u64, u64) {
    let reserve = settings.reserve_tokens.min(window / 4);
    let keep = settings.keep_recent_tokens.min((window - reserve) / 2);
    (reserve, keep)
}

pub fn is_due(tokens: u64, model: &Model, settings: &CompactionSettings) -> bool {
    let (reserve, _) = limits(settings, model.context_window);
    settings.enabled && model.context_window > 0 && tokens > model.context_window - reserve
}

/// What a compaction would do.
pub struct Plan {
    first_kept: String,
    old: Vec<AgentMessage>,
    earlier_notes: Option<String>,
    read: BTreeSet<String>,
    modified: BTreeSet<String>,
}

/// Decides where to cut. `None` when everything is recent enough to stay.
pub fn plan(session: &Session, model: &Model, settings: &CompactionSettings) -> Option<Plan> {
    let (_, keep) = limits(settings, model.context_window);
    let visible = session.visible();
    let mut plan = Plan {
        first_kept: String::new(),
        old: Vec::new(),
        earlier_notes: None,
        read: BTreeSet::new(),
        modified: BTreeSet::new(),
    };
    let mut start = 0;
    if let Some((entry, _)) = visible.first()
        && let Kind::Compaction { summary, .. } = &entry.kind
    {
        start = 1;
        plan.earlier_notes = Some(summary.clone());
        let paths = |name: &str| {
            let list = entry.raw["details"][name].as_array().cloned().unwrap_or_default();
            list.into_iter().filter_map(|path| path.as_str().map(str::to_owned)).collect()
        };
        plan.read = paths("readFiles");
        plan.modified = paths("modifiedFiles");
    }
    let visible: Vec<_> = visible[start..].iter().filter(|(_, messages)| !messages.is_empty()).collect();
    // A result must stay with its call, so the kept part never starts with one.
    let can_start = |index: &usize| !matches!(visible[*index].1.first(), Some(AgentMessage::ToolResult(_)));
    let mut tokens = 0;
    let reached = (0..visible.len()).rev().find(|&index| {
        let sizes = to_llm(&visible[index].1);
        tokens += sizes.iter().map(message_tokens).sum::<u64>();
        tokens >= keep
    })?;
    let cut = (reached..visible.len()).find(can_start).or_else(|| (0..reached).rev().find(can_start))?;
    if cut == 0 {
        return None;
    }
    plan.first_kept.clone_from(&visible[cut].0.id);
    plan.old = visible[..cut].iter().flat_map(|(_, messages)| messages.clone()).collect();
    plan.collect_files();
    Some(plan)
}

fn message_tokens(message: &Message) -> u64 {
    match message {
        Message::User(message) => estimate::content_tokens(&message.content),
        Message::Assistant(message) => estimate::content_tokens(&message.content),
        Message::ToolResult(message) => estimate::content_tokens(&message.content),
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Compacted {
    pub summary: String,
    #[serde(rename = "firstKeptEntryId")]
    pub first_kept: String,
    pub tokens_before: u64,
    pub details: Value,
    pub usage: Usage,
}

impl Plan {
    fn collect_files(&mut self) {
        for message in &self.old {
            let AgentMessage::Assistant(message) = message else { continue };
            for call in message.tool_calls() {
                let Some(path) = call.arguments.get("path").and_then(Value::as_str) else { continue };
                match call.name.as_str() {
                    "read" => self.read.insert(path.to_owned()),
                    "write" | "edit" => self.modified.insert(path.to_owned()),
                    _ => continue,
                };
            }
        }
    }

    /// Asks the model for the summary.
    pub async fn run(
        self,
        provider: &dyn Provider,
        model: &Model,
        thinking: ThinkingLevel,
        focus: Option<&str>,
        signal: &CancellationToken,
        tokens_before: u64,
    ) -> Result<Compacted> {
        let mut request = format!("<transcript>\n{}\n</transcript>\n\n", transcript(&self.old));
        if let Some(notes) = &self.earlier_notes {
            request.push_str(&format!("<earlier_notes>\n{notes}\n</earlier_notes>\n\n{UPDATE}\n\n"));
        }
        request.push_str(FORMAT);
        if let Some(focus) = focus.filter(|focus| !focus.trim().is_empty()) {
            request.push_str(&format!("\n\nThe user asks you to pay special attention to: {}", focus.trim()));
        }
        let context = Context {
            system_prompt: INSTRUCTIONS.into(),
            messages: vec![Message::User(UserMessage::text(request))],
            tools: Vec::new(),
        };
        let options = StreamOptions {
            thinking,
            signal: signal.clone(),
            // This request is never repeated, so caching it would only cost money.
            cache: CacheRetention::None,
            ..Default::default()
        };
        let reply = provider.stream(model, context, options).message().await;
        if let Some(error) = &reply.error_message {
            bail!("{error}");
        }
        let mut summary = content_text(&reply.content).trim().to_owned();
        // A summary that was cut off would silently lose the rest of the conversation.
        if reply.stop_reason != StopReason::Stop || summary.is_empty() {
            bail!("The model did not finish the summary");
        }
        let read: Vec<&String> = self.read.difference(&self.modified).collect();
        for (title, files) in [("Files read", &read), ("Files changed", &self.modified.iter().collect())] {
            if !files.is_empty() {
                let files: String = files.iter().map(|path| format!("\n- {path}")).collect();
                summary.push_str(&format!("\n\n## {title}{files}"));
            }
        }
        Ok(Compacted {
            summary,
            first_kept: self.first_kept,
            tokens_before,
            details: json!({"readFiles": read, "modifiedFiles": self.modified}),
            usage: reply.usage,
        })
    }
}

/// The conversation as plain text, so that the model reads it instead of continuing it.
fn transcript(messages: &[AgentMessage]) -> String {
    let mut parts = Vec::new();
    for message in to_llm(messages) {
        match message {
            Message::User(message) => parts.push(format!("User: {}", content_text(&message.content))),
            Message::Assistant(message) => {
                let text = content_text(&message.content);
                if !text.trim().is_empty() {
                    parts.push(format!("Agent: {text}"));
                }
                for block in &message.content {
                    if let Content::ToolCall(call) = block {
                        let arguments = Value::Object(call.arguments.clone()).to_string();
                        parts.push(format!("Agent calls {} with {}", call.name, shorten(&arguments)));
                    }
                }
            }
            Message::ToolResult(result) => {
                let kind = if result.is_error { "Error" } else { "Result" };
                parts.push(format!(
                    "{kind} of {}: {}",
                    result.tool_name,
                    shorten(&content_text(&result.content))
                ));
            }
        }
    }
    parts.join("\n\n")
}

fn shorten(text: &str) -> String {
    match text.char_indices().nth(RESULT_CHARS) {
        Some((end, _)) => format!("{} [... {} more bytes]", &text[..end], text.len() - end),
        None => text.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::faux::{FauxProvider, Reply};
    use pi_ai::{AssistantMessage, ToolCall, ToolResultMessage};
    use std::path::Path;

    fn model(window: u64) -> Model {
        Model { context_window: window, ..FauxProvider::model() }
    }

    /// `turns` turns of about 1000 tokens: a prompt, a read call and its result.
    fn session(turns: usize) -> Session {
        let mut session = Session::create(Path::new("/"), None);
        for turn in 0..turns {
            let call = ToolCall {
                id: turn.to_string(),
                name: if turn == 0 { "edit" } else { "read" }.into(),
                arguments: json!({"path": format!("f{turn}")}).as_object().unwrap().clone(),
                ..Default::default()
            };
            for message in [
                AgentMessage::User(UserMessage::text(format!("prompt {turn}"))),
                AgentMessage::Assistant(AssistantMessage {
                    content: vec![Content::ToolCall(call)],
                    ..Default::default()
                }),
                AgentMessage::ToolResult(ToolResultMessage {
                    tool_call_id: turn.to_string(),
                    content: vec![Content::text("x".repeat(4000))],
                    ..Default::default()
                }),
            ] {
                session.append_message(&message).unwrap();
            }
        }
        session
    }

    #[test]
    fn is_due_near_the_limit_also_for_small_models() {
        let settings = CompactionSettings::default();
        assert!(!is_due(180_000, &model(200_000), &settings));
        assert!(is_due(190_000, &model(200_000), &settings));
        assert!(!is_due(5000, &model(8000), &settings));
        assert!(is_due(6500, &model(8000), &settings));
        assert!(!is_due(9000, &model(8000), &CompactionSettings { enabled: false, ..settings }));
    }

    #[test]
    fn never_separates_a_result_from_its_call() {
        for keep in [1, 500, 1001, 1500, 3000] {
            let settings = CompactionSettings { keep_recent_tokens: keep, ..Default::default() };
            let session = session(6);
            let plan = plan(&session, &model(100_000), &settings).unwrap();
            let first = session.entry(&plan.first_kept).unwrap().message().unwrap();
            assert!(!matches!(first, AgentMessage::ToolResult(_)), "keep {keep}");
        }
        assert!(plan(&session(3), &model(100_000), &CompactionSettings::default()).is_none());
    }

    #[tokio::test]
    async fn summarizes_and_builds_on_earlier_notes() {
        let settings = CompactionSettings { keep_recent_tokens: 2000, ..Default::default() };
        let faux = FauxProvider::new([Reply::text("first notes"), Reply::text("second notes")]);
        let mut session = session(6);
        let signal = CancellationToken::new();
        let model = model(100_000);
        let run = async |plan: Plan| {
            plan.run(&faux, &model, ThinkingLevel::Off, Some("tests"), &signal, 7).await.unwrap()
        };
        let compacted = run(plan(&session, &model, &settings).unwrap()).await;
        assert!(compacted.summary.starts_with("first notes\n\n## Files read\n- f1"), "{}", compacted.summary);
        assert_eq!(compacted.details["modifiedFiles"], json!(["f0"]));
        session
            .append_compaction(
                &compacted.summary,
                &compacted.first_kept,
                7,
                &compacted.details,
                &compacted.usage,
            )
            .unwrap();
        for _ in 0..3 {
            session.append_message(&AgentMessage::User(UserMessage::text("y".repeat(4000)))).unwrap();
        }
        let compacted = run(plan(&session, &model, &settings).unwrap()).await;
        assert_eq!(compacted.details["modifiedFiles"], json!(["f0"]), "files are carried over");
        let Message::User(request) = &faux.requests()[1].messages[0] else { panic!() };
        let request = content_text(&request.content);
        assert!(
            request.contains("<earlier_notes>\nfirst notes") && !request.contains("prompt 1"),
            "{request:.300}"
        );
    }

    #[tokio::test]
    async fn refuses_a_cut_off_summary() {
        let settings = CompactionSettings { keep_recent_tokens: 1000, ..Default::default() };
        let faux = FauxProvider::new([Reply::Message(vec![Content::text("half")], StopReason::Length)]);
        let plan = plan(&session(4), &model(100_000), &settings).unwrap();
        let result = plan.run(&faux, &model(1), ThinkingLevel::Off, None, &CancellationToken::new(), 0).await;
        assert!(result.unwrap_err().to_string().contains("did not finish"));
    }
}
