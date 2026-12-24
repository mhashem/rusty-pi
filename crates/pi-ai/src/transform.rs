//! Makes a conversation acceptable to a model that may not have produced it.

use std::collections::{HashMap, HashSet};

use crate::models::Model;
use crate::types::{AssistantMessage, Content, Message, ToolCall, ToolResultMessage, now_ms};

const USER_IMAGE_NOTE: &str = "(image omitted: this model cannot read images)";
const TOOL_IMAGE_NOTE: &str = "(tool image omitted: this model cannot read images)";

/// Prepares history for `model`:
/// - images become a note when the model cannot read them;
/// - reasoning and signatures from other models are dropped, since only their author accepts them;
/// - failed responses are dropped;
/// - tool call ids are rewritten with `normalize_id` when they come from another model;
/// - every tool call gets a result, because providers reject a history with open calls.
pub(crate) fn prepare_messages(
    messages: &[Message],
    model: &Model,
    normalize_id: impl Fn(&str) -> String,
) -> Vec<Message> {
    let mut renamed: HashMap<String, String> = HashMap::new();
    let mut prepared = Vec::with_capacity(messages.len());
    let mut open: Vec<ToolCall> = Vec::new();
    let mut answered: HashSet<String> = HashSet::new();

    for message in messages {
        match message {
            Message::User(user) => {
                close_open_calls(&mut prepared, &mut open, &mut answered);
                let mut user = user.clone();
                if !model.accepts_images() {
                    replace_images(&mut user.content, USER_IMAGE_NOTE);
                }
                prepared.push(Message::User(user));
            }
            Message::Assistant(assistant) => {
                close_open_calls(&mut prepared, &mut open, &mut answered);
                if assistant.failed() {
                    continue;
                }
                let assistant = adapt_assistant(assistant, model, &normalize_id, &mut renamed);
                open = assistant.tool_calls().cloned().collect();
                prepared.push(Message::Assistant(assistant));
            }
            Message::ToolResult(result) => {
                let mut result = result.clone();
                if let Some(id) = renamed.get(&result.tool_call_id) {
                    result.tool_call_id = id.clone();
                }
                // A result whose call was dropped or already answered would be rejected.
                if !open.iter().any(|call| call.id == result.tool_call_id)
                    || !answered.insert(result.tool_call_id.clone())
                {
                    continue;
                }
                if !model.accepts_images() {
                    replace_images(&mut result.content, TOOL_IMAGE_NOTE);
                }
                prepared.push(Message::ToolResult(result));
            }
        }
    }
    close_open_calls(&mut prepared, &mut open, &mut answered);
    prepared
}

fn close_open_calls(prepared: &mut Vec<Message>, open: &mut Vec<ToolCall>, answered: &mut HashSet<String>) {
    for call in open.drain(..).filter(|call| !answered.contains(&call.id)) {
        prepared.push(Message::ToolResult(ToolResultMessage {
            tool_call_id: call.id,
            tool_name: call.name,
            content: vec![Content::text("No result: the tool call was interrupted")],
            is_error: true,
            timestamp: now_ms(),
            ..Default::default()
        }));
    }
    answered.clear();
}

fn adapt_assistant(
    source: &AssistantMessage,
    model: &Model,
    normalize_id: &impl Fn(&str) -> String,
    renamed: &mut HashMap<String, String>,
) -> AssistantMessage {
    let same_model = source.provider == model.provider && source.api == model.api && source.model == model.id;
    let content = source
        .content
        .iter()
        .filter_map(|block| match block {
            Content::Thinking { .. } if !same_model => None,
            Content::Thinking { thinking, thinking_signature, redacted } => {
                let replayable = *redacted || thinking_signature.is_some() || !thinking.trim().is_empty();
                replayable.then(|| block.clone())
            }
            Content::Text { text, .. } if !same_model => Some(Content::text(text.clone())),
            Content::ToolCall(call) if !same_model => {
                let id = normalize_id(&call.id);
                if id != call.id {
                    renamed.insert(call.id.clone(), id.clone());
                }
                Some(Content::ToolCall(ToolCall { id, thought_signature: None, ..call.clone() }))
            }
            _ => Some(block.clone()),
        })
        .collect();
    AssistantMessage { content, ..source.clone() }
}

fn replace_images(content: &mut Vec<Content>, note: &str) {
    for block in content.iter_mut() {
        if matches!(block, Content::Image { .. }) {
            *block = Content::text(note);
        }
    }
    content.dedup_by(|next, previous| next == previous && next.as_text() == Some(note));
}

/// Keeps ids inside `[A-Za-z0-9_-]` and `max` characters.
pub(crate) fn plain_id(id: &str, max: usize) -> String {
    id.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(max)
        .collect()
}

/// Merges neighbouring tool results into one batch per assistant turn.
pub(crate) fn split_batches(messages: Vec<Message>) -> Vec<Batch> {
    let mut batches: Vec<Batch> = Vec::new();
    for message in messages {
        match (message, batches.last_mut()) {
            (Message::ToolResult(result), Some(Batch::ToolResults(results))) => results.push(result),
            (Message::ToolResult(result), _) => batches.push(Batch::ToolResults(vec![result])),
            (Message::User(user), _) => batches.push(Batch::User(user.content)),
            (Message::Assistant(assistant), _) => batches.push(Batch::Assistant(Box::new(assistant))),
        }
    }
    batches
}

pub(crate) enum Batch {
    User(Vec<Content>),
    Assistant(Box<AssistantMessage>),
    ToolResults(Vec<ToolResultMessage>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{StopReason, UserMessage};

    fn model(id: &str) -> Model {
        Model {
            id: id.into(),
            provider: "p".into(),
            api: "a".into(),
            input: vec!["text".into()],
            ..Default::default()
        }
    }

    fn assistant(model: &str, content: Vec<Content>) -> AssistantMessage {
        AssistantMessage {
            content,
            provider: "p".into(),
            api: "a".into(),
            model: model.into(),
            stop_reason: StopReason::ToolUse,
            ..Default::default()
        }
    }

    fn call(id: &str) -> Content {
        Content::ToolCall(ToolCall { id: id.into(), name: "read".into(), ..Default::default() })
    }

    fn result(id: &str) -> Message {
        Message::ToolResult(ToolResultMessage { tool_call_id: id.into(), ..Default::default() })
    }

    fn thinking() -> Content {
        Content::Thinking { thinking: "hm".into(), thinking_signature: Some("sig".into()), redacted: false }
    }

    #[test]
    fn answers_interrupted_calls_and_renames_foreign_ids() {
        let history = [
            Message::Assistant(assistant("other", vec![thinking(), call("a|b"), call("c|d")])),
            result("a|b"),
            Message::User(UserMessage::text("go on")),
        ];
        let prepared = prepare_messages(&history, &model("m"), |id| plain_id(id, 64));
        let Message::Assistant(first) = &prepared[0] else { panic!() };
        assert_eq!(first.content.len(), 2, "foreign thinking is dropped");
        let ids: Vec<_> = prepared
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult(result) => Some((result.tool_call_id.as_str(), result.is_error)),
                _ => None,
            })
            .collect();
        assert_eq!(ids, [("a_b", false), ("c_d", true)]);
        assert!(matches!(prepared.last(), Some(Message::User(_))));
    }

    #[test]
    fn drops_failed_turns_with_their_results_and_keeps_own_thinking() {
        let mut failed = assistant("m", vec![call("x")]);
        failed.stop_reason = StopReason::Aborted;
        let history =
            [Message::Assistant(failed), result("x"), Message::Assistant(assistant("m", vec![thinking()]))];
        let prepared = prepare_messages(&history, &model("m"), str::to_owned);
        assert_eq!(prepared.len(), 1);
        assert!(matches!(&prepared[0], Message::Assistant(message) if message.content == [thinking()]));
    }

    #[test]
    fn replaces_runs_of_images_with_one_note() {
        let image = Content::Image { data: "x".into(), mime_type: "image/png".into() };
        let user = UserMessage { content: vec![Content::text("see"), image.clone(), image], timestamp: 0 };
        let prepared = prepare_messages(&[Message::User(user)], &model("m"), str::to_owned);
        assert!(matches!(&prepared[0], Message::User(user) if user.content.len() == 2));
    }
}
