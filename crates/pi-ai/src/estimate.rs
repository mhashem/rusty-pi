//! Rough token counts for when no provider usage is available.

use crate::types::{Content, Context, Message};

const CHARS_PER_TOKEN: usize = 4;
/// What an image is assumed to cost, in characters.
const IMAGE_CHARS: usize = 4800;

pub fn text_tokens(text: &str) -> u64 {
    text.len().div_ceil(CHARS_PER_TOKEN) as u64
}

pub fn content_tokens(content: &[Content]) -> u64 {
    let chars: usize = content
        .iter()
        .map(|block| match block {
            Content::Text { text, .. } => text.len(),
            Content::Thinking { thinking, .. } => thinking.len(),
            Content::Image { .. } => IMAGE_CHARS,
            Content::ToolCall(call) => {
                call.name.len() + serde_json::to_string(&call.arguments).map_or(0, |json| json.len())
            }
        })
        .sum();
    chars.div_ceil(CHARS_PER_TOKEN) as u64
}

/// Uses the last reported usage and estimates only what came after it.
pub fn context_tokens(context: &Context) -> u64 {
    let mut trailing = 0;
    for message in context.messages.iter().rev() {
        trailing += match message {
            Message::Assistant(message) if !message.failed() && message.usage.context_tokens() > 0 => {
                return message.usage.context_tokens() + trailing;
            }
            Message::Assistant(message) => content_tokens(&message.content),
            Message::User(message) => content_tokens(&message.content),
            Message::ToolResult(message) => content_tokens(&message.content),
        };
    }
    let tools = serde_json::to_string(&context.tools).unwrap_or_default();
    trailing + text_tokens(&context.system_prompt) + text_tokens(&tools)
}
