//! Conversation entries, including the ones only the application knows about.

use pi_ai::{AssistantMessage, Content, Message, ToolResultMessage, UserMessage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Everything that can appear in a conversation. [`to_llm`] turns it into what a model sees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum AgentMessage {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
    BashExecution(BashExecution),
    Custom(CustomMessage),
    BranchSummary(BranchSummary),
    CompactionSummary(CompactionSummary),
    /// The original pi stores prompt changes in the conversation. rusty-pi sends its current
    /// prompt with every request instead, so these are kept in the file and otherwise ignored.
    System(Value),
}

/// A command the user ran with `!`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BashExecution {
    pub command: String,
    pub output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
    #[serde(default)]
    pub timestamp: i64,
    /// Run with `!!`: shown to the user, hidden from the model.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exclude_from_context: bool,
}

/// Written by extensions of the original pi.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomMessage {
    pub custom_type: String,
    /// A string or a list of content blocks.
    #[serde(default)]
    pub content: Value,
    #[serde(default)]
    pub display: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(default)]
    pub timestamp: i64,
}

impl CustomMessage {
    pub fn blocks(&self) -> Vec<Content> {
        match &self.content {
            Value::String(text) => vec![Content::text(text)],
            other => serde_json::from_value(other.clone()).unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummary {
    pub summary: String,
    #[serde(default)]
    pub from_id: Option<String>,
    #[serde(default)]
    pub timestamp: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionSummary {
    pub summary: String,
    #[serde(default)]
    pub tokens_before: u64,
    #[serde(default)]
    pub timestamp: i64,
}

impl BashExecution {
    fn to_prompt(&self) -> String {
        let mut text = format!("The user ran `{}`", self.command);
        match self.exit_code {
            _ if self.cancelled => text.push_str(" and cancelled it"),
            Some(code) if code != 0 => text.push_str(&format!(", which exited with code {code}")),
            _ => {}
        }
        if self.output.is_empty() {
            text.push_str(".\n(no output)");
        } else {
            text.push_str(&format!(". Output:\n```\n{}\n```", self.output));
        }
        if self.truncated {
            text.push_str("\n[Output truncated");
            if let Some(path) = &self.full_output_path {
                text.push_str(&format!(". Full output: {path}"));
            }
            text.push(']');
        }
        text
    }
}

/// What the model sees. Entries it should not see are left out.
pub fn to_llm(messages: &[AgentMessage]) -> Vec<Message> {
    let user = |text: String, timestamp| {
        Some(Message::User(UserMessage { content: vec![Content::text(text)], timestamp }))
    };
    messages
        .iter()
        .filter_map(|message| match message {
            AgentMessage::User(message) => Some(Message::User(message.clone())),
            AgentMessage::Assistant(message) => Some(Message::Assistant(message.clone())),
            AgentMessage::ToolResult(message) => Some(Message::ToolResult(message.clone())),
            AgentMessage::BashExecution(run) if run.exclude_from_context => None,
            AgentMessage::BashExecution(run) => user(run.to_prompt(), run.timestamp),
            AgentMessage::Custom(custom) => {
                Some(Message::User(UserMessage { content: custom.blocks(), timestamp: custom.timestamp }))
            }
            AgentMessage::BranchSummary(branch) => user(
                format!(
                    "This conversation explored another branch before returning here. Summary of that branch:\n\n<summary>\n{}\n</summary>",
                    branch.summary
                ),
                branch.timestamp,
            ),
            AgentMessage::CompactionSummary(compaction) => user(
                format!(
                    "Earlier parts of this conversation were replaced by this summary to save space:\n\n<summary>\n{}\n</summary>",
                    compaction.summary
                ),
                compaction.timestamp,
            ),
            AgentMessage::System(_) => None,
        })
        .collect()
}
