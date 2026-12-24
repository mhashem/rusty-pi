//! What a tool is.

use async_trait::async_trait;
use pi_ai::{CancellationToken, Content, JsonObject, ToolDef};
use serde::Serialize;
use serde_json::Value;

/// Whether a tool may run at the same time as others from the same response.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecutionMode {
    #[default]
    Parallel,
    /// One of these makes the whole batch run in order.
    Sequential,
}

/// What a tool returns, and what it reports while running.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolOutput {
    pub content: Vec<Content>,
    /// For the UI. The model never sees this.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(skip)]
    pub is_error: bool,
}

impl ToolOutput {
    pub fn text(text: impl Into<String>) -> Self {
        Self { content: vec![Content::text(text)], ..Default::default() }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self { is_error: true, ..Self::text(text) }
    }
}

/// The surroundings of one call.
pub struct ToolContext<'a> {
    pub call_id: &'a str,
    /// Cancelled when the user aborts. Long-running tools must watch it.
    pub signal: CancellationToken,
    /// Shows a partial result to the user.
    pub update: &'a (dyn Fn(ToolOutput) + Send + Sync),
}

/// Something the model can call. An `Err` is sent to the model as an error result.
#[async_trait]
pub trait Tool: Send + Sync {
    fn definition(&self) -> &ToolDef;

    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Parallel
    }

    /// Repairs arguments that models commonly get wrong, before they are validated.
    fn prepare(&self, arguments: JsonObject) -> JsonObject {
        arguments
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String>;
}
