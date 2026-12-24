//! A scripted provider for tests.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::errors::ProviderError;
use crate::models::Model;
use crate::stream::{self, EventStream, Provider};
use crate::types::*;

/// One scripted reply.
#[derive(Debug, Clone)]
pub enum Reply {
    /// Text and tool calls, streamed in small pieces.
    Message(Vec<Content>, StopReason),
    Error(String),
    /// Starts answering and then waits to be aborted.
    Hang,
}

impl Reply {
    pub fn text(text: &str) -> Self {
        Self::Message(vec![Content::text(text)], StopReason::Stop)
    }

    pub fn tool(id: &str, name: &str, arguments: serde_json::Value) -> Self {
        Self::tools(vec![(id, name, arguments)])
    }

    pub fn tools(calls: Vec<(&str, &str, serde_json::Value)>) -> Self {
        let content = calls
            .into_iter()
            .map(|(id, name, arguments)| {
                Content::ToolCall(ToolCall {
                    id: id.into(),
                    name: name.into(),
                    arguments: arguments.as_object().cloned().unwrap_or_default(),
                    ..Default::default()
                })
            })
            .collect();
        Self::Message(content, StopReason::ToolUse)
    }
}

/// Plays back replies in order and records every request it got.
#[derive(Clone, Default)]
pub struct FauxProvider {
    replies: Arc<Mutex<VecDeque<(Reply, u64)>>>,
    requests: Arc<Mutex<Vec<Context>>>,
}

impl FauxProvider {
    pub fn new(replies: impl IntoIterator<Item = Reply>) -> Self {
        let faux = Self::default();
        replies.into_iter().for_each(|reply| faux.push(reply));
        faux
    }

    pub fn push(&self, reply: Reply) {
        self.push_with_usage(reply, 100);
    }

    /// `input` is the number of input tokens the reply will report.
    pub fn push_with_usage(&self, reply: Reply, input: u64) {
        self.replies.lock().unwrap().push_back((reply, input));
    }

    pub fn requests(&self) -> Vec<Context> {
        self.requests.lock().unwrap().clone()
    }

    pub fn model() -> Model {
        Model {
            id: "faux".into(),
            name: "Faux".into(),
            api: "faux".into(),
            provider: "faux".into(),
            input: vec!["text".into(), "image".into()],
            context_window: 100_000,
            max_tokens: 8_000,
            ..Default::default()
        }
    }
}

impl Provider for FauxProvider {
    fn stream(&self, model: &Model, context: Context, options: StreamOptions) -> EventStream {
        self.requests.lock().unwrap().push(context);
        let reply = self.replies.lock().unwrap().pop_front();
        stream::run(Arc::new(model.clone()), options.thinking, move |mut writer| async move {
            writer.start();
            let result = match reply {
                None => Err(ProviderError::other("The script has no more replies")),
                Some((Reply::Error(text), _)) => Err(ProviderError::other(text)),
                Some((Reply::Hang, _)) => {
                    writer.flow_text("partial");
                    options.signal.cancelled().await;
                    Err(ProviderError::aborted())
                }
                Some((Reply::Message(content, stop), input)) => {
                    for block in content {
                        play(&mut writer, block).await;
                    }
                    writer.message.usage =
                        Usage { input, output: 10, total_tokens: input + 10, ..Default::default() };
                    writer.message.stop_reason = stop;
                    Ok(())
                }
            };
            (writer, result)
        })
    }
}

async fn play(writer: &mut stream::Writer, block: Content) {
    let (index, text) = match block {
        Content::Text { text, .. } => (writer.open_text(), text),
        Content::Thinking { thinking, .. } => (writer.open_thinking(None, false), thinking),
        Content::ToolCall(call) => {
            let arguments = serde_json::to_string(&call.arguments).unwrap_or_default();
            (writer.open_tool_call(call.id, call.name), arguments)
        }
        Content::Image { .. } => return,
    };
    for piece in text.chars().collect::<Vec<_>>().chunks(4) {
        writer.delta(index, &piece.iter().collect::<String>());
        tokio::task::yield_now().await;
    }
    writer.close(index);
}
