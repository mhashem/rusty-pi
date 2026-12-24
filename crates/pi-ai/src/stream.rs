//! The provider trait and the plumbing that turns a wire protocol into an event stream.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::mpsc;

use crate::api;
use crate::errors::ProviderError;
use crate::json;
use crate::models::{Model, ThinkingLevel};
use crate::types::*;

/// Anything that can answer a conversation. Failures are reported inside the stream.
pub trait Provider: Send + Sync {
    fn stream(&self, model: &Model, context: Context, options: StreamOptions) -> EventStream;
}

/// Events of one response. Always ends with [`AssistantEvent::Done`] or [`AssistantEvent::Error`].
pub struct EventStream {
    events: mpsc::UnboundedReceiver<AssistantEvent>,
}

impl EventStream {
    /// A response that failed before anything was sent.
    pub fn failed(model: &Model, error: impl Into<String>) -> Self {
        let error = ProviderError::other(error);
        run(Arc::new(model.clone()), ThinkingLevel::Off, |writer| async move { (writer, Err(error)) })
    }

    pub async fn next(&mut self) -> Option<AssistantEvent> {
        self.events.recv().await
    }

    /// Skips to the end and returns the finished message.
    pub async fn message(mut self) -> AssistantMessage {
        while let Some(event) = self.next().await {
            if let AssistantEvent::Done { message } | AssistantEvent::Error { message } = event {
                return message;
            }
        }
        AssistantMessage {
            stop_reason: StopReason::Error,
            error_message: Some("The response stream ended without a result".into()),
            timestamp: now_ms(),
            ..Default::default()
        }
    }
}

/// Talks to real providers over HTTP.
#[derive(Default, Clone, Copy)]
pub struct Client;

impl Provider for Client {
    fn stream(&self, model: &Model, context: Context, mut options: StreamOptions) -> EventStream {
        let model = Arc::new(model.clone());
        options.thinking = model.clamp_thinking(options.thinking);
        options.max_tokens = Some(output_limit(&model, &context, options.max_tokens));
        run(model.clone(), options.thinking, move |mut writer| async move {
            let result = match model.api.as_str() {
                "anthropic-messages" => api::anthropic::run(&model, &context, &options, &mut writer).await,
                "openai-completions" => {
                    api::openai_completions::run(&model, &context, &options, &mut writer).await
                }
                "openai-responses" => {
                    api::openai_responses::run(&model, &context, &options, &mut writer).await
                }
                "google-generative-ai" => api::google::run(&model, &context, &options, &mut writer).await,
                other => Err(ProviderError::other(format!("API \"{other}\" is not supported"))),
            };
            (writer, result)
        })
    }
}

/// Fits the output cap into what is left of the context window. Token counts are estimates, so a
/// margin is kept.
fn output_limit(model: &Model, context: &Context, wanted: Option<u64>) -> u64 {
    let wanted = wanted.unwrap_or(model.max_tokens);
    if model.context_window == 0 {
        return wanted.max(1);
    }
    let used = crate::estimate::context_tokens(context);
    let margin = (used / 8).max(4096);
    let room = model.context_window.saturating_sub(used + margin);
    wanted.min(room.max(1024)).max(1)
}

/// Runs `produce` in the background and closes the stream with its outcome.
pub(crate) fn run<F, Fut>(model: Arc<Model>, thinking: ThinkingLevel, produce: F) -> EventStream
where
    F: FnOnce(Writer) -> Fut + Send + 'static,
    Fut: Future<Output = (Writer, Result<(), ProviderError>)> + Send,
{
    let (sender, events) = mpsc::unbounded_channel();
    let writer = Writer {
        sender,
        message: AssistantMessage {
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            thinking_level: Some(thinking),
            timestamp: now_ms(),
            ..Default::default()
        },
        arguments: HashMap::new(),
        open: None,
        started: false,
    };
    let clock = Instant::now();
    tokio::spawn(async move {
        let (mut writer, result) = produce(writer).await;
        writer.finish(result, clock);
    });
    EventStream { events }
}

/// Which kind of block a protocol without explicit block boundaries is writing.
#[derive(Clone, Copy, PartialEq)]
enum OpenBlock {
    Text(usize),
    Thinking(usize),
}

/// Builds the message and emits the matching events. Protocol modules only call these methods, so
/// the two can never disagree.
pub(crate) struct Writer {
    sender: mpsc::UnboundedSender<AssistantEvent>,
    pub message: AssistantMessage,
    /// Argument text per tool call that is still streaming.
    arguments: HashMap<usize, String>,
    open: Option<OpenBlock>,
    started: bool,
}

impl Writer {
    fn emit(&self, event: AssistantEvent) {
        // The receiver may be gone after an abort. The producer notices through the signal.
        let _ = self.sender.send(event);
    }

    pub fn start(&mut self) {
        if !std::mem::replace(&mut self.started, true) {
            self.emit(AssistantEvent::Start);
        }
    }

    fn push(&mut self, block: Content) -> usize {
        self.message.content.push(block);
        self.message.content.len() - 1
    }

    pub fn open_text(&mut self) -> usize {
        let content_index = self.push(Content::text(""));
        self.emit(AssistantEvent::TextStart { content_index });
        content_index
    }

    pub fn open_thinking(&mut self, signature: Option<String>, redacted: bool) -> usize {
        let content_index =
            self.push(Content::Thinking { thinking: String::new(), thinking_signature: signature, redacted });
        self.emit(AssistantEvent::ThinkingStart { content_index });
        content_index
    }

    pub fn open_tool_call(&mut self, id: String, name: String) -> usize {
        let call = ToolCall { id: id.clone(), name: name.clone(), ..Default::default() };
        let content_index = self.push(Content::ToolCall(call));
        self.arguments.insert(content_index, String::new());
        self.emit(AssistantEvent::ToolCallStart { content_index, id, tool_name: name });
        content_index
    }

    /// Appends to a text or thinking block, or to a tool call's arguments.
    pub fn delta(&mut self, content_index: usize, delta: &str) {
        if delta.is_empty() {
            return;
        }
        let owned = delta.to_owned();
        match self.message.content.get_mut(content_index) {
            Some(Content::Text { text, .. }) => {
                text.push_str(delta);
                self.emit(AssistantEvent::TextDelta { content_index, delta: owned });
            }
            Some(Content::Thinking { thinking, .. }) => {
                thinking.push_str(delta);
                self.emit(AssistantEvent::ThinkingDelta { content_index, delta: owned });
            }
            Some(Content::ToolCall(_)) => {
                self.arguments.entry(content_index).or_default().push_str(delta);
                self.emit(AssistantEvent::ToolCallDelta { content_index, delta: owned });
            }
            _ => {}
        }
    }

    pub fn block(&mut self, content_index: usize) -> Option<&mut Content> {
        self.message.content.get_mut(content_index)
    }

    pub fn arguments_text(&self, content_index: usize) -> &str {
        self.arguments.get(&content_index).map_or("", String::as_str)
    }

    pub fn close(&mut self, content_index: usize) {
        let event = match self.message.content.get_mut(content_index) {
            Some(Content::Text { text, .. }) => {
                AssistantEvent::TextEnd { content_index, content: text.clone() }
            }
            Some(Content::Thinking { thinking, .. }) => {
                AssistantEvent::ThinkingEnd { content_index, content: thinking.clone() }
            }
            Some(Content::ToolCall(call)) => {
                let Some(text) = self.arguments.remove(&content_index) else { return };
                match json::parse_arguments(&text) {
                    Ok(arguments) => call.arguments = arguments,
                    Err(error) => call.arguments_error = Some(error),
                }
                AssistantEvent::ToolCallEnd { content_index, tool_call: call.clone() }
            }
            _ => return,
        };
        self.emit(event);
    }

    /// For protocols that only send fragments: continues the open text block or starts one.
    pub fn flow_text(&mut self, delta: &str) -> usize {
        let index = match self.open {
            Some(OpenBlock::Text(index)) => index,
            _ => {
                self.close_flow();
                let index = self.open_text();
                self.open = Some(OpenBlock::Text(index));
                index
            }
        };
        self.delta(index, delta);
        index
    }

    /// Like [`Self::flow_text`], for reasoning.
    pub fn flow_thinking(&mut self, delta: &str) -> usize {
        let index = match self.open {
            Some(OpenBlock::Thinking(index)) => index,
            _ => {
                self.close_flow();
                let index = self.open_thinking(None, false);
                self.open = Some(OpenBlock::Thinking(index));
                index
            }
        };
        self.delta(index, delta);
        index
    }

    pub fn close_flow(&mut self) {
        if let Some(OpenBlock::Text(index) | OpenBlock::Thinking(index)) = self.open.take() {
            self.close(index);
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.message.tool_calls().next().is_some()
    }

    fn finish(&mut self, result: Result<(), ProviderError>, clock: Instant) {
        self.message.duration_ms = Some(clock.elapsed().as_millis() as u64);
        let error = match result {
            Err(error) => Some(error),
            Ok(()) if self.message.stop_reason == StopReason::Pending => {
                Some(ProviderError::other("The stream ended without a stop reason"))
            }
            Ok(()) if self.message.stop_reason == StopReason::Error => {
                let reason = self.message.raw_stop_reason.as_deref().unwrap_or("unknown");
                let text = self.message.error_message.take();
                Some(ProviderError::other(text.unwrap_or_else(|| format!("Provider stopped with: {reason}"))))
            }
            Ok(()) => None,
        };
        let event = if let Some(error) = error {
            self.message.stop_reason = if error.aborted { StopReason::Aborted } else { StopReason::Error };
            self.message.error_message = Some(error.message);
            AssistantEvent::Error { message: self.message.clone() }
        } else {
            AssistantEvent::Done { message: self.message.clone() }
        };
        self.emit(event);
    }
}
