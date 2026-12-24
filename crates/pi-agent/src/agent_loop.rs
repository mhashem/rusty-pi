//! The loop itself.

use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use pi_ai::{
    AssistantEvent, AssistantMessage, CancellationToken, Context, Model, Provider, StopReason, StreamOptions,
    ThinkingLevel, ToolCall, ToolResultMessage, now_ms, validate,
};
use serde::Serialize;
use serde_json::Value;

use crate::message::{AgentMessage, to_llm};
use crate::tool::{ExecutionMode, Tool, ToolContext, ToolOutput};

/// Everything that happens during a run, in order. Serializes to pi's JSON event format.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum AgentEvent {
    AgentStart,
    AgentEnd {
        messages: Vec<AgentMessage>,
        /// Set by applications that retry on their own: whether another run follows.
        #[serde(skip_serializing_if = "Option::is_none")]
        will_retry: Option<bool>,
    },
    /// A turn is one response plus the tools it called.
    TurnStart,
    TurnEnd {
        message: AgentMessage,
        tool_results: Vec<AgentMessage>,
    },
    MessageStart {
        message: AgentMessage,
    },
    MessageUpdate {
        assistant_message_event: AssistantEvent,
    },
    MessageEnd {
        message: AgentMessage,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: Value,
    },
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: Value,
        partial_result: ToolOutput,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: ToolOutput,
        is_error: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
}

/// Changes to apply before the next request of a run.
#[derive(Default)]
pub struct NextTurn {
    /// Replaces the conversation, for example after compaction.
    pub messages: Option<Vec<AgentMessage>>,
    pub model: Option<Model>,
    pub thinking: Option<ThinkingLevel>,
}

/// Where the application plugs into the loop. Every method has a neutral default.
#[async_trait]
pub trait Hooks: Send + Sync {
    /// Messages to insert before the next request, typed while the agent was working.
    async fn steering(&self) -> Vec<AgentMessage> {
        Vec::new()
    }

    /// Messages to continue with once the agent would stop.
    async fn follow_up(&self) -> Vec<AgentMessage> {
        Vec::new()
    }

    /// Runs between turns.
    async fn next_turn(&self, _messages: &[AgentMessage], _signal: &CancellationToken) -> NextTurn {
        NextTurn::default()
    }

    /// Returning a reason blocks the call. The model gets the reason as an error.
    async fn before_tool(&self, _call: &ToolCall) -> Option<String> {
        None
    }

    async fn after_tool(&self, _call: &ToolCall, output: ToolOutput) -> ToolOutput {
        output
    }
}

pub struct NoHooks;
impl Hooks for NoHooks {}

pub struct LoopConfig {
    pub provider: Arc<dyn Provider>,
    pub model: Model,
    pub system_prompt: String,
    pub tools: Vec<Arc<dyn Tool>>,
    pub hooks: Arc<dyn Hooks>,
    /// `signal` and `thinking` in here apply to the whole run.
    pub options: StreamOptions,
}

/// Runs until the model stops asking for tools and no queued messages are left. `history` must
/// not include `prompts`. Without prompts it continues from the history, which must then end with
/// something a model can answer.
///
/// Returns only the messages this run added. Failures end up in the last message.
pub async fn run_loop(
    prompts: Vec<AgentMessage>,
    history: Vec<AgentMessage>,
    mut config: LoopConfig,
    emit: &(dyn Fn(AgentEvent) + Send + Sync),
) -> Vec<AgentMessage> {
    let signal = config.options.signal.clone();
    let mut run = Run { messages: history, added: Vec::new(), emit };
    emit(AgentEvent::AgentStart);
    let mut pending = prompts;
    pending.extend(config.hooks.steering().await);
    let mut first_turn = true;

    'follow_ups: loop {
        loop {
            if !std::mem::take(&mut first_turn) {
                let update = config.hooks.next_turn(&run.messages, &signal).await;
                if let Some(messages) = update.messages {
                    run.messages = messages;
                }
                config.model = update.model.unwrap_or(config.model);
                config.options.thinking = update.thinking.unwrap_or(config.options.thinking);
                // Preparing can take a while. Pick up what was typed meanwhile, unless this turn
                // already has a message: the queue hands them out one per turn.
                if pending.is_empty() {
                    pending = config.hooks.steering().await;
                }
            }
            emit(AgentEvent::TurnStart);
            for message in pending.drain(..) {
                run.add(message);
            }

            let response = stream_response(&run.messages, &config, emit).await;
            run.push(AgentMessage::Assistant(response.clone()));
            if response.failed() {
                emit(AgentEvent::TurnEnd {
                    message: AgentMessage::Assistant(response),
                    tool_results: Vec::new(),
                });
                break 'follow_ups;
            }

            let results = run_tools(&response, &config, emit).await;
            for result in &results {
                run.add(AgentMessage::ToolResult(result.clone()));
            }
            let called_tools = !results.is_empty();
            let tool_results = results.into_iter().map(AgentMessage::ToolResult).collect();
            emit(AgentEvent::TurnEnd { message: AgentMessage::Assistant(response), tool_results });

            pending = config.hooks.steering().await;
            if !called_tools && pending.is_empty() {
                break;
            }
        }
        pending = config.hooks.follow_up().await;
        if pending.is_empty() {
            break;
        }
    }
    emit(AgentEvent::AgentEnd { messages: run.added.clone(), will_retry: None });
    run.added
}

struct Run<'a> {
    messages: Vec<AgentMessage>,
    added: Vec<AgentMessage>,
    emit: &'a (dyn Fn(AgentEvent) + Send + Sync),
}

impl Run<'_> {
    fn push(&mut self, message: AgentMessage) {
        self.messages.push(message.clone());
        self.added.push(message);
    }

    fn add(&mut self, message: AgentMessage) {
        (self.emit)(AgentEvent::MessageStart { message: message.clone() });
        (self.emit)(AgentEvent::MessageEnd { message: message.clone() });
        self.push(message);
    }
}

async fn stream_response(
    messages: &[AgentMessage],
    config: &LoopConfig,
    emit: &(dyn Fn(AgentEvent) + Send + Sync),
) -> AssistantMessage {
    let context = Context {
        system_prompt: config.system_prompt.clone(),
        messages: to_llm(messages),
        tools: config.tools.iter().map(|tool| tool.definition().clone()).collect(),
    };
    let mut stream = config.provider.stream(&config.model, context, config.options.clone());
    let mut started = false;
    let empty = || AssistantMessage {
        api: config.model.api.clone(),
        provider: config.model.provider.clone(),
        model: config.model.id.clone(),
        thinking_level: Some(config.options.thinking),
        timestamp: now_ms(),
        ..Default::default()
    };
    let message = loop {
        match stream.next().await {
            Some(AssistantEvent::Start) => {
                started = true;
                emit(AgentEvent::MessageStart { message: AgentMessage::Assistant(empty()) });
            }
            Some(AssistantEvent::Done { message } | AssistantEvent::Error { message }) => break message,
            Some(event) => emit(AgentEvent::MessageUpdate { assistant_message_event: event }),
            None => {
                break AssistantMessage {
                    stop_reason: StopReason::Error,
                    error_message: Some("The response stream ended without a result".into()),
                    ..empty()
                };
            }
        }
    };
    if !started {
        emit(AgentEvent::MessageStart { message: AgentMessage::Assistant(message.clone()) });
    }
    emit(AgentEvent::MessageEnd { message: AgentMessage::Assistant(message.clone()) });
    message
}

/// Runs a response's tool calls. Results come back in the order of the calls, whichever finished
/// first.
async fn run_tools(
    response: &AssistantMessage,
    config: &LoopConfig,
    emit: &(dyn Fn(AgentEvent) + Send + Sync),
) -> Vec<ToolResultMessage> {
    let find = |name: &str| config.tools.iter().find(|tool| tool.definition().name == name);
    let truncated = response.stop_reason == StopReason::Length;
    let run_one = |call: &ToolCall| {
        let call = call.clone();
        async move {
            emit(AgentEvent::ToolExecutionStart {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                args: Value::Object(call.arguments.clone()),
            });
            let (output, duration_ms) = if truncated {
                // The arguments may parse and still be missing their end.
                let text = "This call was not run: the response hit its output limit, so the arguments may be cut off. Call the tool again with complete arguments.";
                (ToolOutput::error(text), None)
            } else {
                run_tool(&call, find(&call.name), config, emit).await
            };
            finish_tool(&call, output, duration_ms, emit)
        }
    };
    let calls: Vec<&ToolCall> = response.tool_calls().collect();
    let in_order = calls
        .iter()
        .filter_map(|call| find(&call.name))
        .any(|tool| tool.execution_mode() == ExecutionMode::Sequential);
    if in_order {
        let mut results = Vec::new();
        for call in calls {
            results.push(run_one(call).await);
        }
        results
    } else {
        futures::future::join_all(calls.into_iter().map(run_one)).await
    }
}

async fn run_tool(
    call: &ToolCall,
    tool: Option<&Arc<dyn Tool>>,
    config: &LoopConfig,
    emit: &(dyn Fn(AgentEvent) + Send + Sync),
) -> (ToolOutput, Option<u64>) {
    let signal = config.options.signal.clone();
    if signal.is_cancelled() {
        return (ToolOutput::error("Operation aborted"), None);
    }
    let Some(tool) = tool else {
        return (ToolOutput::error(format!("There is no tool named {}", call.name)), None);
    };
    let mut prepared = call.clone();
    prepared.arguments = tool.prepare(prepared.arguments);
    prepared.arguments = match validate::validate_arguments(tool.definition(), &prepared) {
        Ok(arguments) => arguments,
        Err(error) => return (ToolOutput::error(error), None),
    };
    if let Some(reason) = config.hooks.before_tool(&prepared).await {
        return (ToolOutput::error(reason), None);
    }
    let update = |partial_result: ToolOutput| {
        emit(AgentEvent::ToolExecutionUpdate {
            tool_call_id: call.id.clone(),
            tool_name: call.name.clone(),
            args: Value::Object(call.arguments.clone()),
            partial_result,
        });
    };
    let clock = Instant::now();
    let context = ToolContext { call_id: &call.id, signal, update: &update };
    let output = tool.execute(prepared.arguments.clone(), context).await.unwrap_or_else(ToolOutput::error);
    let duration = clock.elapsed().as_millis() as u64;
    (config.hooks.after_tool(&prepared, output).await, Some(duration))
}

fn finish_tool(
    call: &ToolCall,
    output: ToolOutput,
    duration_ms: Option<u64>,
    emit: &(dyn Fn(AgentEvent) + Send + Sync),
) -> ToolResultMessage {
    let message = ToolResultMessage {
        tool_call_id: call.id.clone(),
        tool_name: call.name.clone(),
        content: output.content.clone(),
        details: output.details.clone(),
        is_error: output.is_error,
        timestamp: now_ms(),
        duration_ms,
    };
    emit(AgentEvent::ToolExecutionEnd {
        tool_call_id: call.id.clone(),
        tool_name: call.name.clone(),
        is_error: output.is_error,
        result: output,
        duration_ms,
    });
    message
}
