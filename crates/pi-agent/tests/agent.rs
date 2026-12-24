use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use pi_agent::*;
use pi_ai::faux::{FauxProvider, Reply};
use pi_ai::{Content, JsonObject, StopReason, ToolCall, ToolDef, UserMessage, content_text};
use serde_json::json;

/// Echoes `text` after `delay` milliseconds.
struct Echo {
    definition: ToolDef,
    mode: ExecutionMode,
}

impl Echo {
    fn tool(mode: ExecutionMode) -> Arc<dyn Tool> {
        let parameters = json!({"type": "object", "required": ["text"],
            "properties": {"text": {"type": "string"}, "delay": {"type": "number"}}});
        Arc::new(Self {
            definition: ToolDef { name: "echo".into(), description: "Echo".into(), parameters },
            mode,
        })
    }
}

#[async_trait]
impl Tool for Echo {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }
    fn execution_mode(&self) -> ExecutionMode {
        self.mode
    }
    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let delay = arguments.get("delay").and_then(|delay| delay.as_u64()).unwrap_or(0);
        tokio::select! {
            () = context.signal.cancelled() => return Err("Operation aborted".into()),
            () = tokio::time::sleep(Duration::from_millis(delay)) => {}
        }
        (context.update)(ToolOutput::text("..."));
        match arguments["text"].as_str().unwrap() {
            "fail" => Err("echo failed".into()),
            text => Ok(ToolOutput::text(text)),
        }
    }
}

fn user(text: &str) -> AgentMessage {
    AgentMessage::User(UserMessage::text(text))
}

fn agent(replies: impl IntoIterator<Item = Reply>) -> (Agent, FauxProvider, Arc<Mutex<Vec<String>>>) {
    let faux = FauxProvider::new(replies);
    let agent = Agent::new(Arc::new(faux.clone()), FauxProvider::model());
    agent.set_tools(vec![Echo::tool(ExecutionMode::Parallel)]);
    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = log.clone();
    agent.subscribe(move |event| {
        let json = serde_json::to_value(event).unwrap();
        let id = json["toolCallId"].as_str().map(|id| format!(":{id}")).unwrap_or_default();
        sink.lock().unwrap().push(format!("{}{id}", json["type"].as_str().unwrap()));
    });
    (agent, faux, log)
}

/// Role and text of every message, for compact assertions.
fn transcript(messages: &[AgentMessage]) -> Vec<String> {
    messages
        .iter()
        .map(|message| match message {
            AgentMessage::User(message) => format!("user {}", content_text(&message.content)),
            AgentMessage::Assistant(message) => format!("assistant {}", content_text(&message.content)),
            AgentMessage::ToolResult(message) => {
                format!(
                    "{} {}",
                    if message.is_error { "error" } else { "result" },
                    content_text(&message.content)
                )
            }
            other => format!("{other:?}"),
        })
        .collect()
}

#[tokio::test]
async fn runs_tools_until_the_model_stops() {
    let (agent, faux, log) = agent([Reply::tool("1", "echo", json!({"text": "hi"})), Reply::text("done")]);
    agent.prompt(vec![user("go")]).await.unwrap();
    assert_eq!(transcript(&agent.messages()), ["user go", "assistant ", "result hi", "assistant done"]);
    assert_eq!(faux.requests()[1].messages.len(), 3);
    let mut log = log.lock().unwrap().clone();
    log.retain(|event| event != "message_update");
    assert_eq!(
        log,
        [
            "agent_start",
            "turn_start",
            "message_start",
            "message_end",
            "message_start",
            "message_end",
            "tool_execution_start:1",
            "tool_execution_update:1",
            "tool_execution_end:1",
            "message_start",
            "message_end",
            "turn_end",
            "turn_start",
            "message_start",
            "message_end",
            "turn_end",
            "agent_end",
        ]
    );
}

#[tokio::test]
async fn parallel_results_keep_the_order_of_the_calls() {
    let calls = || {
        Reply::tools(vec![
            ("slow", "echo", json!({"text": "slow", "delay": 60})),
            ("fast", "echo", json!({"text": "fast"})),
        ])
    };
    let ends = |log: &Mutex<Vec<String>>| -> Vec<String> {
        log.lock().unwrap().iter().filter(|event| event.starts_with("tool_execution_end")).cloned().collect()
    };
    let (parallel, _, log) = agent([calls(), Reply::text("ok")]);
    parallel.prompt(vec![user("go")]).await.unwrap();
    assert_eq!(ends(&log), ["tool_execution_end:fast", "tool_execution_end:slow"]);
    assert_eq!(transcript(&parallel.messages())[2..4], ["result slow", "result fast"]);

    let (sequential, _, log) = agent([calls(), Reply::text("ok")]);
    sequential.set_tools(vec![Echo::tool(ExecutionMode::Sequential)]);
    sequential.prompt(vec![user("go")]).await.unwrap();
    assert_eq!(ends(&log), ["tool_execution_end:slow", "tool_execution_end:fast"]);
}

#[tokio::test]
async fn tool_problems_go_back_to_the_model() {
    let (agent, ..) = agent([
        Reply::tools(vec![
            ("1", "echo", json!({"text": "fail"})),
            ("2", "echo", json!({})),
            ("3", "nope", json!({})),
        ]),
        Reply::text("ok"),
    ]);
    agent.prompt(vec![user("go")]).await.unwrap();
    let transcript = transcript(&agent.messages());
    assert_eq!(transcript[2], "error echo failed");
    assert!(transcript[3].contains("missing required property \"text\""), "{}", transcript[3]);
    assert!(transcript[4].contains("no tool named nope"));
}

#[tokio::test]
async fn calls_from_a_cut_off_response_do_not_run() {
    let call = ToolCall {
        id: "1".into(),
        name: "echo".into(),
        arguments: json!({"text": "hi"}).as_object().unwrap().clone(),
        ..Default::default()
    };
    let (agent, ..) =
        agent([Reply::Message(vec![Content::ToolCall(call)], StopReason::Length), Reply::text("ok")]);
    agent.prompt(vec![user("go")]).await.unwrap();
    assert!(transcript(&agent.messages())[2].starts_with("error This call was not run"));
}

#[tokio::test]
async fn steering_arrives_between_turns_and_follow_ups_at_the_end() {
    let (agent, ..) = agent([
        Reply::tool("1", "echo", json!({"text": "a", "delay": 50})),
        Reply::text("steered"),
        Reply::text("followed"),
    ]);
    let runner = agent.clone();
    let run = tokio::spawn(async move { runner.prompt(vec![user("go")]).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(agent.prompt(vec![user("no")]).await, Err(AgentError::Busy));
    agent.follow_up(user("later"));
    agent.steer(user("now"));
    run.await.unwrap().unwrap();
    assert_eq!(
        transcript(&agent.messages()),
        [
            "user go",
            "assistant ",
            "result a",
            "user now",
            "assistant steered",
            "user later",
            "assistant followed"
        ]
    );
}

#[tokio::test]
async fn abort_ends_the_run_and_frees_the_agent() {
    let (agent, faux, _) = agent([Reply::Hang]);
    let runner = agent.clone();
    let run = tokio::spawn(async move { runner.prompt(vec![user("go")]).await });
    tokio::time::sleep(Duration::from_millis(20)).await;
    agent.abort();
    agent.wait_until_idle().await;
    let added = run.await.unwrap().unwrap();
    assert!(
        matches!(added.last(), Some(AgentMessage::Assistant(last)) if last.stop_reason == StopReason::Aborted)
    );
    assert_eq!(agent.resume().await, Err(AgentError::NothingToContinue));
    faux.push(Reply::text("again"));
    agent.prompt(vec![user("hello")]).await.unwrap();
    assert_eq!(transcript(&agent.messages()).last().unwrap(), "assistant again");
}

#[tokio::test]
async fn hooks_can_block_tools_and_replace_the_conversation() {
    struct Policy;
    #[async_trait]
    impl Hooks for Policy {
        async fn before_tool(&self, call: &ToolCall) -> Option<String> {
            (call.arguments["text"] == "secret").then(|| "not allowed".into())
        }
        async fn next_turn(&self, _: &[AgentMessage], _: &pi_ai::CancellationToken) -> NextTurn {
            NextTurn { messages: Some(vec![user("summary")]), ..Default::default() }
        }
    }
    let (agent, faux, _) = agent([Reply::tool("1", "echo", json!({"text": "secret"})), Reply::text("ok")]);
    agent.set_hooks(Arc::new(Policy));
    let added = agent.prompt(vec![user("go")]).await.unwrap();
    assert_eq!(transcript(&added)[2], "error not allowed");
    assert_eq!(faux.requests()[1].messages.len(), 1);
    assert_eq!(transcript(&agent.messages()), ["user summary", "assistant ok"]);
}
