//! Runs every wire protocol against a local HTTP server that replays recorded-style streams.

use std::sync::{Arc, Mutex};

use pi_ai::{
    AssistantEvent, AssistantMessage, Client, Content, Context, Message, Model, Provider, StopReason,
    StreamOptions, ThinkingLevel, ToolDef, UserMessage,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

type Requests = Arc<Mutex<Vec<(String, Value)>>>;

/// Answers each connection with the next `(status, body)` and records what was sent.
async fn serve(replies: Vec<(u16, String)>) -> (String, Requests) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let requests = Requests::default();
    let log = requests.clone();
    tokio::spawn(async move {
        for (status, body) in replies {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            let (head, content) = loop {
                let mut chunk = [0; 4096];
                let count = socket.read(&mut chunk).await.unwrap();
                received.extend_from_slice(&chunk[..count]);
                let text = String::from_utf8_lossy(&received);
                let Some((head, content)) = text.split_once("\r\n\r\n") else { continue };
                let length = head
                    .lines()
                    .find_map(|line| line.to_lowercase().strip_prefix("content-length: ")?.parse().ok());
                if content.len() >= length.unwrap_or(0) {
                    break (head.to_owned(), content.to_owned());
                }
            };
            log.lock().unwrap().push((head, serde_json::from_str(&content).unwrap()));
            let head = format!(
                "HTTP/1.1 {status} X\r\ncontent-type: text/event-stream\r\nretry-after: 0\r\nconnection: close\r\n\r\n"
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            // Small writes make sure events are reassembled across reads.
            for piece in body.as_bytes().chunks(17) {
                if socket.write_all(piece).await.is_err() {
                    break;
                }
            }
            let _ = socket.shutdown().await;
        }
    });
    (url, requests)
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| format!("event: {}\ndata: {event}\n\n", event["type"].as_str().unwrap_or("message")))
        .collect()
}

fn model(api: &str, base_url: String) -> Model {
    Model {
        id: "test-model".into(),
        api: api.into(),
        provider: "test".into(),
        base_url,
        reasoning: true,
        input: vec!["text".into()],
        context_window: 200_000,
        max_tokens: 8_000,
        ..Default::default()
    }
}

async fn ask(model: &Model) -> (AssistantMessage, String) {
    let context = Context {
        system_prompt: "Be brief.".into(),
        messages: vec![Message::User(UserMessage::text("List the files"))],
        tools: vec![ToolDef {
            name: "ls".into(),
            description: "List".into(),
            parameters: json!({"type": "object"}),
        }],
    };
    let options =
        StreamOptions { api_key: Some("secret".into()), thinking: ThinkingLevel::Low, ..Default::default() };
    let mut stream = Client.stream(model, context, options);
    let mut deltas = String::new();
    while let Some(event) = stream.next().await {
        match event {
            AssistantEvent::TextDelta { delta, .. } => deltas.push_str(&delta),
            AssistantEvent::Done { message } | AssistantEvent::Error { message } => return (message, deltas),
            _ => {}
        }
    }
    panic!("the stream ended without a result");
}

/// Every protocol must produce the same conversation from its own wire format.
fn assert_thinks_talks_and_calls(message: &AssistantMessage, deltas: &str) {
    assert_eq!(message.error_message, None);
    assert_eq!(message.stop_reason, StopReason::ToolUse);
    assert_eq!(deltas, "Looking.");
    let [Content::Thinking { thinking, .. }, Content::Text { text, .. }, Content::ToolCall(call)] =
        message.content.as_slice()
    else {
        panic!("unexpected content: {:?}", message.content);
    };
    assert_eq!((thinking.as_str(), text.as_str()), ("Hm.", "Looking."));
    assert_eq!((call.name.as_str(), &call.arguments["path"]), ("ls", &json!("src")));
    assert_eq!((message.usage.input, message.usage.output, message.usage.cache_read), (10, 7, 5));
}

#[tokio::test]
async fn anthropic_messages() {
    let start = json!({"type": "message_start", "message": {"id": "msg_1", "model": "test-model",
        "usage": {"input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 5}}});
    let body = sse(&[
        start,
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hm."}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "ping"}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Looking."}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t1", "name": "ls", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\":"}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"src\"}"}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
        json!({"type": "message_stop"}),
    ]);
    let (url, requests) = serve(vec![(200, body)]).await;
    let (message, deltas) = ask(&model("anthropic-messages", url)).await;
    assert_thinks_talks_and_calls(&message, &deltas);
    assert!(
        matches!(&message.content[0], Content::Thinking { thinking_signature: Some(s), .. } if s == "sig")
    );
    let (head, sent) = requests.lock().unwrap()[0].clone();
    assert!(head.starts_with("POST /v1/messages") && head.contains("x-api-key: secret"), "{head}");
    assert_eq!(sent["system"][0]["text"], "Be brief.");
}

#[tokio::test]
async fn openai_completions() {
    let delta = |delta: Value| json!({"id": "c1", "choices": [{"index": 0, "delta": delta}]});
    let chunks = [
        delta(json!({"role": "assistant", "content": "", "reasoning_content": "Hm."})),
        delta(json!({"content": "Look"})),
        delta(json!({"content": "ing."})),
        delta(json!({"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "ls", "arguments": ""}}]})),
        delta(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\":\"src\"}"}}]})),
        json!({"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
        json!({"id": "c1", "choices": [], "usage": {"prompt_tokens": 15, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 5}}}),
    ];
    let body: String = chunks.iter().map(|chunk| format!("data: {chunk}\n\n")).collect();
    let (url, requests) = serve(vec![(200, body + "data: [DONE]\n\n")]).await;
    let (message, deltas) = ask(&model("openai-completions", url)).await;
    assert_thinks_talks_and_calls(&message, &deltas);
    let (head, sent) = requests.lock().unwrap()[0].clone();
    assert!(
        head.starts_with("POST /chat/completions") && head.contains("authorization: Bearer secret"),
        "{head}"
    );
    assert_eq!(sent["reasoning_effort"], "low");
}

#[tokio::test]
async fn openai_responses() {
    let body = sse(&[
        json!({"type": "response.created", "response": {"id": "r1"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "reasoning", "id": "rs1"}}),
        json!({"type": "response.reasoning_summary_text.delta", "output_index": 0, "delta": "Hm."}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "reasoning", "id": "rs1", "summary": [{"text": "Hm."}]}}),
        json!({"type": "response.output_item.added", "output_index": 1, "item": {"type": "message", "id": "m1"}}),
        json!({"type": "response.output_text.delta", "output_index": 1, "delta": "Looking."}),
        json!({"type": "response.output_item.done", "output_index": 1, "item": {"type": "message", "id": "m1", "content": [{"type": "output_text", "text": "Looking."}]}}),
        json!({"type": "response.output_item.added", "output_index": 2, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ls", "arguments": ""}}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{\"path\""}),
        json!({"type": "response.output_item.done", "output_index": 2, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ls", "arguments": "{\"path\":\"src\"}"}}),
        json!({"type": "response.completed", "response": {"id": "r1", "status": "completed",
            "usage": {"input_tokens": 15, "output_tokens": 7, "total_tokens": 22, "input_tokens_details": {"cached_tokens": 5}}}}),
    ]);
    let (url, requests) = serve(vec![(200, body)]).await;
    let (message, deltas) = ask(&model("openai-responses", url)).await;
    assert_thinks_talks_and_calls(&message, &deltas);
    assert_eq!(message.tool_calls().next().unwrap().id, "call_1|fc_1");
    assert_eq!(requests.lock().unwrap()[0].1["store"], false);
}

#[tokio::test]
async fn google_generative_ai() {
    let parts = |parts: Value| json!({"candidates": [{"content": {"parts": parts}}]});
    let chunks = [
        parts(json!([{"text": "Hm.", "thought": true}])),
        parts(json!([{"text": "Looking."}])),
        json!({"candidates": [{"content": {"parts": [{"functionCall": {"name": "ls", "args": {"path": "src"}}, "thoughtSignature": "c2ln"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 15, "cachedContentTokenCount": 5, "candidatesTokenCount": 4, "thoughtsTokenCount": 3, "totalTokenCount": 22}}),
    ];
    let body: String = chunks.iter().map(|chunk| format!("data: {chunk}\r\n\r\n")).collect();
    let (url, requests) = serve(vec![(200, body)]).await;
    let (message, deltas) = ask(&model("google-generative-ai", url)).await;
    assert_thinks_talks_and_calls(&message, &deltas);
    assert_eq!(message.tool_calls().next().unwrap().thought_signature.as_deref(), Some("c2ln"));
    let (head, _) = requests.lock().unwrap()[0].clone();
    assert!(head.starts_with("POST /models/test-model:streamGenerateContent?alt=sse"), "{head}");
}

#[tokio::test]
async fn resends_after_an_overload_but_not_after_a_bad_key() {
    let done = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n";
    let (url, requests) = serve(vec![(529, "overloaded".into()), (200, done.into())]).await;
    let (message, _) = ask(&model("openai-completions", url)).await;
    assert_eq!(message.stop_reason, StopReason::Stop);
    assert_eq!(requests.lock().unwrap().len(), 2);

    let (url, requests) = serve(vec![(401, "bad key".into()), (200, done.into())]).await;
    let (message, _) = ask(&model("openai-completions", url)).await;
    assert_eq!(message.error_message.as_deref(), Some("401 bad key"));
    assert_eq!(requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn a_cut_off_stream_is_an_error_that_keeps_the_text() {
    let body = sse(&[
        json!({"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "half"}}),
    ]);
    let (url, _) = serve(vec![(200, body)]).await;
    let (message, _) = ask(&model("anthropic-messages", url)).await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(message.content, [Content::text("half")]);
    assert!(pi_ai::errors::is_retryable(&message));
}
