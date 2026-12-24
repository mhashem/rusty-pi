//! OpenAI Responses.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{bearer, parse_event, require_key, tokens};
use crate::errors::ProviderError;
use crate::http::{Request, post_sse};
use crate::models::{Model, ThinkingLevel};
use crate::stream::Writer;
use crate::transform::{Batch, plain_id, prepare_messages, split_batches};
use crate::types::*;

/// The API rejects lower output limits.
const MIN_OUTPUT_TOKENS: u64 = 16;

pub(crate) async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    writer: &mut Writer,
) -> Result<(), ProviderError> {
    let headers = bearer(require_key(model, options)?);
    let body = build_body(model, context, options);
    let mut events = post_sse(Request { model, path: "/responses".into(), headers, body }, options).await?;
    writer.start();

    let mut open: HashMap<u64, usize> = HashMap::new();
    let mut complete = false;
    while let Some(event) = events.next().await? {
        if event.data.is_empty() || event.data == "[DONE]" {
            continue;
        }
        let data = parse_event(&event.data)?;
        let output_index = data["output_index"].as_u64().unwrap_or(0);
        match data["type"].as_str().unwrap_or("") {
            "response.created" => {
                writer.message.response_id = data["response"]["id"].as_str().map(Into::into);
            }
            "response.output_item.added" => {
                if let Some(index) = open_item(writer, &data["item"]) {
                    open.insert(output_index, index);
                }
            }
            "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_text.delta"
            | "response.reasoning_summary_text.delta"
            | "response.function_call_arguments.delta" => {
                if let Some(&index) = open.get(&output_index) {
                    writer.delta(index, data["delta"].as_str().unwrap_or(""));
                }
            }
            "response.reasoning_summary_part.done" => {
                if let Some(&index) = open.get(&output_index) {
                    writer.delta(index, "\n\n");
                }
            }
            "response.output_item.done" => {
                let item = &data["item"];
                let index = open.remove(&output_index).or_else(|| open_item(writer, item));
                if let Some(index) = index {
                    close_item(writer, index, item);
                }
            }
            "response.completed" | "response.incomplete" => {
                complete = true;
                finish(model, writer, &data["response"]);
            }
            "response.failed" => {
                let error = &data["response"]["error"];
                let text = |name: &str| error[name].as_str().unwrap_or("unknown").to_owned();
                return Err(ProviderError::other(format!("{}: {}", text("code"), text("message"))));
            }
            "error" => {
                let source = if data["error"].is_object() { &data["error"] } else { &data };
                let text = |name: &str| source[name].as_str().unwrap_or("unknown").to_owned();
                return Err(ProviderError::other(format!("{}: {}", text("code"), text("message"))));
            }
            _ => {}
        }
    }
    if !complete {
        return Err(ProviderError::other("The response stream ended before a final event"));
    }
    // A call that never finished may have cut-off arguments, so it must not run.
    if open.values().any(|&index| matches!(writer.block(index), Some(Content::ToolCall(_)))) {
        return Err(ProviderError::other("The response stream ended with an unfinished tool call"));
    }
    Ok(())
}

fn open_item(writer: &mut Writer, item: &Value) -> Option<usize> {
    let text = |name: &str| item[name].as_str().unwrap_or("");
    match text("type") {
        "message" => Some(writer.open_text()),
        "reasoning" => Some(writer.open_thinking(None, false)),
        "function_call" => Some(
            writer.open_tool_call(format!("{}|{}", text("call_id"), text("id")), text("name").to_owned()),
        ),
        _ => None,
    }
}

/// The finished item is authoritative. Whatever the deltas missed is added before closing.
fn close_item(writer: &mut Writer, index: usize, item: &Value) {
    let parts = |list: &str, field: &str| -> Vec<String> {
        let entries = item[list].as_array().into_iter().flatten();
        entries.filter_map(|entry| entry[field].as_str().map(Into::into)).collect()
    };
    match writer.block(index) {
        Some(Content::Text { text, text_signature }) => {
            let entries = item["content"].as_array().into_iter().flatten();
            let full: String =
                entries.filter_map(|part| part["text"].as_str().or(part["refusal"].as_str())).collect();
            if !full.is_empty() {
                *text = full;
            }
            let mut signature = json!({"v": 1, "id": item["id"]});
            if let Some(phase) = item["phase"].as_str() {
                signature["phase"] = json!(phase);
            }
            *text_signature = Some(signature.to_string());
        }
        Some(Content::Thinking { thinking, thinking_signature, .. }) => {
            let summary = parts("summary", "text").join("\n\n");
            let raw = parts("content", "text").join("\n\n");
            if let Some(full) = [summary, raw].into_iter().find(|text| !text.is_empty()) {
                *thinking = full;
            }
            *thinking_signature = Some(item.to_string());
        }
        Some(Content::ToolCall(_)) => {
            let missing = item["arguments"]
                .as_str()
                .and_then(|full| full.strip_prefix(writer.arguments_text(index)))
                .unwrap_or("")
                .to_owned();
            writer.delta(index, &missing);
        }
        _ => {}
    }
    writer.close(index);
}

fn finish(model: &Model, writer: &mut Writer, response: &Value) {
    let count = |pointer: &str| tokens(response, pointer).unwrap_or(0);
    let cache_read = count("/usage/input_tokens_details/cached_tokens");
    let cache_write = count("/usage/input_tokens_details/cache_write_tokens");
    let mut usage = Usage {
        input: count("/usage/input_tokens").saturating_sub(cache_read + cache_write),
        output: count("/usage/output_tokens"),
        cache_read,
        cache_write,
        reasoning: Some(count("/usage/output_tokens_details/reasoning_tokens")),
        total_tokens: count("/usage/total_tokens"),
        ..Default::default()
    };
    model.price(&mut usage);
    writer.message.usage = usage;
    // Azure-style servers send encrypted reasoning only with the final response.
    for item in response["output"].as_array().into_iter().flatten() {
        if item["type"] == "reasoning" && item["encrypted_content"].is_string() {
            for block in &mut writer.message.content {
                if let Content::Thinking { thinking_signature: Some(signature), .. } = block
                    && let Ok(stored) = serde_json::from_str::<Value>(signature)
                    && stored["id"] == item["id"]
                    && !stored["encrypted_content"].is_string()
                {
                    *signature = item.to_string();
                }
            }
        }
    }
    let status = response["status"].as_str().unwrap_or("completed");
    let reason = response["incomplete_details"]["reason"].as_str();
    let has_calls = writer.has_tool_calls();
    writer.message.raw_stop_reason =
        Some(reason.map_or(status.into(), |reason| format!("{status}.{reason}")));
    writer.message.stop_reason = match (status, reason) {
        ("completed", _) if has_calls => StopReason::ToolUse,
        ("completed", _) => StopReason::Stop,
        ("incomplete", Some("content_filter")) => StopReason::Error,
        ("incomplete", _) => StopReason::Length,
        _ => StopReason::Error,
    };
}

fn build_body(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let mut input = Vec::new();
    if !context.system_prompt.is_empty() {
        let role = if model.reasoning && model.compat_flag("supportsDeveloperRole").unwrap_or(true) {
            "developer"
        } else {
            "system"
        };
        input.push(json!({"role": role, "content": context.system_prompt}));
    }
    input.extend(convert_messages(model, &context.messages));
    let mut body = json!({"model": model.id, "input": input, "stream": true, "store": false});
    if options.cache != CacheRetention::None
        && let Some(session) = &options.session_id
    {
        body["prompt_cache_key"] = json!(session);
    }
    if let Some(limit) = options.max_tokens
        && model.compat_flag("supportsMaxOutputTokens").unwrap_or(true)
    {
        body["max_output_tokens"] = json!(limit.max(MIN_OUTPUT_TOKENS));
    }
    if let Some(temperature) = options.temperature {
        body["temperature"] = json!(temperature);
    }
    if !context.tools.is_empty() {
        let tools: Vec<Value> = context
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function", "name": tool.name, "description": tool.description,
                    "parameters": tool.parameters, "strict": false,
                })
            })
            .collect();
        body["tools"] = json!(tools);
    }
    if model.reasoning {
        if options.thinking != ThinkingLevel::Off {
            body["reasoning"] = json!({"effort": model.effort(options.thinking), "summary": "auto"});
        } else if !model.thinking_is_mandatory() {
            body["reasoning"] = json!({"effort": model.off_value().unwrap_or("none")});
        }
        // Nothing is stored on the server, so reasoning has to travel with the conversation.
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    body
}

fn input_parts(content: &[Content]) -> Vec<Value> {
    content
        .iter()
        .filter_map(|block| match block {
            Content::Text { text, .. } if !text.is_empty() => Some(json!({"type": "input_text", "text": text})),
            Content::Image { data, mime_type } => Some(json!({
                "type": "input_image", "detail": "auto", "image_url": format!("data:{mime_type};base64,{data}"),
            })),
            _ => None,
        })
        .collect()
}

fn convert_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let prepared = prepare_messages(messages, model, |id| {
        let call_id = id.split('|').next().unwrap_or(id);
        plain_id(call_id, 64)
    });
    let mut input = Vec::new();
    for batch in split_batches(prepared) {
        match batch {
            Batch::User(content) => {
                let parts = input_parts(&content);
                if !parts.is_empty() {
                    input.push(json!({"role": "user", "content": parts}));
                }
            }
            Batch::Assistant(message) => input.extend(message.content.iter().filter_map(output_item)),
            Batch::ToolResults(results) => input.extend(results.iter().map(|result| {
                let has_image = result.content.iter().any(|block| matches!(block, Content::Image { .. }));
                let output = if has_image {
                    Value::Array(input_parts(&result.content))
                } else {
                    let text = content_text(&result.content);
                    json!(if text.is_empty() { "(no output)".into() } else { text })
                };
                let call_id = result.tool_call_id.split('|').next().unwrap_or("");
                json!({"type": "function_call_output", "call_id": call_id, "output": output})
            })),
        }
    }
    input
}

fn output_item(block: &Content) -> Option<Value> {
    match block {
        Content::Text { text, text_signature } if !text.trim().is_empty() => {
            let mut item = json!({
                "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            });
            let signature =
                text_signature.as_deref().and_then(|text| serde_json::from_str::<Value>(text).ok());
            if let Some(signature) = signature {
                for name in ["id", "phase"] {
                    if let Some(value) = signature.get(name).filter(|value| value.is_string()) {
                        item[name] = value.clone();
                    }
                }
            }
            Some(item)
        }
        Content::Thinking { thinking_signature: Some(signature), .. } => {
            serde_json::from_str::<Value>(signature).ok().filter(|item| item["type"] == "reasoning")
        }
        Content::ToolCall(call) => {
            let (call_id, item_id) = call.id.split_once('|').unwrap_or((&call.id, ""));
            let arguments = Value::Object(call.arguments.clone()).to_string();
            let mut item = json!({"type": "function_call", "call_id": call_id, "name": call.name, "arguments": arguments});
            if item_id.starts_with("fc_") {
                item["id"] = json!(item_id);
            }
            Some(item)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_reasoning_and_calls() {
        let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "zz"});
        let model = Model {
            id: "gpt".into(),
            provider: "openai".into(),
            api: "openai-responses".into(),
            ..Default::default()
        };
        let message = AssistantMessage {
            provider: "openai".into(),
            api: "openai-responses".into(),
            model: "gpt".into(),
            stop_reason: StopReason::ToolUse,
            content: vec![
                Content::Thinking {
                    thinking: String::new(),
                    thinking_signature: Some(reasoning.to_string()),
                    redacted: false,
                },
                Content::ToolCall(ToolCall {
                    id: "call_1|fc_1".into(),
                    name: "ls".into(),
                    ..Default::default()
                }),
            ],
            ..Default::default()
        };
        let result = ToolResultMessage {
            tool_call_id: "call_1|fc_1".into(),
            content: vec![Content::text("ok")],
            ..Default::default()
        };
        let input = convert_messages(&model, &[Message::Assistant(message), Message::ToolResult(result)]);
        assert_eq!(input[0], reasoning);
        assert_eq!((&input[1]["call_id"], &input[1]["id"]), (&json!("call_1"), &json!("fc_1")));
        assert_eq!(input[2]["call_id"], "call_1");
    }
}
