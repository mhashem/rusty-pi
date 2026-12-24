//! Anthropic Messages.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{parse_event, require_key, tokens};
use crate::errors::ProviderError;
use crate::http::{Request, post_sse};
use crate::models::{Model, ThinkingLevel};
use crate::stream::Writer;
use crate::transform::{Batch, plain_id, prepare_messages, split_batches};
use crate::types::*;

const VERSION: &str = "2023-06-01";
const INTERLEAVED_THINKING: &str = "interleaved-thinking-2025-05-14";
/// Room that a thinking budget must leave for the answer.
const MIN_ANSWER_TOKENS: u64 = 1024;

pub(crate) async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    writer: &mut Writer,
) -> Result<(), ProviderError> {
    let key = require_key(model, options)?;
    if key.is_some_and(|key| key.starts_with("sk-ant-oat")) {
        return Err(ProviderError::other(
            "This is a Claude subscription token. rusty-pi only supports Anthropic API keys (sk-ant-api...).",
        ));
    }
    let mut headers = vec![("anthropic-version", VERSION.to_owned())];
    headers.extend(key.map(|key| ("x-api-key", key.to_owned())));
    let adaptive = model.compat_flag("forceAdaptiveThinking").unwrap_or(false);
    if model.reasoning && options.thinking != ThinkingLevel::Off && !adaptive {
        headers.push(("anthropic-beta", INTERLEAVED_THINKING.to_owned()));
    }
    let body = build_body(model, context, options);
    let mut events = post_sse(Request { model, path: "/v1/messages".into(), headers, body }, options).await?;
    writer.start();

    let mut open: HashMap<u64, usize> = HashMap::new();
    let mut complete = false;
    while let Some(event) = events.next().await? {
        if event.event.as_deref() == Some("error") {
            return Err(ProviderError::other(event.data));
        }
        if event.data.is_empty() {
            continue;
        }
        let data = parse_event(&event.data)?;
        let index = data["index"].as_u64().unwrap_or(0);
        match data["type"].as_str().unwrap_or("") {
            "message_start" => {
                let message = &data["message"];
                writer.message.response_id = message["id"].as_str().map(Into::into);
                writer.message.response_model =
                    message["model"].as_str().filter(|&served| served != model.id).map(Into::into);
                read_usage(model, &message["usage"], &mut writer.message.usage);
            }
            "content_block_start" => {
                let block = &data["content_block"];
                let text = |name: &str| block[name].as_str().unwrap_or("").to_owned();
                let content_index = match block["type"].as_str().unwrap_or("") {
                    "text" => {
                        let content_index = writer.open_text();
                        writer.delta(content_index, &text("text"));
                        content_index
                    }
                    "thinking" => {
                        let content_index = writer.open_thinking(Some(text("signature")), false);
                        writer.delta(content_index, &text("thinking"));
                        content_index
                    }
                    "redacted_thinking" => writer.open_thinking(Some(text("data")), true),
                    "tool_use" => writer.open_tool_call(text("id"), text("name")),
                    _ => continue,
                };
                open.insert(index, content_index);
            }
            "content_block_delta" => {
                let Some(&content_index) = open.get(&index) else { continue };
                let delta = &data["delta"];
                let text = |name: &str| delta[name].as_str().unwrap_or("");
                match delta["type"].as_str().unwrap_or("") {
                    "text_delta" => writer.delta(content_index, text("text")),
                    "thinking_delta" => writer.delta(content_index, text("thinking")),
                    "input_json_delta" => writer.delta(content_index, text("partial_json")),
                    "signature_delta" => {
                        if let Some(Content::Thinking { thinking_signature, .. }) =
                            writer.block(content_index)
                        {
                            thinking_signature.get_or_insert_default().push_str(text("signature"));
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(content_index) = open.remove(&index) {
                    writer.close(content_index);
                }
            }
            "message_delta" => {
                read_usage(model, &data["usage"], &mut writer.message.usage);
                if let Some(reason) = data["delta"]["stop_reason"].as_str() {
                    let explanation = data["delta"]["stop_details"]["explanation"].as_str();
                    set_stop_reason(&mut writer.message, reason, explanation);
                }
            }
            "message_stop" => complete = true,
            _ => {}
        }
    }
    if !complete {
        return Err(ProviderError::other("Anthropic stream ended before message_stop"));
    }
    Ok(())
}

fn set_stop_reason(message: &mut AssistantMessage, reason: &str, explanation: Option<&str>) {
    message.raw_stop_reason = Some(reason.into());
    message.stop_reason = match reason {
        "end_turn" | "stop_sequence" | "pause_turn" => StopReason::Stop,
        "max_tokens" => StopReason::Length,
        "tool_use" => StopReason::ToolUse,
        _ => StopReason::Error,
    };
    if reason == "refusal" {
        message.error_message =
            Some(explanation.unwrap_or("The model refused to complete the request").into());
    }
}

/// `message_delta` repeats only some fields, so absent ones keep their value.
fn read_usage(model: &Model, reported: &Value, usage: &mut Usage) {
    let update = |field: &mut u64, pointer: &str| {
        if let Some(value) = tokens(reported, pointer) {
            *field = value;
        }
    };
    update(&mut usage.input, "/input_tokens");
    update(&mut usage.output, "/output_tokens");
    update(&mut usage.cache_read, "/cache_read_input_tokens");
    update(&mut usage.cache_write, "/cache_creation_input_tokens");
    usage.cache_write_1h =
        tokens(reported, "/cache_creation/ephemeral_1h_input_tokens").or(usage.cache_write_1h);
    usage.reasoning = tokens(reported, "/output_tokens_details/thinking_tokens").or(usage.reasoning);
    usage.total_tokens = usage.input + usage.output + usage.cache_read + usage.cache_write;
    model.price(usage);
}

fn build_body(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let long = options.cache == CacheRetention::Long
        && model.compat_flag("supportsLongCacheRetention").unwrap_or(true);
    let cache_control = match options.cache {
        CacheRetention::None => None,
        _ if long => Some(json!({"type": "ephemeral", "ttl": "1h"})),
        _ => Some(json!({"type": "ephemeral"})),
    };
    let mark = |block: &mut Value| {
        if let (Some(control), Some(block)) = (&cache_control, block.as_object_mut()) {
            block.insert("cache_control".into(), control.clone());
        }
    };

    let mut messages = convert_messages(model, &context.messages);
    // The marker on the newest user message caches the conversation up to it.
    if let Some(last) = messages.last_mut().filter(|message| message["role"] == "user")
        && let Some(block) = last["content"].as_array_mut().and_then(|blocks| blocks.last_mut())
    {
        mark(block);
    }
    let mut max_tokens = options.max_tokens.unwrap_or(model.max_tokens);
    let mut body = json!({"model": model.id, "stream": true, "messages": messages});
    if !context.system_prompt.is_empty() {
        let mut system = json!({"type": "text", "text": context.system_prompt});
        mark(&mut system);
        body["system"] = json!([system]);
    }
    if !context.tools.is_empty() {
        let mut tools: Vec<Value> = context
            .tools
            .iter()
            .map(|tool| {
                let mut definition = json!({
                    "name": tool.name, "description": tool.description, "input_schema": tool.parameters,
                });
                if model.compat_flag("supportsEagerToolInputStreaming").unwrap_or(true) {
                    definition["eager_input_streaming"] = json!(true);
                }
                definition
            })
            .collect();
        if model.compat_flag("supportsCacheControlOnTools").unwrap_or(true)
            && let Some(last) = tools.last_mut()
        {
            mark(last);
        }
        body["tools"] = json!(tools);
    }

    if model.reasoning {
        if options.thinking == ThinkingLevel::Off {
            if !model.thinking_is_mandatory() {
                body["thinking"] = json!({"type": "disabled"});
            }
        } else if model.compat_flag("forceAdaptiveThinking").unwrap_or(false) {
            let effort = match options.thinking {
                ThinkingLevel::Minimal => "low".to_owned(),
                level => model.effort(level),
            };
            body["thinking"] = json!({"type": "adaptive", "display": "summarized"});
            body["output_config"] = json!({"effort": effort});
        } else {
            let wanted = match options.thinking {
                ThinkingLevel::Minimal => 1024,
                ThinkingLevel::Low => 2048,
                ThinkingLevel::Medium => 8192,
                _ => 16384,
            };
            // The budget counts towards max_tokens.
            max_tokens = max_tokens.max(2 * MIN_ANSWER_TOKENS);
            let budget = wanted.min(max_tokens - MIN_ANSWER_TOKENS);
            body["thinking"] = json!({"type": "enabled", "budget_tokens": budget, "display": "summarized"});
        }
    }
    let takes_temperature = model.compat_flag("supportsTemperature").unwrap_or(true);
    if let Some(temperature) = options.temperature
        && options.thinking == ThinkingLevel::Off
        && takes_temperature
    {
        body["temperature"] = json!(temperature);
    }
    body["max_tokens"] = json!(max_tokens);
    body
}

fn image(data: &str, mime_type: &str) -> Value {
    json!({"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": data}})
}

fn input_blocks(content: &[Content]) -> Vec<Value> {
    content
        .iter()
        .filter_map(|block| match block {
            Content::Text { text, .. } if !text.trim().is_empty() => {
                Some(json!({"type": "text", "text": text}))
            }
            Content::Image { data, mime_type } => Some(image(data, mime_type)),
            _ => None,
        })
        .collect()
}

fn convert_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let keep_unsigned_thinking = model.compat_flag("allowEmptySignature").unwrap_or(false);
    let prepared = prepare_messages(messages, model, |id| plain_id(id, 64));
    let mut converted = Vec::new();
    for batch in split_batches(prepared) {
        let (role, blocks) = match batch {
            Batch::User(content) => ("user", input_blocks(&content)),
            Batch::Assistant(message) => (
                "assistant",
                message.content.iter().filter_map(|b| output_block(b, keep_unsigned_thinking)).collect(),
            ),
            Batch::ToolResults(results) => ("user", result_blocks(&results)),
        };
        if !blocks.is_empty() {
            converted.push(json!({"role": role, "content": blocks}));
        }
    }
    converted
}

fn output_block(block: &Content, keep_unsigned_thinking: bool) -> Option<Value> {
    match block {
        Content::Text { text, .. } => {
            (!text.trim().is_empty()).then(|| json!({"type": "text", "text": text}))
        }
        Content::Thinking { thinking_signature, redacted: true, .. } => {
            Some(json!({"type": "redacted_thinking", "data": thinking_signature}))
        }
        Content::Thinking { thinking, thinking_signature, .. } => {
            let signature = thinking_signature.as_deref().unwrap_or("");
            if !signature.is_empty() || (keep_unsigned_thinking && !thinking.is_empty()) {
                Some(json!({"type": "thinking", "thinking": thinking, "signature": signature}))
            } else {
                None
            }
        }
        Content::ToolCall(call) => {
            Some(json!({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}))
        }
        Content::Image { .. } => None,
    }
}

/// All results of a turn go into one user message. Error results may only hold text, so their
/// images follow after the results.
fn result_blocks(results: &[ToolResultMessage]) -> Vec<Value> {
    let mut blocks = Vec::new();
    let mut error_images = Vec::new();
    for result in results {
        let mut content = input_blocks(&result.content);
        if result.is_error {
            let (images, text): (Vec<_>, Vec<_>) =
                content.into_iter().partition(|block| block["type"] == "image");
            error_images.extend(images);
            content = text;
        }
        if !content.iter().any(|block| block["type"] == "text") {
            let note = if content.is_empty() { "(no output)" } else { "(see attached image)" };
            content.insert(0, json!({"type": "text", "text": note}));
        }
        blocks.push(json!({
            "type": "tool_result", "tool_use_id": result.tool_call_id, "content": content, "is_error": result.is_error,
        }));
    }
    blocks.extend(error_images);
    blocks
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(compat: Value) -> Model {
        Model {
            id: "claude".into(),
            api: "anthropic-messages".into(),
            provider: "anthropic".into(),
            reasoning: true,
            input: vec!["text".into(), "image".into()],
            max_tokens: 10_000,
            compat: compat.as_object().unwrap().clone(),
            ..Default::default()
        }
    }

    #[test]
    fn places_cache_markers_and_thinking() {
        let context = Context {
            system_prompt: "sys".into(),
            messages: vec![Message::User(UserMessage::text("hi"))],
            tools: vec![ToolDef {
                name: "read".into(),
                description: "d".into(),
                parameters: json!({"type": "object"}),
            }],
        };
        let options = StreamOptions { thinking: ThinkingLevel::High, ..Default::default() };
        let body = build_body(&model(json!({})), &context, &options);
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["tools"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["messages"][0]["content"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["thinking"]["budget_tokens"], 10_000 - 1024);

        let body = build_body(&model(json!({"forceAdaptiveThinking": true})), &context, &options);
        assert_eq!(body["thinking"]["type"], "adaptive");
        assert_eq!(body["output_config"]["effort"], "high");
    }

    #[test]
    fn moves_images_out_of_error_results() {
        let result = ToolResultMessage {
            tool_call_id: "1".into(),
            content: vec![Content::Image { data: "AA".into(), mime_type: "image/png".into() }],
            is_error: true,
            ..Default::default()
        };
        let blocks = result_blocks(&[result]);
        assert_eq!(blocks[0]["content"][0]["type"], "text");
        assert_eq!(blocks[1]["type"], "image");
    }
}
