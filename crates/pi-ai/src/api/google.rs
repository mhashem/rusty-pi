//! Google Generative AI (Gemini).

use serde_json::{Value, json};

use super::{parse_event, require_key, tokens};
use crate::errors::ProviderError;
use crate::http::{Request, post_sse, unique_suffix};
use crate::models::{Model, ThinkingLevel};
use crate::stream::Writer;
use crate::transform::{Batch, plain_id, prepare_messages, split_batches};
use crate::types::*;

pub(crate) async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    writer: &mut Writer,
) -> Result<(), ProviderError> {
    let key = require_key(model, options)?;
    let headers = key.map(|key| ("x-goog-api-key", key.to_owned())).into_iter().collect();
    let path = format!("/models/{}:streamGenerateContent?alt=sse", model.id);
    let body = build_body(model, context, options);
    let mut events = post_sse(Request { model, path, headers, body }, options).await?;
    writer.start();

    let mut blocked = None;
    while let Some(event) = events.next().await? {
        if event.data.is_empty() {
            continue;
        }
        let chunk = parse_event(&event.data)?;
        if let Some(error) = chunk.get("error") {
            return Err(ProviderError::other(
                error["message"].as_str().unwrap_or("Unknown error").to_owned(),
            ));
        }
        if let Some(reason) = chunk["promptFeedback"]["blockReason"].as_str() {
            blocked = Some(format!("Google blocked the prompt: {reason}"));
        }
        if writer.message.response_id.is_none() {
            writer.message.response_id = chunk["responseId"].as_str().map(Into::into);
        }
        let candidate = &chunk["candidates"][0];
        for part in candidate["content"]["parts"].as_array().into_iter().flatten() {
            read_part(writer, part);
        }
        if let Some(reason) = candidate["finishReason"].as_str() {
            writer.message.raw_stop_reason = Some(reason.into());
            writer.message.stop_reason = match reason {
                "STOP" if writer.has_tool_calls() => StopReason::ToolUse,
                "STOP" => StopReason::Stop,
                "MAX_TOKENS" => StopReason::Length,
                _ => StopReason::Error,
            };
        }
        if chunk["usageMetadata"].is_object() {
            writer.message.usage = read_usage(model, &chunk["usageMetadata"]);
        }
    }
    writer.close_flow();
    match blocked {
        Some(text) if writer.message.stop_reason == StopReason::Pending => Err(ProviderError::other(text)),
        _ => Ok(()),
    }
}

fn read_part(writer: &mut Writer, part: &Value) {
    let signature = part["thoughtSignature"].as_str().filter(|text| !text.is_empty());
    if let Some(text) = part["text"].as_str() {
        let thought = part["thought"] == true;
        let index = if thought { writer.flow_thinking(text) } else { writer.flow_text(text) };
        // Only some pieces of a block carry the signature. Keep the last one seen.
        if let (Some(signature), Some(block)) = (signature, writer.block(index)) {
            match block {
                Content::Text { text_signature, .. } => *text_signature = Some(signature.into()),
                Content::Thinking { thinking_signature, .. } => *thinking_signature = Some(signature.into()),
                _ => {}
            }
        }
    }
    if let Some(call) = part.get("functionCall") {
        writer.close_flow();
        let name = call["name"].as_str().unwrap_or("").to_owned();
        let taken = |id: &str| writer.message.tool_calls().any(|call| call.id == id);
        let id = match call["id"].as_str() {
            Some(id) if !id.is_empty() && !taken(id) => id.to_owned(),
            _ => format!("{name}_{}", unique_suffix()),
        };
        let index = writer.open_tool_call(id, name);
        let arguments = call.get("args").filter(|args| args.is_object());
        writer.delta(index, &arguments.map_or("{}".into(), Value::to_string));
        if let Some(Content::ToolCall(call)) = writer.block(index) {
            call.thought_signature = signature.map(Into::into);
        }
        writer.close(index);
    }
}

fn read_usage(model: &Model, reported: &Value) -> Usage {
    let count = |pointer: &str| tokens(reported, pointer).unwrap_or(0);
    let cache_read = count("/cachedContentTokenCount");
    let thoughts = count("/thoughtsTokenCount");
    let mut usage = Usage {
        input: count("/promptTokenCount").saturating_sub(cache_read),
        output: count("/candidatesTokenCount") + thoughts,
        cache_read,
        reasoning: Some(thoughts),
        total_tokens: count("/totalTokenCount"),
        ..Default::default()
    };
    model.price(&mut usage);
    usage
}

fn build_body(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let mut body = json!({"contents": convert_messages(model, &context.messages)});
    if !context.system_prompt.is_empty() {
        body["systemInstruction"] = json!({"parts": [{"text": context.system_prompt}]});
    }
    if !context.tools.is_empty() {
        let functions: Vec<Value> = context
            .tools
            .iter()
            .map(|tool| {
                json!({"name": tool.name, "description": tool.description, "parametersJsonSchema": tool.parameters})
            })
            .collect();
        body["tools"] = json!([{"functionDeclarations": functions}]);
    }
    let mut config = json!({});
    if let Some(limit) = options.max_tokens {
        config["maxOutputTokens"] = json!(limit);
    }
    if let Some(temperature) = options.temperature {
        config["temperature"] = json!(temperature);
    }
    if model.reasoning {
        config["thinkingConfig"] = thinking_config(model, options.thinking);
    }
    body["generationConfig"] = config;
    body
}

/// Gemini 3 and later take a level, older models a token budget.
fn thinking_config(model: &Model, level: ThinkingLevel) -> Value {
    let by_level = match model.compat_str("thinkingConfig") {
        Some(format) => format == "level",
        None => major_version(&model.id).is_some_and(|version| version >= 3),
    };
    if level == ThinkingLevel::Off {
        return json!({"thinkingBudget": 0});
    }
    if by_level {
        return json!({"includeThoughts": true, "thinkingLevel": model.effort(level).to_uppercase()});
    }
    let budget = match level {
        ThinkingLevel::Minimal if model.id.contains("flash-lite") => 512,
        ThinkingLevel::Minimal => 128,
        ThinkingLevel::Low => 2048,
        ThinkingLevel::Medium => 8192,
        _ if model.id.contains("flash") => 24576,
        _ => 32768,
    };
    json!({"includeThoughts": true, "thinkingBudget": budget})
}

fn major_version(id: &str) -> Option<u32> {
    id.strip_prefix("gemini-")?.split(['.', '-']).next()?.parse().ok()
}

fn convert_messages(model: &Model, messages: &[Message]) -> Vec<Value> {
    let recent = major_version(&model.id).is_none_or(|version| version >= 3);
    let send_ids = model.compat_flag("requiresToolCallId").unwrap_or(recent);
    let same_model =
        |message: &AssistantMessage| message.provider == model.provider && message.model == model.id;
    let prepared = prepare_messages(messages, model, |id| plain_id(id, 64));
    let mut contents = Vec::new();
    for batch in split_batches(prepared) {
        let (role, parts) = match batch {
            Batch::User(content) => ("user", content.iter().filter_map(input_part).collect()),
            Batch::Assistant(message) => {
                let signed = same_model(&message);
                (
                    "model",
                    message.content.iter().filter_map(|block| output_part(block, signed, send_ids)).collect(),
                )
            }
            Batch::ToolResults(results) => {
                let mut parts = Vec::new();
                let mut loose_images = Vec::new();
                for result in &results {
                    let images: Vec<Value> = result
                        .content
                        .iter()
                        .filter(|block| matches!(block, Content::Image { .. }))
                        .filter_map(input_part)
                        .collect();
                    let mut text = content_text(&result.content);
                    if text.trim().is_empty() && !images.is_empty() {
                        text = "(see attached image)".into();
                    }
                    let key = if result.is_error { "error" } else { "output" };
                    let mut response = json!({"name": result.tool_name, "response": {key: text}});
                    if send_ids {
                        response["id"] = json!(result.tool_call_id);
                    }
                    if recent && !images.is_empty() {
                        response["parts"] = json!(images);
                    } else {
                        loose_images.extend(images);
                    }
                    parts.push(json!({"functionResponse": response}));
                }
                contents.push(json!({"role": "user", "parts": parts}));
                if loose_images.is_empty() {
                    continue;
                }
                loose_images.insert(0, json!({"text": "Images from the tool results above:"}));
                ("user", loose_images)
            }
        };
        if !parts.is_empty() {
            contents.push(json!({"role": role, "parts": parts}));
        }
    }
    contents
}

fn input_part(block: &Content) -> Option<Value> {
    match block {
        Content::Text { text, .. } if !text.is_empty() => Some(json!({"text": text})),
        Content::Image { data, mime_type } => {
            Some(json!({"inlineData": {"mimeType": mime_type, "data": data}}))
        }
        _ => None,
    }
}

fn output_part(block: &Content, signed: bool, send_ids: bool) -> Option<Value> {
    let (mut part, signature) = match block {
        // An empty part still matters when it carries a signature.
        Content::Text { text, text_signature } => {
            if text.trim().is_empty() && text_signature.is_none() {
                return None;
            }
            (json!({"text": text}), text_signature)
        }
        Content::Thinking { thinking, thinking_signature, .. } => {
            (json!({"thought": true, "text": thinking}), thinking_signature)
        }
        Content::ToolCall(call) => {
            let mut function = json!({"name": call.name, "args": call.arguments});
            if send_ids {
                function["id"] = json!(call.id);
            }
            (json!({"functionCall": function}), &call.thought_signature)
        }
        Content::Image { .. } => return None,
    };
    if let Some(signature) = signature.as_deref().filter(|_| signed) {
        part["thoughtSignature"] = json!(signature);
    }
    Some(part)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_level_or_budget_by_generation() {
        let model = |id: &str| Model { id: id.into(), ..Default::default() };
        assert_eq!(thinking_config(&model("gemini-3-pro"), ThinkingLevel::Low)["thinkingLevel"], "LOW");
        assert_eq!(thinking_config(&model("gemini-2.5-pro"), ThinkingLevel::High)["thinkingBudget"], 32768);
        assert_eq!(thinking_config(&model("gemini-2.5-flash"), ThinkingLevel::High)["thinkingBudget"], 24576);
    }
}
