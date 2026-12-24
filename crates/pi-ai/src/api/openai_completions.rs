//! OpenAI Chat Completions, and the many servers that speak a dialect of it.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{bearer, parse_event, require_key, tokens};
use crate::errors::ProviderError;
use crate::http::{Request, post_sse, unique_suffix};
use crate::models::{Model, ThinkingLevel};
use crate::stream::Writer;
use crate::transform::{Batch, plain_id, prepare_messages, split_batches};
use crate::types::*;

/// Fields that servers use for plain reasoning text.
const REASONING_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_text"];

/// What a server supports. The catalog's `compat` wins; the rest is guessed from the provider.
struct Dialect {
    developer_role: bool,
    store: bool,
    reasoning_effort: bool,
    max_tokens_field: String,
    thinking_format: String,
    strict_field: bool,
    /// Assistant messages must carry `reasoning_content`, even when empty.
    needs_reasoning_content: bool,
    non_null_content: bool,
    anthropic_cache: bool,
}

impl Dialect {
    fn of(model: &Model) -> Self {
        let host = |names: &[&str], url: &str| {
            names.contains(&model.provider.as_str()) || model.base_url.contains(url)
        };
        let openai = host(&["openai"], "api.openai.com");
        let openrouter = host(&["openrouter"], "openrouter.ai");
        let deepseek = host(&["deepseek"], "deepseek.com");
        let zai = host(&["zai", "zai-coding-cn"], "api.z.ai");
        let moonshot = host(&["moonshotai", "moonshotai-cn"], "api.moonshot.");
        let together = host(&["together"], "api.together.");
        let nvidia = host(&["nvidia"], "integrate.api.nvidia.com");
        let ant_ling = host(&["ant-ling"], "api.ant-ling.com");
        let xai = host(&["xai"], "api.x.ai");
        let old_limit_field = deepseek || zai || moonshot || together || nvidia || ant_ling;
        let format = if deepseek || ant_ling {
            "deepseek"
        } else if zai {
            "zai"
        } else if together {
            "together"
        } else if openrouter {
            "openrouter"
        } else {
            "openai"
        };
        let flag = |name: &str, guess: bool| model.compat_flag(name).unwrap_or(guess);
        let text = |name: &str, guess: &str| model.compat_str(name).unwrap_or(guess).to_owned();
        Self {
            developer_role: flag("supportsDeveloperRole", openai),
            store: flag("supportsStore", openai),
            reasoning_effort: flag(
                "supportsReasoningEffort",
                !(xai || zai || moonshot || together || nvidia || ant_ling),
            ),
            max_tokens_field: text(
                "maxTokensField",
                if old_limit_field { "max_tokens" } else { "max_completion_tokens" },
            ),
            thinking_format: text("thinkingFormat", format).replace("ant-ling", "deepseek"),
            strict_field: flag("supportsStrictMode", false),
            needs_reasoning_content: flag("requiresReasoningContentOnAssistantMessages", deepseek),
            non_null_content: flag("requiresNonNullAssistantContent", false),
            anthropic_cache: text(
                "cacheControlFormat",
                if openrouter && model.id.starts_with("anthropic/") { "anthropic" } else { "" },
            ) == "anthropic",
        }
    }
}

pub(crate) async fn run(
    model: &Model,
    context: &Context,
    options: &StreamOptions,
    writer: &mut Writer,
) -> Result<(), ProviderError> {
    let mut headers = bearer(require_key(model, options)?);
    if let Some(session) = options.session_id.as_ref().filter(|_| options.cache != CacheRetention::None)
        && model.compat_flag("sendSessionAffinityHeaders").unwrap_or(model.provider == "openrouter")
    {
        let name = if model.provider == "openrouter" { "x-session-id" } else { "x-session-affinity" };
        headers.push((name, session.clone()));
    }
    let body = build_body(model, context, options);
    let mut events =
        post_sse(Request { model, path: "/chat/completions".into(), headers, body }, options).await?;
    writer.start();

    let mut calls = Calls::default();
    let mut details: Vec<Value> = Vec::new();
    let mut thinking_index = None;
    while let Some(event) = events.next().await? {
        if event.data.is_empty() {
            continue;
        }
        if event.data == "[DONE]" {
            break;
        }
        let chunk = parse_event(&event.data)?;
        if let Some(error) = chunk.get("error").filter(|error| !error.is_null()) {
            let text = error["message"].as_str().map_or_else(|| error.to_string(), Into::into);
            let code = error["code"].as_u64().map(|code| format!("{code} ")).unwrap_or_default();
            return Err(ProviderError::other(code + &text));
        }
        if writer.message.response_id.is_none() {
            writer.message.response_id = chunk["id"].as_str().map(Into::into);
        }
        let choice = &chunk["choices"][0];
        // Moonshot reports usage inside the choice.
        for usage in [&chunk["usage"], &choice["usage"]] {
            if usage.is_object() {
                writer.message.usage = read_usage(model, usage);
                break;
            }
        }
        let delta = &choice["delta"];
        let reasoning = REASONING_FIELDS.iter().find_map(|&field| {
            delta[field].as_str().filter(|text| !text.is_empty()).map(|text| (field, text))
        });
        if let Some((field, text)) = reasoning {
            let index = writer.flow_thinking(text);
            thinking_index = Some(index);
            // Remembering the field lets the reasoning be sent back the way it came.
            set_signature(writer, index, field.to_owned());
        }
        for detail in delta["reasoning_details"].as_array().into_iter().flatten() {
            append_detail(&mut details, detail);
        }
        if let Some(text) = delta["content"].as_str().filter(|text| !text.is_empty()) {
            writer.flow_text(text);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            writer.close_flow();
            calls.delta(writer, call);
        }
        if let Some(reason) = choice["finish_reason"].as_str() {
            set_stop_reason(&mut writer.message, reason);
        }
    }
    writer.close_flow();
    if !details.is_empty() {
        let index = thinking_index.unwrap_or_else(|| {
            let index = writer.open_thinking(None, false);
            writer.close(index);
            index
        });
        set_signature(writer, index, Value::Array(details).to_string());
    }
    calls.close(writer);
    // Some servers finish with "stop" although they asked for tools.
    if writer.has_tool_calls() && writer.message.stop_reason == StopReason::Stop {
        writer.message.stop_reason = StopReason::ToolUse;
    }
    Ok(())
}

fn set_signature(writer: &mut Writer, index: usize, signature: String) {
    if let Some(Content::Thinking { thinking_signature, .. }) = writer.block(index) {
        *thinking_signature = Some(signature);
    }
}

/// OpenRouter streams each reasoning detail in pieces. Text pieces of one entry are joined again.
fn append_detail(details: &mut Vec<Value>, piece: &Value) {
    let field = match piece["type"].as_str() {
        Some("reasoning.text") => "text",
        Some("reasoning.summary") => "summary",
        _ => {
            details.push(piece.clone());
            return;
        }
    };
    let same_entry = |last: &Value| {
        last["type"] == piece["type"]
            && (last["index"] == piece["index"] || last["index"].is_null() || piece["index"].is_null())
    };
    match details.last_mut().filter(|last| same_entry(last)) {
        Some(last) => {
            let joined = last[field].as_str().unwrap_or("").to_owned() + piece[field].as_str().unwrap_or("");
            last[field] = joined.into();
            for name in ["signature", "id", "format"] {
                if last[name].is_null() && !piece[name].is_null() {
                    last[name] = piece[name].clone();
                }
            }
        }
        None => {
            let mut piece = piece.clone();
            if piece[field].is_null() {
                piece[field] = "".into();
            }
            details.push(piece);
        }
    }
}

/// Matches streamed tool call pieces by index, or by id for servers that send no index.
#[derive(Default)]
struct Calls {
    by_index: HashMap<u64, usize>,
    by_id: HashMap<String, usize>,
    order: Vec<usize>,
}

impl Calls {
    fn delta(&mut self, writer: &mut Writer, piece: &Value) {
        let index = piece["index"].as_u64();
        let id = piece["id"].as_str().filter(|id| !id.is_empty());
        let name = piece["function"]["name"].as_str().unwrap_or("");
        let known = index
            .and_then(|index| self.by_index.get(&index))
            .or_else(|| id.and_then(|id| self.by_id.get(id)))
            // A bare fragment belongs to the call that was started last.
            .or_else(|| if index.is_none() && id.is_none() { self.order.last() } else { None })
            .copied();
        let content_index = known.unwrap_or_else(|| {
            let id = id.map_or_else(|| format!("call_{}", unique_suffix()), Into::into);
            let content_index = writer.open_tool_call(id, name.to_owned());
            self.order.push(content_index);
            content_index
        });
        if let Some(index) = index {
            self.by_index.insert(index, content_index);
        }
        if let Some(id) = id {
            self.by_id.insert(id.to_owned(), content_index);
        }
        if let Some(Content::ToolCall(call)) = writer.block(content_index)
            && call.name.is_empty()
        {
            call.name = name.to_owned();
        }
        match &piece["function"]["arguments"] {
            Value::String(text) => writer.delta(content_index, text),
            Value::Object(object) => writer.delta(content_index, &Value::Object(object.clone()).to_string()),
            _ => {}
        }
    }

    fn close(self, writer: &mut Writer) {
        for content_index in self.order {
            writer.close(content_index);
        }
    }
}

fn set_stop_reason(message: &mut AssistantMessage, reason: &str) {
    message.raw_stop_reason = Some(reason.into());
    message.stop_reason = match reason {
        "stop" | "end" => StopReason::Stop,
        "length" => StopReason::Length,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        _ => StopReason::Error,
    };
}

fn read_usage(model: &Model, reported: &Value) -> Usage {
    let count =
        |pointers: &[&str]| pointers.iter().find_map(|pointer| tokens(reported, pointer)).unwrap_or(0);
    let cache_read =
        count(&["/prompt_tokens_details/cached_tokens", "/prompt_cache_hit_tokens", "/cached_tokens"]);
    let cache_write = count(&["/prompt_tokens_details/cache_write_tokens"]);
    let input = count(&["/prompt_tokens"]).saturating_sub(cache_read + cache_write);
    let output = count(&["/completion_tokens"]);
    let mut usage = Usage {
        input,
        output,
        cache_read,
        cache_write,
        reasoning: Some(count(&["/completion_tokens_details/reasoning_tokens", "/reasoning_tokens"])),
        total_tokens: input + output + cache_read + cache_write,
        ..Default::default()
    };
    model.price(&mut usage);
    if model.provider == "openrouter"
        && let Some(billed) = reported["cost"].as_f64()
    {
        usage.cost.total = billed;
    }
    usage
}

fn build_body(model: &Model, context: &Context, options: &StreamOptions) -> Value {
    let dialect = Dialect::of(model);
    let mut messages = Vec::new();
    if !context.system_prompt.is_empty() {
        let role = if model.reasoning && dialect.developer_role { "developer" } else { "system" };
        messages.push(json!({"role": role, "content": context.system_prompt}));
    }
    messages.extend(convert_messages(model, &context.messages, &dialect));
    let mut tools: Vec<Value> = context
        .tools
        .iter()
        .map(|tool| {
            let mut function =
                json!({"name": tool.name, "description": tool.description, "parameters": tool.parameters});
            if dialect.strict_field {
                function["strict"] = json!(false);
            }
            json!({"type": "function", "function": function})
        })
        .collect();
    if dialect.anthropic_cache && options.cache != CacheRetention::None {
        add_cache_markers(&mut messages, &mut tools);
    }

    let mut body = json!({"model": model.id, "messages": messages, "stream": true});
    if model.compat_flag("supportsUsageInStreaming").unwrap_or(true) {
        body["stream_options"] = json!({"include_usage": true});
    }
    if dialect.store {
        body["store"] = json!(false);
    }
    if options.cache != CacheRetention::None
        && model.base_url.contains("api.openai.com")
        && let Some(session) = &options.session_id
    {
        body["prompt_cache_key"] = json!(session);
    }
    if let Some(limit) = options.max_tokens {
        body[dialect.max_tokens_field.as_str()] = json!(limit);
    }
    if let Some(temperature) = options.temperature {
        body["temperature"] = json!(temperature);
    }
    if !tools.is_empty() {
        body["tools"] = json!(tools);
        if model.compat_flag("zaiToolStream").unwrap_or(false) {
            body["tool_stream"] = json!(true);
        }
    }
    if model.reasoning {
        add_thinking(&mut body, model, &dialect, options.thinking);
    }
    body
}

/// Every vendor has its own switch for reasoning.
fn add_thinking(body: &mut Value, model: &Model, dialect: &Dialect, level: ThinkingLevel) {
    let on = level != ThinkingLevel::Off;
    let effort = model.effort(level);
    let mut send_effort = on && dialect.reasoning_effort;
    match dialect.thinking_format.as_str() {
        "zai" => {
            body["thinking"] = if on {
                json!({"type": "enabled", "clear_thinking": false})
            } else {
                json!({"type": "disabled"})
            };
        }
        "deepseek" => {
            if on || !model.thinking_is_mandatory() {
                body["thinking"] = json!({"type": if on { "enabled" } else { "disabled" }});
            }
        }
        "qwen" => body["enable_thinking"] = json!(on),
        "qwen-chat-template" => {
            body["chat_template_kwargs"] = json!({"enable_thinking": on, "preserve_thinking": true});
            send_effort = false;
        }
        "together" => body["reasoning"] = json!({"enabled": on}),
        "openrouter" => {
            if on {
                body["reasoning"] = json!({"effort": effort});
            } else if !model.thinking_is_mandatory() {
                body["reasoning"] = json!({"effort": model.off_value().unwrap_or("none")});
            }
            send_effort = false;
        }
        "string-thinking" => {
            if on {
                body["thinking"] = json!(effort);
            } else if !model.thinking_is_mandatory() {
                body["thinking"] = json!(model.off_value().unwrap_or("none"));
            }
            send_effort = false;
        }
        _ => {
            if let Some(value) = model.off_value().filter(|_| !on && dialect.reasoning_effort) {
                body["reasoning_effort"] = json!(value);
            }
        }
    }
    if send_effort {
        body["reasoning_effort"] = json!(effort);
    }
}

/// Anthropic models behind an OpenAI-style API only cache what is marked.
fn add_cache_markers(messages: &mut [Value], tools: &mut [Value]) {
    let marker = json!({"type": "ephemeral"});
    let mark_text = |message: &mut Value| -> bool {
        if let Some(text) = message["content"].as_str().filter(|text| !text.is_empty()) {
            message["content"] = json!([{"type": "text", "text": text, "cache_control": marker}]);
            return true;
        }
        let text_part = message["content"]
            .as_array_mut()
            .and_then(|parts| parts.iter_mut().rev().find(|part| part["type"] == "text"));
        text_part.map(|part| part["cache_control"] = marker.clone()).is_some()
    };
    if let Some(system) = messages.first_mut().filter(|message| message["role"] != "user") {
        mark_text(system);
    }
    if let Some(tool) = tools.last_mut() {
        tool["cache_control"] = marker.clone();
    }
    for message in messages.iter_mut().rev() {
        if message["role"] != "tool" && mark_text(message) {
            break;
        }
    }
}

fn image(data: &str, mime_type: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": format!("data:{mime_type};base64,{data}")}})
}

fn convert_messages(model: &Model, messages: &[Message], dialect: &Dialect) -> Vec<Value> {
    // Responses API ids look like `call_id|item_id` and may be hundreds of characters long.
    let prepared = prepare_messages(messages, model, |id| {
        let plain = plain_id(id, usize::MAX);
        if plain.len() <= 40 { plain } else { short_id(&plain) }
    });
    let mut converted = Vec::new();
    for batch in split_batches(prepared) {
        match batch {
            Batch::User(content) => converted.extend(user_message(&content)),
            Batch::Assistant(message) => converted.extend(assistant_message(model, &message, dialect)),
            Batch::ToolResults(results) => {
                let mut images = vec![json!({"type": "text", "text": "Images from the tool results above:"})];
                for result in &results {
                    let text = content_text(&result.content);
                    let has_image = result.content.iter().any(|block| matches!(block, Content::Image { .. }));
                    let text = match (text.trim().is_empty(), has_image) {
                        (false, _) => text,
                        (true, true) => "(see attached image)".into(),
                        (true, false) => "(no output)".into(),
                    };
                    converted
                        .push(json!({"role": "tool", "tool_call_id": result.tool_call_id, "content": text}));
                    images.extend(result.content.iter().filter_map(|block| match block {
                        Content::Image { data, mime_type } => Some(image(data, mime_type)),
                        _ => None,
                    }));
                }
                if images.len() > 1 {
                    converted.push(json!({"role": "user", "content": images}));
                }
            }
        }
    }
    converted
}

/// Shortens an id to 40 characters while keeping different ids different.
fn short_id(id: &str) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    id.hash(&mut hasher);
    format!("{}_{:08x}", &id[..31], hasher.finish() as u32)
}

fn user_message(content: &[Content]) -> Option<Value> {
    let parts: Vec<Value> = content
        .iter()
        .filter_map(|block| match block {
            Content::Text { text, .. } if !text.is_empty() => Some(json!({"type": "text", "text": text})),
            Content::Image { data, mime_type } => Some(image(data, mime_type)),
            _ => None,
        })
        .collect();
    match parts.as_slice() {
        [] => None,
        // The simplest form is the one every server accepts.
        [only] if only["type"] == "text" => Some(json!({"role": "user", "content": only["text"]})),
        _ => Some(json!({"role": "user", "content": parts})),
    }
}

fn assistant_message(model: &Model, message: &AssistantMessage, dialect: &Dialect) -> Option<Value> {
    let text: String = message.content.iter().filter_map(Content::as_text).collect();
    let calls: Vec<Value> = message
        .tool_calls()
        .map(|call| {
            let arguments = Value::Object(call.arguments.clone()).to_string();
            json!({"id": call.id, "type": "function", "function": {"name": call.name, "arguments": arguments}})
        })
        .collect();
    if text.trim().is_empty() && calls.is_empty() {
        return None;
    }
    let mut converted = json!({"role": "assistant", "content": null});
    if !text.trim().is_empty() {
        converted["content"] = json!(text);
    } else if dialect.non_null_content {
        converted["content"] = json!("");
    }
    if !calls.is_empty() {
        converted["tool_calls"] = json!(calls);
    }
    let mut reasoning = Vec::new();
    let mut signature = None;
    for block in &message.content {
        if let Content::Thinking { thinking, thinking_signature, .. } = block {
            signature = signature.or(thinking_signature.as_deref());
            if !thinking.trim().is_empty() {
                reasoning.push(thinking.as_str());
            }
        }
    }
    if let Some(signature) = signature {
        if let Ok(details @ Value::Array(_)) = serde_json::from_str::<Value>(signature) {
            converted["reasoning_details"] = details;
        } else if REASONING_FIELDS.contains(&signature) && !reasoning.is_empty() {
            converted[signature] = json!(reasoning.join("\n"));
        }
    }
    if dialect.needs_reasoning_content && model.reasoning && converted.get("reasoning_content").is_none() {
        converted["reasoning_content"] = json!("");
    }
    Some(converted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(provider: &str) -> Model {
        Model {
            id: "m".into(),
            api: "openai-completions".into(),
            provider: provider.into(),
            reasoning: true,
            ..Default::default()
        }
    }

    fn body(provider: &str, thinking: ThinkingLevel) -> Value {
        let options = StreamOptions { thinking, max_tokens: Some(5), ..Default::default() };
        build_body(&model(provider), &Context { system_prompt: "s".into(), ..Default::default() }, &options)
    }

    #[test]
    fn speaks_each_vendors_dialect() {
        let openai = body("openai", ThinkingLevel::High);
        assert_eq!(openai["messages"][0]["role"], "developer");
        assert_eq!(openai["reasoning_effort"], "high");
        assert_eq!(openai["max_completion_tokens"], 5);
        let deepseek = body("deepseek", ThinkingLevel::Off);
        assert_eq!(deepseek["messages"][0]["role"], "system");
        assert_eq!(deepseek["thinking"]["type"], "disabled");
        assert_eq!(deepseek["max_tokens"], 5);
        assert_eq!(body("openrouter", ThinkingLevel::Low)["reasoning"]["effort"], "low");
    }

    #[test]
    fn replays_reasoning_in_the_field_it_came_from() {
        let message = |signature: &str| AssistantMessage {
            content: vec![
                Content::Thinking {
                    thinking: "why".into(),
                    thinking_signature: Some(signature.into()),
                    redacted: false,
                },
                Content::text("answer"),
            ],
            ..Default::default()
        };
        let model = model("openrouter");
        let dialect = Dialect::of(&model);
        let field = assistant_message(&model, &message("reasoning"), &dialect).unwrap();
        assert_eq!(field["reasoning"], "why");
        let details =
            assistant_message(&model, &message(r#"[{"type":"reasoning.text","text":"why"}]"#), &dialect)
                .unwrap();
        assert_eq!(details["reasoning_details"][0]["text"], "why");
        assert!(details.get("reasoning").is_none());
    }

    #[test]
    fn joins_reasoning_detail_pieces() {
        let mut details = Vec::new();
        append_detail(&mut details, &json!({"type": "reasoning.text", "index": 0, "text": "a"}));
        append_detail(&mut details, &json!({"type": "reasoning.text", "index": 0, "text": "b"}));
        append_detail(&mut details, &json!({"type": "reasoning.text", "index": 0, "signature": "s"}));
        append_detail(&mut details, &json!({"type": "reasoning.encrypted", "data": "x"}));
        assert_eq!(details.len(), 2);
        assert_eq!(details[0]["text"], "ab");
        assert_eq!(details[0]["signature"], "s");
    }
}
