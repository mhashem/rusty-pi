//! One module per wire protocol. Each has a `run` that sends the request and feeds the writer.

pub mod anthropic;
pub mod google;
pub mod openai_completions;
pub mod openai_responses;

use serde_json::Value;

use crate::errors::ProviderError;
use crate::models::Model;
use crate::types::StreamOptions;

/// The key, or a clear error. A key is optional when the caller sets its own auth header.
fn require_key<'a>(model: &Model, options: &'a StreamOptions) -> Result<Option<&'a str>, ProviderError> {
    let has_auth_header = options.headers.iter().any(|(name, value)| {
        value.is_some()
            && matches!(name.to_lowercase().as_str(), "authorization" | "x-api-key" | "x-goog-api-key")
    });
    match options.api_key.as_deref() {
        Some(key) if !key.is_empty() => Ok(Some(key)),
        _ if has_auth_header => Ok(None),
        _ => Err(ProviderError::other(format!("No API key for provider: {}", model.provider))),
    }
}

fn bearer(key: Option<&str>) -> Vec<(&'static str, String)> {
    key.map(|key| ("authorization", format!("Bearer {key}"))).into_iter().collect()
}

fn parse_event(data: &str) -> Result<Value, ProviderError> {
    serde_json::from_str(data).map_err(|error| {
        ProviderError::other(format!("Could not parse a stream event: {error}; data={data}"))
    })
}

fn tokens(value: &Value, pointer: &str) -> Option<u64> {
    value.pointer(pointer).and_then(Value::as_u64)
}
