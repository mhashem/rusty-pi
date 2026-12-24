//! Provider failures and what to do about them.

use std::sync::OnceLock;

use regex::{Regex, RegexBuilder};

use crate::types::{AssistantMessage, StopReason};

#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}")]
pub struct ProviderError {
    pub status: Option<u16>,
    pub message: String,
    pub aborted: bool,
    /// The request never got an answer.
    pub(crate) network: bool,
}

impl ProviderError {
    pub fn other(message: impl Into<String>) -> Self {
        Self { status: None, message: message.into(), aborted: false, network: false }
    }

    pub(crate) fn aborted() -> Self {
        Self { aborted: true, ..Self::other("Request was aborted") }
    }

    pub(crate) fn http(status: u16, body: &str) -> Self {
        let message = if body.is_empty() { format!("{status}") } else { format!("{status} {body}") };
        Self { status: Some(status), ..Self::other(message) }
    }

    pub(crate) fn network(error: reqwest::Error) -> Self {
        // reqwest's own text is only "error sending request"; the reason sits in the sources. The
        // URL is left out because some providers accept keys in it.
        let error = error.without_url();
        let mut message = error.to_string();
        let mut source = std::error::Error::source(&error);
        while let Some(inner) = source {
            message.push_str(&format!(": {inner}"));
            source = inner.source();
        }
        Self { network: true, ..Self::other(format!("Connection error: {message}")) }
    }

    /// Whether sending the same request again right away may help.
    pub(crate) fn worth_resending(&self) -> bool {
        if is_account_limit(&self.message) {
            return false;
        }
        self.network || self.status.is_some_and(|status| matches!(status, 408 | 409 | 429 | 500..))
    }
}

fn pattern(cell: &'static OnceLock<Regex>, alternatives: &[&str]) -> &'static Regex {
    cell.get_or_init(|| {
        RegexBuilder::new(&alternatives.join("|")).case_insensitive(true).build().expect("valid pattern")
    })
}

/// Quota and billing limits also arrive as HTTP 429, but waiting a few seconds never fixes them.
fn is_account_limit(message: &str) -> bool {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    pattern(
        &PATTERN,
        &[
            "insufficient_quota",
            "quota exceeded",
            "billing",
            "out of budget",
            "available balance",
            "usage ?limit",
        ],
    )
    .is_match(message)
}

/// Whether a failed response is likely to succeed when the turn is retried.
pub fn is_retryable(message: &AssistantMessage) -> bool {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    let Some(error) = message.error_message.as_deref() else { return false };
    if message.stop_reason != StopReason::Error || is_account_limit(error) || is_context_overflow(message) {
        return false;
    }
    pattern(
        &PATTERN,
        &[
            r"\b(429|500|502|503|504|520|524|525|529)\b",
            "overloaded",
            "at capacity",
            "high demand",
            "rate.?limit",
            "too many requests",
            "unavailable",
            "(server|internal|network|connection|api).?error",
            "connection.?(refused|reset|lost|closed)",
            "returned.?(an.?)?error",
            "timed? ?out",
            "stream ended",
            "ended without",
            "unexpected eof",
            "schema_enforcement_failed",
            "malformed_",
            "retry your request",
            "retry delay",
            "resource.?exhausted",
        ],
    )
    .is_match(error)
}

/// Whether the request was refused because the conversation no longer fits the model.
pub fn is_context_overflow(message: &AssistantMessage) -> bool {
    static PATTERN: OnceLock<Regex> = OnceLock::new();
    let Some(error) = message.error_message.as_deref() else { return false };
    // Tokens-per-minute limits talk about token counts too, but compacting does not lift them.
    let throttled = error.to_lowercase().contains("rate limit") || error.starts_with("429");
    message.stop_reason == StopReason::Error
        && !throttled
        && pattern(
            &PATTERN,
            &[
                "(prompt|input) (is )?too (long|large)",
                "prompt exceeds",
                "body exceeds",
                "request_too_large",
                r"^413\b",
                "exceeds? .{0,40}(context|maximum) ?(window|length|size|number of tokens|allowed)",
                "exceeds .{0,20}available context",
                "maximum (context|prompt) length",
                "context.?(window|length).?exceeded",
                "input token count",
                "longer than the model's context",
                "reduce the length of the messages",
                "prompt token count of",
                "greater than the context length",
                "(exceeded|exceeds) .{0,20}token limit",
                "token limit exceeded",
                "context window exceeds",
            ],
        )
        .is_match(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed(text: &str) -> AssistantMessage {
        AssistantMessage {
            stop_reason: StopReason::Error,
            error_message: Some(text.into()),
            ..Default::default()
        }
    }

    #[test]
    fn separates_transient_failures_from_limits_and_overflow() {
        for text in
            ["529 overloaded_error", "429 rate_limit_error", "Connection error: reset", "Stream ended early"]
        {
            assert!(is_retryable(&failed(text)), "{text}");
        }
        for text in ["401 invalid x-api-key", "429 insufficient_quota", "400 bad request id 5001"] {
            assert!(!is_retryable(&failed(text)), "{text}");
        }
        for text in [
            "400 prompt is too long: 213462 tokens > 200000 maximum",
            "Your input exceeds the context window of this model",
            "The input token count (1196265) exceeds the maximum number of tokens allowed (1048575)",
            "This model's maximum prompt length is 131072 but the request contains 537812 tokens",
        ] {
            assert!(is_context_overflow(&failed(text)), "{text}");
            assert!(!is_retryable(&failed(text)), "{text}");
        }
    }
}
