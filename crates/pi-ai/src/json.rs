//! Reading JSON that a model is still writing, or wrote slightly wrong.

use serde_json::Value;

use crate::types::JsonObject;

/// Parses complete tool call arguments. No arguments at all counts as `{}`.
pub fn parse_arguments(text: &str) -> Result<JsonObject, String> {
    if text.trim().is_empty() {
        return Ok(JsonObject::new());
    }
    let parsed = serde_json::from_str(text)
        .or_else(|error| serde_json::from_str(&escape_control_characters(text)).map_err(|_| error));
    match parsed {
        Ok(Value::Object(arguments)) => Ok(arguments),
        Ok(_) => Err(format!("Tool arguments must be a JSON object. Received: {}", excerpt(text))),
        Err(error) => {
            Err(format!("Tool arguments are not valid JSON ({error}). Received: {}", excerpt(text)))
        }
    }
}

fn excerpt(text: &str) -> String {
    const LIMIT: usize = 2000;
    match text.char_indices().nth(LIMIT) {
        Some((end, _)) => format!("{}... [truncated]", &text[..end]),
        None => text.to_owned(),
    }
}

/// Some models put raw newlines and tabs inside strings. JSON wants them escaped.
fn escape_control_characters(text: &str) -> String {
    let mut fixed = String::with_capacity(text.len() + 16);
    let (mut in_string, mut escaped) = (false, false);
    for c in text.chars() {
        if in_string && c < ' ' {
            fixed.push_str(&format!("\\u{:04x}", c as u32));
            escaped = false;
            continue;
        }
        if escaped {
            escaped = false;
        } else if in_string && c == '\\' {
            escaped = true;
        } else if c == '"' {
            in_string = !in_string;
        }
        fixed.push(c);
    }
    fixed
}

/// Best guess at an object whose text is still arriving. Used to show tool calls as they stream.
pub fn parse_partial(text: &str) -> JsonObject {
    let mut closers = Vec::new();
    let (mut in_string, mut escaped) = (false, false);
    // Where the text could be cut and closed into valid JSON, with the brackets open there.
    let mut safe: Option<(usize, Vec<char>)> = None;
    for (index, c) in text.char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => closers.push('}'),
            '[' => closers.push(']'),
            '}' | ']' => {
                closers.pop();
            }
            ',' => safe = Some((index, closers.clone())),
            _ => {}
        }
        if matches!(c, '{' | '[' | '}' | ']') {
            safe = Some((index + 1, closers.clone()));
        }
    }
    let close = |head: &str, tail: &str, closers: &[char]| {
        let json: String = head.chars().chain(tail.chars()).chain(closers.iter().rev().copied()).collect();
        match serde_json::from_str(&escape_control_characters(&json)) {
            Ok(Value::Object(object)) => Some(object),
            _ => None,
        }
    };
    if in_string {
        // Drop an escape sequence that was cut in half.
        let cut = if escaped { text.len() - 1 } else { half_unicode_escape(text).unwrap_or(text.len()) };
        if let Some(object) = close(&text[..cut], "\"", &closers) {
            return object;
        }
    } else if let Some(object) = close(text, "", &closers) {
        return object;
    }
    safe.and_then(|(end, closers)| close(&text[..end], "", &closers)).unwrap_or_default()
}

fn half_unicode_escape(text: &str) -> Option<usize> {
    let start = text.rfind("\\u")?;
    (text.len() - start < 6).then_some(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn partial_objects_grow_with_the_text() {
        let partial = |text: &str| Value::Object(parse_partial(text));
        assert_eq!(partial(""), json!({}));
        assert_eq!(partial("{\"pa"), json!({}));
        assert_eq!(partial("{\"path\": \"src/ma"), json!({"path": "src/ma"}));
        assert_eq!(partial("{\"path\": \"a\", \"off"), json!({"path": "a"}));
        assert_eq!(partial("{\"path\": \"a\\"), json!({"path": "a"}));
        assert_eq!(partial("{\"path\": \"a\\u00"), json!({"path": "a"}));
        assert_eq!(partial("{\"e\": [{\"a\": \"x\"}, {\"a\": \"y"), json!({"e": [{"a": "x"}, {"a": "y"}]}));
        assert_eq!(partial("{\"n\": 12"), json!({"n": 12}));
        assert_eq!(partial("{\"n\": tr"), json!({}));
    }

    #[test]
    fn every_prefix_is_accepted() {
        let full = r#"{"path":"a\"bé\\","edits":[{"oldText":"x\ny","newText":""}],"n":-1.5e3,"b":true}"#;
        for (end, _) in full.char_indices() {
            parse_partial(&full[..end]);
        }
        assert_eq!(parse_partial(full), parse_arguments(full).unwrap());
    }

    #[test]
    fn repairs_raw_newlines_but_reports_garbage() {
        assert_eq!(parse_arguments("{\"a\":\"x\ny\"}").unwrap()["a"], "x\ny");
        assert!(parse_arguments("").unwrap().is_empty());
        assert!(parse_arguments("[1]").unwrap_err().contains("must be a JSON object"));
        assert!(parse_arguments("{\"a\":").unwrap_err().contains("not valid JSON"));
    }
}
