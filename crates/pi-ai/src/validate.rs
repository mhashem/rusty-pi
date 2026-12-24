//! Checks tool arguments against the subset of JSON Schema that tool definitions use.

use serde_json::{Number, Value};

use crate::types::{JsonObject, ToolCall, ToolDef};

/// Returns the call's arguments with harmless type mistakes fixed (`"5"` for a number, for
/// example), or an error text the model can act on.
pub fn validate_arguments(tool: &ToolDef, call: &ToolCall) -> Result<JsonObject, String> {
    if let Some(error) = &call.arguments_error {
        return Err(error.clone());
    }
    let mut arguments = Value::Object(call.arguments.clone());
    let mut problems = Vec::new();
    check(&tool.parameters, &mut arguments, "", &mut problems);
    match arguments {
        Value::Object(arguments) if problems.is_empty() => Ok(arguments),
        _ => Err(format!(
            "Invalid arguments for tool \"{}\":\n{}\n\nReceived:\n{}",
            tool.name,
            problems.iter().map(|problem| format!("  - {problem}")).collect::<Vec<_>>().join("\n"),
            serde_json::to_string_pretty(&call.arguments).unwrap_or_default(),
        )),
    }
}

fn check(schema: &Value, value: &mut Value, path: &str, problems: &mut Vec<String>) {
    let label = if path.is_empty() { "arguments" } else { path };
    if let Some(expected) = schema.get("type").and_then(Value::as_str) {
        coerce(expected, value);
        if !has_type(expected, value) {
            problems.push(format!("{label}: expected {expected}"));
            return;
        }
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array)
        && !allowed.contains(value)
    {
        problems.push(format!("{label}: expected one of {}", Value::Array(allowed.clone())));
    }
    match value {
        Value::Object(object) => {
            let properties = schema.get("properties").and_then(Value::as_object);
            let required: Vec<&str> = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|names| names.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            // Models often send null for an optional parameter they mean to leave out.
            object.retain(|name, value| !value.is_null() || required.contains(&name.as_str()));
            for name in required {
                if !object.contains_key(name) {
                    problems.push(format!("{label}: missing required property \"{name}\""));
                }
            }
            for (name, schema) in properties.into_iter().flatten() {
                if let Some(value) = object.get_mut(name) {
                    let path = if path.is_empty() { name.clone() } else { format!("{path}.{name}") };
                    check(schema, value, &path, problems);
                }
            }
        }
        Value::Array(items) => {
            if let Some(schema) = schema.get("items") {
                for (index, item) in items.iter_mut().enumerate() {
                    check(schema, item, &format!("{path}[{index}]"), problems);
                }
            }
        }
        _ => {}
    }
}

fn has_type(expected: &str, value: &Value) -> bool {
    match expected {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.as_f64().is_some_and(|number| number.fract() == 0.0),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    }
}

fn coerce(expected: &str, value: &mut Value) {
    let fixed = match (expected, &*value) {
        ("number" | "integer", Value::String(text)) => {
            let text = text.trim();
            text.parse::<i64>()
                .ok()
                .map(Value::from)
                .or_else(|| text.parse().ok().and_then(Number::from_f64).map(Value::Number))
        }
        ("boolean", Value::String(text)) => text.trim().parse::<bool>().ok().map(Value::Bool),
        ("string", Value::Number(number)) => Some(Value::String(number.to_string())),
        ("string", Value::Bool(flag)) => Some(Value::String(flag.to_string())),
        _ => None,
    };
    if let Some(fixed) = fixed {
        *value = fixed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(arguments: Value) -> Result<JsonObject, String> {
        let tool = ToolDef {
            name: "read".into(),
            description: String::new(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {"type": "string"},
                    "limit": {"type": "number"},
                    "edits": {"type": "array", "items": {"type": "object", "required": ["a"]}}
                }
            }),
        };
        let arguments = arguments.as_object().unwrap().clone();
        validate_arguments(&tool, &ToolCall { arguments, ..Default::default() })
    }

    #[test]
    fn coerces_and_drops_nulls() {
        let fixed = run(json!({"path": "a", "limit": "5"})).unwrap();
        assert_eq!(fixed["limit"], 5);
        assert!(!run(json!({"path": "a", "limit": null})).unwrap().contains_key("limit"));
    }

    #[test]
    fn names_every_problem() {
        let error = run(json!({"limit": "many", "edits": [{}]})).unwrap_err();
        assert!(error.contains("missing required property \"path\""), "{error}");
        assert!(error.contains("limit: expected number"), "{error}");
        assert!(error.contains("edits[0]: missing required property \"a\""), "{error}");
    }
}
