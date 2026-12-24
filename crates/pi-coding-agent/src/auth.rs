//! API keys from `auth.json`, `models.json`, the environment and the command line.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;

use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::paths::AgentDir;
use crate::store;

pub struct Auth {
    path: PathBuf,
    /// From `--api-key`. Wins over everything else and is never saved.
    overrides: Mutex<HashMap<String, String>>,
}

impl Auth {
    pub fn new(dir: &AgentDir) -> Self {
        Self { path: dir.join("auth.json"), overrides: Mutex::default() }
    }

    pub fn set_override(&self, provider: &str, key: &str) {
        self.overrides.lock().unwrap().insert(provider.to_owned(), key.to_owned());
    }

    fn stored(&self, provider: &str) -> Result<Option<String>> {
        let entries = store::read_object(&self.path)?;
        let entry = entries.get(provider);
        // Subscription logins saved by pi have another type and cannot be used here.
        Ok(entry
            .filter(|entry| entry["type"] == "api_key")
            .and_then(|entry| entry["key"].as_str())
            .map(Into::into))
    }

    /// Whether a key is configured. Does not run commands, so it is cheap enough for lists.
    pub fn has_key(&self, provider: &str, configured: Option<&str>) -> bool {
        let usable = |value: &str| value.starts_with('!') || resolve(value).is_ok();
        self.overrides.lock().unwrap().contains_key(provider)
            || self.stored(provider).ok().flatten().is_some_and(|value| usable(&value))
            || configured.is_some_and(usable)
            || pi_ai::env::api_key(provider).is_some()
    }

    /// The key to use for a request. `configured` comes from `models.json`.
    pub fn key(&self, provider: &str, configured: Option<&str>) -> Result<Option<String>> {
        if let Some(key) = self.overrides.lock().unwrap().get(provider) {
            return Ok(Some(key.clone()));
        }
        if let Some(value) = self.stored(provider)?.as_deref().or(configured) {
            return resolve(value).map(Some);
        }
        Ok(pi_ai::env::api_key(provider))
    }

    pub fn save_key(&self, provider: &str, key: &str) -> Result<()> {
        store::update_object(&self.path, |entries| {
            entries.insert(provider.to_owned(), json!({"type": "api_key", "key": key}));
        })
    }

    /// Returns whether there was something to remove.
    pub fn remove(&self, provider: &str) -> Result<bool> {
        let mut removed = false;
        store::update_object(&self.path, |entries| removed = entries.shift_remove(provider).is_some())?;
        Ok(removed)
    }

    pub fn saved_providers(&self) -> Result<Vec<String>> {
        let entries = store::read_object(&self.path)?;
        Ok(entries
            .iter()
            .filter(|(_, entry): &(_, &Value)| entry["type"] == "api_key")
            .map(|(name, _)| name.clone())
            .collect())
    }
}

/// Resolves a configured value: `!command` runs a command and uses its output, `$NAME` and
/// `${NAME}` are environment variables, `$$` and `$!` are a literal `$` and `!`.
pub fn resolve(value: &str) -> Result<String> {
    if let Some(command) = value.strip_prefix('!') {
        return run(command);
    }
    let mut resolved = String::new();
    let mut rest = value;
    while let Some((before, after)) = rest.split_once('$') {
        resolved.push_str(before);
        if let Some(escaped) = after.chars().next().filter(|c| matches!(c, '$' | '!')) {
            resolved.push(escaped);
            rest = &after[1..];
            continue;
        }
        let braced = after.strip_prefix('{').and_then(|inner| inner.split_once('}'));
        let (name, tail) = braced.unwrap_or_else(|| {
            let end = after.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(after.len());
            after.split_at(end)
        });
        if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) {
            resolved.push('$');
            rest = after;
            continue;
        }
        match std::env::var(name) {
            Ok(value) if !value.is_empty() => resolved.push_str(&value),
            _ => bail!("Environment variable {name} is not set"),
        }
        rest = tail;
    }
    Ok(resolved + rest)
}

fn run(command: &str) -> Result<String> {
    let output =
        Command::new("sh").arg("-c").arg(command).stdin(Stdio::null()).stderr(Stdio::inherit()).output()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if !output.status.success() || text.is_empty() {
        // The command itself may contain secrets, so it is not repeated here.
        bail!("The configured command for the API key failed or printed nothing");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_variables_commands_and_escapes() {
        let path = std::env::var("PATH").unwrap();
        assert_eq!(resolve("a-$PATH").unwrap(), format!("a-{path}"));
        assert_eq!(resolve("${PATH}x").unwrap(), format!("{path}x"));
        assert_eq!(resolve("$$5 $!x $ 1").unwrap(), "$5 !x $ 1");
        assert_eq!(resolve("!echo key").unwrap(), "key");
        assert!(resolve("!false").is_err());
        assert!(resolve("$RUSTY_PI_SURELY_UNSET").is_err());
    }

    #[test]
    fn stored_keys_win_over_configured_ones_and_are_private() {
        let temp = tempfile::tempdir().unwrap();
        let auth = Auth::new(&AgentDir::new(temp.path()));
        assert_eq!(auth.key("nobody", Some("configured")).unwrap().as_deref(), Some("configured"));
        auth.save_key("nobody", "stored").unwrap();
        assert_eq!(auth.key("nobody", Some("configured")).unwrap().as_deref(), Some("stored"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(temp.path().join("auth.json")).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        auth.set_override("nobody", "flag");
        assert_eq!(auth.key("nobody", None).unwrap().as_deref(), Some("flag"));
        assert!(auth.remove("nobody").unwrap());
        assert!(auth.saved_providers().unwrap().is_empty());
    }
}
