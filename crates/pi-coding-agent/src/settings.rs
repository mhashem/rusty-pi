//! `settings.json`, global and per project. Uses pi's names, and ignores the ones it does not know.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use pi_ai::ThinkingLevel;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::paths::{AgentDir, PROJECT_DIR};
use crate::store;

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub default_thinking_level: Option<ThinkingLevel>,
    /// Models that Ctrl+P cycles through. Patterns may contain `*`.
    pub enabled_models: Vec<String>,
    pub steering_mode: QueueSetting,
    pub follow_up_mode: QueueSetting,
    pub compaction: CompactionSettings,
    pub retry: RetrySettings,
    pub hide_thinking_block: bool,
    pub default_project_trust: ProjectTrust,
    /// Shell for the bash tool. Default: `bash` from the PATH.
    pub shell_path: Option<String>,
    /// Put in front of every command, for example to load a profile.
    pub shell_command_prefix: Option<String>,
    pub session_dir: Option<String>,
    /// `dark` or `light`.
    pub theme: Option<String>,
    /// Extra skill and prompt template files or folders.
    pub skills: Vec<String>,
    pub prompts: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QueueSetting {
    #[default]
    OneAtATime,
    All,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProjectTrust {
    #[default]
    Ask,
    Always,
    Never,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionSettings {
    pub enabled: bool,
    /// Compact when fewer than this many tokens are left.
    pub reserve_tokens: u64,
    /// How much of the recent conversation stays as it is.
    pub keep_recent_tokens: u64,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self { enabled: true, reserve_tokens: 16_384, keep_recent_tokens: 20_000 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RetrySettings {
    pub enabled: bool,
    pub max_retries: u32,
    /// Doubles with every attempt.
    pub base_delay_ms: u64,
}

impl Default for RetrySettings {
    fn default() -> Self {
        Self { enabled: true, max_retries: 3, base_delay_ms: 2000 }
    }
}

/// Settings that decide what may run or which files are trusted. A project cannot set them, not
/// even a trusted one.
const GLOBAL_ONLY: [&str; 2] = ["defaultProjectTrust", "sessionDir"];

fn global_path(dir: &AgentDir) -> PathBuf {
    dir.join("settings.json")
}

impl Settings {
    /// Loads the global settings and, for a trusted project, the project's on top.
    pub fn load(dir: &AgentDir, trusted_project: Option<&Path>) -> Result<Self> {
        let path = global_path(dir);
        let mut merged = store::read_object(&path)?;
        // Checked on its own first, so that a mistake is reported for the right file.
        parse(&merged, &path)?;
        if let Some(project) = trusted_project {
            let path = project.join(PROJECT_DIR).join("settings.json");
            let mut overrides = store::read_object(&path)?;
            overrides.retain(|name, _| !GLOBAL_ONLY.contains(&name.as_str()));
            parse(&overrides, &path)?;
            merge(&mut merged, overrides);
        }
        parse(&merged, &path)
    }

    /// Saves one global setting and leaves everything else in the file alone.
    pub fn save(dir: &AgentDir, name: &str, value: Value) -> Result<()> {
        store::update_object(&global_path(dir), |settings| {
            settings.insert(name.to_owned(), value);
        })
    }
}

fn parse(object: &Map<String, Value>, path: &Path) -> Result<Settings> {
    serde_json::from_value(Value::Object(object.clone()))
        .with_context(|| format!("There is a mistake in {}", path.display()))
}

/// Objects are merged key by key; everything else is replaced.
fn merge(base: &mut Map<String, Value>, overrides: Map<String, Value>) {
    for (name, value) in overrides {
        match (base.get_mut(&name), value) {
            (Some(Value::Object(old)), Value::Object(new)) => merge(old, new),
            (_, value) => {
                base.insert(name, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_settings_override_only_when_trusted() {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path().join("agent"));
        let project = temp.path().join("project");
        std::fs::create_dir_all(dir.path()).unwrap();
        std::fs::create_dir_all(project.join(".pi")).unwrap();
        let global = r#"{"compaction": {"reserveTokens": 5, "enabled": false}, "someExtension": 1}"#;
        std::fs::write(dir.join("settings.json"), global).unwrap();
        let local = r#"{"compaction": {"reserveTokens": 7}, "defaultProjectTrust": "always"}"#;
        std::fs::write(project.join(".pi/settings.json"), local).unwrap();

        let settings = Settings::load(&dir, None).unwrap();
        assert_eq!(settings.compaction.reserve_tokens, 5);
        let settings = Settings::load(&dir, Some(&project)).unwrap();
        assert_eq!((settings.compaction.reserve_tokens, settings.compaction.enabled), (7, false));
        assert_eq!(settings.default_project_trust, ProjectTrust::Ask);

        Settings::save(&dir, "theme", "light".into()).unwrap();
        let saved = std::fs::read_to_string(dir.join("settings.json")).unwrap();
        assert!(saved.contains("someExtension") && saved.contains("light"), "{saved}");
    }

    #[test]
    fn mistakes_name_the_file() {
        let temp = tempfile::tempdir().unwrap();
        let dir = AgentDir::new(temp.path());
        std::fs::write(dir.join("settings.json"), r#"{"retry": {"maxRetries": "many"}}"#).unwrap();
        let error = Settings::load(&dir, None).unwrap_err();
        assert!(format!("{error:#}").contains("settings.json"), "{error:#}");
    }
}
