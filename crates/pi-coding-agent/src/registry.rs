//! All models the user can pick: the bundled catalog plus `models.json`.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use pi_ai::{Catalog, Model, ThinkingLevel};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::auth::{Auth, resolve};
use crate::paths::AgentDir;
use crate::store;

/// One provider in `models.json`. Without `models` it only changes a built-in provider.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ProviderConfig {
    base_url: Option<String>,
    api: Option<String>,
    api_key: Option<String>,
    headers: HashMap<String, String>,
    compat: Map<String, Value>,
    models: Vec<Model>,
    /// Changes to built-in models, by id.
    model_overrides: HashMap<String, Map<String, Value>>,
}

pub struct Registry {
    models: Vec<Model>,
    providers: HashMap<String, ProviderConfig>,
    pub auth: Auth,
}

/// A model together with the thinking level typed after it, as in `opus:high`.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub model: Model,
    pub thinking: Option<ThinkingLevel>,
}

/// What to start with when nothing is configured. The first one with a key is used.
const PREFERRED: &[(&str, &str)] = &[
    ("anthropic", "claude-opus-5-5"),
    ("openai", "gpt-6.2-sol"),
    ("google", "gemini-4-argon"),
    ("openrouter", "moonshotai/kimi-k2.7-code"),
    ("deepseek", "deepseek-v4-pro"),
    ("xai", "grok-4.7"),
    ("zai", "glm-5.3"),
    ("groq", "openai/gpt-oss-120b"),
];

impl Registry {
    pub fn load(dir: &AgentDir) -> Result<Self> {
        let path = dir.join("models.json");
        let file = store::read_object(&path)?;
        let providers: HashMap<String, ProviderConfig> = match file.get("providers") {
            Some(providers) => serde_json::from_value(providers.clone())
                .with_context(|| format!("There is a mistake in {}", path.display()))?,
            None => HashMap::new(),
        };
        let mut models = Catalog::models().to_vec();
        for (name, config) in &providers {
            for model in models.iter_mut().filter(|model| model.provider == *name) {
                if let Some(url) = &config.base_url {
                    model.base_url.clone_from(url);
                }
                model.compat.extend(config.compat.clone());
                if let Some(changes) = config.model_overrides.get(&model.id) {
                    let mut value = serde_json::to_value(&*model)?;
                    if let Some(fields) = value.as_object_mut() {
                        fields.extend(changes.clone());
                    }
                    *model = serde_json::from_value(value).with_context(|| {
                        format!("Invalid override for {name}/{} in {}", model.id, path.display())
                    })?;
                }
            }
            for custom in &config.models {
                let model = custom_model(name, config, custom)
                    .with_context(|| format!("There is a mistake in {}", path.display()))?;
                models.retain(|known| known.provider != *name || known.id != model.id);
                models.push(model);
            }
        }
        Ok(Self { models, providers, auth: Auth::new(dir) })
    }

    pub fn models(&self) -> &[Model] {
        &self.models
    }

    fn configured_key(&self, provider: &str) -> Option<&str> {
        self.providers.get(provider)?.api_key.as_deref()
    }

    pub fn has_key(&self, provider: &str) -> bool {
        self.auth.has_key(provider, self.configured_key(provider))
    }

    /// Models that can be used right now.
    pub fn available(&self) -> Vec<&Model> {
        let mut known: HashMap<&str, bool> = HashMap::new();
        self.models
            .iter()
            .filter(|model| *known.entry(&model.provider).or_insert_with(|| self.has_key(&model.provider)))
            .collect()
    }

    /// Key and extra headers for a request.
    pub fn credentials(&self, provider: &str) -> Result<(Option<String>, HashMap<String, String>)> {
        let key = self.auth.key(provider, self.configured_key(provider))?;
        let mut headers = HashMap::new();
        for (name, value) in self.providers.get(provider).into_iter().flat_map(|config| &config.headers) {
            headers.insert(name.clone(), resolve(value)?);
        }
        Ok((key, headers))
    }

    /// Finds the model the user means. Exact ids win, then models with a key, then the shortest
    /// matching id. Matches from several equally good models are reported instead of guessed.
    pub fn find(&self, text: &str, provider: Option<&str>) -> Result<Selection> {
        // An id may contain a colon itself, so the whole text is tried first.
        if let Some(model) = self.find_model(text, provider)? {
            return Ok(Selection { model, thinking: None });
        }
        if let Some((name, level)) = text.rsplit_once(':')
            && let Ok(level) = level.parse()
            && let Some(model) = self.find_model(name, provider)?
        {
            return Ok(Selection { model, thinking: Some(level) });
        }
        bail!("No model matches \"{text}\". Run with --list-models to see what there is.")
    }

    fn find_model(&self, text: &str, provider: Option<&str>) -> Result<Option<Model>> {
        let text = text.to_lowercase();
        let candidates: Vec<&Model> =
            self.models.iter().filter(|model| provider.is_none_or(|name| model.provider == name)).collect();
        let pick = |matches: Vec<&Model>| -> Result<Option<Model>> {
            let usable: Vec<&Model> =
                matches.iter().copied().filter(|model| self.has_key(&model.provider)).collect();
            let matches = if usable.is_empty() { matches } else { usable };
            let preferred = matches.iter().find(|model| PREFERRED.contains(&(&model.provider, &model.id)));
            match (matches.as_slice(), preferred) {
                ([], _) => Ok(None),
                ([only], _) | (_, Some(only)) => Ok(Some((*only).clone())),
                _ => {
                    let names: Vec<String> = matches.iter().take(8).map(|model| model.reference()).collect();
                    bail!("Several models match \"{text}\": {}", names.join(", "))
                }
            }
        };
        let filtered = |test: &dyn Fn(&Model) -> bool| -> Vec<&Model> {
            candidates.iter().copied().filter(|model| test(model)).collect()
        };
        let exact = filtered(&|model| model.reference().to_lowercase() == text);
        if let Some(model) = exact.first() {
            return Ok(Some((*model).clone()));
        }
        let same_id = filtered(&|model| model.id.to_lowercase() == text);
        if !same_id.is_empty() {
            return pick(same_id);
        }
        let partial = filtered(&|model| {
            model.reference().to_lowercase().contains(&text) || model.name.to_lowercase().contains(&text)
        });
        let with_key: Vec<&Model> =
            partial.iter().copied().filter(|model| self.has_key(&model.provider)).collect();
        let partial = if with_key.is_empty() { partial } else { with_key };
        // "sonnet" should find the newest Sonnet, not a dated or preview variant of it.
        let newest = partial.iter().map(|model| version(&model.id)).max();
        let newest: Vec<&Model> =
            partial.into_iter().filter(|model| Some(version(&model.id)) == newest).collect();
        let shortest = newest.iter().map(|model| model.id.len()).min();
        pick(newest.into_iter().filter(|model| Some(model.id.len()) == shortest).collect())
    }

    /// The model to start with when the user named none.
    pub fn default_model(&self, provider: Option<&str>, id: Option<&str>) -> Option<Model> {
        let configured = provider.zip(id).and_then(|(provider, id)| {
            self.models.iter().find(|model| model.provider == provider && model.id == id)
        });
        let available = self.available();
        let preferred = PREFERRED.iter().find_map(|(provider, id)| {
            available.iter().copied().find(|model| model.provider == *provider && model.id == *id)
        });
        configured.or(preferred).or(available.first().copied()).cloned()
    }

    /// Models matching any of the patterns, in pattern order. `*` stands for any text.
    pub fn matching(&self, patterns: &[String]) -> Result<Vec<Selection>> {
        let mut selected: Vec<Selection> = Vec::new();
        for pattern in patterns {
            let found = if pattern.contains('*') {
                let expression = regex::escape(&pattern.to_lowercase()).replace(r"\*", ".*");
                let expression = regex::Regex::new(&format!("^{expression}$"))?;
                let matches = |model: &Model| {
                    expression.is_match(&model.reference().to_lowercase())
                        || expression.is_match(&model.id.to_lowercase())
                };
                let available = self.available().into_iter().filter(|model| matches(model));
                available.map(|model| Selection { model: model.clone(), thinking: None }).collect()
            } else {
                vec![self.find(pattern, None)?]
            };
            for selection in found {
                if !selected.iter().any(|known| known.model.reference() == selection.model.reference()) {
                    selected.push(selection);
                }
            }
        }
        Ok(selected)
    }
}

/// Numbers in an id, for comparing versions. Long ones are dates and do not count.
fn version(id: &str) -> Vec<u32> {
    id.split(|c: char| !c.is_ascii_digit())
        .filter(|part| (1..=2).contains(&part.len()))
        .filter_map(|part| part.parse().ok())
        .collect()
}

fn custom_model(provider: &str, config: &ProviderConfig, custom: &Model) -> Result<Model> {
    let mut model = custom.clone();
    model.provider = provider.to_owned();
    if model.name.is_empty() {
        model.name.clone_from(&model.id);
    }
    if model.api.is_empty() {
        model.api = config.api.clone().unwrap_or_default();
    }
    if model.base_url.is_empty() {
        model.base_url = config.base_url.clone().unwrap_or_default();
    }
    if model.api.is_empty() || model.base_url.is_empty() {
        bail!("Provider \"{provider}\" needs \"baseUrl\" and \"api\" for its model \"{}\"", model.id);
    }
    let mut compat = config.compat.clone();
    compat.extend(model.compat);
    model.compat = compat;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry(models_json: &str) -> Result<Registry> {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("models.json"), models_json).unwrap();
        Registry::load(&AgentDir::new(temp.path()))
    }

    const OLLAMA: &str = r#"{"providers": {
        "ollama": {
            "baseUrl": "http://localhost:11434/v1", "api": "openai-completions", "apiKey": "ollama",
            "compat": {"supportsStore": false},
            "models": [{"id": "qwen2.5-coder:7b"}, {"id": "qwen2.5-coder:32b"}, {"id": "zz-thinker-9", "reasoning": true}]
        },
        "anthropic": {"baseUrl": "https://proxy.example.com", "modelOverrides": {"claude-opus-5-5": {"contextWindow": 5}}}
    }}"#;

    #[test]
    fn adds_custom_providers_and_overrides_built_in_ones() {
        let registry = registry(OLLAMA).unwrap();
        let found = registry.find("ollama/qwen2.5-coder:7b", None).unwrap();
        assert_eq!(found.model.base_url, "http://localhost:11434/v1");
        assert_eq!(found.model.context_window, 128_000);
        assert_eq!(found.model.compat["supportsStore"], false);
        assert!(registry.has_key("ollama"));
        assert_eq!(registry.credentials("ollama").unwrap().0.as_deref(), Some("ollama"));
        let claude = registry.find("anthropic/claude-opus-5-5", None).unwrap().model;
        assert_eq!((claude.base_url.as_str(), claude.context_window), ("https://proxy.example.com", 5));
    }

    #[test]
    fn finds_by_part_of_the_name_with_a_thinking_level() {
        let registry = registry(OLLAMA).unwrap();
        let found = registry.find("thinker:high", None).unwrap();
        assert_eq!((found.model.id.as_str(), found.thinking), ("zz-thinker-9", Some(ThinkingLevel::High)));
        let error = registry.find("no-such-model", None).unwrap_err();
        assert!(error.to_string().contains("--list-models"));
    }

    #[test]
    fn ambiguous_names_are_reported() {
        let json = r#"{"providers": {
            "a": {"baseUrl": "http://a", "api": "x", "apiKey": "k", "models": [{"id": "twin-zz"}]},
            "b": {"baseUrl": "http://b", "api": "x", "apiKey": "k", "models": [{"id": "twin-zz"}]}
        }}"#;
        let error = registry(json).unwrap().find("twin-zz", None).unwrap_err().to_string();
        assert!(error.contains("a/twin-zz") && error.contains("b/twin-zz"), "{error}");
    }

    #[test]
    fn partial_names_prefer_the_newest_version() {
        let json = r#"{"providers": {"p": {"baseUrl": "http://p", "api": "x", "apiKey": "k", "models": [
            {"id": "zork-4-5-20250929"}, {"id": "zork-5-6"}, {"id": "zork-5-5"}, {"id": "zork-5-6-preview"}
        ]}}}"#;
        assert_eq!(registry(json).unwrap().find("zork", None).unwrap().model.id, "zork-5-6");
    }

    #[test]
    fn incomplete_providers_are_explained() {
        let error = registry(r#"{"providers": {"x": {"models": [{"id": "m"}]}}}"#).err().unwrap();
        assert!(format!("{error:#}").contains("needs \"baseUrl\""), "{error:#}");
    }

    #[test]
    fn default_models_exist_in_the_catalog() {
        for (provider, id) in PREFERRED {
            assert!(Catalog::find(provider, id).is_some(), "{provider}/{id}");
        }
    }

    #[test]
    fn patterns_select_available_models() {
        let selected =
            registry(OLLAMA).unwrap().matching(&["ollama/qwen*".into(), "thinker:low".into()]).unwrap();
        let names: Vec<&str> = selected.iter().map(|selection| selection.model.id.as_str()).collect();
        assert_eq!(names, ["qwen2.5-coder:7b", "qwen2.5-coder:32b", "zz-thinker-9"]);
    }
}
