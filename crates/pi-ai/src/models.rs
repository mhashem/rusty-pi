//! Model metadata, the bundled catalog, thinking levels and pricing.

use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::types::Usage;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ThinkingLevel {
    pub const ALL: [Self; 7] =
        [Self::Off, Self::Minimal, Self::Low, Self::Medium, Self::High, Self::Xhigh, Self::Max];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ThinkingLevel {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        Self::ALL.into_iter().find(|level| level.as_str() == text).ok_or(())
    }
}

/// USD per million tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Rates {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Pricing {
    #[serde(flatten)]
    pub base: Rates,
    /// Rates for the whole request once its input passes a threshold.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tiers: Vec<PriceTier>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PriceTier {
    pub input_tokens_above: u64,
    #[serde(flatten)]
    pub rates: Rates,
}

fn text_only() -> Vec<String> {
    vec!["text".into()]
}
fn default_context_window() -> u64 {
    128_000
}
fn default_max_tokens() -> u64 {
    16_384
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// Wire protocol, for example `anthropic-messages`.
    #[serde(default)]
    pub api: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub reasoning: bool,
    /// Accepted input kinds: `text`, `image`.
    #[serde(default = "text_only")]
    pub input: Vec<String>,
    #[serde(default)]
    pub cost: Pricing,
    #[serde(default = "default_context_window")]
    pub context_window: u64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u64,
    /// Value to send for a level. `null` hides the level; a missing key uses the level's own name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level_map: Option<HashMap<ThinkingLevel, Option<String>>>,
    /// Provider quirks, using pi's names (`supportsStore`, `maxTokensField`, ...).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub compat: Map<String, Value>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub headers: HashMap<String, String>,
}

impl Model {
    /// `provider/id`, the form used on the command line and in settings.
    pub fn reference(&self) -> String {
        format!("{}/{}", self.provider, self.id)
    }

    pub fn accepts_images(&self) -> bool {
        self.input.iter().any(|kind| kind == "image")
    }

    pub(crate) fn compat_flag(&self, name: &str) -> Option<bool> {
        self.compat.get(name).and_then(Value::as_bool)
    }

    pub(crate) fn compat_str(&self, name: &str) -> Option<&str> {
        self.compat.get(name).and_then(Value::as_str)
    }

    fn mapped(&self, level: ThinkingLevel) -> Option<&Option<String>> {
        self.thinking_level_map.as_ref()?.get(&level)
    }

    /// The model cannot run without thinking.
    pub(crate) fn thinking_is_mandatory(&self) -> bool {
        matches!(self.mapped(ThinkingLevel::Off), Some(None))
    }

    /// Provider value for a level: the catalog's mapping, else the level's own name.
    pub(crate) fn effort(&self, level: ThinkingLevel) -> String {
        match self.mapped(level) {
            Some(Some(value)) => value.clone(),
            _ => level.to_string(),
        }
    }

    /// Provider value for "off", when the catalog names one.
    pub(crate) fn off_value(&self) -> Option<&str> {
        self.mapped(ThinkingLevel::Off)?.as_deref()
    }

    pub fn thinking_levels(&self) -> Vec<ThinkingLevel> {
        if !self.reasoning {
            return vec![ThinkingLevel::Off];
        }
        ThinkingLevel::ALL
            .into_iter()
            .filter(|&level| match self.mapped(level) {
                Some(value) => value.is_some(),
                // The top two levels are only offered when the catalog says so.
                None => level < ThinkingLevel::Xhigh,
            })
            .collect()
    }

    /// The nearest supported level, preferring a higher one.
    pub fn clamp_thinking(&self, wanted: ThinkingLevel) -> ThinkingLevel {
        let levels = self.thinking_levels();
        let above = levels.iter().find(|&&level| level >= wanted);
        above.or(levels.last()).copied().unwrap_or_default()
    }

    /// Fills in `usage.cost` from the catalog's prices.
    pub fn price(&self, usage: &mut Usage) {
        let input_tokens = usage.input + usage.cache_read + usage.cache_write;
        let rates = self
            .cost
            .tiers
            .iter()
            .filter(|tier| input_tokens > tier.input_tokens_above)
            .max_by_key(|tier| tier.input_tokens_above)
            .map_or(&self.cost.base, |tier| &tier.rates);
        let per_token = |rate: f64, tokens: u64| rate * tokens as f64 / 1e6;
        // Anthropic bills one-hour cache writes at twice the input price.
        let long_writes = usage.cache_write_1h.unwrap_or(0).min(usage.cache_write);
        usage.cost.input = per_token(rates.input, usage.input);
        usage.cost.output = per_token(rates.output, usage.output);
        usage.cost.cache_read = per_token(rates.cache_read, usage.cache_read);
        usage.cost.cache_write = per_token(rates.cache_write, usage.cache_write - long_writes)
            + per_token(rates.input * 2.0, long_writes);
        usage.cost.total =
            usage.cost.input + usage.cost.output + usage.cost.cache_read + usage.cost.cache_write;
    }
}

/// The models bundled with this build. `scripts/update_models.py` refreshes them.
pub struct Catalog;

impl Catalog {
    pub fn models() -> &'static [Model] {
        static MODELS: OnceLock<Vec<Model>> = OnceLock::new();
        MODELS.get_or_init(|| {
            serde_json::from_str(include_str!("../data/models.json"))
                .expect("the bundled model catalog is valid")
        })
    }

    pub fn find(provider: &str, id: &str) -> Option<&'static Model> {
        Self::models().iter().find(|model| model.provider == provider && model.id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_parses() {
        assert!(Catalog::models().len() > 1000);
        assert!(Catalog::models().iter().all(|model| model.context_window > 0));
    }

    #[test]
    fn clamps_to_the_next_supported_level() {
        let mut model = Model { reasoning: true, ..Default::default() };
        assert_eq!(model.clamp_thinking(ThinkingLevel::Max), ThinkingLevel::High);
        model.thinking_level_map =
            Some(HashMap::from([(ThinkingLevel::Off, None), (ThinkingLevel::Minimal, None)]));
        assert_eq!(model.clamp_thinking(ThinkingLevel::Off), ThinkingLevel::Low);
        model.reasoning = false;
        assert_eq!(model.clamp_thinking(ThinkingLevel::High), ThinkingLevel::Off);
    }

    #[test]
    fn uses_the_highest_matching_price_tier() {
        let rates = |input| Rates { input, ..Default::default() };
        let model = Model {
            cost: Pricing {
                base: rates(1.0),
                tiers: vec![
                    PriceTier { input_tokens_above: 100, rates: rates(2.0) },
                    PriceTier { input_tokens_above: 1000, rates: rates(4.0) },
                ],
            },
            ..Default::default()
        };
        let cost = |input| {
            let mut usage = Usage { input, ..Default::default() };
            model.price(&mut usage);
            usage.cost.total * 1e6
        };
        assert_eq!(cost(100).round(), 100.0);
        assert_eq!(cost(200).round(), 400.0);
        assert_eq!(cost(2000).round(), 8000.0);
    }
}
