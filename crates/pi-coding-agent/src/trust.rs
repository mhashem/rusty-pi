//! Whether a project's own `.pi` folder may be used.
//!
//! A repository can bring settings, skills and prompts that change what the agent does. They are
//! only loaded once the user agreed. `AGENTS.md` files are always read, as documentation.

use std::path::{Path, PathBuf};

use anyhow::Result;
use serde_json::Value;

use crate::paths::{AgentDir, PROJECT_DIR};
use crate::settings::ProjectTrust;
use crate::store;

/// Things in a project's folder that need trust.
const SENSITIVE: [&str; 5] = ["settings.json", "skills", "prompts", "SYSTEM.md", "APPEND_SYSTEM.md"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trust {
    Trusted,
    Untrusted,
    /// The user has to decide. Counts as untrusted where nobody can be asked.
    Undecided,
}

fn normalize(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_owned())
}

pub struct TrustStore(PathBuf);

impl TrustStore {
    pub fn new(dir: &AgentDir) -> Self {
        Self(dir.join("trust.json"))
    }

    /// `choice` comes from the command line and wins. Then the decision for the nearest folder
    /// counts, then the setting.
    pub fn check(&self, project: &Path, choice: Option<bool>, default: ProjectTrust) -> Result<Trust> {
        let decided = |trusted: bool| if trusted { Trust::Trusted } else { Trust::Untrusted };
        if let Some(choice) = choice {
            return Ok(decided(choice));
        }
        let project = normalize(project);
        let saved = store::read_object(&self.0)?;
        let nearest = project.ancestors().find_map(|folder| saved.get(folder.to_str()?)?.as_bool());
        if let Some(trusted) = nearest {
            return Ok(decided(trusted));
        }
        let folder = project.join(PROJECT_DIR);
        if !SENSITIVE.iter().any(|name| folder.join(name).exists()) {
            return Ok(Trust::Trusted);
        }
        Ok(match default {
            ProjectTrust::Always => Trust::Trusted,
            ProjectTrust::Never => Trust::Untrusted,
            ProjectTrust::Ask => Trust::Undecided,
        })
    }

    pub fn save(&self, project: &Path, trusted: bool) -> Result<()> {
        let project = normalize(project).to_string_lossy().into_owned();
        store::update_object(&self.0, |saved| {
            saved.insert(project, Value::Bool(trusted));
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asks_only_when_there_is_something_to_load() {
        let temp = tempfile::tempdir().unwrap();
        let store = TrustStore::new(&AgentDir::new(temp.path().join("agent")));
        let project = temp.path().join("work/repo");
        std::fs::create_dir_all(project.join(".pi")).unwrap();
        let check = |choice, default| store.check(&project, choice, default).unwrap();
        assert_eq!(check(None, ProjectTrust::Ask), Trust::Trusted);
        std::fs::write(project.join(".pi/settings.json"), "{}").unwrap();
        assert_eq!(check(None, ProjectTrust::Ask), Trust::Undecided);
        assert_eq!(check(None, ProjectTrust::Never), Trust::Untrusted);
        assert_eq!(check(Some(true), ProjectTrust::Never), Trust::Trusted);
        store.save(&temp.path().join("work"), true).unwrap();
        assert_eq!(check(None, ProjectTrust::Never), Trust::Trusted, "a parent folder counts");
        store.save(&project, false).unwrap();
        assert_eq!(check(None, ProjectTrust::Always), Trust::Untrusted, "the nearest folder wins");
    }
}
