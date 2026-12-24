//! Where things live on disk.

use std::path::{Path, PathBuf};

/// Project settings and resources. The same name as in pi, so projects work with both.
pub const PROJECT_DIR: &str = ".pi";

/// The config folder.
#[derive(Debug, Clone)]
pub struct AgentDir(PathBuf);

impl AgentDir {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    /// `RUSTY_PI_DIR`, else `~/.rusty-pi`.
    pub fn from_env() -> Self {
        match std::env::var("RUSTY_PI_DIR") {
            Ok(path) if !path.is_empty() => Self(expand_home(&path)),
            _ => Self(home().join(".rusty-pi")),
        }
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

fn home() -> PathBuf {
    std::env::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

/// Replaces a leading `~`.
pub fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix('~') {
        Some("") => home(),
        Some(rest) if rest.starts_with('/') => home().join(&rest[1..]),
        _ => PathBuf::from(path),
    }
}
