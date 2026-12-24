//! The lines below the editor: where you are, what it costs, and which model answers.

use std::path::{Path, PathBuf};

use pi_tui::{paint, truncate, visible_width};

use super::theme::Theme;
use crate::agent_session::AgentSession;

pub struct Footer {
    cwd: PathBuf,
    place: String,
    numbers: String,
    /// Share of the context window in use.
    fill: f64,
    model: String,
}

impl Footer {
    pub fn new(cwd: &Path) -> Self {
        Self {
            cwd: cwd.to_owned(),
            place: String::new(),
            numbers: String::new(),
            fill: 0.0,
            model: String::new(),
        }
    }

    /// Reads the numbers again. Too slow to do for every frame.
    pub fn refresh(&mut self, session: &AgentSession) {
        // The working folder has its links resolved, so the home folder needs the same.
        let home = std::env::home_dir().unwrap_or_default();
        let home = home.canonicalize().unwrap_or(home);
        self.place = match self.cwd.strip_prefix(&home) {
            Ok(rest) if !home.as_os_str().is_empty() => Path::new("~").join(rest).display().to_string(),
            _ => self.cwd.display().to_string(),
        };
        if let Some(branch) = git_branch(&self.cwd) {
            self.place.push_str(&format!(" ({branch})"));
        }
        if let Some(name) = session.with_session(|session| session.name().map(str::to_owned)) {
            self.place.push_str(&format!(" · {name}"));
        }
        let usage = session.total_usage();
        let model = session.model();
        self.fill = match model.context_window {
            0 => 0.0,
            window => session.context_tokens() as f64 / window as f64,
        };
        let mut numbers =
            vec![format!("↑{}", short(usage.input + usage.cache_write)), format!("↓{}", short(usage.output))];
        if usage.cache_read > 0 {
            numbers.push(format!("cached {}", short(usage.cache_read)));
        }
        if usage.cost.total > 0.0 {
            numbers.push(format!("${:.3}", usage.cost.total));
        }
        numbers.push(format!("{:.0}% of {}", self.fill * 100.0, short(model.context_window)));
        self.numbers = numbers.join("  ");
        self.model = model.reference();
        if model.reasoning {
            self.model.push_str(&format!(" · {}", session.thinking()));
        }
    }

    pub fn render(&self, width: usize, theme: &Theme) -> Vec<String> {
        let color = match self.fill {
            0.9.. => theme.error,
            0.7.. => theme.warning,
            _ => theme.dim,
        };
        let space = width.saturating_sub(visible_width(&self.numbers) + visible_width(&self.model)).max(2);
        let numbers =
            format!("{}{}{}", paint(color, &self.numbers), " ".repeat(space), paint(theme.dim, &self.model));
        vec![truncate(&paint(theme.dim, &self.place), width), truncate(&numbers, width)]
    }
}

fn short(count: u64) -> String {
    match count {
        0..1000 => count.to_string(),
        1000..1_000_000 => format!("{:.1}k", count as f64 / 1e3).replace(".0k", "k"),
        _ => format!("{:.1}M", count as f64 / 1e6).replace(".0M", "M"),
    }
}

/// Reads the branch from the files in `.git`, which is much faster than running git.
fn git_branch(cwd: &Path) -> Option<String> {
    let git = cwd.ancestors().map(|folder| folder.join(".git")).find(|path| path.exists())?;
    let folder = if git.is_file() {
        // In worktrees and submodules `.git` is a file that points to the real folder.
        let text = std::fs::read_to_string(&git).ok()?;
        git.parent()?.join(text.strip_prefix("gitdir:")?.trim())
    } else {
        git
    };
    let head = std::fs::read_to_string(folder.join("HEAD")).ok()?;
    let head = head.trim();
    Some(head.strip_prefix("ref: refs/heads/").unwrap_or(head.get(..7)?).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortens_numbers() {
        assert_eq!(
            [0, 999, 1000, 1250, 200_000, 1_000_000].map(short),
            ["0", "999", "1k", "1.2k", "200k", "1M"]
        );
    }

    #[test]
    fn reads_the_branch_also_in_worktrees() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(temp.path().join(".git/worktrees/x")).unwrap();
        std::fs::create_dir_all(temp.path().join("tree/deep")).unwrap();
        std::fs::write(temp.path().join(".git/HEAD"), "ref: refs/heads/feature/a\n").unwrap();
        std::fs::write(temp.path().join(".git/worktrees/x/HEAD"), "0123456789abcdef\n").unwrap();
        std::fs::write(temp.path().join("tree/.git"), "gitdir: ../.git/worktrees/x\n").unwrap();
        assert_eq!(git_branch(temp.path()).unwrap(), "feature/a");
        assert_eq!(git_branch(&temp.path().join("tree/deep")).unwrap(), "0123456");
    }
}
