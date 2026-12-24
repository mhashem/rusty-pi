//! Colours. Each value is what goes between `ESC[` and `m`.

use pi_tui::MarkdownStyle;

#[derive(Debug, Clone)]
pub struct Theme {
    pub accent: &'static str,
    pub dim: &'static str,
    pub error: &'static str,
    pub warning: &'static str,
    pub success: &'static str,
    pub added: &'static str,
    pub removed: &'static str,
    pub thinking: &'static str,
    /// Background of the user's own messages.
    pub user: &'static str,
    /// Editor border while a `!` command is typed.
    pub shell: &'static str,
    pub markdown: MarkdownStyle,
}

impl Theme {
    pub fn named(name: Option<&str>) -> Self {
        let light = name == Some("light");
        let pick = |dark, bright| if light { bright } else { dark };
        let (accent, dim, code) =
            (pick("38;5;110", "38;5;25"), pick("38;5;245", "38;5;242"), pick("38;5;180", "38;5;130"));
        Self {
            accent,
            dim,
            error: pick("38;5;203", "38;5;160"),
            warning: pick("38;5;221", "38;5;136"),
            success: pick("38;5;114", "38;5;28"),
            added: pick("38;5;114", "38;5;28"),
            removed: pick("38;5;203", "38;5;160"),
            thinking: pick("3;38;5;245", "3;38;5;242"),
            user: pick("48;5;237", "48;5;254"),
            shell: pick("38;5;114", "38;5;28"),
            markdown: MarkdownStyle {
                base: String::new(),
                heading: format!("1;{accent}"),
                code: code.into(),
                code_block: pick("38;5;252", "38;5;236").into(),
                quote: format!("3;{dim}"),
                link: accent.into(),
                dim: dim.into(),
            },
        }
    }
}
