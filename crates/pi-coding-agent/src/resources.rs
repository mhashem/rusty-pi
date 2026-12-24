//! Files that shape the agent: `AGENTS.md`, skills and prompt templates.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::paths::{AgentDir, PROJECT_DIR, expand_home};
use crate::settings::Settings;

/// Checked in this order. Only the first one found in a folder is used.
const CONTEXT_FILES: [&str; 3] = ["AGENTS.override.md", "AGENTS.md", "CLAUDE.md"];

#[derive(Debug, Clone, PartialEq)]
pub struct ContextFile {
    pub path: PathBuf,
    pub content: String,
}

/// Instructions the model reads when a task calls for them.
#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    /// Only the user can start it, with `/skill:name`.
    pub manual: bool,
}

/// A prompt the user inserts with `/name`.
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    pub name: String,
    pub description: String,
    pub hint: Option<String>,
    pub body: String,
}

/// What to load besides the defaults, and which defaults to leave out.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    pub skills: Vec<PathBuf>,
    pub templates: Vec<PathBuf>,
    pub no_skills: bool,
    pub no_templates: bool,
    pub no_context_files: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Resources {
    pub context_files: Vec<ContextFile>,
    pub skills: Vec<Skill>,
    pub templates: Vec<Template>,
    /// Replaces the built-in instructions.
    pub system: Option<String>,
    /// Added to the instructions.
    pub append_system: Option<String>,
    /// Problems worth telling the user about.
    pub warnings: Vec<String>,
}

impl Resources {
    pub fn load(
        dir: &AgentDir,
        cwd: &Path,
        trusted: bool,
        settings: &Settings,
        selection: &Selection,
    ) -> Self {
        let mut resources = Self::default();
        let project = cwd.join(PROJECT_DIR);
        // Project files come first and win over global ones of the same name.
        let mut roots = Vec::new();
        if trusted {
            roots.push(project.clone());
        }
        roots.push(dir.path().to_owned());

        if !selection.no_context_files {
            resources.context_files = context_files(dir, cwd);
        }
        let configured =
            |paths: &[String]| paths.iter().map(|path| cwd.join(expand_home(path))).collect::<Vec<_>>();
        let mut skill_paths = selection.skills.clone();
        if !selection.no_skills {
            skill_paths.extend(configured(&settings.skills));
            skill_paths.extend(roots.iter().map(|root| root.join("skills")).filter(|path| path.exists()));
        }
        for path in skill_paths {
            resources.add_skills(&path);
        }
        let mut template_paths = selection.templates.clone();
        if !selection.no_templates {
            template_paths.extend(configured(&settings.prompts));
            template_paths.extend(roots.iter().map(|root| root.join("prompts")).filter(|path| path.exists()));
        }
        for path in template_paths {
            resources.add_templates(&path);
        }
        let first = |name: &str| roots.iter().find_map(|root| std::fs::read_to_string(root.join(name)).ok());
        resources.system = first("SYSTEM.md");
        resources.append_system = first("APPEND_SYSTEM.md");
        resources
    }

    fn add_skills(&mut self, path: &Path) {
        if !path.exists() {
            self.warnings.push(format!("Skill path not found: {}", path.display()));
            return;
        }
        let mut files = Vec::new();
        if path.is_file() {
            files.push(path.to_owned());
        } else {
            find_skills(path, true, &mut HashSet::new(), &mut files);
        }
        for file in files {
            match read_skill(&file) {
                Ok(Some(skill)) if self.skills.iter().any(|known| known.name == skill.name) => {}
                Ok(Some(skill)) => self.skills.push(skill),
                Ok(None) => {}
                Err(problem) => self.warnings.push(format!("Skipped skill {}: {problem}", file.display())),
            }
        }
    }

    fn add_templates(&mut self, path: &Path) {
        let files = if path.is_dir() { markdown_files(path) } else { vec![path.to_owned()] };
        for file in files {
            match read_template(&file) {
                Ok(template) if self.templates.iter().any(|known| known.name == template.name) => {}
                Ok(template) => self.templates.push(template),
                Err(problem) => self.warnings.push(format!("Skipped prompt {}: {problem}", file.display())),
            }
        }
    }

    /// Turns `/skill:name ...` and `/template ...` into the full prompt. Other text comes back as
    /// it is.
    pub fn expand(&self, text: &str) -> Result<String, String> {
        let Some(command) = text.strip_prefix('/') else { return Ok(text.to_owned()) };
        let (name, arguments) = command.split_once(char::is_whitespace).unwrap_or((command, ""));
        if let Some(name) = name.strip_prefix("skill:") {
            let skill = self.skills.iter().find(|skill| skill.name == name);
            let skill = skill.ok_or_else(|| format!("There is no skill named {name}"))?;
            let content = std::fs::read_to_string(&skill.path).map_err(|error| error.to_string())?;
            let folder = skill.path.parent().unwrap_or(Path::new("."));
            let mut prompt = format!(
                "<skill name=\"{}\" location=\"{}\">\nPaths in this skill are relative to {}.\n\n{}\n</skill>",
                skill.name,
                skill.path.display(),
                folder.display(),
                split_front_matter(&content).1.trim(),
            );
            if !arguments.trim().is_empty() {
                prompt.push_str(&format!("\n\n{}", arguments.trim()));
            }
            return Ok(prompt);
        }
        let template = self.templates.iter().find(|template| template.name == name);
        Ok(template
            .map_or_else(|| text.to_owned(), |template| fill(&template.body, &split_arguments(arguments))))
    }
}

/// The global file, then one per folder from the root down to the working directory, so that the
/// most specific instructions come last.
fn context_files(dir: &AgentDir, cwd: &Path) -> Vec<ContextFile> {
    let mut files: Vec<ContextFile> = Vec::new();
    let folders: Vec<&Path> = cwd.ancestors().collect();
    for folder in std::iter::once(dir.path()).chain(folders.into_iter().rev()) {
        let found = CONTEXT_FILES.iter().find_map(|name| {
            let path = folder.join(name);
            let content = std::fs::read_to_string(&path).ok()?;
            Some(ContextFile { path, content: content.trim_start_matches('\u{feff}').to_owned() })
        });
        if let Some(file) = found
            && !files.iter().any(|known| known.path == file.path)
        {
            files.push(file);
        }
    }
    files
}

fn sorted_entries(folder: &Path) -> Vec<PathBuf> {
    let mut entries: Vec<PathBuf> =
        std::fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path()).collect();
    entries.sort();
    entries
}

fn markdown_files(folder: &Path) -> Vec<PathBuf> {
    let is_markdown = |path: &PathBuf| path.is_file() && path.extension().is_some_and(|name| name == "md");
    sorted_entries(folder).into_iter().filter(is_markdown).collect()
}

/// A folder with a `SKILL.md` is one skill. Loose Markdown files count at the top level only.
fn find_skills(folder: &Path, top: bool, seen: &mut HashSet<PathBuf>, found: &mut Vec<PathBuf>) {
    // Links may lead back up.
    let real = std::fs::canonicalize(folder).unwrap_or_else(|_| folder.to_owned());
    if !seen.insert(real) {
        return;
    }
    let skill = folder.join("SKILL.md");
    if skill.is_file() {
        found.push(skill);
        return;
    }
    if top {
        found.extend(markdown_files(folder));
    }
    for entry in sorted_entries(folder) {
        let name = entry.file_name().unwrap_or_default().to_string_lossy();
        if entry.is_dir() && !name.starts_with('.') && name != "node_modules" {
            find_skills(&entry, false, seen, found);
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "kebab-case", default)]
struct FrontMatter {
    name: Option<String>,
    description: Option<String>,
    argument_hint: Option<String>,
    disable_model_invocation: bool,
}

/// Separates the YAML block between `---` lines at the top from the rest.
fn split_front_matter(content: &str) -> (Option<&str>, &str) {
    let content = content.trim_start_matches('\u{feff}');
    let split = || {
        let rest = content.strip_prefix("---")?.trim_start_matches('\r').strip_prefix('\n')?;
        let end = if rest.starts_with("---") { 0 } else { rest.find("\n---")? + 1 };
        let body = rest[end + 3..].split_once('\n').map_or("", |(_, body)| body);
        Some((&rest[..end], body))
    };
    split().map_or((None, content), |(yaml, body)| (Some(yaml), body))
}

fn parse_front_matter(content: &str) -> Result<(FrontMatter, &str), String> {
    let (yaml, body) = split_front_matter(content);
    let front = match yaml.filter(|yaml| !yaml.trim().is_empty()) {
        Some(yaml) => serde_yaml_ng::from_str(yaml).map_err(|error| error.to_string())?,
        None => FrontMatter::default(),
    };
    Ok((front, body))
}

fn read_skill(path: &Path) -> Result<Option<Skill>, String> {
    let content = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let declared = path.file_name().is_some_and(|name| name == "SKILL.md");
    let front = match parse_front_matter(&content) {
        Ok((front, _)) => front,
        // A loose file such as a README is not meant to be a skill.
        Err(_) if !declared => return Ok(None),
        Err(problem) => return Err(problem),
    };
    let Some(description) = front.description.filter(|text| !text.trim().is_empty()) else {
        return if declared { Err("it has no description".into()) } else { Ok(None) };
    };
    let fallback = if declared { path.parent().and_then(Path::file_name) } else { path.file_stem() };
    let name = front.name.unwrap_or_else(|| fallback.unwrap_or_default().to_string_lossy().into_owned());
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
        return Err(format!("the name \"{name}\" may only use a-z, 0-9 and -"));
    }
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    Ok(Some(Skill { name, description, path, manual: front.disable_model_invocation }))
}

fn read_template(path: &Path) -> Result<Template, String> {
    let content = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    let (front, body) = parse_front_matter(&content)?;
    let first_line = || {
        let line = body.lines().find(|line| !line.trim().is_empty()).unwrap_or("");
        line.chars().take(60).collect::<String>()
    };
    Ok(Template {
        name: path.file_stem().unwrap_or_default().to_string_lossy().into_owned(),
        description: front.description.unwrap_or_else(first_line),
        hint: front.argument_hint,
        body: body.trim().to_owned(),
    })
}

/// Splits like a shell: quotes keep words together. A quote inside a word is an apostrophe.
fn split_arguments(text: &str) -> Vec<String> {
    let mut arguments = Vec::new();
    let mut rest = text.trim_start();
    while let Some(first) = rest.chars().next() {
        let quoted = matches!(first, '"' | '\'').then(|| rest[1..].split_once(first)).flatten();
        // Text right after the closing quote belongs to the same argument.
        let (start, tail) = quoted.unwrap_or(("", rest));
        let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
        arguments.push(format!("{start}{}", &tail[..end]));
        rest = tail[end..].trim_start();
    }
    arguments
}

/// Fills in `$1`, `$@`, `$ARGUMENTS`, `${2:-default}`, `${@:2}` and `${@:2:1}`.
fn fill(body: &str, arguments: &[String]) -> String {
    static PLACEHOLDER: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\$\{(\d+|ARGUMENTS|@):-([^}]*)\}|\$\{@:(\d+)(?::(\d+))?\}|\$(ARGUMENTS|@|\d+)")
            .expect("valid pattern")
    });
    let value = |name: &str| match name.parse::<usize>() {
        Ok(number) => {
            number.checked_sub(1).and_then(|index| arguments.get(index)).cloned().unwrap_or_default()
        }
        Err(_) => arguments.join(" "),
    };
    let number = |text: &str| text.parse::<usize>().unwrap_or(0);
    PLACEHOLDER
        .replace_all(body, |found: &regex::Captures<'_>| {
            if let (Some(name), Some(default)) = (found.get(1), found.get(2)) {
                let value = value(name.as_str());
                return if value.is_empty() { default.as_str().to_owned() } else { value };
            }
            if let Some(start) = found.get(3) {
                let start = number(start.as_str()).saturating_sub(1);
                let count = found.get(4).map_or(usize::MAX, |count| number(count.as_str()));
                return arguments.iter().skip(start).take(count).cloned().collect::<Vec<_>>().join(" ");
            }
            value(&found[5])
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, files: &[(&str, &str)]) {
        for (name, content) in files {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
    }

    fn load(root: &Path, trusted: bool) -> Resources {
        let dir = AgentDir::new(root.join("agent"));
        Resources::load(&dir, &root.join("repo/sub"), trusted, &Settings::default(), &Selection::default())
    }

    #[test]
    fn context_files_go_from_general_to_specific() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            &[
                ("agent/AGENTS.md", "global"),
                ("repo/CLAUDE.md", "repo"),
                ("repo/sub/AGENTS.md", "sub"),
                ("repo/sub/CLAUDE.md", "ignored"),
            ],
        );
        let contents: Vec<String> =
            load(temp.path(), false).context_files.into_iter().map(|file| file.content).collect();
        assert_eq!(contents, ["global", "repo", "sub"]);
    }

    #[test]
    fn untrusted_projects_add_nothing() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            &[
                ("repo/sub/.pi/skills/evil/SKILL.md", "---\ndescription: x\n---\n"),
                ("repo/sub/.pi/prompts/fix.md", "project"),
                ("repo/sub/.pi/SYSTEM.md", "project"),
                ("agent/prompts/fix.md", "global"),
            ],
        );
        let untrusted = load(temp.path(), false);
        assert!(untrusted.skills.is_empty() && untrusted.system.is_none());
        assert_eq!(untrusted.templates[0].body, "global");
        let trusted = load(temp.path(), true);
        assert_eq!((trusted.skills.len(), trusted.system.as_deref()), (1, Some("project")));
        assert_eq!((trusted.templates.len(), trusted.templates[0].body.as_str()), (1, "project"));
    }

    #[test]
    fn finds_skills_and_reports_broken_ones() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            &[
                (
                    "agent/skills/pdf/SKILL.md",
                    "---\nname: pdf-tools\ndescription: Work with PDFs\n---\nDo it.",
                ),
                ("agent/skills/pdf/nested/SKILL.md", "---\ndescription: part of pdf\n---\n"),
                (
                    "agent/skills/group/deep/SKILL.md",
                    "---\ndescription: d\ndisable-model-invocation: true\n---\n",
                ),
                ("agent/skills/loose.md", "---\ndescription: a loose file\n---\n"),
                ("agent/skills/README.md", "# not a skill"),
                ("agent/skills/broken/SKILL.md", "no front matter"),
            ],
        );
        let resources = load(temp.path(), false);
        let names: Vec<(&str, bool)> =
            resources.skills.iter().map(|skill| (skill.name.as_str(), skill.manual)).collect();
        assert_eq!(names, [("loose", false), ("deep", true), ("pdf-tools", false)]);
        assert_eq!(resources.warnings.len(), 1);
        let prompt = resources.expand("/skill:pdf-tools merge a.pdf").unwrap();
        assert!(prompt.contains("Do it.\n</skill>\n\nmerge a.pdf"), "{prompt}");
        assert!(resources.expand("/skill:nope").is_err());
    }

    #[test]
    fn templates_take_arguments() {
        let arguments = split_arguments(r#"one "two words" don't "" x"#);
        assert_eq!(arguments, ["one", "two words", "don't", "", "x"]);
        let filled = |body: &str| fill(body, &arguments);
        assert_eq!(filled("$1-$2 $9."), "one-two words .");
        assert_eq!(filled("${4:-empty} ${1:-no} ${@:3}"), "empty one don't  x");
        assert_eq!(filled("${@:1:2}|$@"), "one two words|one two words don't  x");
        assert_eq!(fill("$1", &["$2".into(), "no".into()]), "$2");
        assert_eq!(split_arguments("'open end"), ["'open", "end"]);
    }

    #[test]
    fn unknown_commands_stay_as_typed() {
        assert_eq!(Resources::default().expand("/etc/hosts is odd").unwrap(), "/etc/hosts is odd");
    }

    #[test]
    fn front_matter_is_optional() {
        assert_eq!(split_front_matter("a\n---\nb").0, None);
        assert_eq!(split_front_matter("---\nx: 1\n---\nbody"), (Some("x: 1\n"), "body"));
        assert_eq!(split_front_matter("---\r\nx: 1\r\n---\r\nbody").1, "body");
        assert_eq!(split_front_matter("---\n---\nbody").1, "body");
    }
}
