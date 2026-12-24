//! Turns the command line and the configuration into a running session.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use pi_ai::{Catalog, Client, Content, Model, Provider, ThinkingLevel};

use crate::agent_session::{AgentSession, SessionOptions};
use crate::args::Args;
use crate::paths::{AgentDir, expand_home};
use crate::registry::{Registry, Selection as ModelSelection};
use crate::resources::{Resources, Selection as ResourceSelection};
use crate::session::{self, Session};
use crate::settings::Settings;
use crate::tools;
use crate::trust::{Trust, TrustStore};

const DEFAULT_THINKING: ThinkingLevel = ThinkingLevel::Medium;

/// Paths and choices that stay the same while the program runs.
#[derive(Clone)]
pub struct Environment {
    pub dir: AgentDir,
    pub cwd: PathBuf,
    /// Folder for this project's sessions, and the folder with all of them.
    pub project_sessions: PathBuf,
    pub all_sessions: PathBuf,
    pub save_sessions: bool,
    pub trusted: bool,
    selection: ResourceSelection,
}

pub struct Setup {
    pub session: AgentSession,
    pub environment: Environment,
    /// Models that Ctrl+P cycles through. Empty means all usable ones.
    pub cycle: Vec<ModelSelection>,
    pub warnings: Vec<String>,
}

/// What the user said about a project nobody had decided on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Answer {
    pub trusted: bool,
    pub remember: bool,
}

impl Environment {
    /// `ask` decides about a project nobody has decided on yet.
    pub fn new(args: &Args, ask: impl FnOnce(&Path) -> Answer) -> Result<Self> {
        let dir = args.agent_dir.clone().map_or_else(AgentDir::from_env, AgentDir::new);
        let cwd = std::env::current_dir().context("The current folder cannot be used")?;
        let settings = Settings::load(&dir, None)?;
        let store = TrustStore::new(&dir);
        let trusted = match store.check(&cwd, args.trust, settings.default_project_trust)? {
            Trust::Trusted => true,
            Trust::Untrusted => false,
            Trust::Undecided => {
                let answer = ask(&cwd);
                if answer.remember {
                    store.save(&cwd, answer.trusted)?;
                }
                answer.trusted
            }
        };
        let configured = args.session_dir.clone().or(settings.session_dir.as_deref().map(expand_home));
        let (project_sessions, all_sessions) = match configured {
            Some(folder) => (cwd.join(&folder), cwd.join(folder)),
            None => {
                let all = dir.join("sessions");
                (session::project_folder(&all, &cwd), all)
            }
        };
        Ok(Self {
            dir,
            project_sessions,
            all_sessions,
            save_sessions: !args.no_session,
            trusted,
            selection: ResourceSelection {
                skills: args.skills.iter().map(|path| cwd.join(path)).collect(),
                templates: args.templates.iter().map(|path| cwd.join(path)).collect(),
                no_skills: args.no_skills,
                no_templates: args.no_templates,
                no_context_files: args.no_context_files,
            },
            cwd,
        })
    }

    /// Remembers whether this folder is trusted. The new choice counts from the next load.
    pub fn save_trust(&mut self, trusted: bool) -> Result<()> {
        TrustStore::new(&self.dir).save(&self.cwd, trusted)?;
        self.trusted = trusted;
        Ok(())
    }

    pub fn settings(&self) -> Result<Settings> {
        Settings::load(&self.dir, self.trusted.then_some(&self.cwd))
    }

    pub fn resources(&self, settings: &Settings) -> Resources {
        Resources::load(&self.dir, &self.cwd, self.trusted, settings, &self.selection)
    }

    /// Where new sessions go, or `None` to keep them in memory.
    pub fn session_folder(&self) -> Option<&Path> {
        self.save_sessions.then_some(self.project_sessions.as_path())
    }

    fn open_session(&self, args: &Args) -> Result<Session> {
        let find = |text: &str| session::find(&self.all_sessions, &self.project_sessions, text);
        let folder = self.session_folder();
        if let Some(text) = &args.session {
            return Session::open(&find(text)?);
        }
        if let Some(text) = &args.fork {
            let source = Session::open(&find(text)?)?;
            return source.fork(&self.cwd, folder, source.leaf());
        }
        if let Some(id) = &args.session_id {
            let valid = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
            if id.is_empty() || !id.chars().all(valid) || !id.starts_with(|c: char| c.is_ascii_alphanumeric())
            {
                bail!("A session id may only contain letters, digits, '-', '_' and '.'");
            }
            let known = session::list(&self.project_sessions).into_iter().find(|info| info.id == *id);
            return match known {
                Some(info) => Session::open(&info.path),
                None => Ok(Session::with_id(&self.cwd, folder, id.clone(), None)),
            };
        }
        if args.continue_last {
            // With a shared folder, other projects' sessions are in the list too.
            let sessions = session::list(&self.project_sessions);
            if let Some(info) = sessions.into_iter().find(|info| info.cwd == self.cwd) {
                return Session::open(&info.path);
            }
        }
        Ok(Session::create(&self.cwd, folder))
    }
}

impl Setup {
    pub fn new(args: &Args, environment: Environment) -> Result<Self> {
        Self::with_provider(args, environment, Arc::new(Client))
    }

    pub fn with_provider(args: &Args, environment: Environment, provider: Arc<dyn Provider>) -> Result<Self> {
        let settings = environment.settings()?;
        let registry = Arc::new(Registry::load(&environment.dir)?);
        let session = environment.open_session(args)?;
        let mut resources = environment.resources(&settings);
        let mut warnings = std::mem::take(&mut resources.warnings);

        let patterns = if args.models.is_empty() { &settings.enabled_models } else { &args.models };
        let cycle = match registry.matching(patterns) {
            Ok(cycle) => cycle,
            Err(error) if args.models.is_empty() => {
                warnings.push(format!("enabledModels in the settings: {error}"));
                Vec::new()
            }
            Err(error) => return Err(error),
        };
        let conversation = session.conversation();
        let chosen = match &args.model {
            Some(name) => registry.find(name, args.provider.as_deref())?,
            None => ModelSelection {
                model: start_model(args, &registry, &settings, &cycle, conversation.model.as_ref()),
                thinking: None,
            },
        };
        if let Some(key) = &args.api_key {
            registry.auth.set_override(&chosen.model.provider, key);
        }
        let thinking = args
            .thinking
            .or(chosen.thinking)
            .or(conversation.thinking)
            .or(settings.default_thinking_level)
            .unwrap_or(DEFAULT_THINKING);
        let session = AgentSession::new(SessionOptions {
            tools: select_tools(args)?,
            custom_prompt: args.system_prompt.as_deref().map(text_or_file).transpose()?,
            append_prompt: args
                .append_system_prompt
                .iter()
                .map(|text| text_or_file(text))
                .collect::<Result<_>>()?,
            cwd: environment.cwd.clone(),
            settings,
            registry,
            provider,
            session,
            model: chosen.model,
            thinking,
            resources,
        });
        session.record_start();
        if let Some(name) = &args.name {
            session.set_name(name)?;
        }
        Ok(Self { session, environment, cycle, warnings })
    }
}

/// Switches to the next model, or the one before. Returns `None` when there is only one.
pub fn cycle_model(session: &AgentSession, cycle: &[ModelSelection], forward: bool) -> Option<Model> {
    let usable = |model: &Model| session.registry().has_key(&model.provider);
    let mut choices: Vec<ModelSelection> =
        cycle.iter().filter(|selection| usable(&selection.model)).cloned().collect();
    if cycle.is_empty() {
        let available = session.registry().available();
        choices = available
            .into_iter()
            .map(|model| ModelSelection { model: model.clone(), thinking: None })
            .collect();
    }
    let current = session.model().reference();
    let position = choices.iter().position(|selection| selection.model.reference() == current);
    let count = choices.len();
    let next = match position {
        Some(_) if count < 2 => return None,
        Some(index) if forward => (index + 1) % count,
        Some(index) => (index + count - 1) % count,
        None if count == 0 => return None,
        None => 0,
    };
    let next = choices.swap_remove(next);
    session.set_model(next.model.clone());
    if let Some(level) = next.thinking {
        session.set_thinking(level);
    }
    Some(next.model)
}

/// Switches to the next thinking level the model has.
pub fn cycle_thinking(session: &AgentSession) -> Option<ThinkingLevel> {
    let levels = session.model().thinking_levels();
    let index = levels.iter().position(|level| *level == session.thinking())?;
    if levels.len() < 2 {
        return None;
    }
    let next = levels[(index + 1) % levels.len()];
    session.set_thinking(next);
    Some(next)
}

fn start_model(
    args: &Args,
    registry: &Registry,
    settings: &Settings,
    cycle: &[ModelSelection],
    last: Option<&(String, String)>,
) -> Model {
    let usable = |model: &&Model| registry.has_key(&model.provider);
    let find = |provider: &str, id: &str| {
        registry.models().iter().find(|model| model.provider == provider && model.id == id)
    };
    if let Some(provider) = &args.provider {
        let of_provider = registry.available().into_iter().find(|model| model.provider == *provider);
        if let Some(model) = of_provider {
            return model.clone();
        }
    }
    let last = last.and_then(|(provider, id)| find(provider, id)).filter(usable);
    if let Some(model) = last.or_else(|| cycle.first().map(|selection| &selection.model)) {
        return model.clone();
    }
    // Without any key there is still a model, so that the program starts and can say what to do.
    let fallback = || Catalog::models().iter().find(|model| model.provider == "anthropic").cloned();
    registry
        .default_model(settings.default_provider.as_deref(), settings.default_model.as_deref())
        .or_else(|| Catalog::find("anthropic", "claude-opus-5-5").cloned())
        .or_else(fallback)
        .unwrap_or_default()
}

/// `--tools` names the tools to use, or changes the default set with `+` and `-`.
fn select_tools(args: &Args) -> Result<Vec<String>> {
    let known: Vec<String> = tools::names();
    let check = |name: &str| {
        if !known.iter().any(|tool| tool == name) {
            bail!("There is no tool named {name}. Available: {}", known.join(", "));
        }
        Ok(())
    };
    let mut selected: Vec<String> = tools::DEFAULT_TOOLS.map(Into::into).to_vec();
    if args.no_tools {
        selected.clear();
    }
    let changes = args.tools.iter().filter(|name| name.starts_with(['+', '-'])).count();
    if changes > 0 && changes < args.tools.len() {
        bail!("--tools takes either a list of names or changes with + and -, not both");
    }
    if changes == 0 && !args.tools.is_empty() {
        selected.clear();
    }
    for entry in &args.tools {
        let name = entry.trim_start_matches(['+', '-']);
        check(name)?;
        selected.retain(|tool| tool != name);
        if !entry.starts_with('-') {
            selected.push(name.to_owned());
        }
    }
    for name in &args.exclude_tools {
        check(name)?;
        selected.retain(|tool| tool != name);
    }
    Ok(selected)
}

fn text_or_file(text: &str) -> Result<String> {
    let path = expand_home(text);
    if path.is_file() {
        return std::fs::read_to_string(&path).with_context(|| format!("Could not read {text}"));
    }
    Ok(text.to_owned())
}

/// A prompt from the command line: text, and images from `@file` arguments.
#[derive(Debug, Default, PartialEq)]
pub struct Prompt {
    pub text: String,
    pub images: Vec<Content>,
}

/// The first prompt combines piped input, `@files` and the first message. Every further message is
/// a prompt of its own.
pub fn prompts(args: &Args, piped: Option<String>) -> Result<Vec<Prompt>> {
    let mut first = Prompt::default();
    let mut parts: Vec<String> = piped.into_iter().filter(|text| !text.trim().is_empty()).collect();
    for name in &args.files {
        let bytes = std::fs::read(expand_home(name)).with_context(|| format!("Could not read {name}"))?;
        match tools::load_image(name, &bytes) {
            Some(loaded) => first.images.extend(loaded.map_err(anyhow::Error::msg)?),
            None => {
                parts.push(format!("<file name=\"{name}\">\n{}\n</file>", String::from_utf8_lossy(&bytes)))
            }
        }
    }
    let mut messages = args.messages.iter().cloned();
    parts.extend(messages.next());
    first.text = parts.join("\n\n");
    let mut prompts = Vec::new();
    if !first.text.is_empty() || !first.images.is_empty() {
        prompts.push(first);
    }
    prompts.extend(messages.map(|text| Prompt { text, images: Vec::new() }));
    Ok(prompts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &[&str]) -> Args {
        Args::parse(line.iter().map(|text| text.to_string())).unwrap()
    }

    #[test]
    fn tools_are_a_list_or_changes() {
        let selected = |line: &[&str]| select_tools(&args(line)).map(|names| names.join(" "));
        assert_eq!(selected(&[]).unwrap(), "read bash edit write");
        assert_eq!(selected(&["-t", "ls,read"]).unwrap(), "ls read");
        assert_eq!(selected(&["-t", "+grep,-bash"]).unwrap(), "read edit write grep");
        assert_eq!(selected(&["-xt", "bash"]).unwrap(), "read edit write");
        assert_eq!(selected(&["-nt"]).unwrap(), "");
        assert!(selected(&["-t", "read,+ls"]).is_err());
        assert!(selected(&["-t", "nope"]).unwrap_err().to_string().contains("Available: read"));
    }

    #[test]
    fn the_first_prompt_collects_input_and_files() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("a.txt");
        std::fs::write(&file, "content").unwrap();
        let file = format!("@{}", file.display());
        let prompts = prompts(&args(&[&file, "one", "two"]), Some("piped".into())).unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(
            prompts[0].text.starts_with("piped\n\n<file name=")
                && prompts[0].text.ends_with("</file>\n\none")
        );
        assert_eq!(prompts[1].text, "two");
        assert!(super::prompts(&args(&[]), Some(" \n".into())).unwrap().is_empty());
    }
}
