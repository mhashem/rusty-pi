//! Slash commands and the dialogs they open.

use std::collections::{HashMap, HashSet};
use std::io::Write;

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use pi_agent::AgentMessage;
use pi_ai::{Catalog, ThinkingLevel, content_text};
use pi_tui::{Input, KeyCode, Screen, SelectEvent, SelectItem, SelectList, Terminal, paint};

use super::complete::{FileList, complete};
use super::theme::Theme;
use super::transcript::Level;
use super::{App, Event, load_keys};
use crate::session::{self, Entry, Kind, Session, summary_line};
use crate::settings::Settings;

/// Rows of a list that are visible at once.
const LIST_ROWS: usize = 12;

const COMMANDS: &[(&str, &str)] = &[
    ("model", "Change the model"),
    ("thinking", "Change the thinking level"),
    ("new", "Start a new session"),
    ("resume", "Continue another session"),
    ("tree", "Go to another point of this session"),
    ("fork", "Copy this session up to an earlier prompt"),
    ("compact", "Summarize the older part of the conversation. Text after it says what to focus on"),
    ("name", "Name this session"),
    ("session", "Show the session's file, size and cost"),
    ("copy", "Copy the last answer"),
    ("login", "Save an API key"),
    ("logout", "Delete a saved API key"),
    ("trust", "Trust this folder's .pi settings, skills and prompts, or stop trusting them"),
    ("reload", "Load settings, keys, skills, prompts and AGENTS.md again"),
    ("help", "Show keys and commands"),
    ("quit", "Leave"),
];

/// Shown in place of the editor.
pub enum Dialog {
    Pick {
        choice: Choice,
        list: SelectList,
    },
    /// An API key being typed.
    Key {
        provider: String,
        text: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Choice {
    Model,
    Thinking,
    Session,
    Tree,
    Fork,
    Login,
    Logout,
    Trust,
}

impl Dialog {
    pub fn render(&self, width: usize, theme: &Theme) -> Vec<String> {
        match self {
            Self::Pick { choice, list } => {
                let mut lines = list.render(width, theme.accent, theme.dim);
                let save = if matches!(choice, Choice::Model | Choice::Thinking) {
                    ", ctrl+s to also use it for new sessions"
                } else {
                    ""
                };
                lines.push(String::new());
                lines.push(paint(theme.dim, &format!("Enter to pick, Esc to go back{save}")));
                lines
            }
            Self::Key { provider, text } => vec![
                paint(theme.accent, &format!("API key for {provider}")),
                format!("> {}", "•".repeat(text.chars().count().min(width.saturating_sub(2)))),
                String::new(),
                paint(
                    theme.dim,
                    "Paste the key and press Enter. It is saved in auth.json, readable only by you.",
                ),
            ],
        }
    }
}

impl App {
    /// Runs a slash command. Returns false when the text is a prompt instead.
    pub fn command(&mut self, text: &str) -> bool {
        let Some(command) = text.strip_prefix('/') else { return false };
        let (name, argument) = command.split_once(char::is_whitespace).unwrap_or((command, ""));
        let argument = argument.trim();
        let result = match name {
            "model" => self.choose_model(argument),
            "thinking" => self.choose_thinking(argument),
            "new" => self.start_session(None),
            "resume" => {
                self.pick_session();
                Ok(())
            }
            "tree" => self.pick_entry(Choice::Tree),
            "fork" => self.pick_entry(Choice::Fork),
            "compact" => {
                self.compact(argument);
                Ok(())
            }
            "name" => self.rename(argument),
            "session" => {
                self.show_stats();
                Ok(())
            }
            "copy" => self.copy(),
            "login" => {
                self.login(argument);
                Ok(())
            }
            "logout" => self.pick_logout(),
            "trust" => {
                self.pick_trust();
                Ok(())
            }
            "reload" => self.reload(),
            "help" => {
                self.show_help();
                Ok(())
            }
            "quit" | "exit" => {
                self.exit = true;
                Ok(())
            }
            _ => {
                let resources = self.session.resources();
                let known = name.starts_with("skill:")
                    || resources.templates.iter().any(|template| template.name == name);
                // "/etc/hosts is wrong" is a sentence, not a command.
                if known || name.is_empty() || name.contains('/') {
                    return false;
                }
                Err(anyhow::anyhow!("There is no command /{name}. Type / to see all of them."))
            }
        };
        if let Err(error) = result {
            self.transcript.note(Level::Error, format!("{error:#}"));
        }
        true
    }

    pub fn set_completer(&mut self) {
        let resources = self.session.resources();
        let mut commands: Vec<(String, String)> = COMMANDS
            .iter()
            .map(|(name, description)| ((*name).to_owned(), (*description).to_owned()))
            .collect();
        commands.extend(resources.templates.iter().map(|template| {
            let hint = template.hint.as_ref().map(|hint| format!("{hint}  ")).unwrap_or_default();
            (template.name.clone(), format!("{hint}{}", template.description))
        }));
        commands.extend(
            resources.skills.iter().map(|skill| (format!("skill:{}", skill.name), skill.description.clone())),
        );
        let events = self.events.clone();
        let files = FileList::new(self.session.cwd(), move || {
            let _ = events.send(Event::FilesListed);
        });
        self.editor.set_completer(move |before| complete(before, &commands, &files));
    }

    // --- Dialogs ---

    fn open(&mut self, choice: Choice, list: SelectList) {
        self.dialog = Some(Dialog::Pick { choice, list });
    }

    pub fn dialog_input(&mut self, input: &Input) {
        let save = matches!(input, Input::Key(key) if self.keymap.matches("app.models.save", key));
        let picked = match &mut self.dialog {
            Some(Dialog::Pick { choice, list }) => {
                let choice = *choice;
                let savable = matches!(choice, Choice::Model | Choice::Thinking);
                let event = match list.current() {
                    Some(value) if save && savable => SelectEvent::Picked(value),
                    _ => list.handle(input, &self.keymap),
                };
                match event {
                    SelectEvent::None => return,
                    SelectEvent::Cancelled => None,
                    SelectEvent::Picked(value) => Some((choice, value)),
                }
            }
            Some(Dialog::Key { provider, text }) => {
                match input {
                    Input::Paste(pasted) => text.push_str(pasted.trim()),
                    Input::Key(key) if self.keymap.matches("tui.select.cancel", key) => {
                        self.dialog = None;
                        return;
                    }
                    Input::Key(key) if key.code == KeyCode::Enter && !text.is_empty() => {
                        let (provider, text) = (provider.clone(), text.clone());
                        self.dialog = None;
                        let result = self.save_key(&provider, &text);
                        self.report(result);
                        return;
                    }
                    Input::Key(key) if key.code == KeyCode::Backspace => {
                        text.pop();
                    }
                    Input::Key(key) => text.extend(key.typed().filter(|c| !c.is_whitespace())),
                }
                return;
            }
            None => return,
        };
        self.dialog = None;
        if let Some((choice, value)) = picked {
            let result = self.pick(choice, &value, save);
            self.report(result);
        }
        self.send_waiting();
    }

    fn report(&mut self, result: Result<()>) {
        if let Err(error) = result {
            self.transcript.note(Level::Error, format!("{error:#}"));
        }
    }

    fn pick(&mut self, choice: Choice, value: &str, save: bool) -> Result<()> {
        let dir = self.setup.environment.dir.clone();
        match choice {
            Choice::Model => {
                let model = self.session.registry().find(value, None)?.model;
                if save {
                    Settings::save(&dir, "defaultProvider", model.provider.clone().into())?;
                    Settings::save(&dir, "defaultModel", model.id.clone().into())?;
                    self.transcript.note(Level::Info, format!("New sessions will use {value}"));
                }
                self.session.set_model(model);
                self.footer.refresh(&self.session);
            }
            Choice::Thinking => {
                if save {
                    Settings::save(&dir, "defaultThinkingLevel", value.into())?;
                    self.transcript
                        .note(Level::Info, format!("New sessions will use thinking level {value}"));
                }
                self.choose_thinking(value)?;
            }
            Choice::Session => self.start_session(Some(Session::open(value.as_ref())?))?,
            Choice::Tree => {
                let prompt = self.session.navigate(value)?;
                self.show_session();
                if let Some(prompt) = prompt {
                    self.editor.set_text(&prompt);
                }
            }
            Choice::Fork => {
                let environment = &self.setup.environment;
                let (copy, prompt) = self.session.with_session(|session| -> Result<_> {
                    let entry = session.entry(value).context("The prompt is gone")?;
                    let copy = session.fork(
                        &environment.cwd,
                        environment.session_folder(),
                        entry.parent.as_deref(),
                    )?;
                    Ok((copy, entry.prompt().unwrap_or_default()))
                })?;
                self.start_session(Some(copy))?;
                self.editor.set_text(&prompt);
            }
            Choice::Login => {
                self.dialog = Some(Dialog::Key { provider: value.to_owned(), text: String::new() })
            }
            Choice::Logout => {
                self.session.registry().auth.remove(value)?;
                self.transcript.note(Level::Info, format!("Deleted the saved key for {value}"));
            }
            Choice::Trust => {
                self.setup.environment.save_trust(value == "yes")?;
                self.reload()?;
            }
        }
        Ok(())
    }

    // --- Models and keys ---

    pub fn pick_model(&mut self, query: &str) {
        let items: Vec<SelectItem> = self
            .session
            .registry()
            .available()
            .iter()
            .map(|model| SelectItem::new(model.reference(), model.reference(), model.name.clone()))
            .collect();
        if items.is_empty() {
            self.transcript
                .note(Level::Warning, "No model can be used yet. Save an API key with /login first.");
            return;
        }
        let current = self.session.model().reference();
        let list = SelectList::new("Model", items, LIST_ROWS).select(&current).with_query(query);
        self.open(Choice::Model, list);
    }

    fn choose_model(&mut self, name: &str) -> Result<()> {
        if name.is_empty() {
            self.pick_model("");
            return Ok(());
        }
        match self.session.registry().find(name, None) {
            Ok(found) => {
                self.session.set_model(found.model);
                if let Some(level) = found.thinking {
                    self.session.set_thinking(level);
                }
                self.footer.refresh(&self.session);
            }
            // Several match, or none does. The list helps in both cases.
            Err(_) => self.pick_model(name),
        }
        Ok(())
    }

    fn choose_thinking(&mut self, level: &str) -> Result<()> {
        let levels = self.session.model().thinking_levels();
        if level.is_empty() {
            let items =
                levels.iter().map(|level| SelectItem::new(level.as_str(), level.as_str(), "")).collect();
            let list =
                SelectList::new("Thinking level", items, LIST_ROWS).select(self.session.thinking().as_str());
            self.open(Choice::Thinking, list);
            return Ok(());
        }
        let wanted: Option<ThinkingLevel> = level.parse().ok();
        let Some(wanted) = wanted.filter(|level| levels.contains(level)) else {
            let names: Vec<&str> = levels.iter().map(|level| level.as_str()).collect();
            bail!("This model has the thinking levels {}", names.join(", "));
        };
        self.session.set_thinking(wanted);
        self.footer.refresh(&self.session);
        Ok(())
    }

    fn login(&mut self, provider: &str) {
        if !provider.is_empty() {
            self.dialog = Some(Dialog::Key { provider: provider.to_owned(), text: String::new() });
            return;
        }
        let mut providers: Vec<&str> =
            Catalog::models().iter().map(|model| model.provider.as_str()).collect();
        providers.dedup();
        let items = providers.into_iter().map(|name| {
            let state = if self.session.registry().has_key(name) { "has a key" } else { "" };
            SelectItem::new(name, name, state)
        });
        let list = SelectList::new("Provider", items.collect(), LIST_ROWS).select("anthropic");
        self.open(Choice::Login, list);
    }

    fn save_key(&mut self, provider: &str, key: &str) -> Result<()> {
        let registry = self.session.registry();
        registry.auth.save_key(provider, key)?;
        let current = self.session.model();
        let mut text = format!("Saved the key for {provider}");
        // A first key makes the first model usable. Switch to it instead of asking again.
        if !registry.has_key(&current.provider)
            && let Some(model) = registry.default_model(None, None)
        {
            text.push_str(&format!(" and changed the model to {}", model.reference()));
            self.session.set_model(model);
        }
        self.transcript.note(Level::Info, text);
        self.footer.refresh(&self.session);
        Ok(())
    }

    fn pick_logout(&mut self) -> Result<()> {
        let providers = self.session.registry().auth.saved_providers()?;
        if providers.is_empty() {
            bail!("There are no saved keys. Keys from environment variables are not stored here.");
        }
        let items = providers.iter().map(|name| SelectItem::new(name, name, "")).collect();
        self.open(Choice::Logout, SelectList::new("Delete the key for", items, LIST_ROWS));
        Ok(())
    }

    fn pick_trust(&mut self) {
        let items = vec![
            SelectItem::new("yes", "Trust", "Load .pi settings, skills and prompts from this folder"),
            SelectItem::new("no", "Don't trust", "Ignore them"),
        ];
        let current = if self.setup.environment.trusted { "yes" } else { "no" };
        self.open(Choice::Trust, SelectList::new("This folder", items, LIST_ROWS).select(current));
    }

    // --- Sessions ---

    pub fn pick_session(&mut self) {
        let current = self.session.with_session(|session| session.id().to_owned());
        let sessions = session::list(&self.setup.environment.project_sessions);
        let items: Vec<SelectItem> = sessions
            .into_iter()
            .filter(|info| info.id != current)
            .map(|info| {
                let title = info.name.unwrap_or(info.first_prompt);
                let title: String =
                    title.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(60).collect();
                let age = info.modified.elapsed().unwrap_or_default().as_secs();
                let details = format!("{}, {} messages", describe_age(age), info.messages);
                SelectItem::new(info.path.to_string_lossy(), title, details)
            })
            .collect();
        if items.is_empty() {
            self.transcript.note(Level::Info, "There are no other sessions in this folder");
            return;
        }
        self.open(Choice::Session, SelectList::new("Continue a session", items, LIST_ROWS));
    }

    /// Switches to a session, or to a new one.
    fn start_session(&mut self, session: Option<Session>) -> Result<()> {
        let environment = &self.setup.environment;
        let session =
            session.unwrap_or_else(|| Session::create(&environment.cwd, environment.session_folder()));
        self.session.replace_session(session)?;
        self.editor.clear();
        self.show_session();
        Ok(())
    }

    fn pick_entry(&mut self, choice: Choice) -> Result<()> {
        let items = self.session.with_session(|session| match choice {
            Choice::Fork => {
                let prompts = session.branch().into_iter().rev();
                prompts
                    .filter_map(|entry| Some(SelectItem::new(&entry.id, one_line(&entry.prompt()?), "")))
                    .collect()
            }
            _ => tree_items(session),
        });
        if items.is_empty() {
            bail!("This session is still empty");
        }
        let (title, leaf) = match choice {
            Choice::Fork => ("Copy the session up to", String::new()),
            _ => {
                let shown = |id: &str| items.iter().any(|item: &SelectItem| item.value == id);
                // The leaf itself may be something the list leaves out.
                let leaf = self.session.with_session(|session| {
                    session.branch().iter().rev().map(|entry| entry.id.clone()).find(|id| shown(id))
                });
                ("Go to", leaf.unwrap_or_default())
            }
        };
        self.open(choice, SelectList::new(title, items, LIST_ROWS).select(&leaf));
        Ok(())
    }

    fn compact(&mut self, focus: &str) {
        let (session, events, focus) = (self.session.clone(), self.events.clone(), focus.to_owned());
        tokio::spawn(async move {
            let before = session.with_session(|session| session.entries().len());
            if let Err(error) = session.compact(Some(&focus)).await {
                // A failed attempt was already reported as an event. Not even starting was not.
                let nothing_happened = session.with_session(|session| session.entries().len()) == before;
                let text = format!("{error:#}");
                if nothing_happened && (text.contains("nothing to compact") || text.contains("still working"))
                {
                    let _ = events.send(Event::Failed(text));
                }
            }
        });
    }

    fn rename(&mut self, name: &str) -> Result<()> {
        if name.is_empty() {
            bail!("Add the name after the command, as in /name Fix the login");
        }
        self.session.set_name(name)?;
        self.footer.refresh(&self.session);
        Ok(())
    }

    fn show_stats(&mut self) {
        let usage = self.session.total_usage();
        let model = self.session.model();
        let context = self.session.context_tokens();
        let mut lines = self.session.with_session(|session| {
            let file =
                session.file().map_or_else(|| "not saved yet".to_owned(), |file| file.display().to_string());
            let messages = session.entries().iter().filter(|entry| entry.message().is_some()).count();
            let mut lines = vec![
                format!("Id        {}", session.id()),
                format!("File      {file}"),
                format!("Messages  {messages}"),
            ];
            lines.extend(session.name().map(|name| format!("Name      {name}")));
            lines
        });
        lines.push(format!("Context   {context} of {} tokens", model.context_window));
        lines.push(format!(
            "Used      {} in, {} out, {} read from cache, {} written to cache",
            usage.input, usage.output, usage.cache_read, usage.cache_write
        ));
        lines.push(format!("Cost      ${:.4}", usage.cost.total));
        lines.push(format!("Tools     {}", self.session.active_tools().join(", ")));
        self.transcript.note(Level::Info, lines.join("\n"));
    }

    // --- The rest ---

    fn copy(&mut self) -> Result<()> {
        let answer = self.session.messages().into_iter().rev().find_map(|message| match message {
            AgentMessage::Assistant(message) => {
                Some(content_text(&message.content)).filter(|text| !text.is_empty())
            }
            _ => None,
        });
        let answer = answer.context("There is no answer to copy yet")?;
        // OSC 52 asks the terminal to do it, which also works over SSH.
        let mut out = std::io::stdout();
        write!(out, "\x1b]52;c;{}\x07", BASE64_STANDARD.encode(answer))?;
        out.flush()?;
        self.transcript.note(Level::Info, "Copied the last answer. If pasting gives something else, your terminal does not allow programs to copy.");
        Ok(())
    }

    fn reload(&mut self) -> Result<()> {
        let settings = self.setup.environment.settings()?;
        let mut resources = self.setup.environment.resources(&settings);
        let warnings = std::mem::take(&mut resources.warnings);
        let (keymap, problems) = load_keys(&self.setup);
        self.keymap = keymap;
        self.look.theme = Theme::named(settings.theme.as_deref());
        self.look.show_thinking = !settings.hide_thinking_block;
        self.look.unfold_key = self.keymap.label("app.tools.expand");
        self.session.set_resources(resources, settings);
        self.set_completer();
        self.transcript.redraw();
        for problem in warnings.into_iter().chain(problems) {
            self.transcript.note(Level::Warning, problem);
        }
        self.transcript.note(Level::Info, "Loaded settings, keys, skills, prompts and instructions again");
        Ok(())
    }

    fn show_help(&mut self) {
        let keys = [
            ("tui.input.submit", "Send. While the agent works: deliver after the current step"),
            ("app.message.followUp", "Deliver once the agent is done"),
            ("tui.input.newLine", "New line. A backslash before Enter does the same"),
            ("app.interrupt", "Stop, and take back waiting messages"),
            ("app.message.dequeue", "Take back waiting messages"),
            ("app.clear", "Clear the editor. Twice: leave"),
            ("app.exit", "Leave, when the editor is empty"),
            ("app.model.select", "Pick a model"),
            ("app.model.cycleForward", "Next model"),
            ("app.thinking.cycle", "Next thinking level"),
            ("app.thinking.toggle", "Show or hide thinking"),
            ("app.tools.expand", "Show all or part of the tool output"),
            ("app.editor.external", "Write in $VISUAL or $EDITOR"),
            ("app.suspend", "Suspend. fg brings it back"),
        ];
        let mut lines = vec!["Keys".to_owned()];
        lines.extend(keys.iter().map(|(action, text)| format!("  {:<12} {text}", self.keymap.label(action))));
        lines.push("\nCommands".into());
        lines.extend(COMMANDS.iter().map(|(name, text)| format!("  /{name:<11} {text}")));
        lines.push(
            "\nStart a line with ! to run a shell command, or with !! to run it without telling the model."
                .into(),
        );
        self.transcript.note(Level::Info, lines.join("\n"));
    }

    /// Lets the user write the message in their own editor.
    pub fn edit_externally(&mut self, terminal: &mut Terminal, screen: &mut Screen) -> Result<()> {
        let variable = |name| std::env::var(name).ok().filter(|value| !value.is_empty());
        let Some(program) = variable("VISUAL").or_else(|| variable("EDITOR")) else {
            self.transcript.note(Level::Warning, "Set VISUAL or EDITOR to the editor you want to use");
            return Ok(());
        };
        let mut file = tempfile::Builder::new().prefix("rusty-pi-").suffix(".md").tempfile()?;
        file.write_all(self.editor.text().as_bytes())?;
        screen.finish(&mut std::io::stdout())?;
        terminal.suspend()?;
        // Through a shell, because these variables often hold arguments too.
        let status = tokio::task::block_in_place(|| {
            std::process::Command::new("sh")
                .args(["-c", &format!("{program} \"$1\""), "sh"])
                .arg(file.path())
                .status()
        });
        terminal.resume()?;
        screen.invalidate();
        match status {
            Ok(status) if status.success() => {
                let text = std::fs::read_to_string(file.path())?;
                self.editor.set_text(text.trim_end_matches('\n'));
            }
            _ => {
                self.transcript.note(Level::Warning, format!("{program} failed, so the text stays as it was"))
            }
        }
        Ok(())
    }
}

fn describe_age(seconds: u64) -> String {
    match seconds {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", seconds / 60),
        3600..86_400 => format!("{} h ago", seconds / 3600),
        _ => format!("{} days ago", seconds / 86_400),
    }
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The session as an indented list. Only a fork in the conversation indents, so a long one stays
/// readable.
fn tree_items(session: &Session) -> Vec<SelectItem> {
    let mut children: HashMap<Option<&str>, Vec<&Entry>> = HashMap::new();
    for entry in session.entries() {
        children.entry(entry.parent.as_deref()).or_default().push(entry);
    }
    let on_branch: HashSet<&str> = session.branch().iter().map(|entry| entry.id.as_str()).collect();
    let mut items = Vec::new();
    let mut open: Vec<(&Entry, usize)> = Vec::new();
    let mut next = Some((None, 0));
    while let Some((parent, depth)) = next {
        let below = children.remove(&parent).unwrap_or_default();
        let depth = depth + usize::from(below.len() > 1);
        open.extend(below.into_iter().rev().map(|entry| (entry, depth)));
        next = open.pop().map(|(entry, depth)| {
            if let Some(label) = tree_label(entry) {
                let mark = if on_branch.contains(entry.id.as_str()) { "• " } else { "  " };
                items.push(SelectItem::new(&entry.id, format!("{mark}{}{label}", "  ".repeat(depth)), ""));
            }
            (Some(entry.id.as_str()), depth)
        });
    }
    items
}

fn tree_label(entry: &Entry) -> Option<String> {
    match &entry.kind {
        Kind::Message(message) => match &**message {
            AgentMessage::User(message) => Some(format!("you: {}", summary_line(&message.content))),
            AgentMessage::Assistant(message) => {
                let text = summary_line(&message.content);
                (!text.is_empty()).then(|| format!("agent: {text}"))
            }
            AgentMessage::BashExecution(run) => Some(format!("! {}", one_line(&run.command))),
            _ => None,
        },
        Kind::Compaction { .. } => Some("(summary of everything above)".into()),
        _ => None,
    }
}
