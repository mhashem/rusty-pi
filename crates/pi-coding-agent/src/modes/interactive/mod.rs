//! The terminal app.

mod footer;
mod theme;
mod transcript;

use std::collections::HashMap;
use std::io::Write;
use std::time::Duration;

use anyhow::Result;
use pi_agent::{AgentEvent, AgentMessage, BashExecution};
use pi_ai::{CancellationToken, content_text};
use pi_tui::{Editor, EditorEvent, Frame, Input, Key, Keymap, Screen, Terminal, paint, truncate};
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::mpsc;
use tokio::time::Instant;

use crate::agent_session::{AgentSession, Notice, Reason, SessionEvent};
use crate::setup::{Prompt, Setup, cycle_model, cycle_thinking};
use crate::store;
use footer::Footer;
use theme::Theme;
use transcript::{Block, Level, Look, Status, Transcript, shell_block};

/// Actions of the app and their default keys. `keybindings.json` can change them.
const ACTIONS: &[(&str, &[&str])] = &[
    ("app.interrupt", &["escape"]),
    ("app.clear", &["ctrl+c"]),
    ("app.exit", &["ctrl+d"]),
    ("app.suspend", &["ctrl+z"]),
    ("app.thinking.cycle", &["shift+tab"]),
    ("app.thinking.toggle", &["ctrl+t"]),
    ("app.model.cycleForward", &["ctrl+p"]),
    ("app.model.cycleBackward", &["ctrl+shift+p"]),
    ("app.tools.expand", &["ctrl+o"]),
    ("app.message.followUp", &["alt+enter"]),
    ("app.message.dequeue", &["alt+up"]),
];

/// Fast enough to look smooth, slow enough not to keep the terminal busy.
const FRAME_TIME: Duration = Duration::from_millis(16);
const SPINNER_TIME: Duration = Duration::from_millis(100);
const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Ctrl+C twice within this time leaves the app.
const EXIT_WINDOW: Duration = Duration::from_millis(1000);

/// Everything the main loop waits for besides the clock.
enum Event {
    Input(Input),
    Session(SessionEvent),
    ShellOutput(usize, String),
    ShellDone(usize, Result<BashExecution>),
}

enum Activity {
    Working,
    Compacting,
    Retrying { attempt: u32, of: u32, at: Instant },
}

struct App {
    setup: Setup,
    session: AgentSession,
    events: mpsc::UnboundedSender<Event>,
    keymap: Keymap,
    look: Look,
    editor: Editor,
    transcript: Transcript,
    footer: Footer,
    activity: Option<Activity>,
    shell: Option<CancellationToken>,
    last_clear: Option<Instant>,
    spinner: usize,
    /// Prompts from the command line that wait for the ones before them.
    waiting: Vec<Prompt>,
    exit: bool,
}

/// Runs the app until the user leaves it. Returns the exit code.
pub async fn run(setup: Setup, prompts: Vec<Prompt>) -> Result<i32> {
    let (events, mut inbox) = mpsc::unbounded_channel();
    let sender = events.clone();
    setup.session.subscribe(move |event| {
        let _ = sender.send(Event::Session(event.clone()));
    });
    let sender = events.clone();
    let mut app = App::new(setup, events)?;
    let mut terminal = Terminal::enter()?;
    Terminal::read_input(move |input| sender.send(Event::Input(input)).is_ok());

    let mut resized = signal(SignalKind::window_change())?;
    let mut terminate = signal(SignalKind::terminate())?;
    let mut hangup = signal(SignalKind::hangup())?;
    let mut screen = Screen::default();
    let mut next_frame = Instant::now();
    let mut dirty = true;
    let mut code = 0;
    app.waiting = prompts;
    app.send_waiting();
    while !app.exit {
        tokio::select! {
            Some(event) = inbox.recv() => {
                if app.handle(event, &mut terminal, &mut screen)? {
                    dirty = true;
                }
            }
            _ = resized.recv() => dirty = true,
            _ = terminate.recv() => { code = 143; break; }
            _ = hangup.recv() => { code = 129; break; }
            () = tokio::time::sleep_until(next_frame), if dirty => {
                app.draw(&mut screen)?;
                dirty = false;
                next_frame = Instant::now() + FRAME_TIME;
            }
            () = tokio::time::sleep(SPINNER_TIME), if app.is_active() && !dirty => {
                app.spinner += 1;
                dirty = true;
            }
        }
    }
    app.stop();
    app.draw(&mut screen)?;
    screen.finish(&mut std::io::stdout())?;
    drop(terminal);
    // Lets running commands end properly.
    let _ = tokio::time::timeout(Duration::from_secs(2), async {
        while app.session.is_busy() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    if let Some(id) = app.session.with_session(|session| session.file().map(|_| session.id().to_owned())) {
        println!("{}", paint(app.look.theme.dim, &format!("Continue with: rusty-pi --session {id}")));
    }
    Ok(code)
}

impl App {
    fn new(setup: Setup, events: mpsc::UnboundedSender<Event>) -> Result<Self> {
        let settings = setup.environment.settings()?;
        let mut keymap = Keymap::with_actions(ACTIONS);
        let mut problems = setup.warnings.clone();
        problems.extend(load_keys(&mut keymap, &setup));
        let look = Look {
            theme: Theme::named(settings.theme.as_deref()),
            show_thinking: !settings.hide_thinking_block,
            unfold_tools: false,
            unfold_key: keymap.label("app.tools.expand"),
        };
        let session = setup.session.clone();
        let footer = Footer::new(session.cwd());
        let mut app = Self {
            setup,
            session,
            events,
            keymap,
            look,
            editor: Editor::default(),
            transcript: Transcript::default(),
            footer,
            activity: None,
            shell: None,
            last_clear: None,
            spinner: 0,
            waiting: Vec::new(),
            exit: false,
        };
        app.show_session();
        for problem in problems {
            app.transcript.note(Level::Warning, problem);
        }
        Ok(app)
    }

    /// Shows the current conversation from the start.
    fn show_session(&mut self) {
        self.transcript.clear();
        let messages = self.session.messages();
        if messages.is_empty() {
            self.transcript.note(Level::Info, self.welcome());
        }
        for message in &messages {
            if let AgentMessage::User(message) = message {
                self.editor.add_history(&content_text(&message.content));
            }
        }
        self.transcript.load(&messages);
        self.footer.refresh(&self.session);
    }

    fn welcome(&self) -> String {
        let key = |action: &str| self.keymap.label(action);
        let resources = self.session.resources();
        let mut lines = vec![
            format!("rusty-pi {}", env!("CARGO_PKG_VERSION")),
            format!(
                "{} stops, {} twice exits, {} changes the model, {} the thinking level, !command runs a command",
                key("app.interrupt"),
                key("app.clear"),
                key("app.model.cycleForward"),
                key("app.thinking.cycle"),
            ),
        ];
        let mut list = |title: &str, names: Vec<String>| {
            if !names.is_empty() {
                lines.push(format!("{title}: {}", names.join(", ")));
            }
        };
        list(
            "Instructions",
            resources.context_files.iter().map(|file| file.path.display().to_string()).collect(),
        );
        list("Skills", resources.skills.iter().map(|skill| skill.name.clone()).collect());
        lines.join("\n")
    }

    fn is_active(&self) -> bool {
        self.activity.is_some() || self.shell.is_some()
    }

    /// Returns whether the screen has to be drawn again.
    fn handle(&mut self, event: Event, terminal: &mut Terminal, screen: &mut Screen) -> Result<bool> {
        match event {
            Event::Input(Input::Key(key)) if self.keymap.matches("app.suspend", &key) => {
                screen.finish(&mut std::io::stdout())?;
                terminal.suspend()?;
                // SAFETY: stops this process like Ctrl+Z in a shell does. It goes on here after `fg`.
                unsafe { libc::raise(libc::SIGTSTP) };
                terminal.resume()?;
                screen.invalidate();
            }
            Event::Input(input) => self.input(&input),
            Event::Session(event) => return Ok(self.session_event(event)),
            Event::ShellOutput(index, text) => self.transcript.change(index, |block| {
                if let Block::Shell { output, .. } = block {
                    *output = text;
                }
            }),
            Event::ShellDone(index, result) => {
                self.shell = None;
                match result {
                    Ok(run) => self.transcript.change(index, |block| *block = shell_block(&run)),
                    Err(error) => self.transcript.note(Level::Error, format!("{error:#}")),
                }
            }
        }
        Ok(true)
    }

    fn input(&mut self, input: &Input) {
        if let Input::Key(key) = input
            && self.app_key(key)
        {
            return;
        }
        if let EditorEvent::Submitted(text) = self.editor.handle(input, &self.keymap) {
            self.submit(&text, false);
        }
    }

    /// Handles keys of the app. Returns false for keys that belong to the editor.
    fn app_key(&mut self, key: &Key) -> bool {
        let is = |action: &str| self.keymap.matches(action, key);
        if is("app.interrupt") && !self.editor.has_menu() {
            self.stop();
        } else if is("app.clear") {
            let again = self.last_clear.is_some_and(|time| time.elapsed() < EXIT_WINDOW);
            if again && self.editor.is_empty() {
                self.exit = true;
            }
            self.editor.clear();
            self.last_clear = Some(Instant::now());
        } else if is("app.exit") && self.editor.is_empty() {
            self.exit = true;
        } else if is("app.thinking.cycle") {
            match cycle_thinking(&self.session) {
                Some(_) => self.footer.refresh(&self.session),
                None => self.transcript.note(Level::Info, "This model has only one thinking level"),
            }
        } else if is("app.thinking.toggle") {
            self.look.show_thinking = !self.look.show_thinking;
            self.transcript.redraw();
        } else if is("app.tools.expand") {
            self.look.unfold_tools = !self.look.unfold_tools;
            self.transcript.redraw();
        } else if is("app.model.cycleForward") || is("app.model.cycleBackward") {
            let forward = is("app.model.cycleForward");
            match cycle_model(&self.session, &self.setup.cycle, forward) {
                Some(_) => self.footer.refresh(&self.session),
                None => self.transcript.note(Level::Info, "There is no other model to change to"),
            }
        } else if is("app.message.followUp") {
            let text = self.editor.text();
            self.editor.clear();
            self.submit(&text, true);
        } else if is("app.message.dequeue") {
            self.take_back_queue();
        } else {
            return false;
        }
        true
    }

    /// Stops what is running. Messages that were still waiting return to the editor.
    fn stop(&mut self) {
        if let Some(signal) = &self.shell {
            signal.cancel();
        }
        if self.session.is_busy() {
            self.waiting.clear();
            self.take_back_queue();
            self.session.abort();
        }
    }

    fn take_back_queue(&mut self) {
        let (steering, follow_up) = self.session.clear_queues();
        let mut texts: Vec<String> = steering.into_iter().chain(follow_up).collect();
        if texts.is_empty() {
            return;
        }
        texts.extend(Some(self.editor.text()).filter(|text| !text.is_empty()));
        self.editor.set_text(&texts.join("\n\n"));
    }

    fn submit(&mut self, text: &str, later: bool) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        self.editor.add_history(text);
        if let Some(command) = trimmed.strip_prefix('!') {
            let hidden = command.starts_with('!');
            self.run_shell(command.trim_start_matches('!').trim(), hidden);
            return;
        }
        let prompt = Prompt { text: trimmed.to_owned(), images: Vec::new() };
        if let Err(error) = self.send(prompt, later) {
            self.transcript.note(Level::Error, format!("{error:#}"));
            // Nothing the user typed gets lost.
            self.editor.set_text(text);
        }
    }

    fn send(&mut self, prompt: Prompt, later: bool) -> Result<()> {
        if self.session.is_busy() {
            return if later {
                self.session.follow_up(&prompt.text, prompt.images)
            } else {
                self.session.steer(&prompt.text, prompt.images)
            };
        }
        let accepted = self.session.accept(&prompt.text, prompt.images)?;
        self.activity = Some(Activity::Working);
        tokio::spawn(accepted.run());
        Ok(())
    }

    fn send_waiting(&mut self) {
        if !self.waiting.is_empty() && !self.session.is_busy() {
            let prompt = self.waiting.remove(0);
            if let Err(error) = self.send(prompt, false) {
                self.waiting.clear();
                self.transcript.note(Level::Error, format!("{error:#}"));
            }
        }
    }

    fn run_shell(&mut self, command: &str, hidden: bool) {
        if command.is_empty() {
            return;
        }
        if self.shell.is_some() {
            self.transcript.note(Level::Warning, "Another command is still running");
            return;
        }
        let index = self.transcript.push(Block::Shell {
            command: command.to_owned(),
            output: String::new(),
            status: Status::Running,
            hidden,
            note: None,
        });
        let signal = CancellationToken::new();
        self.shell = Some(signal.clone());
        let (session, events, command) = (self.session.clone(), self.events.clone(), command.to_owned());
        tokio::spawn(async move {
            let update = |output: &str| {
                let _ = events.send(Event::ShellOutput(index, output.to_owned()));
            };
            let result = session.run_bash(&command, hidden, &signal, &update).await;
            let _ = events.send(Event::ShellDone(index, result));
        });
    }

    fn session_event(&mut self, event: SessionEvent) -> bool {
        match event {
            SessionEvent::Agent(event) => return self.agent_event(*event),
            SessionEvent::Notice(notice) => self.notice(notice),
        }
        true
    }

    fn agent_event(&mut self, event: AgentEvent) -> bool {
        match event {
            AgentEvent::AgentStart => self.activity = Some(Activity::Working),
            AgentEvent::MessageStart { message: AgentMessage::Assistant(_) } => {
                self.transcript.start_response()
            }
            AgentEvent::MessageUpdate { assistant_message_event } => {
                self.transcript.stream(&assistant_message_event)
            }
            AgentEvent::MessageEnd { message: AgentMessage::Assistant(message) } => {
                self.transcript.finish_response(&message);
                self.footer.refresh(&self.session);
            }
            // The tool events already showed the result, and shell commands show themselves.
            AgentEvent::MessageEnd {
                message: AgentMessage::ToolResult(_) | AgentMessage::BashExecution(_),
            } => {
                return false;
            }
            AgentEvent::MessageEnd { message } => self.transcript.add_message(&message),
            AgentEvent::ToolExecutionUpdate { tool_call_id, partial_result, .. } => {
                self.transcript.change_tool(&tool_call_id, |tool| tool.output = Some(partial_result));
            }
            AgentEvent::ToolExecutionEnd { tool_call_id, result, is_error, .. } => {
                self.transcript.change_tool(&tool_call_id, |tool| {
                    tool.output = Some(result);
                    tool.status = if is_error { Status::Failed } else { Status::Done };
                });
            }
            _ => return false,
        }
        true
    }

    fn notice(&mut self, notice: Notice) {
        match notice {
            Notice::CompactionStart { .. } => self.activity = Some(Activity::Compacting),
            Notice::CompactionEnd { reason, result, aborted, error_message, .. } => {
                self.activity = self.session.is_busy().then_some(Activity::Working);
                match (result, error_message) {
                    (Some(result), _) => {
                        let why = match reason {
                            Reason::Manual => "",
                            Reason::Threshold | Reason::Overflow => " to make room",
                        };
                        let text = format!(
                            "Summarized the older part of the conversation{why} ({}k tokens before)",
                            result.tokens_before / 1000
                        );
                        self.transcript.note(Level::Info, text);
                    }
                    (None, _) if aborted => self.transcript.note(Level::Warning, "Compaction stopped"),
                    (None, error) => {
                        let error = error.unwrap_or_default();
                        self.transcript.note(Level::Error, format!("Compaction failed: {error}"));
                    }
                }
                self.footer.refresh(&self.session);
            }
            Notice::AutoRetryStart { attempt, max_attempts, delay_ms, .. } => {
                let at = Instant::now() + Duration::from_millis(delay_ms);
                self.activity = Some(Activity::Retrying { attempt, of: max_attempts, at });
            }
            Notice::SaveFailed { error_message } => self.transcript.note(Level::Error, error_message),
            Notice::AgentSettled { .. } => {
                self.activity = None;
                self.footer.refresh(&self.session);
                self.send_waiting();
            }
            Notice::ThinkingLevelChanged { .. } | Notice::SessionInfoChanged { .. } => {
                self.footer.refresh(&self.session);
            }
            Notice::QueueUpdate { .. } | Notice::AutoRetryEnd { .. } => {}
        }
    }

    // --- Drawing ---

    fn draw(&mut self, screen: &mut Screen) -> Result<()> {
        let (width, height) = Terminal::size();
        let frame = self.frame(width, height);
        screen.draw(&mut std::io::stdout(), &frame, width, height)?;
        std::io::stdout().flush()?;
        Ok(())
    }

    fn frame(&mut self, width: usize, height: usize) -> Frame {
        let mut lines = Vec::new();
        self.transcript.render(width, &self.look, self.session.cwd(), &mut lines);
        let theme = &self.look.theme;
        if let Some(status) = self.status() {
            lines.push(truncate(&status, width));
            lines.push(String::new());
        }
        let (steering, follow_up) = self.session.queued();
        for (kind, texts) in [("Next", steering), ("Later", follow_up)] {
            for text in texts {
                let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                lines.push(truncate(&paint(theme.dim, &format!("{kind}: {text}")), width));
            }
        }
        let border = if self.editor.text().trim_start().starts_with('!') { theme.shell } else { theme.dim };
        let rows = (height / 3).max(3);
        let (editor, (row, column)) = self.editor.render(width, rows, border, theme.accent, theme.dim);
        let cursor = Some((lines.len() + row, column));
        lines.extend(editor);
        lines.extend(self.footer.render(width, theme));
        Frame { lines, cursor }
    }

    fn status(&self) -> Option<String> {
        let theme = &self.look.theme;
        let stop = self.keymap.label("app.interrupt");
        let text = match &self.activity {
            Some(Activity::Working) => format!("Working ({stop} to stop)"),
            Some(Activity::Compacting) => format!("Summarizing the conversation ({stop} to stop)"),
            Some(Activity::Retrying { attempt, of, at }) => {
                let seconds = at.saturating_duration_since(Instant::now()).as_secs_f64().ceil();
                format!("The request failed. Attempt {attempt} of {of} in {seconds}s ({stop} to stop)")
            }
            None if self.shell.is_some() => format!("Running ({stop} to stop)"),
            None => return None,
        };
        let spinner = SPINNER[self.spinner % SPINNER.len()];
        Some(format!("{} {}", paint(theme.accent, spinner), paint(theme.dim, &text)))
    }
}

/// Applies `keybindings.json`: an object from action to a key or a list of keys.
fn load_keys(keymap: &mut Keymap, setup: &Setup) -> Vec<String> {
    let path = setup.environment.dir.join("keybindings.json");
    let file = match store::read_object(&path) {
        Ok(file) => file,
        Err(error) => return vec![format!("{error:#}")],
    };
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Keys {
        One(String),
        Many(Vec<String>),
    }
    let bindings: HashMap<String, Keys> = match serde_json::from_value(file.into()) {
        Ok(bindings) => bindings,
        Err(error) => return vec![format!("There is a mistake in {}: {error}", path.display())],
    };
    bindings
        .into_iter()
        .filter_map(|(action, keys)| {
            let keys = match keys {
                Keys::One(key) => vec![key],
                Keys::Many(keys) => keys,
            };
            keymap.bind(&action, &keys).err().map(|problem| format!("{}: {problem}", path.display()))
        })
        .collect()
}
