//! An agent working on a saved conversation.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use anyhow::{Result, bail};
use async_trait::async_trait;
use pi_agent::{Agent, AgentEvent, AgentMessage, BashExecution, Hooks, NextTurn, QueueMode, Tool};
use pi_ai::{
    AssistantMessage, CancellationToken, Content, Context, EventStream, Model, Provider, StreamOptions,
    ThinkingLevel, Usage, UserMessage, errors, now_ms,
};
use serde::Serialize;

use crate::compaction::{self, Compacted};
use crate::prompt::{self, PromptInput};
use crate::registry::Registry;
use crate::resources::Resources;
use crate::session::Session;
use crate::settings::{QueueSetting, Settings};
use crate::tools::{self, Ending, Shell};

/// Everything a front end needs to know about, in order. Serializes to pi's JSON events.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum SessionEvent {
    Agent(Box<AgentEvent>),
    Notice(Notice),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum Notice {
    QueueUpdate {
        steering: Vec<String>,
        follow_up: Vec<String>,
    },
    CompactionStart {
        reason: Reason,
    },
    CompactionEnd {
        reason: Reason,
        result: Option<Box<Compacted>>,
        aborted: bool,
        will_retry: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        error_message: Option<String>,
    },
    AutoRetryStart {
        attempt: u32,
        max_attempts: u32,
        delay_ms: u64,
        error_message: String,
    },
    AutoRetryEnd {
        success: bool,
        attempt: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        final_error: Option<String>,
    },
    ThinkingLevelChanged {
        level: ThinkingLevel,
    },
    SessionInfoChanged {
        name: Option<String>,
    },
    /// The conversation goes on, but could not be written to disk.
    SaveFailed {
        error_message: String,
    },
    /// Nothing is left to do: no retry, compaction or queued message is pending.
    AgentSettled {
        aborted: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Reason {
    /// The user asked for it.
    Manual,
    /// The conversation came close to the model's limit.
    Threshold,
    /// The provider refused the conversation as too long.
    Overflow,
}

pub struct SessionOptions {
    pub cwd: PathBuf,
    pub settings: Settings,
    pub registry: Arc<Registry>,
    pub provider: Arc<dyn Provider>,
    pub session: Session,
    pub model: Model,
    pub thinking: ThinkingLevel,
    /// Names of the active tools.
    pub tools: Vec<String>,
    pub resources: Resources,
    pub custom_prompt: Option<String>,
    pub append_prompt: Vec<String>,
}

type Listener = Arc<dyn Fn(&SessionEvent) + Send + Sync>;

struct State {
    session: Session,
    settings: Settings,
    resources: Resources,
    tools: Vec<String>,
    /// What the user asked for. The agent uses the nearest level the model supports.
    wanted_thinking: ThinkingLevel,
    auto_compaction: bool,
    auto_retry: bool,
    /// Retries of the current prompt so far.
    retries: u32,
    /// Set while there is something to abort.
    operation: Option<CancellationToken>,
}

struct Inner {
    cwd: PathBuf,
    registry: Arc<Registry>,
    provider: Arc<dyn Provider>,
    custom_prompt: Option<String>,
    append_prompt: Vec<String>,
    agent: Agent,
    state: Mutex<State>,
    listeners: Mutex<Vec<Listener>>,
}

/// Cheap to clone. All clones share one conversation.
#[derive(Clone)]
pub struct AgentSession(Arc<Inner>);

/// Adds keys and headers to every request, so that nothing else has to handle them.
struct WithCredentials {
    provider: Arc<dyn Provider>,
    registry: Arc<Registry>,
}

impl Provider for WithCredentials {
    fn stream(&self, model: &Model, context: Context, mut options: StreamOptions) -> EventStream {
        match self.registry.credentials(&model.provider) {
            Ok((key, headers)) => {
                options.api_key = key;
                options.headers.extend(headers.into_iter().map(|(name, value)| (name, Some(value))));
                self.provider.stream(model, context, options)
            }
            Err(error) => EventStream::failed(model, format!("{error:#}")),
        }
    }
}

impl AgentSession {
    pub fn new(options: SessionOptions) -> Self {
        let provider: Arc<dyn Provider> =
            Arc::new(WithCredentials { provider: options.provider, registry: options.registry.clone() });
        let agent = Agent::new(provider.clone(), options.model);
        let mode = |setting| match setting {
            QueueSetting::OneAtATime => QueueMode::OneAtATime,
            QueueSetting::All => QueueMode::All,
        };
        agent.set_queue_modes(mode(options.settings.steering_mode), mode(options.settings.follow_up_mode));
        let state = State {
            session: options.session,
            resources: options.resources,
            tools: options.tools,
            wanted_thinking: options.thinking,
            auto_compaction: options.settings.compaction.enabled,
            auto_retry: options.settings.retry.enabled,
            retries: 0,
            settings: options.settings,
            operation: None,
        };
        let inner = Arc::new(Inner {
            cwd: options.cwd,
            registry: options.registry,
            provider,
            custom_prompt: options.custom_prompt,
            append_prompt: options.append_prompt,
            agent,
            state: Mutex::new(state),
            listeners: Mutex::default(),
        });
        // The agent must not keep the session alive, since the session owns the agent.
        let weak = Arc::downgrade(&inner);
        inner.agent.subscribe(move |event| {
            if let Some(inner) = weak.upgrade() {
                AgentSession(inner).on_agent_event(event);
            }
        });
        inner.agent.set_hooks(Arc::new(CompactBetweenTurns(Arc::downgrade(&inner))));
        let session = Self(inner);
        session.load_conversation();
        session.refresh();
        session
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn subscribe(&self, listener: impl Fn(&SessionEvent) + Send + Sync + 'static) {
        self.0.listeners.lock().unwrap().push(Arc::new(listener));
    }

    fn emit(&self, event: &SessionEvent) {
        let listeners = self.0.listeners.lock().unwrap().clone();
        listeners.iter().for_each(|listener| listener(event));
    }

    fn notify(&self, notice: Notice) {
        self.emit(&SessionEvent::Notice(notice));
    }

    fn on_agent_event(&self, event: &AgentEvent) {
        if let AgentEvent::MessageEnd { message } = event {
            self.save(message);
        }
        let mut event = event.clone();
        if let AgentEvent::AgentEnd { messages, will_retry } = &mut event {
            let reply = messages.iter().rev().find_map(|message| match message {
                AgentMessage::Assistant(reply) => Some(reply),
                _ => None,
            });
            *will_retry = Some(reply.is_some_and(|reply| self.should_retry(reply)));
        }
        let delivered = matches!(event, AgentEvent::MessageEnd { message: AgentMessage::User(_) });
        self.emit(&SessionEvent::Agent(Box::new(event)));
        // A queued message that was just delivered is no longer waiting.
        if delivered {
            self.notify_queues();
        }
    }

    fn save(&self, message: &AgentMessage) {
        let saved = self.state().session.append_message(message);
        self.report(saved);
    }

    fn report<T>(&self, saved: Result<T>) {
        if let Err(error) = saved {
            self.notify(Notice::SaveFailed { error_message: format!("{error:#}") });
        }
    }

    /// Rebuilds the tools and the system prompt after something they depend on changed.
    fn refresh(&self) {
        let model = self.model();
        let state = self.state();
        let mut env = vec![
            ("PI_SESSION_ID".to_owned(), state.session.id().to_owned()),
            ("PI_PROVIDER".to_owned(), model.provider.clone()),
            ("PI_MODEL".to_owned(), model.id.clone()),
            ("PI_REASONING_LEVEL".to_owned(), self.thinking().to_string()),
        ];
        if let Some(file) = state.session.file() {
            env.push(("PI_SESSION_FILE".to_owned(), file.display().to_string()));
        }
        let mut shell = Self::shell(&state.settings);
        shell.env = env;
        let active: Vec<Arc<dyn Tool>> = tools::all(&self.0.cwd, shell)
            .into_iter()
            .filter(|tool| state.tools.contains(&tool.definition().name))
            .collect();
        let prompt = prompt::build(&PromptInput {
            custom: self.0.custom_prompt.as_deref(),
            append: &self.0.append_prompt,
            tools: &state.tools,
            model: Some(&model),
            cwd: &self.0.cwd,
            resources: &state.resources,
        });
        let id = state.session.id().to_owned();
        drop(state);
        self.0.agent.set_tools(active);
        self.0.agent.set_system_prompt(prompt);
        self.0.agent.update_options(|options| options.session_id = Some(id));
    }

    fn shell(settings: &Settings) -> Shell {
        Shell {
            path: settings.shell_path.clone(),
            prefix: settings.shell_command_prefix.clone(),
            env: Vec::new(),
        }
    }

    fn load_conversation(&self) {
        let mut messages = self.state().session.conversation().messages;
        // The file keeps failed replies. At the end they would stand in the way of trying again.
        while matches!(messages.last(), Some(AgentMessage::Assistant(reply)) if reply.failed()) {
            messages.pop();
        }
        self.0.agent.set_messages(messages);
    }

    // --- Looking at the session ---

    pub fn cwd(&self) -> &Path {
        &self.0.cwd
    }

    pub fn registry(&self) -> &Registry {
        &self.0.registry
    }

    pub fn model(&self) -> Model {
        self.0.agent.model()
    }

    pub fn thinking(&self) -> ThinkingLevel {
        self.0.agent.thinking()
    }

    pub fn messages(&self) -> Vec<AgentMessage> {
        self.0.agent.messages()
    }

    pub fn resources(&self) -> Resources {
        self.state().resources.clone()
    }

    pub fn active_tools(&self) -> Vec<String> {
        self.state().tools.clone()
    }

    pub fn system_prompt(&self) -> String {
        self.0.agent.system_prompt()
    }

    /// Reads from the saved session.
    pub fn with_session<T>(&self, read: impl FnOnce(&Session) -> T) -> T {
        read(&self.state().session)
    }

    pub fn is_busy(&self) -> bool {
        self.state().operation.is_some()
    }

    /// Tokens in the conversation, by the last count from the provider.
    pub fn context_tokens(&self) -> u64 {
        let messages = self.messages();
        if messages.is_empty() { 0 } else { compaction::context_tokens(&messages, &self.system_prompt()) }
    }

    pub fn total_usage(&self) -> Usage {
        self.state().session.total_usage()
    }

    // --- Changing it ---

    pub fn set_model(&self, model: Model) {
        let saved = self.state().session.append_model(&model.provider, &model.id);
        self.0.agent.set_model(model);
        self.report(saved);
        self.apply_thinking();
        self.refresh();
    }

    pub fn set_thinking(&self, level: ThinkingLevel) {
        self.state().wanted_thinking = level;
        self.apply_thinking();
        self.refresh();
    }

    fn apply_thinking(&self) {
        let level = self.model().clamp_thinking(self.state().wanted_thinking);
        if level != self.thinking() {
            self.0.agent.set_thinking(level);
            let saved = self.state().session.append_thinking(level);
            self.report(saved);
            self.notify(Notice::ThinkingLevelChanged { level });
        }
    }

    /// Records the model and level a new session starts with.
    pub fn record_start(&self) {
        let level = self.model().clamp_thinking(self.state().wanted_thinking);
        self.0.agent.set_thinking(level);
        let conversation = self.with_session(Session::conversation);
        let model = self.model();
        let reference = (model.provider.clone(), model.id.clone());
        let mut results = Vec::new();
        if conversation.model != Some(reference) {
            results.push(self.state().session.append_model(&model.provider, &model.id));
        }
        if conversation.thinking != Some(level) {
            results.push(self.state().session.append_thinking(level));
        }
        results.into_iter().for_each(|saved| self.report(saved));
        self.refresh();
    }

    pub fn set_name(&self, name: &str) -> Result<()> {
        self.state().session.append_name(name)?;
        self.notify(Notice::SessionInfoChanged {
            name: self.with_session(|session| session.name().map(Into::into)),
        });
        Ok(())
    }

    pub fn set_auto_compaction(&self, enabled: bool) {
        self.state().auto_compaction = enabled;
    }

    pub fn auto_compaction(&self) -> bool {
        self.state().auto_compaction
    }

    pub fn set_auto_retry(&self, enabled: bool) {
        self.state().auto_retry = enabled;
    }

    pub fn set_queue_modes(&self, steering: QueueMode, follow_up: QueueMode) {
        self.0.agent.set_queue_modes(steering, follow_up);
    }

    pub fn queue_modes(&self) -> (QueueMode, QueueMode) {
        self.0.agent.queue_modes()
    }

    pub fn set_resources(&self, resources: Resources, settings: Settings) {
        let mut state = self.state();
        state.resources = resources;
        state.settings = settings;
        drop(state);
        self.refresh();
    }

    /// Switches to another session: a new one, a saved one or a fork.
    pub fn replace_session(&self, session: Session) -> Result<()> {
        self.ensure_idle()?;
        let conversation = session.conversation();
        self.state().session = session;
        self.0.agent.clear_queues();
        self.load_conversation();
        // Go on with the model the conversation was held with, if it is still usable.
        let known = conversation.model.and_then(|(provider, id)| {
            let registry = &self.0.registry;
            let found = registry.models().iter().find(|model| model.provider == provider && model.id == id);
            found.filter(|model| registry.has_key(&model.provider)).cloned()
        });
        if let Some(model) = known {
            self.0.agent.set_model(model);
        }
        if let Some(level) = conversation.thinking {
            self.state().wanted_thinking = level;
        }
        self.record_start();
        Ok(())
    }

    /// Moves to another point of the session. A prompt is taken back: the conversation continues
    /// before it, and its text is returned for editing.
    pub fn navigate(&self, id: &str) -> Result<Option<String>> {
        self.ensure_idle()?;
        let prompt = {
            let mut state = self.state();
            let Some(entry) = state.session.entry(id) else { bail!("The session has no entry {id}") };
            let (prompt, parent) = (entry.prompt(), entry.parent.clone());
            let target = if prompt.is_some() { parent } else { Some(id.to_owned()) };
            state.session.set_leaf(target.as_deref())?;
            prompt
        };
        self.load_conversation();
        Ok(prompt)
    }

    fn ensure_idle(&self) -> Result<()> {
        if self.is_busy() {
            bail!("The agent is still working. Stop it first.");
        }
        Ok(())
    }

    // --- Working ---

    /// Marks the session as busy. Dropping the result ends that.
    fn begin(&self) -> Result<Operation> {
        let mut state = self.state();
        if state.operation.is_some() {
            bail!("The agent is still working. Queue the message or stop it first.");
        }
        let signal = CancellationToken::new();
        state.operation = Some(signal.clone());
        Ok(Operation { session: self.clone(), signal })
    }

    /// Stops whatever is going on: a response, a tool, a retry or a compaction.
    pub fn abort(&self) {
        if let Some(signal) = &self.state().operation {
            signal.cancel();
        }
        self.0.agent.abort();
    }

    fn user_message(&self, text: &str, images: Vec<Content>) -> Result<AgentMessage> {
        let text = self.state().resources.expand(text).map_err(anyhow::Error::msg)?;
        let mut content = vec![Content::text(text)];
        content.extend(images);
        Ok(AgentMessage::User(UserMessage { content, timestamp: now_ms() }))
    }

    /// Sends a prompt and returns once everything that follows from it is done. Failures of the
    /// model are part of the conversation, not an `Err`.
    pub async fn prompt(&self, text: &str, images: Vec<Content>) -> Result<()> {
        self.accept(text, images)?.run().await;
        Ok(())
    }

    /// Checks that a prompt can be sent and reserves the session for it.
    pub fn accept(&self, text: &str, images: Vec<Content>) -> Result<AcceptedPrompt> {
        let message = self.user_message(text, images)?;
        let provider = self.model().provider;
        if !self.0.registry.has_key(&provider) {
            bail!("{}", missing_key(&provider));
        }
        Ok(AcceptedPrompt { message, operation: self.begin()? })
    }

    fn last_reply(&self) -> Option<AssistantMessage> {
        match self.messages().pop() {
            Some(AgentMessage::Assistant(message)) => Some(message),
            _ => None,
        }
    }

    fn should_retry(&self, reply: &AssistantMessage) -> bool {
        let state = self.state();
        errors::is_retryable(reply)
            && !errors::is_context_overflow(reply)
            && state.auto_retry
            && state.retries < state.settings.retry.max_retries
    }

    /// Runs the agent, then deals with failures that can be recovered from.
    async fn work(&self, prompts: Vec<AgentMessage>, signal: &CancellationToken) {
        let retry = self.state().settings.retry;
        self.state().retries = 0;
        let mut recovered_overflow = false;
        let mut result = self.0.agent.prompt(prompts).await;
        loop {
            let Some(reply) = self.last_reply().filter(|_| result.is_ok() && !signal.is_cancelled()) else {
                break;
            };
            if errors::is_context_overflow(&reply) && self.auto_compaction() && !recovered_overflow {
                recovered_overflow = true;
                self.drop_last_reply();
                if !self.compact_automatically(Reason::Overflow, true, signal).await {
                    break;
                }
            } else if self.should_retry(&reply) {
                let attempt = {
                    let mut state = self.state();
                    state.retries += 1;
                    state.retries
                };
                let delay_ms = (retry.base_delay_ms << (attempt - 1).min(10)).min(60_000);
                self.notify(Notice::AutoRetryStart {
                    attempt,
                    max_attempts: retry.max_retries,
                    delay_ms,
                    error_message: reply.error_message.unwrap_or_default(),
                });
                self.drop_last_reply();
                tokio::select! {
                    () = signal.cancelled() => {
                        let final_error = Some("Retry cancelled".into());
                        self.notify(Notice::AutoRetryEnd { success: false, attempt, final_error });
                        return;
                    }
                    () = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                }
            } else {
                let attempt = self.state().retries;
                if attempt > 0 {
                    let success = !reply.failed();
                    self.notify(Notice::AutoRetryEnd { success, attempt, final_error: reply.error_message });
                }
                break;
            }
            result = self.0.agent.resume().await;
        }
    }

    /// Forgets a failed reply. It stays in the session file, but the model never sees it.
    fn drop_last_reply(&self) {
        let mut messages = self.messages();
        messages.pop();
        self.0.agent.set_messages(messages);
    }

    // --- Compaction ---

    fn compaction_due(&self) -> bool {
        let mut settings = self.state().settings.compaction;
        settings.enabled = self.auto_compaction();
        compaction::is_due(self.context_tokens(), &self.model(), &settings)
    }

    /// Replaces the older part of the conversation with a summary, on request.
    pub async fn compact(&self, focus: Option<&str>) -> Result<Compacted> {
        let operation = self.begin()?;
        let result = self.run_compaction(Reason::Manual, focus, false, &operation.signal).await;
        drop(operation);
        match result {
            Ok(Some(compacted)) => Ok(compacted),
            Ok(None) => bail!("There is nothing to compact yet"),
            Err(error) => Err(error),
        }
    }

    /// Returns whether the conversation got shorter. Failures are reported as events.
    async fn compact_automatically(
        &self,
        reason: Reason,
        will_retry: bool,
        signal: &CancellationToken,
    ) -> bool {
        matches!(self.run_compaction(reason, None, will_retry, signal).await, Ok(Some(_)))
    }

    async fn run_compaction(
        &self,
        reason: Reason,
        focus: Option<&str>,
        will_retry: bool,
        signal: &CancellationToken,
    ) -> Result<Option<Compacted>> {
        let model = self.model();
        let plan = {
            let state = self.state();
            compaction::plan(&state.session, &model, &state.settings.compaction)
        };
        // Automatic attempts happen again and again, so there is nothing to say when there is
        // nothing to do. After an overflow the user has to know.
        if plan.is_none() && reason != Reason::Overflow {
            return Ok(None);
        }
        self.notify(Notice::CompactionStart { reason });
        let tokens = self.context_tokens();
        let result = match plan {
            Some(plan) => plan
                .run(&*self.0.provider, &model, self.thinking(), focus, signal, tokens)
                .await
                .and_then(|done| {
                    let mut state = self.state();
                    state.session.append_compaction(
                        &done.summary,
                        &done.first_kept,
                        done.tokens_before,
                        &done.details,
                        &done.usage,
                    )?;
                    Ok(done)
                }),
            None => {
                Err(anyhow::anyhow!("The conversation is too long for the model and cannot be shortened"))
            }
        };
        if result.is_ok() {
            self.load_conversation();
        }
        self.notify(Notice::CompactionEnd {
            reason,
            result: result.as_ref().ok().cloned().map(Box::new),
            aborted: signal.is_cancelled(),
            will_retry: will_retry && result.is_ok(),
            error_message: result.as_ref().err().map(|error| format!("{error:#}")),
        });
        result.map(Some)
    }

    // --- Queues and shell commands ---

    /// Delivers a message as soon as the current step is done.
    pub fn steer(&self, text: &str, images: Vec<Content>) -> Result<()> {
        self.0.agent.steer(self.user_message(text, images)?);
        self.notify_queues();
        Ok(())
    }

    /// Delivers a message once the agent would stop.
    pub fn follow_up(&self, text: &str, images: Vec<Content>) -> Result<()> {
        self.0.agent.follow_up(self.user_message(text, images)?);
        self.notify_queues();
        Ok(())
    }

    pub fn queued(&self) -> (Vec<String>, Vec<String>) {
        let (steering, follow_up) = self.0.agent.queued();
        (texts(&steering), texts(&follow_up))
    }

    /// Takes back everything that is still waiting.
    pub fn clear_queues(&self) -> (Vec<String>, Vec<String>) {
        let (steering, follow_up) = self.0.agent.clear_queues();
        self.notify_queues();
        (texts(&steering), texts(&follow_up))
    }

    fn notify_queues(&self) {
        let (steering, follow_up) = self.queued();
        self.notify(Notice::QueueUpdate { steering, follow_up });
    }

    /// Runs a command for the user. The model learns about it with the next prompt, unless it is
    /// hidden.
    pub async fn run_bash(
        &self,
        command: &str,
        hidden: bool,
        signal: &CancellationToken,
        update: &(dyn Fn(&str) + Send + Sync),
    ) -> Result<BashExecution> {
        let shell = Self::shell(&self.state().settings);
        let result = tools::run_command(command, &self.0.cwd, &shell, None, signal, update).await;
        let result = result.map_err(anyhow::Error::msg)?;
        let execution = BashExecution {
            command: command.to_owned(),
            output: result.output,
            exit_code: match result.ending {
                Ending::Exited(code) => Some(code),
                _ => None,
            },
            cancelled: result.ending == Ending::Aborted,
            truncated: result.note.is_some(),
            full_output_path: result.full_output.map(|path| path.display().to_string()),
            timestamp: now_ms(),
            exclude_from_context: hidden,
        };
        let message = AgentMessage::BashExecution(execution.clone());
        // In the middle of a run this would end up between a tool call and its result.
        if self.is_busy() {
            self.0.agent.steer(message);
        } else {
            self.save(&message);
            self.0.agent.push_message(message);
        }
        Ok(execution)
    }
}

/// A prompt that is about to run. The session is busy as long as this exists.
pub struct AcceptedPrompt {
    message: AgentMessage,
    operation: Operation,
}

impl AcceptedPrompt {
    pub async fn run(self) {
        let Self { message, operation } = self;
        let session = operation.session.clone();
        let signal = operation.signal.clone();
        if session.compaction_due() {
            session.compact_automatically(Reason::Threshold, false, &signal).await;
        }
        let mut next = vec![message];
        while !next.is_empty() && !signal.is_cancelled() {
            session.work(next, &signal).await;
            // Messages can be queued in the moment between the agent's last look and its end.
            next = Vec::new();
            if !signal.is_cancelled() && !session.last_reply().is_some_and(|reply| reply.failed()) {
                let (steering, follow_up) = session.0.agent.clear_queues();
                next = steering.into_iter().chain(follow_up).collect();
            }
        }
        drop(operation);
        session.notify(Notice::AgentSettled { aborted: signal.is_cancelled() });
    }
}

pub fn missing_key(provider: &str) -> String {
    let variables = pi_ai::env::api_key_vars(provider).join(" or ");
    let advice = if variables.is_empty() {
        "Add one with /login.".to_owned()
    } else {
        format!("Set {variables}, or add one with /login.")
    };
    format!("There is no API key for {provider}. {advice}")
}

fn texts(messages: &[AgentMessage]) -> Vec<String> {
    let text = |message: &AgentMessage| match message {
        AgentMessage::User(message) => Some(pi_ai::content_text(&message.content)),
        _ => None,
    };
    messages.iter().filter_map(text).collect()
}

struct Operation {
    session: AgentSession,
    signal: CancellationToken,
}

impl Drop for Operation {
    fn drop(&mut self) {
        self.session.state().operation = None;
    }
}

/// A single prompt can lead to hundreds of steps, so waiting for its end would be too late.
struct CompactBetweenTurns(Weak<Inner>);

#[async_trait]
impl Hooks for CompactBetweenTurns {
    async fn next_turn(&self, _: &[AgentMessage], signal: &CancellationToken) -> NextTurn {
        let mut next = NextTurn::default();
        if let Some(inner) = self.0.upgrade() {
            let session = AgentSession(inner);
            if session.compaction_due()
                && session.compact_automatically(Reason::Threshold, false, signal).await
            {
                next.messages = Some(session.messages());
            }
        }
        next
    }
}
