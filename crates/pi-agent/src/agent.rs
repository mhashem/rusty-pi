//! A conversation with its queues, listeners and cancellation.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use pi_ai::{CancellationToken, Model, Provider, StreamOptions, ThinkingLevel, ToolCall};
use tokio::sync::watch;

use crate::agent_loop::{AgentEvent, Hooks, LoopConfig, NextTurn, run_loop};
use crate::message::AgentMessage;
use crate::tool::{Tool, ToolOutput};

/// How many queued messages the agent takes at once.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum QueueMode {
    #[default]
    OneAtATime,
    All,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AgentError {
    #[error("The agent is already working. Queue the message or wait until it is done.")]
    Busy,
    #[error("There is nothing to continue from")]
    NothingToContinue,
}

type Listener = Arc<dyn Fn(&AgentEvent) + Send + Sync>;

struct State {
    model: Model,
    thinking: ThinkingLevel,
    system_prompt: String,
    messages: Vec<AgentMessage>,
    tools: Vec<Arc<dyn Tool>>,
    options: StreamOptions,
    steering: VecDeque<AgentMessage>,
    follow_up: VecDeque<AgentMessage>,
    steering_mode: QueueMode,
    follow_up_mode: QueueMode,
    listeners: Vec<Listener>,
    hooks: Option<Arc<dyn Hooks>>,
    /// Set while a run is active.
    active: Option<CancellationToken>,
}

/// Cheap to clone. All clones share one conversation.
#[derive(Clone)]
pub struct Agent {
    provider: Arc<dyn Provider>,
    state: Arc<Mutex<State>>,
    running: Arc<watch::Sender<bool>>,
}

impl Agent {
    pub fn new(provider: Arc<dyn Provider>, model: Model) -> Self {
        let state = State {
            model,
            thinking: ThinkingLevel::Off,
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            options: StreamOptions::default(),
            steering: VecDeque::new(),
            follow_up: VecDeque::new(),
            steering_mode: QueueMode::default(),
            follow_up_mode: QueueMode::default(),
            listeners: Vec::new(),
            hooks: None,
            active: None,
        };
        Self { provider, state: Arc::new(Mutex::new(state)), running: Arc::new(watch::Sender::new(false)) }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Listeners run inside the loop, so they see events in order and must not block.
    pub fn subscribe(&self, listener: impl Fn(&AgentEvent) + Send + Sync + 'static) {
        self.state().listeners.push(Arc::new(listener));
    }

    /// Extra hooks. The agent's own queues are always consulted.
    pub fn set_hooks(&self, hooks: Arc<dyn Hooks>) {
        self.state().hooks = Some(hooks);
    }

    pub fn model(&self) -> Model {
        self.state().model.clone()
    }

    /// Takes effect with the next request, also during a run.
    pub fn set_model(&self, model: Model) {
        self.state().model = model;
    }

    pub fn thinking(&self) -> ThinkingLevel {
        self.state().thinking
    }

    pub fn set_thinking(&self, level: ThinkingLevel) {
        self.state().thinking = level;
    }

    pub fn set_system_prompt(&self, prompt: String) {
        self.state().system_prompt = prompt;
    }

    pub fn system_prompt(&self) -> String {
        self.state().system_prompt.clone()
    }

    pub fn set_tools(&self, tools: Vec<Arc<dyn Tool>>) {
        self.state().tools = tools;
    }

    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.state().tools.clone()
    }

    /// Changes request settings such as the API key.
    pub fn update_options(&self, change: impl FnOnce(&mut StreamOptions)) {
        change(&mut self.state().options);
    }

    pub fn messages(&self) -> Vec<AgentMessage> {
        self.state().messages.clone()
    }

    pub fn set_messages(&self, messages: Vec<AgentMessage>) {
        self.state().messages = messages;
    }

    pub fn push_message(&self, message: AgentMessage) {
        self.state().messages.push(message);
    }

    pub fn set_queue_modes(&self, steering: QueueMode, follow_up: QueueMode) {
        let mut state = self.state();
        state.steering_mode = steering;
        state.follow_up_mode = follow_up;
    }

    pub fn queue_modes(&self) -> (QueueMode, QueueMode) {
        let state = self.state();
        (state.steering_mode, state.follow_up_mode)
    }

    /// Delivers a message as soon as the current response and its tools are done.
    pub fn steer(&self, message: AgentMessage) {
        self.state().steering.push_back(message);
    }

    /// Delivers a message once the agent has nothing left to do.
    pub fn follow_up(&self, message: AgentMessage) {
        self.state().follow_up.push_back(message);
    }

    /// Queued steering and follow-up messages.
    pub fn queued(&self) -> (Vec<AgentMessage>, Vec<AgentMessage>) {
        let state = self.state();
        (state.steering.iter().cloned().collect(), state.follow_up.iter().cloned().collect())
    }

    /// Empties both queues and returns what was in them.
    pub fn clear_queues(&self) -> (Vec<AgentMessage>, Vec<AgentMessage>) {
        let mut state = self.state();
        (state.steering.drain(..).collect(), state.follow_up.drain(..).collect())
    }

    pub fn is_running(&self) -> bool {
        *self.running.borrow()
    }

    pub fn abort(&self) {
        if let Some(signal) = &self.state().active {
            signal.cancel();
        }
    }

    pub async fn wait_until_idle(&self) {
        let mut running = self.running.subscribe();
        // Fails only when the sender is gone, and `self` holds it.
        let _ = running.wait_for(|running| !running).await;
    }

    /// Sends messages and works until the agent is done. Returns what was added.
    pub async fn prompt(&self, messages: Vec<AgentMessage>) -> Result<Vec<AgentMessage>, AgentError> {
        self.run(messages).await
    }

    /// Answers the conversation as it stands, for example after a failed response was removed.
    pub async fn resume(&self) -> Result<Vec<AgentMessage>, AgentError> {
        match self.state().messages.last() {
            None | Some(AgentMessage::Assistant(_)) => return Err(AgentError::NothingToContinue),
            _ => {}
        }
        self.run(Vec::new()).await
    }

    async fn run(&self, prompts: Vec<AgentMessage>) -> Result<Vec<AgentMessage>, AgentError> {
        let (config, history) = {
            let mut state = self.state();
            if state.active.is_some() {
                return Err(AgentError::Busy);
            }
            let signal = CancellationToken::new();
            state.active = Some(signal.clone());
            let options = StreamOptions { signal, thinking: state.thinking, ..state.options.clone() };
            let config = LoopConfig {
                provider: self.provider.clone(),
                model: state.model.clone(),
                system_prompt: state.system_prompt.clone(),
                tools: state.tools.clone(),
                hooks: Arc::new(AgentHooks { agent: self.clone(), extra: state.hooks.clone() }),
                options,
            };
            (config, state.messages.clone())
        };
        self.running.send_replace(true);
        // Also clears the flag when the caller drops this future half-way.
        let _guard = RunGuard(self);
        let emit = |event: AgentEvent| self.handle(event);
        Ok(run_loop(prompts, history, config, &emit).await)
    }

    fn handle(&self, event: AgentEvent) {
        let listeners = {
            let mut state = self.state();
            if let AgentEvent::MessageEnd { message } = &event {
                state.messages.push(message.clone());
            }
            state.listeners.clone()
        };
        // Without the lock, so listeners can call back into the agent.
        for listener in listeners {
            listener(&event);
        }
    }
}

struct RunGuard<'a>(&'a Agent);

impl Drop for RunGuard<'_> {
    fn drop(&mut self) {
        self.0.state().active = None;
        self.0.running.send_replace(false);
    }
}

fn take(queue: &mut VecDeque<AgentMessage>, mode: QueueMode) -> Vec<AgentMessage> {
    match mode {
        QueueMode::All => queue.drain(..).collect(),
        QueueMode::OneAtATime => queue.pop_front().into_iter().collect(),
    }
}

/// Connects the loop to the agent's queues and to the application's hooks.
struct AgentHooks {
    agent: Agent,
    extra: Option<Arc<dyn Hooks>>,
}

#[async_trait]
impl Hooks for AgentHooks {
    async fn steering(&self) -> Vec<AgentMessage> {
        let mut state = self.agent.state();
        let mode = state.steering_mode;
        take(&mut state.steering, mode)
    }

    async fn follow_up(&self) -> Vec<AgentMessage> {
        let mut state = self.agent.state();
        let mode = state.follow_up_mode;
        take(&mut state.follow_up, mode)
    }

    async fn next_turn(&self, messages: &[AgentMessage], signal: &CancellationToken) -> NextTurn {
        let mut update = match &self.extra {
            Some(hooks) => hooks.next_turn(messages, signal).await,
            None => NextTurn::default(),
        };
        let mut state = self.agent.state();
        if let Some(messages) = &update.messages {
            state.messages = messages.clone();
        }
        update.model.get_or_insert_with(|| state.model.clone());
        update.thinking.get_or_insert(state.thinking);
        update
    }

    async fn before_tool(&self, call: &ToolCall) -> Option<String> {
        self.extra.as_ref()?.before_tool(call).await
    }

    async fn after_tool(&self, call: &ToolCall, output: ToolOutput) -> ToolOutput {
        match &self.extra {
            Some(hooks) => hooks.after_tool(call, output).await,
            None => output,
        }
    }
}
