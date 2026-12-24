//! Lets another program drive the agent.
//!
//! Commands arrive on stdin and responses and events leave on stdout, one JSON object per line. A
//! command may carry an `id`, which its response repeats. Names and shapes are pi's.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use pi_agent::{AgentMessage, QueueMode};
use pi_ai::{CancellationToken, Content, content_text};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::signal::unix::{SignalKind, signal};
use tokio::task::JoinSet;

use super::print::print_line;
use crate::agent_session::{AgentSession, Notice, SessionEvent};
use crate::paths::expand_home;
use crate::session::{Entry, Kind, Session};
use crate::setup::{Setup, cycle_model, cycle_thinking};

struct Rpc {
    setup: Setup,
    session: AgentSession,
    compacting: Arc<AtomicBool>,
    /// Cancels the shell commands started with `bash`.
    bash: Mutex<CancellationToken>,
}

/// Serves commands until stdin closes. Returns the exit code.
pub async fn run(setup: Setup) -> Result<i32> {
    let session = setup.session.clone();
    let compacting = Arc::new(AtomicBool::new(false));
    let flag = compacting.clone();
    session.subscribe(move |event| {
        match event {
            SessionEvent::Notice(Notice::CompactionStart { .. }) => flag.store(true, Ordering::Relaxed),
            SessionEvent::Notice(Notice::CompactionEnd { .. }) => flag.store(false, Ordering::Relaxed),
            _ => {}
        }
        if let Ok(line) = serde_json::to_string(event) {
            print_line(&line);
        }
    });
    let rpc = Arc::new(Rpc { setup, session: session.clone(), compacting, bash: Mutex::default() });

    let mut terminate = signal(SignalKind::terminate())?;
    let mut hangup = signal(SignalKind::hangup())?;
    let mut input = BufReader::new(tokio::io::stdin());
    let mut tasks = JoinSet::new();
    let mut line = Vec::new();
    let code = loop {
        // `read_until` keeps what it has read in `line` when another branch wins.
        let count = tokio::select! {
            count = input.read_until(b'\n', &mut line) => count.context("Could not read stdin")?,
            _ = terminate.recv() => break 143,
            _ = hangup.recv() => break 129,
        };
        if count == 0 {
            break 0;
        }
        let text = String::from_utf8_lossy(&line).trim().to_owned();
        line.clear();
        if text.is_empty() {
            continue;
        }
        let command: Value = match serde_json::from_str(&text) {
            Ok(command) => command,
            Err(error) => {
                respond(
                    &Value::Null,
                    "parse",
                    Err(anyhow::anyhow!("The command is not valid JSON: {error}")),
                );
                continue;
            }
        };
        let kind = command["type"].as_str().unwrap_or("").to_owned();
        match kind.as_str() {
            // These take a while. Other commands must get through in the meantime.
            "prompt" => {
                let result = rpc.prompt(&command, &mut tasks);
                respond(&command["id"], &kind, result);
            }
            "compact" | "bash" => {
                let rpc = rpc.clone();
                tasks.spawn(async move {
                    let result =
                        if kind == "bash" { rpc.bash(&command).await } else { rpc.compact(&command).await };
                    respond(&command["id"], &kind, result);
                });
            }
            _ => respond(&command["id"], &kind, rpc.handle(&kind, &command)),
        }
    };
    // Stops running commands properly before leaving.
    session.abort();
    rpc.bash.lock().unwrap().cancel();
    while tasks.join_next().await.is_some() {}
    Ok(code)
}

fn respond(id: &Value, command: &str, result: Result<Value>) {
    let mut response = json!({});
    if !id.is_null() {
        response["id"] = id.clone();
    }
    response["type"] = json!("response");
    response["command"] = json!(command);
    response["success"] = json!(result.is_ok());
    match result {
        // Most commands have nothing to return. The cycle commands say so when there is no other choice.
        Ok(Value::Null) if !command.starts_with("cycle_") => {}
        Ok(data) => response["data"] = data,
        Err(error) => response["error"] = json!(format!("{error:#}")),
    }
    print_line(&response.to_string());
}

fn text<'a>(command: &'a Value, name: &str) -> Result<&'a str> {
    command[name].as_str().with_context(|| format!("\"{name}\" is missing"))
}

fn flag(command: &Value, name: &str) -> Result<bool> {
    command[name].as_bool().with_context(|| format!("\"{name}\" must be true or false"))
}

fn images(command: &Value) -> Result<Vec<Content>> {
    match command.get("images") {
        Some(images) if !images.is_null() => {
            serde_json::from_value(images.clone()).context("\"images\" is not a list of image blocks")
        }
        _ => Ok(Vec::new()),
    }
}

fn mode_name(mode: QueueMode) -> &'static str {
    match mode {
        QueueMode::OneAtATime => "one-at-a-time",
        QueueMode::All => "all",
    }
}

impl Rpc {
    /// Answers as soon as the prompt is accepted. The events tell the rest.
    fn prompt(&self, command: &Value, tasks: &mut JoinSet<()>) -> Result<Value> {
        let (message, images) = (text(command, "message")?, images(command)?);
        if self.session.is_busy() {
            match command["streamingBehavior"].as_str() {
                Some("steer") => self.session.steer(message, images)?,
                Some("followUp") => self.session.follow_up(message, images)?,
                _ => bail!(
                    "The agent is still working. Set streamingBehavior to \"steer\" or \"followUp\" to queue the message."
                ),
            }
            return Ok(json!({"disposition": "queued"}));
        }
        let accepted = self.session.accept(message, images)?;
        tasks.spawn(accepted.run());
        Ok(json!({"disposition": "started"}))
    }

    async fn compact(&self, command: &Value) -> Result<Value> {
        let compacted = self.session.compact(command["customInstructions"].as_str()).await?;
        Ok(serde_json::to_value(compacted)?)
    }

    async fn bash(&self, command: &Value) -> Result<Value> {
        let hidden = command["excludeFromContext"].as_bool().unwrap_or(false);
        let signal = self.bash.lock().unwrap().clone();
        let update = |output: &str| {
            let mut event = json!({"type": "bash_execution_update", "output": output});
            if !command["id"].is_null() {
                event["id"] = command["id"].clone();
            }
            print_line(&event.to_string());
        };
        let done = self.session.run_bash(text(command, "command")?, hidden, &signal, &update).await?;
        Ok(json!({
            "output": done.output, "exitCode": done.exit_code, "cancelled": done.cancelled,
            "truncated": done.truncated, "fullOutputPath": done.full_output_path,
        }))
    }

    /// Commands that are done at once.
    fn handle(&self, kind: &str, command: &Value) -> Result<Value> {
        let session = &self.session;
        match kind {
            "steer" => {
                session.steer(text(command, "message")?, images(command)?)?;
                return Ok(json!({"disposition": "queued"}));
            }
            "follow_up" => {
                session.follow_up(text(command, "message")?, images(command)?)?;
                return Ok(json!({"disposition": "queued"}));
            }
            "abort" | "abort_retry" => session.abort(),
            "clear_queue" => {
                let (steering, follow_up) = session.clear_queues();
                return Ok(json!({"steering": steering, "followUp": follow_up}));
            }
            "abort_bash" => std::mem::take(&mut *self.bash.lock().unwrap()).cancel(),

            "get_state" => return Ok(self.state()),
            "get_messages" => return Ok(json!({"messages": session.messages()})),
            "get_last_assistant_text" => {
                let last = session.messages().into_iter().rev().find_map(|message| match message {
                    AgentMessage::Assistant(message) => Some(content_text(&message.content)),
                    _ => None,
                });
                return Ok(json!({"text": last}));
            }
            "get_session_stats" => return Ok(self.stats()),
            "get_commands" => return Ok(self.commands()),

            "set_model" => {
                let (provider, id) = (text(command, "provider")?, text(command, "modelId")?);
                let known = session.registry().models().iter();
                let model = known.clone().find(|model| model.provider == provider && model.id == id);
                let model = model.with_context(|| format!("There is no model {provider}/{id}"))?.clone();
                session.set_model(model.clone());
                return Ok(serde_json::to_value(model)?);
            }
            "cycle_model" => {
                return Ok(match cycle_model(session, &self.setup.cycle, true) {
                    Some(model) => {
                        json!({"model": model, "thinkingLevel": session.thinking(), "isScoped": !self.setup.cycle.is_empty()})
                    }
                    None => Value::Null,
                });
            }
            "get_available_models" => return Ok(json!({"models": session.registry().available()})),
            "set_thinking_level" => {
                let level = text(command, "level")?;
                let parsed =
                    level.parse().map_err(|()| anyhow::anyhow!("\"{level}\" is not a thinking level"))?;
                session.set_thinking(parsed);
            }
            "cycle_thinking_level" => {
                return Ok(cycle_thinking(session).map_or(Value::Null, |level| json!({"level": level})));
            }
            "get_available_thinking_levels" => {
                return Ok(json!({"levels": session.model().thinking_levels()}));
            }
            "set_steering_mode" | "set_follow_up_mode" => {
                let mode = match text(command, "mode")? {
                    "all" => QueueMode::All,
                    "one-at-a-time" => QueueMode::OneAtATime,
                    other => bail!("\"{other}\" is not a mode. Use \"all\" or \"one-at-a-time\"."),
                };
                let (steering, follow_up) = session.queue_modes();
                let steers = kind == "set_steering_mode";
                session.set_queue_modes(
                    if steers { mode } else { steering },
                    if steers { follow_up } else { mode },
                );
            }
            "set_auto_compaction" => session.set_auto_compaction(flag(command, "enabled")?),
            "set_auto_retry" => session.set_auto_retry(flag(command, "enabled")?),

            "new_session" => {
                let environment = &self.setup.environment;
                session.replace_session(Session::create(&environment.cwd, environment.session_folder()))?;
                return Ok(json!({"cancelled": false}));
            }
            "switch_session" => {
                session.replace_session(Session::open(&expand_home(text(command, "sessionPath")?))?)?;
                return Ok(json!({"cancelled": false}));
            }
            "fork" => {
                let id = text(command, "entryId")?;
                let found = session.with_session(|saved| {
                    let entry = saved.entry(id)?;
                    Some((entry.prompt()?, entry.parent.clone()))
                });
                let (prompt, parent) =
                    found.with_context(|| format!("{id} is not a prompt in this session"))?;
                self.fork(parent.as_deref())?;
                return Ok(json!({"text": prompt, "cancelled": false}));
            }
            "clone" => {
                let leaf = session.with_session(|saved| saved.leaf().map(str::to_owned));
                self.fork(leaf.as_deref())?;
                return Ok(json!({"cancelled": false}));
            }
            "get_fork_messages" => {
                let prompts: Vec<Value> = session.with_session(|saved| {
                    let entries = saved.branch().into_iter();
                    entries
                        .filter_map(|entry| Some(json!({"entryId": entry.id, "text": entry.prompt()?})))
                        .collect()
                });
                return Ok(json!({"messages": prompts}));
            }
            "get_entries" => {
                return session.with_session(|saved| {
                    let mut entries = saved.entries();
                    if let Some(since) = command["since"].as_str() {
                        let index = entries.iter().position(|entry| entry.id == since);
                        entries = &entries
                            [index.with_context(|| format!("The session has no entry {since}"))? + 1..];
                    }
                    let entries: Vec<&Value> = entries.iter().map(|entry| &entry.raw).collect();
                    Ok(json!({"entries": entries, "leafId": saved.leaf()}))
                });
            }
            "get_tree" => {
                return Ok(session
                    .with_session(|saved| json!({"tree": tree(saved.entries()), "leafId": saved.leaf()})));
            }
            "set_session_name" => session.set_name(text(command, "name")?)?,
            "export_html" => bail!("rusty-pi cannot export sessions to HTML"),
            "" => bail!("\"type\" is missing"),
            other => bail!("Unknown command: {other}"),
        }
        Ok(Value::Null)
    }

    fn fork(&self, leaf: Option<&str>) -> Result<()> {
        let environment = &self.setup.environment;
        let copy = self
            .session
            .with_session(|saved| saved.fork(&environment.cwd, environment.session_folder(), leaf))?;
        self.session.replace_session(copy)
    }

    fn state(&self) -> Value {
        let session = &self.session;
        let (steering, follow_up) = session.queue_modes();
        let queued = session.queued();
        // Asked before looking into the session, which is locked while it is read.
        let (busy, auto_compaction) = (session.is_busy(), session.auto_compaction());
        session.with_session(|saved| {
            json!({
                "model": session.model(),
                "thinkingLevel": session.thinking(),
                "isStreaming": busy,
                "isCompacting": self.compacting.load(Ordering::Relaxed),
                "steeringMode": mode_name(steering),
                "followUpMode": mode_name(follow_up),
                "sessionFile": saved.file(),
                "sessionId": saved.id(),
                "sessionName": saved.name(),
                "autoCompactionEnabled": auto_compaction,
                "messageCount": session.messages().len(),
                "pendingMessageCount": queued.0.len() + queued.1.len(),
            })
        })
    }

    fn stats(&self) -> Value {
        let session = &self.session;
        let usage = session.total_usage();
        let window = session.model().context_window;
        let context = session.context_tokens();
        session.with_session(|saved| {
            let (mut user, mut assistant, mut calls, mut results) = (0, 0, 0, 0);
            for entry in saved.entries() {
                match &entry.kind {
                    Kind::Message(message) => match &**message {
                        AgentMessage::User(_) => user += 1,
                        AgentMessage::Assistant(message) => {
                            assistant += 1;
                            calls += message.tool_calls().count();
                        }
                        AgentMessage::ToolResult(_) => results += 1,
                        _ => {}
                    },
                    _ => continue,
                }
            }
            json!({
                "sessionFile": saved.file(), "sessionId": saved.id(),
                "userMessages": user, "assistantMessages": assistant, "toolCalls": calls, "toolResults": results,
                "totalMessages": user + assistant + results,
                "tokens": {
                    "input": usage.input, "output": usage.output, "cacheRead": usage.cache_read,
                    "cacheWrite": usage.cache_write, "total": usage.input + usage.output + usage.cache_read + usage.cache_write,
                },
                "cost": usage.cost.total,
                "contextUsage": {
                    "tokens": context, "contextWindow": window,
                    "percent": if window == 0 { 0.0 } else { context as f64 * 100.0 / window as f64 },
                },
            })
        })
    }

    fn commands(&self) -> Value {
        let resources = self.session.resources();
        let templates = resources.templates.iter().map(|template| {
            json!({"name": template.name, "description": template.description, "source": "prompt"})
        });
        let skills = resources.skills.iter().map(|skill| {
            json!({"name": format!("skill:{}", skill.name), "description": skill.description, "source": "skill"})
        });
        json!({"commands": templates.chain(skills).collect::<Vec<_>>()})
    }
}

/// Nests entries under their parents. Works without recursion, since a long conversation is a very
/// deep tree.
fn tree(entries: &[Entry]) -> Vec<Value> {
    let mut children: std::collections::HashMap<Option<&str>, Vec<Value>> = std::collections::HashMap::new();
    // Children always come after their parent, so going backwards completes them first.
    for entry in entries.iter().rev() {
        let mut below = children.remove(&Some(entry.id.as_str())).unwrap_or_default();
        below.reverse();
        let node = json!({"entry": entry.raw, "children": below});
        children.entry(entry.parent.as_deref()).or_default().push(node);
    }
    let mut roots = children.remove(&None).unwrap_or_default();
    roots.reverse();
    roots
}
