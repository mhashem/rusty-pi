//! Runs the given prompts and exits. For scripts.

use std::io::Write;

use anyhow::Result;
use pi_agent::AgentMessage;
use pi_ai::{Content, StopReason};
use tokio::signal::unix::{SignalKind, signal};

use crate::agent_session::AgentSession;
use crate::setup::Prompt;

/// Prints the answer, or every event as a line of JSON. Returns the exit code.
pub async fn run(session: &AgentSession, prompts: Vec<Prompt>, json: bool) -> Result<i32> {
    if json {
        print_line(&session.with_session(|session| session.header().to_string()));
        session.subscribe(|event| {
            if let Ok(line) = serde_json::to_string(event) {
                print_line(&line);
            }
        });
    }
    let work = async {
        for prompt in prompts {
            session.prompt(&prompt.text, prompt.images).await?;
            if last_reply_failed(session) {
                break;
            }
        }
        anyhow::Ok(())
    };
    tokio::pin!(work);
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    let mut hangup = signal(SignalKind::hangup())?;
    let mut code = 0;
    loop {
        // Commands run in process groups of their own and do not get these signals. Stopping
        // through the session makes sure they end too.
        code = tokio::select! {
            result = &mut work => {
                result?;
                break;
            }
            _ = interrupt.recv() => 130,
            _ = terminate.recv() => 143,
            _ = hangup.recv() => 129,
        };
        session.abort();
    }
    if code != 0 {
        return Ok(code);
    }
    let Some(AgentMessage::Assistant(reply)) = session.messages().pop() else { return Ok(0) };
    if !json {
        if let Some(error) = reply.error_message.as_deref().filter(|_| reply.failed()) {
            eprintln!("{error}");
        } else {
            for text in reply.content.iter().filter_map(Content::as_text) {
                print_line(text);
            }
            if reply.stop_reason == StopReason::Length {
                eprintln!("The answer is incomplete: the model reached its output limit.");
            }
        }
    }
    Ok(i32::from(reply.failed() || reply.stop_reason == StopReason::Length))
}

fn last_reply_failed(session: &AgentSession) -> bool {
    matches!(session.messages().last(), Some(AgentMessage::Assistant(reply)) if reply.failed())
}

/// Like `println!`, but a reader that went away (as in `| head`) is not a crash.
pub(crate) fn print_line(line: &str) {
    let mut out = std::io::stdout().lock();
    if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
        std::process::exit(141);
    }
}
