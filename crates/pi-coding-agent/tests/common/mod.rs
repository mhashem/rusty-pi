//! Runs the real program against a local server that plays the model.
#![allow(dead_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

pub enum Step {
    Text(&'static str),
    Tool(&'static str, Value),
    Status(u16),
    /// Sends some text and then nothing more.
    Hang(&'static str),
}

pub struct Server {
    pub url: String,
    pub requests: Arc<Mutex<Vec<Value>>>,
}

/// Answers requests with the steps in order, using the Chat Completions protocol.
pub fn serve(steps: Vec<Step>) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let log = requests.clone();
    std::thread::spawn(move || {
        let mut open = Vec::new();
        for (number, step) in steps.into_iter().enumerate() {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                if line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            log.lock().unwrap().push(serde_json::from_slice(&body).unwrap());
            let status = if let Step::Status(status) = step { status } else { 200 };
            write!(socket, "HTTP/1.1 {status} X\r\nretry-after: 0\r\nconnection: close\r\n\r\n").unwrap();
            let mut send = |chunk: Value| {
                let _ = write!(socket, "data: {chunk}\n\n");
                let _ = socket.flush();
            };
            let delta = |delta: Value| json!({"choices": [{"delta": delta}]});
            let finish = |reason: &str| json!({"choices": [{"delta": {}, "finish_reason": reason}], "usage": {"prompt_tokens": 100, "completion_tokens": 5}});
            match step {
                Step::Text(text) => {
                    for word in text.split_inclusive(' ') {
                        send(delta(json!({"content": word})));
                    }
                    send(finish("stop"));
                }
                Step::Tool(name, arguments) => {
                    let function = json!({"name": name, "arguments": arguments.to_string()});
                    send(delta(
                        json!({"tool_calls": [{"index": 0, "id": format!("call_{number}"), "function": function}]}),
                    ));
                    send(finish("tool_calls"));
                }
                Step::Status(_) => {}
                Step::Hang(text) => {
                    send(delta(json!({"content": text})));
                    open.push(socket);
                }
            }
        }
        // Keeps hanging connections alive until the test ends.
        std::thread::park();
    });
    Server { url, requests }
}

/// A config folder that knows one model, `fake/test-model`, on the server.
pub fn configure(folder: &Path, server: &Server) {
    std::fs::create_dir_all(folder.join("agent")).unwrap();
    std::fs::create_dir_all(folder.join("work")).unwrap();
    let models = json!({"providers": {"fake": {
        "baseUrl": server.url, "api": "openai-completions", "apiKey": "k",
        "models": [{"id": "test-model", "contextWindow": 50000}, {"id": "other-model", "reasoning": true}]
    }}});
    std::fs::write(folder.join("agent/models.json"), models.to_string()).unwrap();
    let settings =
        json!({"defaultProvider": "fake", "defaultModel": "test-model", "retry": {"baseDelayMs": 1}});
    std::fs::write(folder.join("agent/settings.json"), settings.to_string()).unwrap();
}

/// The program, set up for the folder and shielded from the developer's own environment.
pub fn command(folder: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rusty-pi"));
    let path = std::env::var_os("PATH").unwrap();
    command.env_clear().env("PATH", path).env("HOME", folder).env("TERM", "xterm-256color");
    command.env("RUSTY_PI_DIR", folder.join("agent")).current_dir(folder.join("work"));
    command
}
