mod common;

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use common::{Step, command, configure, serve};
use serde_json::{Value, json};

struct Client {
    process: Child,
    input: Option<ChildStdin>,
    lines: Receiver<Value>,
}

impl Client {
    fn start(folder: &std::path::Path) -> Self {
        let mut process = command(folder)
            .args(["--mode", "rpc"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let (sender, lines) = channel();
        let output = BufReader::new(process.stdout.take().unwrap());
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                let _ = sender.send(serde_json::from_str(&line).unwrap());
            }
        });
        Self { input: process.stdin.take(), process, lines }
    }

    fn send(&mut self, command: &str) {
        writeln!(self.input.as_mut().unwrap(), "{command}").unwrap();
    }

    /// The next line for which `test` holds.
    fn wait_for(&self, test: impl Fn(&Value) -> bool) -> Value {
        loop {
            let line =
                self.lines.recv_timeout(Duration::from_secs(10)).expect("the expected line never came");
            if test(&line) {
                return line;
            }
        }
    }

    /// Sends a command and returns its response.
    fn ask(&mut self, mut command: Value) -> Value {
        command["id"] = json!("q");
        self.send(&command.to_string());
        self.wait_for(|line| line["type"] == "response" && line["id"] == "q")
    }

    fn data(&mut self, command: Value) -> Value {
        let response = self.ask(command);
        assert_eq!(response["success"], true, "{response}");
        response["data"].clone()
    }

    fn settle(&self) -> Value {
        self.wait_for(|line| line["type"] == "agent_settled")
    }
}

#[test]
fn drives_a_whole_conversation() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![
        Step::Tool("bash", json!({"command": "echo from tool"})),
        Step::Text("first answer"),
        Step::Text("second answer"),
        Step::Text("other branch"),
    ]);
    configure(temp.path(), &server);
    let mut client = Client::start(temp.path());

    let state = client.data(json!({"type": "get_state"}));
    assert_eq!((&state["model"]["id"], &state["isStreaming"]), (&json!("test-model"), &json!(false)));
    assert_eq!(client.data(json!({"type": "prompt", "message": "one"}))["disposition"], "started");
    client.wait_for(|line| line["type"] == "tool_execution_end" && line["isError"] == false);
    assert_eq!(client.settle()["aborted"], false);
    assert_eq!(client.data(json!({"type": "get_last_assistant_text"}))["text"], "first answer");
    client.data(json!({"type": "prompt", "message": "two"}));
    client.settle();

    let prompts = client.data(json!({"type": "get_fork_messages"}));
    assert_eq!(prompts["messages"][1]["text"], "two");
    let before = client.data(json!({"type": "get_state"}))["sessionId"].clone();
    let fork = client.data(json!({"type": "fork", "entryId": prompts["messages"][1]["entryId"]}));
    assert_eq!(fork["text"], "two");
    assert_ne!(client.data(json!({"type": "get_state"}))["sessionId"], before);
    client.data(json!({"type": "prompt", "message": "three"}));
    client.settle();
    let stats = client.data(json!({"type": "get_session_stats"}));
    assert_eq!((&stats["userMessages"], &stats["toolCalls"]), (&json!(2), &json!(1)));
    assert_eq!(stats["contextUsage"]["tokens"], 105);
    let tree = client.data(json!({"type": "get_tree"}));
    assert_eq!(tree["tree"].as_array().unwrap().len(), 1);

    let models = client.data(json!({"type": "get_available_models"}));
    assert_eq!(models["models"].as_array().unwrap().len(), 2);
    assert_eq!(client.data(json!({"type": "cycle_model"}))["model"]["id"], "other-model");
    assert_eq!(client.data(json!({"type": "set_thinking_level", "level": "high"})), Value::Null);
    assert_eq!(client.data(json!({"type": "get_state"}))["thinkingLevel"], "high");

    drop(client.input.take());
    assert_eq!(client.process.wait().unwrap().code(), Some(0));
}

#[test]
fn stays_responsive_while_working() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Hang("thinking"), Step::Text("after")]);
    configure(temp.path(), &server);
    let mut client = Client::start(temp.path());
    client.data(json!({"type": "prompt", "message": "one"}));
    client.wait_for(|line| line["type"] == "message_update");
    let refused = client.ask(json!({"type": "prompt", "message": "two"}));
    assert!(refused["error"].as_str().unwrap().contains("streamingBehavior"));
    client.data(json!({"type": "prompt", "message": "two", "streamingBehavior": "followUp"}));
    assert_eq!(client.data(json!({"type": "get_state"}))["pendingMessageCount"], 1);
    assert_eq!(client.data(json!({"type": "clear_queue"}))["followUp"], json!(["two"]));
    client.data(json!({"type": "abort"}));
    assert_eq!(client.settle()["aborted"], true);
    client.data(json!({"type": "prompt", "message": "three"}));
    client.settle();
    assert_eq!(client.data(json!({"type": "get_last_assistant_text"}))["text"], "after");
}

#[test]
fn runs_and_stops_shell_commands() {
    let temp = tempfile::tempdir().unwrap();
    configure(temp.path(), &serve(Vec::new()));
    let mut client = Client::start(temp.path());
    let result = client.data(json!({"type": "bash", "command": "echo hi; exit 2"}));
    assert_eq!((&result["output"], &result["exitCode"]), (&json!("hi"), &json!(2)));
    client.send(r#"{"id":"slow","type":"bash","command":"echo go; sleep 60"}"#);
    client.wait_for(|line| line["type"] == "bash_execution_update" && line["id"] == "slow");
    client.send(r#"{"type":"abort_bash"}"#);
    let stopped = client.wait_for(|line| line["id"] == "slow" && line["type"] == "response");
    assert_eq!(stopped["data"]["cancelled"], true);
}

#[test]
fn mistakes_get_an_error_response() {
    let temp = tempfile::tempdir().unwrap();
    configure(temp.path(), &serve(Vec::new()));
    let mut client = Client::start(temp.path());
    client.send("not json");
    assert_eq!(client.wait_for(|_| true)["command"], "parse");
    for (command, expected) in [
        (json!({"type": "dance"}), "Unknown command: dance"),
        (json!({"type": "prompt"}), "\"message\" is missing"),
        (json!({"type": "set_model", "provider": "x", "modelId": "y"}), "There is no model x/y"),
        (json!({"type": "compact"}), "There is nothing to compact yet"),
    ] {
        assert_eq!(client.ask(command)["error"], expected);
    }
}
