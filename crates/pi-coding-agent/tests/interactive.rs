mod common;
#[path = "common/terminal.rs"]
mod terminal;

use common::{Step, configure, serve};
use serde_json::json;
use terminal::Terminal;

fn start(steps: Vec<Step>, arguments: &[&str]) -> (Terminal, common::Server, tempfile::TempDir) {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(steps);
    configure(temp.path(), &server);
    let terminal = Terminal::start(temp.path(), arguments);
    terminal.wait_for("fake/test-model");
    (terminal, server, temp)
}

#[test]
fn answers_shows_tools_and_exits() {
    let steps = vec![
        Step::Tool("write", json!({"path": "a.txt", "content": "one\ntwo\n"})),
        Step::Tool("edit", json!({"path": "a.txt", "edits": [{"oldText": "two", "newText": "three"}]})),
        Step::Text("All **done** now."),
    ];
    let (mut terminal, _server, temp) = start(steps, &[]);
    terminal.send("make a file\r");
    let screen = terminal.wait_for("All done now.");
    for expected in ["make a file", "● write a.txt", "● edit a.txt", "-2 two", "+2 three"] {
        assert!(screen.contains(expected), "{expected} is missing:\n{screen}");
    }
    terminal.wait_gone("Working");
    assert_eq!(std::fs::read_to_string(temp.path().join("work/a.txt")).unwrap(), "one\nthree\n");
    terminal.send("\x04");
    assert_eq!(terminal.wait_for_exit(), 0);
    terminal.wait_for("Continue with: rusty-pi --session");
}

#[test]
fn stopping_returns_waiting_messages_to_the_editor() {
    let (mut terminal, server, _temp) =
        start(vec![Step::Hang("Let me think"), Step::Text("fresh start")], &[]);
    terminal.send("first\r");
    terminal.wait_for("Let me think");
    terminal.send("second\r");
    terminal.wait_for("Next: second");
    terminal.send("third\x1b\r");
    terminal.wait_for("Later: third");
    terminal.send("\x1b");
    terminal.wait_for("Stopped");
    terminal.wait_gone("Next: second");
    terminal.wait_gone("Working");
    terminal.send("\r");
    terminal.wait_for("fresh start");
    let requests = server.requests.lock().unwrap();
    assert!(requests[1]["messages"].to_string().contains("second\\n\\nthird"));
}

#[test]
fn messages_typed_during_a_tool_are_delivered_next() {
    let steps = vec![Step::Tool("bash", json!({"command": "echo busy; sleep 0.6"})), Step::Text("got it")];
    let (mut terminal, server, _temp) = start(steps, &[]);
    terminal.send("go\r");
    terminal.wait_for("  busy");
    terminal.send("also this\r");
    terminal.wait_for("got it");
    let requests = server.requests.lock().unwrap();
    let messages = requests[1]["messages"].as_array().unwrap();
    assert_eq!(messages.last().unwrap()["content"], "also this");
}

#[test]
fn runs_shell_commands() {
    let (mut terminal, _server, _temp) = start(Vec::new(), &[]);
    terminal.send("!echo $((40 + 2)); exit 3\r");
    terminal.wait_for("(exit code 3)");
    assert!(terminal.contents().contains("  42"));
    terminal.send("!sleep 60\r");
    terminal.wait_for("Running");
    terminal.send("\x1b");
    terminal.wait_for("(stopped)");
}

#[test]
fn survives_resizing_and_long_answers() {
    let long: String = (1..=60).map(|line| format!("- item {line}\n")).collect();
    let (terminal, _server, _temp) = start(vec![Step::Text(long.leak())], &["list please"]);
    terminal.wait_for("item 60");
    terminal.wait_gone("Working");
    for (rows, columns) in [(15, 40), (30, 100), (24, 80)] {
        terminal.resize(rows, columns);
        terminal.wait("the end of the list", |screen| {
            let position = |text: &str| screen.find(text);
            position("item 59") < position("item 60") && position("item 60") < position("fake/test-model")
        });
    }
}

#[test]
fn keys_change_model_and_can_be_rebound() {
    let temp = tempfile::tempdir().unwrap();
    configure(temp.path(), &serve(Vec::new()));
    let keys = r#"{"app.model.cycleForward": "ctrl+n", "app.nope": "x"}"#;
    std::fs::write(temp.path().join("agent/keybindings.json"), keys).unwrap();
    let mut terminal = Terminal::start(temp.path(), &[]);
    terminal.wait_for("\"app.nope\" is not an action");
    terminal.send("\x0e");
    terminal.wait_for("fake/other-model · medium");
    terminal.send("\x1b[Z");
    terminal.wait_for("fake/other-model · high");
    terminal.send("draft\x03");
    terminal.wait_gone("draft");
    terminal.send("\x03");
    assert_eq!(terminal.wait_for_exit(), 0);
}

#[test]
fn a_missing_key_keeps_the_text() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(temp.path().join("work")).unwrap();
    let mut terminal = Terminal::start(temp.path(), &[]);
    terminal.wait_for("anthropic/");
    terminal.send("hello there\r");
    terminal.wait_for("There is no API key for anthropic. Set ANTHROPIC_API_KEY");
    assert!(terminal.contents().contains("hello there"));
}
