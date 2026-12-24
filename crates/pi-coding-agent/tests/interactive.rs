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

#[test]
fn picks_models_with_a_filter_and_saves_the_choice() {
    let (mut terminal, _server, temp) = start(Vec::new(), &[]);
    terminal.send("/mod");
    terminal.wait_for("/model");
    terminal.send("\r\r");
    terminal.wait_for("Type to filter");
    terminal.send("other");
    terminal.wait_gone("fake/test-model  ");
    terminal.send("\x13");
    terminal.wait_for("New sessions will use fake/other-model");
    let settings = std::fs::read_to_string(temp.path().join("agent/settings.json")).unwrap();
    assert!(settings.contains("\"defaultModel\": \"other-model\""), "{settings}");
    terminal.send("/thinking high\r");
    terminal.wait_for("fake/other-model · high");
}

#[test]
fn goes_back_and_resumes() {
    let steps = vec![Step::Text("answer one"), Step::Text("answer two"), Step::Text("answer three")];
    let (mut terminal, server, temp) = start(steps, &[]);
    terminal.send("question one\r");
    terminal.wait_for("answer one");
    terminal.wait_gone("Working");
    terminal.send("question two\r");
    terminal.wait_for("answer two");
    terminal.wait_gone("Working");
    terminal.send("/tree\r");
    terminal.wait_for("agent: answer two");
    terminal.send("\x1b[A\r");
    terminal.wait_gone("answer two");
    terminal.wait_for("question two");
    terminal.send(" again\r");
    terminal.wait_for("answer three");
    terminal.wait_gone("Working");
    assert!(!server.requests.lock().unwrap()[2]["messages"].to_string().contains("answer two"));
    terminal.send("/new\r");
    terminal.wait_gone("answer three");
    terminal.send("/quit\r");
    assert_eq!(terminal.wait_for_exit(), 0);

    let mut terminal = Terminal::start(temp.path(), &["--resume"]);
    terminal.wait_for("Continue a session");
    terminal.wait_for("just now, 6 messages");
    terminal.send("\r");
    terminal.wait_for("answer three");
    terminal.send("/fork\r");
    terminal.wait_for("Copy the session up to");
    terminal.send("\r");
    terminal.wait_gone("answer three");
    terminal.wait_for("question two again");
}

#[test]
fn saves_a_key_without_showing_it() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(temp.path().join("work")).unwrap();
    let mut terminal = Terminal::start(temp.path(), &[]);
    terminal.wait_for("anthropic/");
    terminal.send("/login\r");
    terminal.wait_for("Provider");
    terminal.send("openai\r");
    terminal.wait_for("API key for openai");
    terminal.send("\x1b[200~sk-secret-key\n\x1b[201~");
    terminal.wait_for("•••••••••••••");
    assert!(!terminal.contents().contains("secret"));
    terminal.send("\r");
    terminal.wait_for("changed the model to openai/");
    let saved = std::fs::read_to_string(temp.path().join("agent/auth.json")).unwrap();
    assert!(saved.contains("sk-secret-key\""), "{saved}");
    terminal.send("/logout\r");
    terminal.wait_for("Delete the key for");
    terminal.send("\r");
    terminal.wait_for("Deleted the saved key for openai");
}

#[test]
fn asks_before_trusting_a_project() {
    let temp = tempfile::tempdir().unwrap();
    configure(temp.path(), &serve(Vec::new()));
    std::fs::create_dir_all(temp.path().join("work/.pi/prompts")).unwrap();
    std::fs::write(temp.path().join("work/.pi/prompts/deploy.md"), "Deploy to $1").unwrap();
    let mut terminal = Terminal::start(temp.path(), &[]);
    terminal.wait_for("Do you trust it?");
    terminal.send("\r");
    terminal.wait_for("fake/test-model");
    terminal.send("/deploy x\r");
    terminal.wait_for("There is no command /deploy");
    terminal.send("/trust\r");
    terminal.wait_for("Don't trust");
    terminal.send("\x1b[A\r");
    terminal.wait_for("Loaded settings");
    terminal.send("/dep");
    terminal.wait_for("Deploy to $1");
    drop(terminal);
    let terminal = Terminal::start(temp.path(), &[]);
    let screen = terminal.wait_for("fake/test-model");
    assert!(!screen.contains("Do you trust it?"));
}

#[test]
fn completes_files_and_uses_the_external_editor() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Text("read it")]);
    configure(temp.path(), &server);
    // So many files that typing is faster than listing them.
    for number in 0..5000 {
        std::fs::write(temp.path().join(format!("work/{number}")), "").unwrap();
    }
    std::fs::write(temp.path().join("work/interesting.txt"), "").unwrap();
    // Reads a line from the terminal, to prove that the app leaves it alone meanwhile.
    let editor = "f() { echo EDITING; read line; echo \"$line\" >> \"$1\"; sleep 0.3; }; f";
    let mut terminal = Terminal::start_with(temp.path(), &[], &[("EDITOR", editor)]);
    terminal.wait_for("fake/test-model");
    terminal.send("see @intr");
    terminal.wait_for("→ interesting.txt");
    terminal.send("\t");
    terminal.wait_for("see @interesting.txt");
    terminal.send("\x07");
    terminal.wait_for("EDITING");
    terminal.send("from outside\r");
    // The whole line, because the terminal itself already echoes what was typed in the editor.
    terminal.wait_for("see @interesting.txt from outside");
    terminal.send("\r");
    terminal.wait_for("read it");
    let sent = server.requests.lock().unwrap()[0]["messages"].to_string();
    assert!(sent.contains("see @interesting.txt from outside"), "{sent}");
}

#[test]
fn compacts_on_request_and_shows_help() {
    let (mut terminal, _server, _temp) = start(Vec::new(), &[]);
    terminal.send("/compact\r");
    terminal.wait_for("There is nothing to compact yet");
    terminal.send("/name My task\r");
    terminal.wait_for("· My task");
    terminal.send("/session\r");
    terminal.wait_for("not saved yet");
    terminal.send("/help\r");
    terminal.wait_for("/quit");
}

/// On macOS even the usual temporary folder is reached through a link.
#[test]
fn shortens_a_home_folder_behind_a_link() {
    let temp = tempfile::tempdir().unwrap();
    let real = temp.path().join("real");
    configure(&real, &serve(Vec::new()));
    let link = temp.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    let terminal = Terminal::start(&link, &[]);
    terminal.wait_for("~/work");
}
