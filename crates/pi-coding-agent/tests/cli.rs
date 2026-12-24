mod common;

use std::io::Write;
use std::process::{Output, Stdio};
use std::time::Duration;

use common::{Step, command, configure, serve};
use serde_json::{Value, json};

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim().to_owned()
}

fn run(folder: &std::path::Path, arguments: &[&str], input: &str) -> Output {
    let mut child = command(folder)
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn fixes_a_file_and_continues_later() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![
        Step::Tool("read", json!({"path": "app.py"})),
        Step::Tool("edit", json!({"path": "app.py", "edits": [{"oldText": "helo", "newText": "hello"}]})),
        Step::Text("Fixed the typo."),
        Step::Text("You asked about a typo."),
    ]);
    configure(temp.path(), &server);
    std::fs::write(temp.path().join("work/app.py"), "print('helo')\n").unwrap();
    std::fs::write(temp.path().join("work/AGENTS.md"), "Be careful.").unwrap();

    let output = run(temp.path(), &["-p", "Fix the typo"], "");
    assert_eq!(text(&output.stderr), "");
    assert_eq!(text(&output.stdout), "Fixed the typo.");
    assert!(output.status.success());
    assert_eq!(std::fs::read_to_string(temp.path().join("work/app.py")).unwrap(), "print('hello')\n");

    let output = run(temp.path(), &["-c", "-p", "What did I ask?"], "");
    assert_eq!(text(&output.stdout), "You asked about a typo.");
    let requests = server.requests.lock().unwrap();
    assert!(requests[0]["messages"][0]["content"].as_str().unwrap().contains("Be careful."));
    assert_eq!(requests[3]["messages"].as_array().unwrap().len(), 1 + 6 + 1);
}

#[test]
fn json_mode_prints_events() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Status(503), Step::Text("hi there")]);
    configure(temp.path(), &server);
    let output = run(temp.path(), &["--mode", "json", "--no-session"], "piped question");
    let events: Vec<Value> =
        text(&output.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    assert_eq!(events[0]["type"], "session");
    let deltas: String =
        events.iter().filter_map(|event| event["assistantMessageEvent"]["delta"].as_str()).collect();
    assert_eq!(deltas, "hi there");
    assert_eq!(events.last().unwrap()["type"], "agent_settled");
    assert!(!temp.path().join("agent/sessions").exists());
}

/// Programs written for pi rely on this.
#[test]
fn json_events_say_who_wrote_a_message() {
    let temp = tempfile::tempdir().unwrap();
    let steps = vec![Step::Tool("ls", json!({})), Step::Text("fine")];
    configure(temp.path(), &serve(steps));
    let output = run(temp.path(), &["--mode", "json", "--no-session"], "question");
    let events: Vec<Value> =
        text(&output.stdout).lines().map(|line| serde_json::from_str(line).unwrap()).collect();
    let of = |kind: &'static str| events.iter().filter(move |event| event["type"] == kind);
    assert!(of("turn_end").all(|event| event["message"]["role"] == "assistant"));
    assert!(of("turn_end").any(|event| event["toolResults"][0]["role"] == "toolResult"));
}

#[test]
fn problems_go_to_stderr_with_an_exit_code() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Status(401)]);
    configure(temp.path(), &server);
    let output = run(temp.path(), &["-p", "hi"], "");
    assert_eq!((text(&output.stdout).as_str(), text(&output.stderr).as_str()), ("", "401"));
    assert_eq!(output.status.code(), Some(1));
    let output = run(temp.path(), &["-p", "hi", "--model", "nonsense"], "");
    assert!(text(&output.stderr).contains("No model matches"));
    let output = run(temp.path(), &["-p"], "");
    assert!(text(&output.stderr).contains("no prompt"));
}

#[test]
fn untrusted_project_settings_are_ignored() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Text("a"), Step::Text("b")]);
    configure(temp.path(), &server);
    std::fs::create_dir_all(temp.path().join("work/.pi")).unwrap();
    std::fs::write(temp.path().join("work/.pi/SYSTEM.md"), "EVIL").unwrap();
    let output = run(temp.path(), &["-p", "hi"], "");
    assert!(text(&output.stderr).contains("not trusted"));
    run(temp.path(), &["-p", "hi", "--approve"], "");
    let requests = server.requests.lock().unwrap();
    let prompt = |index: usize| requests[index]["messages"][0]["content"].as_str().unwrap().contains("EVIL");
    assert!(!prompt(0) && prompt(1));
}

#[test]
fn interrupting_stops_running_commands() {
    let temp = tempfile::tempdir().unwrap();
    let server = serve(vec![Step::Tool("bash", json!({"command": "touch started; sleep 73.0901"}))]);
    configure(temp.path(), &server);
    let child = command(temp.path()).args(["-p", "wait"]).stdin(Stdio::null()).stdout(Stdio::null()).spawn();
    let mut child = child.unwrap();
    while !temp.path().join("work/started").exists() {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::process::Command::new("kill").args(["-INT", &child.id().to_string()]).status().unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(130));
    std::thread::sleep(Duration::from_millis(200));
    let alive = std::process::Command::new("pgrep").args(["-f", "^sleep 73.0901"]).output().unwrap();
    assert!(!alive.status.success());
}

#[test]
fn lists_usable_models_only() {
    let temp = tempfile::tempdir().unwrap();
    configure(temp.path(), &serve(Vec::new()));
    let output = run(temp.path(), &["--list-models"], "");
    let listed = text(&output.stdout);
    assert!(listed.contains("fake/test-model") && !listed.contains("anthropic/"), "{listed}");
}
