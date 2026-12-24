//! Whole conversations against a scripted model, with real tools and session files.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use pi_agent::AgentMessage;
use pi_ai::faux::{FauxProvider, Reply};
use pi_ai::{CancellationToken, Message, ThinkingLevel, content_text};
use pi_coding_agent::agent_session::{AgentSession, SessionOptions};
use pi_coding_agent::paths::AgentDir;
use pi_coding_agent::registry::Registry;
use pi_coding_agent::resources::Resources;
use pi_coding_agent::session::Session;
use pi_coding_agent::settings::Settings;
use serde_json::{Value, json};

struct Fixture {
    session: AgentSession,
    faux: FauxProvider,
    events: Arc<Mutex<Vec<Value>>>,
    folder: tempfile::TempDir,
}

fn fixture(settings: &str, replies: impl IntoIterator<Item = Reply>) -> Fixture {
    let folder = tempfile::tempdir().unwrap();
    let registry = Registry::load(&AgentDir::new(folder.path().join("agent"))).unwrap();
    registry.auth.set_override("faux", "key");
    let faux = FauxProvider::new(replies);
    let session = AgentSession::new(SessionOptions {
        cwd: folder.path().to_owned(),
        settings: serde_json::from_str::<Settings>(settings).unwrap(),
        registry: Arc::new(registry),
        provider: Arc::new(faux.clone()),
        session: Session::create(folder.path(), Some(&folder.path().join("sessions"))),
        model: FauxProvider::model(),
        thinking: ThinkingLevel::Off,
        tools: ["read", "bash", "edit", "write"].map(str::to_owned).to_vec(),
        resources: Resources::default(),
        custom_prompt: None,
        append_prompt: Vec::new(),
    });
    session.record_start();
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    session.subscribe(move |event| sink.lock().unwrap().push(serde_json::to_value(event).unwrap()));
    Fixture { session, faux, events, folder }
}

impl Fixture {
    async fn prompt(&self, text: &str) {
        self.session.prompt(text, Vec::new()).await.unwrap();
    }

    fn notices(&self, kind: &str) -> Vec<Value> {
        self.events.lock().unwrap().iter().filter(|event| event["type"] == kind).cloned().collect()
    }

    /// Role and start of each message.
    fn transcript(&self) -> Vec<String> {
        let show = |message: &AgentMessage| match message {
            AgentMessage::User(message) => format!("user {:.20}", content_text(&message.content)),
            AgentMessage::Assistant(message) => format!("assistant {:.20}", content_text(&message.content)),
            AgentMessage::ToolResult(message) => format!("tool {:.20}", content_text(&message.content)),
            AgentMessage::CompactionSummary(summary) => format!("summary {:.20}", summary.summary),
            other => format!("{other:?}"),
        };
        self.session.messages().iter().map(show).collect()
    }
}

const FAST_RETRY: &str = r#"{"retry": {"baseDelayMs": 1, "maxRetries": 2}}"#;

#[tokio::test]
async fn changes_files_and_saves_the_conversation() {
    let fixture = fixture(
        "{}",
        [
            Reply::tool("1", "write", json!({"path": "a.txt", "content": "one\n"})),
            Reply::tool(
                "2",
                "edit",
                json!({"path": "a.txt", "edits": [{"oldText": "one", "newText": "two"}]}),
            ),
            Reply::tool("3", "bash", json!({"command": "cat a.txt; echo $PI_MODEL"})),
            Reply::text("done"),
        ],
    );
    fixture.prompt("go").await;
    assert_eq!(std::fs::read_to_string(fixture.folder.path().join("a.txt")).unwrap(), "two\n");
    assert_eq!(fixture.transcript().last().unwrap(), "assistant done");
    assert!(fixture.transcript().contains(&"tool two\nfaux".to_owned()), "{:?}", fixture.transcript());
    let file = fixture.session.with_session(|session| session.file().unwrap().to_owned());
    let reopened = Session::open(&file).unwrap().conversation();
    assert_eq!(reopened.messages, fixture.session.messages());
    assert_eq!(fixture.notices("agent_settled").len(), 1);
}

#[tokio::test]
async fn retries_temporary_failures_without_showing_them_to_the_model() {
    let fixture = fixture(FAST_RETRY, [Reply::Error("529 overloaded".into()), Reply::text("ok")]);
    fixture.prompt("hi").await;
    assert_eq!(fixture.transcript(), ["user hi", "assistant ok"]);
    assert_eq!(fixture.notices("auto_retry_end")[0]["success"], true);
    let ends = fixture.notices("agent_end");
    assert_eq!(ends.iter().map(|end| &end["willRetry"]).collect::<Vec<_>>(), [true, false]);
    assert_eq!(fixture.faux.requests()[1].messages.len(), 1);
}

#[tokio::test]
async fn gives_up_after_the_last_attempt_and_on_permanent_errors() {
    let overloaded = || Reply::Error("529 overloaded".into());
    let fixture1 = fixture(FAST_RETRY, [overloaded(), overloaded(), overloaded()]);
    fixture1.prompt("hi").await;
    assert_eq!(fixture1.notices("auto_retry_start").len(), 2);
    assert_eq!(fixture1.notices("auto_retry_end")[0]["finalError"], "529 overloaded");

    let fixture2 = fixture(FAST_RETRY, [Reply::Error("401 bad key".into())]);
    fixture2.prompt("hi").await;
    assert!(fixture2.notices("auto_retry_start").is_empty());
}

const SMALL_KEEP: &str = r#"{"compaction": {"keepRecentTokens": 1000}, "retry": {"baseDelayMs": 1}}"#;

fn big_file(fixture: &Fixture) {
    std::fs::write(fixture.folder.path().join("big"), "word ".repeat(1500)).unwrap();
}

#[tokio::test]
async fn compacts_in_the_middle_of_a_run() {
    let fixture = fixture(SMALL_KEEP, []);
    big_file(&fixture);
    let read = |id: &str| Reply::tool(id, "read", json!({"path": "big"}));
    fixture.faux.push(read("1"));
    // The model has 100k tokens, so this reply reports a nearly full conversation.
    fixture.faux.push_with_usage(read("2"), 95_000);
    fixture.faux.push(Reply::text("my notes"));
    fixture.faux.push(Reply::text("finished"));
    fixture.prompt("start").await;
    let transcript = fixture.transcript();
    assert!(transcript[0].starts_with("summary my notes"), "{transcript:?}");
    assert_eq!(transcript[1..].iter().map(|line| &line[..4]).collect::<Vec<_>>(), ["assi", "tool", "assi"]);
    let ends = fixture.notices("compaction_end");
    assert_eq!((&ends[0]["reason"], &ends[0]["errorMessage"]), (&json!("threshold"), &Value::Null));
    assert_eq!(fixture.faux.requests().len(), 4, "the old token count must not trigger it again");
}

#[tokio::test]
async fn recovers_when_the_provider_says_it_is_too_long() {
    let fixture = fixture(SMALL_KEEP, []);
    big_file(&fixture);
    fixture.faux.push(Reply::tool("1", "read", json!({"path": "big"})));
    fixture.faux.push(Reply::text("read it"));
    fixture.prompt("first").await;
    fixture.faux.push(Reply::Error("400 prompt is too long: 9 tokens > 8 maximum".into()));
    fixture.faux.push(Reply::text("notes"));
    fixture.faux.push(Reply::text("answer"));
    fixture.prompt("second").await;
    assert_eq!(fixture.notices("compaction_end")[0]["willRetry"], true);
    assert_eq!(fixture.transcript().last().unwrap(), "assistant answer");
    assert!(fixture.transcript()[0].starts_with("summary notes"));
}

#[tokio::test]
async fn abort_works_while_waiting_for_a_retry() {
    let fixture = fixture(r#"{"retry": {"baseDelayMs": 60000}}"#, [Reply::Error("503".into())]);
    let session = fixture.session.clone();
    let run = tokio::spawn(async move { session.prompt("hi", Vec::new()).await });
    while fixture.notices("auto_retry_start").is_empty() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(fixture.session.prompt("again", Vec::new()).await.is_err());
    fixture.session.abort();
    tokio::time::timeout(Duration::from_secs(2), run).await.unwrap().unwrap().unwrap();
    assert_eq!(fixture.notices("agent_settled")[0]["aborted"], true);
    assert!(!fixture.session.is_busy());
}

#[tokio::test]
async fn going_back_starts_a_branch() {
    let fixture = fixture("{}", [Reply::text("one"), Reply::text("two"), Reply::text("three")]);
    fixture.prompt("a").await;
    fixture.prompt("b").await;
    let prompt = fixture.session.with_session(|session| {
        session.entries().iter().find(|entry| entry.prompt().as_deref() == Some("b")).unwrap().id.clone()
    });
    assert_eq!(fixture.session.navigate(&prompt).unwrap().as_deref(), Some("b"));
    fixture.prompt("c").await;
    assert_eq!(fixture.transcript(), ["user a", "assistant one", "user c", "assistant three"]);
}

#[tokio::test]
async fn shell_commands_reach_the_model_unless_hidden() {
    let fixture = fixture("{}", [Reply::text("ok")]);
    let signal = CancellationToken::new();
    fixture.session.run_bash("echo seen", false, &signal, &|_| {}).await.unwrap();
    fixture.session.run_bash("echo hidden", true, &signal, &|_| {}).await.unwrap();
    fixture.prompt("hi").await;
    let messages = &fixture.faux.requests()[0].messages;
    let Message::User(first) = &messages[0] else { panic!() };
    assert!(content_text(&first.content).contains("echo seen"));
    assert_eq!(messages.len(), 2);
}

#[tokio::test]
async fn a_missing_key_is_reported_before_anything_is_saved() {
    let fixture = fixture("{}", []);
    fixture.session.set_model(pi_ai::Model { provider: "nobody".into(), ..FauxProvider::model() });
    let error = fixture.session.prompt("hi", Vec::new()).await.unwrap_err();
    assert_eq!(error.to_string(), "There is no API key for nobody. Add one with /login.");
    assert!(fixture.session.with_session(|session| session.file().is_none()));
}

/// The file was written by the original pi 1.11.0, talking to a scripted model.
#[test]
fn reads_a_session_of_the_original_pi() {
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pi-1.11.0.jsonl");
    let session = Session::open(&file).unwrap();
    let messages = session.conversation().messages;
    let count = |wanted: fn(&AgentMessage) -> bool| messages.iter().filter(|message| wanted(message)).count();
    assert_eq!(count(|message| matches!(message, AgentMessage::User(_))), 2);
    assert_eq!(count(|message| matches!(message, AgentMessage::ToolResult(_))), 4);
    assert_eq!(count(|message| matches!(message, AgentMessage::Assistant(_))), 6);
    let last = messages.last().unwrap();
    assert!(
        matches!(last, AgentMessage::Assistant(reply) if content_text(&reply.content) == "done after 12 messages")
    );
}
