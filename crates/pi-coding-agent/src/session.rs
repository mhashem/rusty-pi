//! Saved conversations.
//!
//! A session is a file with one JSON object per line: a header, then entries. Every entry names its
//! parent, so entries form a tree, and the conversation is the path from the root to the current
//! entry (the leaf). Going back and continuing from an earlier point just adds another branch;
//! nothing is ever changed or removed. The format is version 3 of pi's.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, SecondsFormat, Utc};
use pi_agent::{AgentMessage, BranchSummary, CompactionSummary, CustomMessage};
use pi_ai::{Content, ThinkingLevel, Usage, content_text};
use serde_json::{Value, json};
use uuid::Uuid;

const VERSION: u64 = 3;

/// One line of the file. `raw` is the line itself, including fields this program does not know.
#[derive(Debug, Clone)]
pub struct Entry {
    pub id: String,
    pub parent: Option<String>,
    /// Milliseconds since the Unix epoch.
    pub timestamp: i64,
    pub kind: Kind,
    pub raw: Value,
}

#[derive(Debug, Clone)]
pub enum Kind {
    Message(Box<AgentMessage>),
    ModelChange {
        provider: String,
        model: String,
    },
    ThinkingChange(ThinkingLevel),
    Compaction {
        summary: String,
        first_kept: String,
        tokens_before: u64,
        usage: Option<Usage>,
    },
    BranchSummary {
        summary: String,
        from: String,
        usage: Option<Usage>,
    },
    Name(Option<String>),
    /// Hides an earlier message from the model or replaces its content.
    ContextEdit {
        target: String,
        content: Option<Value>,
    },
    /// Something this program does not use. It stays in the file.
    Other,
}

impl Entry {
    fn parse(raw: Value) -> Option<Self> {
        let text = |name: &str| raw[name].as_str().map(str::to_owned);
        let timestamp = parse_time(raw["timestamp"].as_str().unwrap_or(""));
        let usage = || serde_json::from_value(raw["usage"].clone()).ok();
        let kind = match raw["type"].as_str()? {
            "message" => match serde_json::from_value(raw["message"].clone()) {
                Ok(message) => Kind::Message(Box::new(message)),
                Err(_) => Kind::Other,
            },
            "custom_message" => Kind::Message(Box::new(AgentMessage::Custom(CustomMessage {
                custom_type: text("customType").unwrap_or_default(),
                content: raw["content"].clone(),
                display: raw["display"].as_bool().unwrap_or(false),
                details: raw.get("details").cloned(),
                timestamp,
            }))),
            "model_change" => Kind::ModelChange { provider: text("provider")?, model: text("modelId")? },
            "thinking_level_change" => {
                text("thinkingLevel")?.parse().map_or(Kind::Other, Kind::ThinkingChange)
            }
            "compaction" => Kind::Compaction {
                summary: text("summary")?,
                first_kept: text("firstKeptEntryId").unwrap_or_default(),
                tokens_before: raw["tokensBefore"].as_u64().unwrap_or(0),
                usage: usage(),
            },
            "branch_summary" => Kind::BranchSummary {
                summary: text("summary")?,
                from: text("fromId").unwrap_or_default(),
                usage: usage(),
            },
            "session_info" => Kind::Name(text("name").filter(|name| !name.trim().is_empty())),
            "context_edit" => Kind::ContextEdit {
                target: text("targetId")?,
                content: raw["replacement"].get("content").cloned(),
            },
            _ => Kind::Other,
        };
        Some(Self { id: text("id")?, parent: text("parentId"), timestamp, kind, raw })
    }

    pub fn message(&self) -> Option<&AgentMessage> {
        match &self.kind {
            Kind::Message(message) => Some(message),
            _ => None,
        }
    }

    /// The text of a user's prompt.
    pub fn prompt(&self) -> Option<String> {
        match self.message()? {
            AgentMessage::User(message) => Some(content_text(&message.content)),
            _ => None,
        }
    }

    fn usage(&self) -> Option<&Usage> {
        match &self.kind {
            Kind::Message(message) => match &**message {
                AgentMessage::Assistant(message) => Some(&message.usage),
                _ => None,
            },
            Kind::Compaction { usage, .. } | Kind::BranchSummary { usage, .. } => usage.as_ref(),
            _ => None,
        }
    }
}

fn parse_time(text: &str) -> i64 {
    DateTime::parse_from_rfc3339(text).map_or(0, |time| time.timestamp_millis())
}

fn now() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Millis, true)
}

/// What the current branch amounts to.
#[derive(Debug, Clone, Default)]
pub struct Conversation {
    pub messages: Vec<AgentMessage>,
    /// Provider and id of the last model used.
    pub model: Option<(String, String)>,
    pub thinking: Option<ThinkingLevel>,
}

pub struct Session {
    header: Value,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    leaf: Option<String>,
    /// `None` keeps the session in memory only.
    path: Option<PathBuf>,
    /// The file is created with the first prompt, so that just starting the program leaves nothing
    /// behind.
    written: bool,
}

impl Session {
    /// A new session, saved in `folder` once it has content.
    pub fn create(cwd: &Path, folder: Option<&Path>) -> Self {
        Self::with_id(cwd, folder, Uuid::now_v7().to_string(), None)
    }

    pub fn with_id(cwd: &Path, folder: Option<&Path>, id: String, parent: Option<&Path>) -> Self {
        let timestamp = now();
        let path =
            folder.map(|folder| folder.join(format!("{}_{id}.jsonl", timestamp.replace([':', '.'], "-"))));
        let mut header =
            json!({"type": "session", "version": VERSION, "id": id, "timestamp": timestamp, "cwd": cwd});
        if let Some(parent) = parent {
            header["parentSession"] = json!(parent);
        }
        Self { header, entries: Vec::new(), index: HashMap::new(), leaf: None, path, written: false }
    }

    pub fn open(path: &Path) -> Result<Self> {
        let failed = || format!("Could not open session {}", path.display());
        let text = std::fs::read(path).with_context(failed)?;
        let text = String::from_utf8_lossy(&text);
        let mut lines = text.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok());
        let header = lines.next().filter(|line| line["type"] == "session" && line["id"].is_string());
        let Some(header) = header else { bail!("{} is not a session file", path.display()) };
        let version = header["version"].as_u64().unwrap_or(1);
        if version != VERSION {
            bail!(
                "{} uses session format {version}, but only {VERSION} is supported. Open it once with a current version of pi to convert it.",
                path.display()
            );
        }
        let mut session = Self {
            header,
            entries: Vec::new(),
            index: HashMap::new(),
            leaf: None,
            path: Some(path.to_owned()),
            written: true,
        };
        for entry in lines.filter_map(Entry::parse) {
            session.remember(entry);
        }
        // A crash can leave half a line at the end. New entries must not be glued to it.
        if !text.ends_with('\n') {
            append(path, "\n").with_context(failed)?;
        }
        Ok(session)
    }

    fn remember(&mut self, entry: Entry) {
        self.leaf = Some(entry.id.clone());
        self.index.insert(entry.id.clone(), self.entries.len());
        self.entries.push(entry);
    }

    pub fn id(&self) -> &str {
        self.header["id"].as_str().unwrap_or("")
    }

    pub fn header(&self) -> &Value {
        &self.header
    }

    /// The working directory the session was started in.
    pub fn cwd(&self) -> PathBuf {
        PathBuf::from(self.header["cwd"].as_str().unwrap_or(""))
    }

    /// The file, once there is one.
    pub fn file(&self) -> Option<&Path> {
        self.path.as_deref().filter(|_| self.written)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn entry(&self, id: &str) -> Option<&Entry> {
        self.index.get(id).map(|&index| &self.entries[index])
    }

    pub fn leaf(&self) -> Option<&str> {
        self.leaf.as_deref()
    }

    /// Continues from another entry, or from the very beginning. The next entry starts a branch.
    pub fn set_leaf(&mut self, id: Option<&str>) -> Result<()> {
        if let Some(id) = id
            && !self.index.contains_key(id)
        {
            bail!("The session has no entry {id}");
        }
        self.leaf = id.map(Into::into);
        Ok(())
    }

    pub fn name(&self) -> Option<&str> {
        self.entries.iter().rev().find_map(|entry| match &entry.kind {
            Kind::Name(name) => Some(name.as_deref()),
            _ => None,
        })?
    }

    /// Adds an entry after the current one and saves it. Returns its id.
    fn append(&mut self, kind: &str, mut fields: Value) -> Result<String> {
        let id = loop {
            let id = Uuid::new_v4().simple().to_string()[..8].to_owned();
            if !self.index.contains_key(&id) {
                break id;
            }
        };
        let mut raw = json!({"type": kind, "id": id, "parentId": self.leaf, "timestamp": now()});
        if let (Some(raw), Some(fields)) = (raw.as_object_mut(), fields.as_object_mut()) {
            raw.append(fields);
        }
        let entry = Entry::parse(raw).context("Could not build a session entry")?;
        // Saved first: an entry that is not in the file must not become a parent.
        self.save(&entry)?;
        self.remember(entry);
        Ok(id)
    }

    fn save(&mut self, entry: &Entry) -> Result<()> {
        let Some(path) = &self.path else { return Ok(()) };
        let failed = || format!("Could not save the session to {}", path.display());
        if self.written {
            return append(path, &format!("{}\n", entry.raw)).with_context(failed);
        }
        if !matches!(entry.message(), Some(AgentMessage::User(_) | AgentMessage::BashExecution(_))) {
            return Ok(());
        }
        self.write_all(path, Some(entry)).with_context(failed)?;
        self.written = true;
        Ok(())
    }

    fn write_all(&self, path: &Path, last: Option<&Entry>) -> std::io::Result<()> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        let mut text = format!("{}\n", self.header);
        for entry in self.entries.iter().chain(last) {
            text.push_str(&format!("{}\n", entry.raw));
        }
        create_private(path)?.write_all(text.as_bytes())
    }

    pub fn append_message(&mut self, message: &AgentMessage) -> Result<String> {
        self.append("message", json!({"message": message}))
    }

    pub fn append_model(&mut self, provider: &str, model: &str) -> Result<String> {
        self.append("model_change", json!({"provider": provider, "modelId": model}))
    }

    pub fn append_thinking(&mut self, level: ThinkingLevel) -> Result<String> {
        self.append("thinking_level_change", json!({"thinkingLevel": level}))
    }

    pub fn append_name(&mut self, name: &str) -> Result<String> {
        self.append("session_info", json!({"name": name.trim()}))
    }

    pub fn append_compaction(
        &mut self,
        summary: &str,
        first_kept: &str,
        tokens_before: u64,
        details: &Value,
        usage: &Usage,
    ) -> Result<String> {
        self.append(
            "compaction",
            json!({
                "summary": summary, "firstKeptEntryId": first_kept, "tokensBefore": tokens_before,
                "details": details, "usage": usage,
            }),
        )
    }

    /// Entries from the root to the leaf.
    pub fn branch(&self) -> Vec<&Entry> {
        self.branch_to(self.leaf.as_deref())
    }

    fn branch_to(&self, leaf: Option<&str>) -> Vec<&Entry> {
        let mut branch = Vec::new();
        let mut seen = HashSet::new();
        let mut current = leaf.and_then(|id| self.entry(id));
        while let Some(entry) = current.filter(|entry| seen.insert(entry.id.as_str())) {
            branch.push(entry);
            current = entry.parent.as_deref().and_then(|id| self.entry(id));
        }
        branch.reverse();
        branch
    }

    /// Entries whose messages the model sees, each with its messages. After a compaction these are
    /// the summary, the entries it kept, and everything since.
    pub fn visible(&self) -> Vec<(&Entry, Vec<AgentMessage>)> {
        let branch = self.branch();
        let compaction = branch.iter().rposition(|entry| matches!(entry.kind, Kind::Compaction { .. }));
        let mut chosen: Vec<&Entry> = Vec::new();
        let since = match compaction {
            Some(position) => {
                chosen.push(branch[position]);
                if let Kind::Compaction { first_kept, .. } = &branch[position].kind {
                    chosen.extend(branch[..position].iter().skip_while(|entry| entry.id != *first_kept));
                }
                position + 1
            }
            None => 0,
        };
        chosen.extend(&branch[since..]);
        let edits: HashMap<&str, &Option<Value>> = chosen
            .iter()
            .filter_map(|entry| match &entry.kind {
                Kind::ContextEdit { target, content } => Some((target.as_str(), content)),
                _ => None,
            })
            .collect();
        let compacted_at = compaction.map_or(0, |position| branch[position].timestamp);
        chosen
            .into_iter()
            .enumerate()
            .map(|(index, entry)| {
                let message = match &entry.kind {
                    Kind::Message(message) => Some((**message).clone()),
                    // An older compaction inside the kept part is already covered by the newest.
                    Kind::Compaction { summary, tokens_before, .. } if index == 0 => {
                        Some(AgentMessage::CompactionSummary(CompactionSummary {
                            summary: summary.clone(),
                            tokens_before: *tokens_before,
                            timestamp: entry.timestamp,
                        }))
                    }
                    Kind::BranchSummary { summary, from, .. } => {
                        Some(AgentMessage::BranchSummary(BranchSummary {
                            summary: summary.clone(),
                            from_id: Some(from.clone()),
                            timestamp: entry.timestamp,
                        }))
                    }
                    _ => None,
                };
                let message = match edits.get(entry.id.as_str()) {
                    Some(None) => None,
                    Some(Some(content)) => message.map(|message| with_content(message, content)),
                    None => message,
                };
                let message = message.map(|mut message| {
                    // Token counts from before a compaction say nothing about the size now.
                    if let AgentMessage::Assistant(assistant) = &mut message
                        && entry.timestamp < compacted_at
                    {
                        assistant.usage = Usage::default();
                    }
                    message
                });
                (entry, message.into_iter().collect())
            })
            .collect()
    }

    pub fn conversation(&self) -> Conversation {
        let mut conversation = Conversation {
            messages: self.visible().into_iter().flat_map(|(_, messages)| messages).collect(),
            ..Default::default()
        };
        for entry in self.branch() {
            match &entry.kind {
                Kind::ModelChange { provider, model } => {
                    conversation.model = Some((provider.clone(), model.clone()));
                }
                Kind::ThinkingChange(level) => conversation.thinking = Some(*level),
                Kind::Message(message) => {
                    if let AgentMessage::Assistant(message) = &**message {
                        conversation.model = Some((message.provider.clone(), message.model.clone()));
                    }
                }
                _ => {}
            }
        }
        conversation
    }

    /// Everything spent on this session, abandoned branches and summaries included.
    pub fn total_usage(&self) -> Usage {
        let mut total = Usage::default();
        self.entries.iter().filter_map(Entry::usage).for_each(|usage| total.add(usage));
        total
    }

    /// Copies the branch up to `leaf` into a new session in `folder`. The copy is saved right away
    /// when it has content.
    pub fn fork(&self, cwd: &Path, folder: Option<&Path>, leaf: Option<&str>) -> Result<Self> {
        let source = self.file().map(Path::to_owned);
        let mut copy = Self::with_id(cwd, folder, Uuid::now_v7().to_string(), source.as_deref());
        for entry in self.branch_to(leaf) {
            copy.remember(entry.clone());
        }
        if let Some(path) = &copy.path
            && copy.entries.iter().any(|entry| entry.prompt().is_some())
        {
            copy.write_all(path, None).with_context(|| format!("Could not save {}", path.display()))?;
            copy.written = true;
        }
        Ok(copy)
    }
}

fn with_content(message: AgentMessage, content: &Value) -> AgentMessage {
    let mut value = serde_json::to_value(&message).unwrap_or_default();
    value["content"] = content.clone();
    serde_json::from_value(value).unwrap_or(message)
}

fn create_private(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)
}

fn append(path: &Path, text: &str) -> std::io::Result<()> {
    OpenOptions::new().append(true).open(path)?.write_all(text.as_bytes())
}

/// The folder for a project's sessions inside the sessions folder.
pub fn project_folder(sessions: &Path, cwd: &Path) -> PathBuf {
    let name = cwd.to_string_lossy().trim_start_matches('/').replace(['/', '\\', ':'], "-");
    sessions.join(format!("--{name}--"))
}

/// What a session picker shows.
#[derive(Debug, Clone)]
pub struct Info {
    pub path: PathBuf,
    pub id: String,
    pub name: Option<String>,
    pub cwd: PathBuf,
    pub first_prompt: String,
    pub messages: usize,
    pub modified: SystemTime,
}

/// Sessions in a folder, the most recently used first. Files that are not sessions are skipped.
pub fn list(folder: &Path) -> Vec<Info> {
    let files = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|entry| entry.path());
    let mut sessions: Vec<Info> = files
        .filter(|path| path.extension().is_some_and(|name| name == "jsonl"))
        .filter_map(|path| info(&path))
        .collect();
    sessions.sort_by_key(|session| std::cmp::Reverse(session.modified));
    sessions
}

/// Sessions of every project.
pub fn list_all(sessions: &Path) -> Vec<Info> {
    let folders = std::fs::read_dir(sessions).into_iter().flatten().flatten().map(|entry| entry.path());
    let mut all: Vec<Info> = folders.filter(|path| path.is_dir()).flat_map(|folder| list(&folder)).collect();
    all.sort_by_key(|session| std::cmp::Reverse(session.modified));
    all
}

fn info(path: &Path) -> Option<Info> {
    let file = File::open(path).ok()?;
    let modified = file.metadata().ok()?.modified().ok()?;
    let mut lines = BufReader::new(file).lines().map_while(Result::ok);
    let header: Value = serde_json::from_str(&lines.next()?).ok()?;
    if header["type"] != "session" {
        return None;
    }
    let mut info = Info {
        path: path.to_owned(),
        id: header["id"].as_str()?.to_owned(),
        name: None,
        cwd: PathBuf::from(header["cwd"].as_str().unwrap_or("")),
        first_prompt: String::new(),
        messages: 0,
        modified,
    };
    for line in lines {
        // Parsing every line would make long lists slow. Only a few kinds matter.
        if line.starts_with(r#"{"type":"message""#) {
            info.messages += 1;
            if info.first_prompt.is_empty() && line.contains(r#""role":"user""#) {
                let entry = serde_json::from_str(&line).ok().and_then(Entry::parse);
                info.first_prompt = entry.and_then(|entry| entry.prompt()).unwrap_or_default();
            }
        } else if line.starts_with(r#"{"type":"session_info""#) {
            let entry: Value = serde_json::from_str(&line).unwrap_or_default();
            info.name = entry["name"].as_str().filter(|name| !name.is_empty()).map(Into::into);
        }
    }
    Some(info)
}

/// Finds a session by file path, or by the start of its id. The current project is searched first.
pub fn find(sessions: &Path, project: &Path, text: &str) -> Result<PathBuf> {
    let path = crate::paths::expand_home(text);
    if path.is_file() {
        return Ok(path);
    }
    for candidates in [list(project), list_all(sessions)] {
        let mut matches: Vec<Info> =
            candidates.into_iter().filter(|info| info.id.starts_with(text)).collect();
        match matches.len() {
            0 => {}
            1 => return Ok(matches.remove(0).path),
            count => bail!("{count} sessions start with \"{text}\". Give more of the id."),
        }
    }
    bail!("No session found for \"{text}\"")
}

/// Text blocks of a message, for lists.
pub fn summary_line(content: &[Content]) -> String {
    content_text(content).split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{AssistantMessage, StopReason, UserMessage, now_ms};

    fn user(text: &str) -> AgentMessage {
        AgentMessage::User(UserMessage::text(text))
    }

    fn assistant(text: &str, tokens: u64) -> AgentMessage {
        AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text(text)],
            provider: "p".into(),
            model: "m".into(),
            stop_reason: StopReason::Stop,
            usage: Usage { input: tokens, total_tokens: tokens, ..Default::default() },
            timestamp: now_ms(),
            ..Default::default()
        })
    }

    fn texts(session: &Session) -> Vec<String> {
        let show = |message: AgentMessage| match message {
            AgentMessage::User(message) => content_text(&message.content),
            AgentMessage::Assistant(message) => content_text(&message.content),
            AgentMessage::CompactionSummary(summary) => format!("<{}>", summary.summary),
            other => format!("{other:?}"),
        };
        session.conversation().messages.into_iter().map(show).collect()
    }

    #[test]
    fn saves_with_the_first_prompt_and_reopens() {
        let temp = tempfile::tempdir().unwrap();
        let mut session = Session::create(Path::new("/work"), Some(temp.path()));
        session.append_model("p", "m").unwrap();
        assert!(session.file().is_none());
        session.append_message(&user("hi")).unwrap();
        session.append_message(&assistant("hello", 5)).unwrap();
        session.append_thinking(ThinkingLevel::High).unwrap();
        session.append_name(" My work ").unwrap();

        let path = session.file().unwrap().to_owned();
        let reopened = Session::open(&path).unwrap();
        assert_eq!(texts(&reopened), ["hi", "hello"]);
        assert_eq!(reopened.name(), Some("My work"));
        let conversation = reopened.conversation();
        assert_eq!(conversation.thinking, Some(ThinkingLevel::High));
        assert_eq!(conversation.model, Some(("p".into(), "m".into())));
        assert_eq!(reopened.total_usage().total_tokens, 5);

        let listed = &list(temp.path())[0];
        assert_eq!((listed.first_prompt.as_str(), listed.messages), ("hi", 2));
        assert_eq!(listed.name.as_deref(), Some("My work"));
        assert_eq!(find(temp.path(), temp.path(), &session.id()[..13]).unwrap(), path);
    }

    #[test]
    fn branches_share_a_file() {
        let mut session = Session::create(Path::new("/"), None);
        let first = session.append_message(&user("a")).unwrap();
        session.append_message(&user("b")).unwrap();
        session.set_leaf(Some(&first)).unwrap();
        session.append_message(&user("c")).unwrap();
        assert_eq!(texts(&session), ["a", "c"]);
        assert_eq!(session.entries().len(), 3);
        assert_eq!(texts(&session.fork(Path::new("/"), None, Some(&first)).unwrap()), ["a"]);
        assert!(session.set_leaf(Some("nope")).is_err());
    }

    #[test]
    fn compaction_replaces_what_came_before() {
        let mut session = Session::create(Path::new("/"), None);
        session.append_message(&user("old")).unwrap();
        let kept = session.append_message(&user("kept")).unwrap();
        session.append_message(&assistant("reply", 90_000)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        session.append_compaction("sum", &kept, 90_000, &json!({}), &Usage::default()).unwrap();
        session.append_message(&user("new")).unwrap();
        assert_eq!(texts(&session), ["<sum>", "kept", "reply", "new"]);
        let usage = session.conversation().messages.iter().find_map(|message| match message {
            AgentMessage::Assistant(message) => Some(message.usage.total_tokens),
            _ => None,
        });
        assert_eq!(usage, Some(0), "old token counts are dropped");
        session.append_compaction("sum2", "", 1, &json!({}), &Usage::default()).unwrap();
        assert_eq!(texts(&session), ["<sum2>"]);
    }

    /// Entry shapes that only pi itself writes.
    const FROM_PI: &str = concat!(
        r#"{"type":"session","version":3,"id":"0190","timestamp":"2026-01-01T00:00:00.000Z","cwd":"/w"}"#,
        "\n",
        r#"{"type":"message","id":"s","parentId":null,"timestamp":"2026-01-01T00:00:00.000Z","message":{"role":"system","content":"","sections":{"preamble":"x"},"timestamp":0}}"#,
        "\n",
        r#"{"type":"message","id":"u","parentId":"s","timestamp":"2026-01-01T00:00:01.000Z","message":{"role":"user","content":"plain string","timestamp":1}}"#,
        "\n",
        r#"{"type":"message","id":"a","parentId":"u","timestamp":"2026-01-01T00:00:02.000Z","message":{"role":"assistant","content":[{"type":"text","text":"bad"}],"api":"x","provider":"p","model":"m","usage":{"input":1,"output":1,"cacheRead":0,"cacheWrite":0,"totalTokens":2,"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0,"total":0}},"stopReason":"error","errorMessage":"x","diagnostics":[{"type":"d"}],"timestamp":2}}"#,
        "\n",
        r#"{"type":"context_edit","id":"e","parentId":"a","timestamp":"2026-01-01T00:00:03.000Z","targetId":"a","replacement":null}"#,
        "\n",
        r#"{"type":"custom","id":"c","parentId":"e","timestamp":"2026-01-01T00:00:04.000Z","customType":"ext","data":{"k":1}}"#,
        "\n",
        r#"{"type":"custom_message","id":"m","parentId":"c","timestamp":"2026-01-01T00:00:05.000Z","customType":"ext","content":"note","display":true}"#,
        "\n",
        r#"{"type":"mess"#,
    );

    #[test]
    fn opens_files_from_pi_and_only_appends() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("s.jsonl");
        std::fs::write(&path, FROM_PI).unwrap();
        let mut session = Session::open(&path).unwrap();
        let llm = pi_agent::to_llm(&session.conversation().messages);
        let seen: Vec<String> = llm
            .iter()
            .map(|message| match message {
                pi_ai::Message::User(message) => content_text(&message.content),
                other => format!("{other:?}"),
            })
            .collect();
        assert_eq!(seen, ["plain string", "note"]);
        session.append_message(&user("next")).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(FROM_PI));
        let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(last["parentId"], "m");
    }

    #[test]
    fn rejects_other_files() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("x.jsonl");
        std::fs::write(&path, "{}\n").unwrap();
        assert!(Session::open(&path).err().unwrap().to_string().contains("not a session file"));
        std::fs::write(&path, r#"{"type":"session","id":"a"}"#).unwrap();
        assert!(Session::open(&path).err().unwrap().to_string().contains("format 1"));
        assert!(list(temp.path()).len() <= 1);
    }

    #[test]
    fn names_project_folders_like_pi() {
        assert_eq!(project_folder(Path::new("/s"), Path::new("/home/me/x")), Path::new("/s/--home-me-x--"));
    }
}
