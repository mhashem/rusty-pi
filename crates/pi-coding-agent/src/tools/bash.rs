use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use pi_agent::{Tool, ToolContext, ToolOutput};
use pi_ai::{CancellationToken, JsonObject, ToolDef};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;
use tokio::time::{Instant, sleep_until};

use super::output::{MAX_BYTES, MAX_LINES, floor_boundary, size};
use super::{define, text};

/// How often the user sees new output.
const UPDATE_INTERVAL: Duration = Duration::from_millis(100);
/// A background process can keep the pipes open after the shell exits. Reading goes on while
/// output keeps arriving, but not for long.
const QUIET_TIME: Duration = Duration::from_millis(100);
const LINGER_TIME: Duration = Duration::from_secs(2);

/// Which shell runs commands, and what it gets.
#[derive(Debug, Clone, Default)]
pub struct Shell {
    /// Default: `bash`, or `sh` where there is no bash.
    pub path: Option<String>,
    pub prefix: Option<String>,
    /// Extra environment variables, such as the session id.
    pub env: Vec<(String, String)>,
}

pub(super) struct Bash {
    cwd: PathBuf,
    shell: Shell,
    definition: ToolDef,
}

impl Bash {
    pub fn new(cwd: &Path, shell: Shell) -> Self {
        let description = format!(
            "Run a bash command in the working directory. Returns stdout and stderr. Only the last {MAX_LINES} lines or {} are returned; longer output is saved to a file.",
            size(MAX_BYTES)
        );
        let definition = define(
            "bash",
            &description,
            &[
                ("command", "string", "Command to run"),
                ("timeout?", "number", "Stop the command after this many seconds. No limit by default"),
            ],
        );
        Self { cwd: cwd.to_owned(), shell, definition }
    }
}

#[async_trait]
impl Tool for Bash {
    fn definition(&self) -> &ToolDef {
        &self.definition
    }

    async fn execute(&self, arguments: JsonObject, context: ToolContext<'_>) -> Result<ToolOutput, String> {
        let timeout = match arguments.get("timeout").and_then(Value::as_f64) {
            Some(seconds) if seconds > 0.0 => {
                Some(Duration::try_from_secs_f64(seconds).map_err(|_| "timeout is too large".to_owned())?)
            }
            Some(_) => return Err("timeout must be greater than 0".into()),
            None => None,
        };
        let update = |output: &str| (context.update)(ToolOutput::text(output));
        let command = text(&arguments, "command");
        let result = run_command(command, &self.cwd, &self.shell, timeout, &context.signal, &update).await?;
        let mut text = result.output.clone();
        if let Some(note) = &result.note {
            text.push_str(&format!("\n\n[{note}]"));
        }
        let status = match result.ending {
            Ending::Exited(0) => None,
            Ending::Exited(code) => Some(format!("Command exited with code {code}")),
            Ending::TimedOut => {
                Some(format!("Command timed out after {} seconds", timeout.unwrap_or_default().as_secs_f64()))
            }
            Ending::Aborted => Some("Command aborted".into()),
        };
        if text.is_empty() {
            text = "(no output)".into();
        }
        if let Some(status) = &status {
            text.push_str(&format!("\n\n{status}"));
        }
        let details = result.full_output.map(|path| json!({"fullOutputPath": path}));
        Ok(ToolOutput { details, is_error: status.is_some(), ..ToolOutput::text(text) })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ending {
    /// Killed by a signal counts as 128 plus its number, as in a shell.
    Exited(i32),
    TimedOut,
    Aborted,
}

#[derive(Debug, Clone)]
pub struct BashResult {
    /// The end of the combined output.
    pub output: String,
    /// Says what was left out, if anything.
    pub note: Option<String>,
    pub full_output: Option<PathBuf>,
    pub ending: Ending,
}

/// Runs a command to its end. `Err` means it could not be started.
pub async fn run_command(
    command: &str,
    cwd: &Path,
    shell: &Shell,
    timeout: Option<Duration>,
    signal: &CancellationToken,
    update: &(dyn Fn(&str) + Send + Sync),
) -> Result<BashResult, String> {
    if !cwd.is_dir() {
        return Err(format!("The working directory {} no longer exists", cwd.display()));
    }
    let mut child = spawn(command, cwd, shell)?;
    // Tells the group kill which processes belong to this command, even after the shell is gone.
    let group = Group(child.id());
    let (sender, mut chunks) = mpsc::channel(64);
    forward(child.stdout.take(), sender.clone());
    forward(child.stderr.take(), sender);

    let deadline = timeout.map(|timeout| Instant::now() + timeout);
    let mut capture = Capture::default();
    let mut next_update = Instant::now();
    let mut dirty = false;
    let mut ending = None;
    let mut pipes_open = true;
    // Set once the shell exited: when to stop waiting for more output.
    let mut quiet_at = Instant::now();
    let mut linger_until = Instant::now();
    while ending.is_none() || pipes_open {
        tokio::select! {
            chunk = chunks.recv(), if pipes_open => match chunk {
                Some(chunk) => {
                    capture.push(&chunk);
                    dirty = true;
                    quiet_at = Instant::now() + QUIET_TIME;
                }
                None => pipes_open = false,
            },
            status = child.wait(), if ending.is_none() => {
                ending = Some(Ending::Exited(exit_code(&status.map_err(|error| error.to_string())?)));
                quiet_at = Instant::now() + QUIET_TIME;
                linger_until = Instant::now() + LINGER_TIME;
            }
            () = sleep_until(quiet_at.min(linger_until)), if ending.is_some() => break,
            () = signal.cancelled(), if ending.is_none() => {
                group.kill();
                ending = Some(Ending::Aborted);
                break;
            }
            () = sleep_until(deadline.unwrap_or_else(Instant::now)), if deadline.is_some() && ending.is_none() => {
                group.kill();
                ending = Some(Ending::TimedOut);
                break;
            }
            () = sleep_until(next_update), if dirty => {
                update(&capture.tail().0);
                dirty = false;
                next_update = Instant::now() + UPDATE_INTERVAL;
            }
        }
    }
    while let Ok(chunk) = chunks.try_recv() {
        capture.push(&chunk);
    }
    if matches!(ending, Some(Ending::Exited(_))) {
        // Servers started with & are meant to keep running.
        std::mem::forget(group);
    }
    Ok(capture.finish(ending.unwrap_or(Ending::Aborted)))
}

fn spawn(command: &str, cwd: &Path, shell: &Shell) -> Result<Child, String> {
    let program = match &shell.path {
        Some(path) => path.as_str(),
        None if Path::new("/bin/bash").exists() || Path::new("/usr/bin/bash").exists() => "bash",
        None => "sh",
    };
    let command = match &shell.prefix {
        Some(prefix) => format!("{prefix}\n{command}"),
        None => command.to_owned(),
    };
    let mut process = Command::new(program);
    process
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .envs(shell.env.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    process.spawn().map_err(|error| format!("Could not start {program}: {error}"))
}

fn exit_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    status.code().unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
}

/// A command and everything it started. Dropping it stops them all.
struct Group(Option<u32>);

impl Group {
    fn kill(&self) {
        if let Some(id) = self.0 {
            // SAFETY: killpg only sends a signal. The group was created for this command.
            unsafe { libc::killpg(id as i32, libc::SIGKILL) };
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.kill();
    }
}

fn forward(pipe: Option<impl AsyncRead + Unpin + Send + 'static>, sender: mpsc::Sender<Vec<u8>>) {
    let Some(mut pipe) = pipe else { return };
    tokio::spawn(async move {
        let mut buffer = vec![0; 16 * 1024];
        while let Ok(count @ 1..) = pipe.read(&mut buffer).await {
            if sender.send(buffer[..count].to_vec()).await.is_err() {
                break;
            }
        }
    });
}

/// Keeps the end of the output in memory, and all of it in a file once it gets long.
#[derive(Default)]
struct Capture {
    tail: VecDeque<u8>,
    total_bytes: usize,
    newlines: usize,
    ends_with_newline: bool,
    file: Option<Result<tempfile::NamedTempFile, String>>,
}

impl Capture {
    fn push(&mut self, chunk: &[u8]) {
        self.total_bytes += chunk.len();
        self.newlines += chunk.iter().filter(|&&byte| byte == b'\n').count();
        self.ends_with_newline = chunk.last() == Some(&b'\n');
        self.tail.extend(chunk);
        let too_long = self.total_bytes > MAX_BYTES || self.newlines > MAX_LINES;
        if too_long && self.file.is_none() {
            // Nothing has been dropped yet, so the tail is still the whole output.
            let create = || -> std::io::Result<_> {
                let mut file = tempfile::Builder::new().prefix("rusty-pi-bash-").suffix(".log").tempfile()?;
                let (first, second) = self.tail.as_slices();
                file.write_all(first)?;
                file.write_all(second)?;
                Ok(file)
            };
            self.file = Some(create().map_err(|error| error.to_string()));
        } else if let Some(Ok(file)) = &mut self.file
            && let Err(error) = file.write_all(chunk)
        {
            self.file = Some(Err(error.to_string()));
        }
        // Twice the limit, so that this does not happen for every chunk.
        if self.file.is_some() && self.tail.len() > 2 * MAX_BYTES {
            self.tail.drain(..self.tail.len() - MAX_BYTES - 4);
        }
    }

    fn total_lines(&self) -> usize {
        self.newlines + usize::from(self.total_bytes > 0 && !self.ends_with_newline)
    }

    /// The last lines within the limits, and how many there are.
    fn tail(&self) -> (String, usize) {
        let bytes: Vec<u8> = self.tail.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let text = text.strip_suffix('\n').unwrap_or(&text);
        let mut start = text.len();
        let mut lines = 0;
        for line in text.split('\n').rev() {
            let next = start.saturating_sub(line.len() + usize::from(lines > 0));
            if lines == MAX_LINES || text.len() - next > MAX_BYTES {
                break;
            }
            start = next;
            lines += 1;
        }
        if lines == 0 && !text.is_empty() {
            // One endless line: show its end.
            let cut = text.len() - MAX_BYTES;
            let cut = if text.is_char_boundary(cut) { cut } else { floor_boundary(text, cut) + 1 };
            let cut = (cut..text.len()).find(|&index| text.is_char_boundary(index)).unwrap_or(text.len());
            return (text[cut..].to_owned(), 0);
        }
        (text[start..].to_owned(), lines)
    }

    fn finish(mut self, ending: Ending) -> BashResult {
        let (output, lines) = self.tail();
        let total = self.total_lines();
        let mut full_output = None;
        let note = self.file.take().map(|file| {
            let saved = file.and_then(|file| file.keep().map_err(|error| error.to_string()));
            let place = match saved {
                Ok((_, path)) => {
                    let place = format!("Full output: {}", path.display());
                    full_output = Some(path);
                    place
                }
                Err(error) => format!("The full output could not be saved: {error}"),
            };
            if lines == 0 {
                format!("Last {} of line {total}. {place}", size(output.len()))
            } else {
                format!("Lines {}-{total} of {total}. {place}", total - lines + 1)
            }
        });
        BashResult { output, note, full_output, ending }
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{call, call_with, shown};
    use super::*;

    fn bash() -> Bash {
        Bash::new(Path::new("/"), Shell::default())
    }

    async fn run(command: &str) -> ToolOutput {
        call(&bash(), json!({"command": command})).await.unwrap()
    }

    #[tokio::test]
    async fn returns_output_and_exit_code() {
        assert_eq!(shown(&run("echo out; echo err >&2").await).lines().count(), 2);
        let failed = run("echo no; exit 3").await;
        assert_eq!(shown(&failed), "no\n\nCommand exited with code 3");
        assert!(failed.is_error);
        assert_eq!(shown(&run("true").await), "(no output)");
        assert!(shown(&run("kill -TERM $$").await).contains("code 143"));
    }

    #[tokio::test]
    async fn keeps_the_end_of_long_output_and_saves_the_rest() {
        let output = run("seq 1 5000").await;
        let text = shown(&output);
        assert!(
            text.starts_with("3001\n") && text.contains("[Lines 3001-5000 of 5000. Full output: "),
            "{text:.200}"
        );
        let path = output.details.unwrap()["fullOutputPath"].as_str().unwrap().to_owned();
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 5000);
        std::fs::remove_file(path).unwrap();

        let output = run("head -c 200000 /dev/zero | tr '\\0' 'é'").await;
        assert!(shown(&output).contains("of line 1. Full output"));
        std::fs::remove_file(output.details.unwrap()["fullOutputPath"].as_str().unwrap()).unwrap();
    }

    /// Runs `sleep` with a recognisable duration and reports whether it is still alive.
    fn is_alive(marker: &str) -> bool {
        let found = std::process::Command::new("pgrep").args(["-f", &format!("^sleep {marker}")]).output();
        found.unwrap().status.success()
    }

    #[tokio::test]
    async fn timeout_stops_the_whole_process_tree() {
        let clock = Instant::now();
        let arguments = json!({"command": "echo start; (sleep 71.0901 & wait)", "timeout": 0.3});
        let output = call(&bash(), arguments).await.unwrap();
        assert_eq!(shown(&output), "start\n\nCommand timed out after 0.3 seconds");
        assert!(clock.elapsed() < Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!is_alive("71.0901"));
    }

    #[tokio::test]
    async fn abort_stops_the_command() {
        let signal = CancellationToken::new();
        let cancel = signal.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            cancel.cancel();
        });
        let output = call_with(&bash(), json!({"command": "echo hi; sleep 71.0902"}), signal).await.unwrap();
        assert_eq!(shown(&output), "hi\n\nCommand aborted");
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!is_alive("71.0902"));
    }

    #[tokio::test]
    async fn background_processes_do_not_block_and_keep_running() {
        let clock = Instant::now();
        assert_eq!(shown(&run("sleep 3.0903 & echo started").await), "started");
        assert!(clock.elapsed() < Duration::from_secs(2));
        assert!(is_alive("3.0903"));
        let clock = Instant::now();
        run("(for i in $(seq 60); do echo tick; sleep 0.05; done) & true").await;
        assert!(clock.elapsed() < Duration::from_millis(2900));
    }

    #[tokio::test]
    async fn prefix_and_environment_reach_the_command() {
        let shell = Shell { prefix: Some("X=1".into()), env: vec![("Y".into(), "2".into())], path: None };
        let output = call(&Bash::new(Path::new("/"), shell), json!({"command": "echo $X$Y"})).await.unwrap();
        assert_eq!(shown(&output), "12");
    }
}
